"""Persistent MLX inference for a final-block LoRA with author and feature heads."""
import json
from pathlib import Path
import sys


def render(state, question):
    options = '\n'.join(f'{letter}. {key}: {value}' for letter, (key, value)
                        in zip('AB', question['crit'].items(), strict=True))
    return ('[kind] choice\n[state] ' + json.dumps(state, ensure_ascii=False, separators=(',', ':'))
            + '\n[question] ' + question['ins'] + '\n' + options + '\n[decision]:')


def load(model_dir, weights):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm.tuner.utils import linear_to_lora_layers
    from mlx_lm.utils import load_model
    from tokenizers import Tokenizer

    runtime = json.loads((weights / 'config.json').read_bytes())['runtime']
    files = runtime['files']
    if {p.name for p in model_dir.glob('model*.safetensors')} != {
            k for k in files if k.endswith('.safetensors')}:
        raise ValueError('Unexpected base model shards')
    recipe = json.loads((weights / 'paired.json').read_bytes())
    question = json.loads((weights / 'question.json').read_bytes())
    if list(question['crit']) != ['human', 'ai'] or not mx.metal.is_available():
        raise RuntimeError('Expected the paired author task and a Metal device')
    mx.set_cache_limit(512 << 20)
    tok = Tokenizer.from_file(str(model_dir / 'tokenizer.json'))
    tok.no_padding()
    tok.no_truncation()
    model, config = load_model(model_dir, lazy=True, strict=True, model_config={'model_type': 'qwen3_5'})
    if len(model.layers) != 32 or config['quantization']['bits'] != 8 or model.layers[-1].is_linear:
        raise ValueError('Unsupported JEV backbone')
    model.freeze()
    linear_to_lora_layers(model, 1, recipe['lora'])
    block = model.layers[-1]
    for _, layer in list(block.named_modules()):
        if hasattr(layer, 'lora_a') and isinstance(layer.linear, nn.QuantizedLinear):
            original = layer.linear
            dense = nn.Linear(1, 1, bias=False)
            dense.weight = mx.dequantize(original.weight, original.scales, original.get('biases'),
                                         group_size=original.group_size, bits=original.bits, mode=original.mode)
            if 'bias' in original:
                dense.bias = original.bias
            dense.freeze()
            layer.linear = dense
    saved = mx.load(str(weights / 'adapter.safetensors'))
    if {k: v.size for k, v in saved.items()} != recipe['parameters']:
        raise ValueError('Unexpected adapter tensors')
    lora = {k.removeprefix('block.'): v for k, v in saved.items() if k.startswith('block.')}
    expected = {key + '.' + side for key in recipe['lora']['keys'] for side in ('lora_a', 'lora_b')}
    shapes = {k: v.shape for k, v in tree_flatten(block.parameters()) if k in expected}
    if {k: v.shape for k, v in lora.items()} != shapes or shapes.keys() != expected:
        raise ValueError('Incomplete last-block adapter')
    block.load_weights(list(lora.items()), strict=False)
    model.eval()
    mx.eval(block.parameters())
    return model, tok, saved, question


def predict(model, tok, saved, question, row):
    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask

    ids = [tok.encode(render(s, question), add_special_tokens=False).ids for s in row['states']]
    width = max(map(len, ids))
    tokens = mx.array([v + [0] * (width - len(v)) for v in ids])
    inner = model.language_model.model
    h = inner.embed_tokens(tokens)
    mask = create_attention_mask(h)
    for i, layer in enumerate(model.layers):
        h = layer(h, mask=None if layer.is_linear else mask)
        if i % 4 == 3:
            mx.eval(h)
    ends = mx.array([len(v) - 1 for v in ids])
    features = inner.norm(h[mx.arange(2), ends]).astype(mx.float32)
    logits = mx.addmm(saved['author.bias'], features, saved['author.weight'].T)
    raw = logits[:, 0] - logits[:, 1] + mx.array(row['echo'])
    z = features * mx.rsqrt(mx.mean(features * features, axis=1, keepdims=True) + 1e-6)
    gate = 1 + .5 * mx.tanh(z @ saved['features.gate.weight'].T)
    vectors = mx.array(row['vectors'], dtype=mx.float32)
    bonus = (gate * mx.tanh(vectors @ saved['features.project.weight'].T)) @ saved['features.readout']
    a, b = (raw + bonus).tolist()
    return dict(logits=[a, b], margin=a-b, standalone=raw.tolist(), feature_delta=bonus.tolist())


if __name__ == '__main__':
    loaded = load(*map(Path, sys.argv[1:]))
    for line in sys.stdin:
        result = predict(*loaded, json.loads(line))
        print(json.dumps(result, allow_nan=False), flush=True)
