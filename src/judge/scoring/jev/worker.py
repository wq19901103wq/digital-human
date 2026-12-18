"""MLX inference only, in the local MLX interpreter. No training imports."""
import json
import math
from pathlib import Path
import sys


def predict(net, rows, config, fusion, question):
    import mlx.core as mx
    items = [net.renderer.render(state, question) for row in rows for state in row['states']]
    width = 32 * math.ceil(max(len(item.ids) for item in items) / 32)
    ids = mx.array([item.ids + [0] * (width - len(item.ids)) for item in items])
    ends = [[stop for start, stop in item.blocks for _ in range(start, stop)]
            + [len(item.ids)] * (width - len(item.ids)) for item in items]
    mask = mx.arange(width)[None, None, None, :] < mx.array(ends)[:, None, :, None]
    inner = net.engine.inner
    x = inner.embed_tokens(ids)
    for layer in inner.layers[:-1]:
        x = layer(x, mask=None if layer.is_linear else mask)
    mx.eval(x)
    x = inner.layers[-1](x, mask=mask)
    slots = mx.array([item.slots for item in items])
    pair = inner.norm(x[mx.arange(len(items))[:, None], slots]).astype(mx.float32)
    state = pair[:, 0] - pair[:, 1]
    vectors = mx.array([v for row in rows for v in row['vectors']], dtype=mx.float32)
    echo = mx.array([v for row in rows for v in row['echo']])
    z = state * mx.rsqrt(mx.mean(state * state, axis=1, keepdims=True) + 1e-6)
    gate = 1 + 0.5 * mx.tanh(z @ fusion['gate.weight'].T)
    temp = config['temperature']
    delta = (gate * mx.tanh(vectors @ fusion['project.weight'].T)) @ fusion['readout'] / temp
    scores = (state @ net.engine.direction) / temp + delta + echo
    mx.eval(scores, delta)
    return [dict(logits=v, feature_delta=d, margin=v[0]-v[1])
            for v, d in zip(scores.reshape(-1, 2).tolist(), delta.reshape(-1, 2).tolist())]


def main():
    import mlx.core as mx
    from mlx_lm.tuner.lora import LoRALinear
    model, weights = map(Path, sys.argv[1:])
    sys.path.insert(0, str(model))
    from jev_style_decision_mlx import JevStyleDecisionMLX, verify_manifest
    config = json.loads((weights / 'paired.json').read_text())
    mx.random.seed(config['seed'])
    checked = verify_manifest(model, only=['8bit/', 'readout_config.json', 'release_config.json',
                                           'jev_style_decision_mlx.py'])
    if not checked['ok']:
        raise ValueError(f'Invalid local MLX release: {checked}')
    net = JevStyleDecisionMLX(model, precision='8bit')
    try:
        inner = net.engine.inner
        inner.freeze()
        if config['layer'] != len(inner.layers) - 1:
            raise ValueError('Unexpected adapter layer')
        for parent, names in config['targets'].items():
            part = getattr(inner.layers[-1], parent)
            for name in names:
                base = getattr(part, name)
                setattr(part, name, LoRALinear.from_base(base, r=config['rank'], scale=config['scale']))
        inner.load_weights(str(weights / 'adapter.safetensors'), strict=False)
        inner.eval()
        fusion = mx.load(str(weights / 'features.safetensors'))
        for line in sys.stdin:
            job = json.loads(line)
            inputs = job['inputs']
            lengths = {k: max(len(net.renderer.render(s, job['question']).ids) for s in row['states'])
                       for k, row in inputs.items()}
            keys = sorted(inputs, key=lengths.get)
            for start in range(0, len(keys), config['batch']):
                chunk = keys[start:start + config['batch']]
                rows = [inputs[key] for key in chunk]
                # Keep the original MLX batch shape on sparse retries. Only real keys are emitted.
                rows.extend([rows[-1]] * (config['batch'] - len(rows)))
                for key, score in zip(chunk, predict(net, rows, config, fusion, job['question'])):
                    print(json.dumps([key, score], allow_nan=False), flush=True)
    finally:
        net.close()


if __name__ == '__main__':
    main()
