"""Batched inference with the unmodified MLX release, without learned adapters."""
import json
from pathlib import Path
import sys


def predict(net, states, question):
    import mlx.core as mx

    items = [net.renderer.render(state, question) for state in states]
    scores = [None] * len(items)
    order = sorted(range(len(items)), key=lambda i: len(items[i].ids))
    inner = net.engine.inner
    for start in range(0, len(order), 8):
        batch = order[start:start + 8]
        rows = [items[i] for i in batch]
        width = max(len(r.ids) for r in rows)
        ids = mx.array([r.ids + [0] * (width - len(r.ids)) for r in rows])
        ends = [[b for a, b in r.blocks for _ in range(a, b)] +
                [len(r.ids)] * (width - len(r.ids)) for r in rows]
        mask = mx.arange(width)[None, None, None, :] < mx.array(ends)[:, None, :, None]
        x = inner.embed_tokens(ids)
        for layer in inner.layers:
            x = layer(x, mask=None if layer.is_linear else mask)
        pos = mx.array([r.slots for r in rows])
        pair = inner.norm(x[mx.arange(len(rows))[:, None], pos]).astype(mx.float32)
        logits = ((pair[:, 0] - pair[:, 1]) @ net.engine.direction) / net.default_temperature
        for i, value in zip(batch, logits.tolist()):
            scores[i] = value
    return scores


def main():
    import mlx.core as mx
    model = Path(sys.argv[1])
    sys.path.insert(0, str(model))
    from jev_style_decision_mlx import JevStyleDecisionMLX, verify_manifest

    checked = verify_manifest(model, only=['8bit/', 'readout_config.json', 'release_config.json',
                                           'jev_style_decision_mlx.py'])
    if not checked['ok']:
        raise ValueError('Invalid base model release')
    with JevStyleDecisionMLX(model, precision='8bit') as net:
        mx.set_cache_limit(96 << 20)
        for line in sys.stdin:
            data = json.loads(line)
            result = predict(net, data['states'], data['question'])
            print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
