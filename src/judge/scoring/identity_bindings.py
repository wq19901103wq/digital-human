"""Closed compatibility transitions for unchanged frozen Judge execution paths."""
from __future__ import annotations

from src.infrastructure.cache import digest
from src.infrastructure.config import ConfigError


TRANSITIONS = frozenset({
    ('identity_self_background_v1',
     'c90af4609c3091144d3ffb1736a4df0ac95c1288b93db66e9fbb5767332a68c5',
     'ac0b0c3f46ff9afb05c1a67f85b5ea2dbb3163810524002f5bbd02eded0cd042'),
    ('identity_self_background_group_v1',
     'a57a05fadd04affdb80e76ea5fb8b54d5ce741fdb98cf25a72e01fd376460c21',
     '6a9ff87fc2e08e7808a46e0a722b4762a820ef1bcf46bf8754b321e04c2ef9cd'),
})

# Exact complete documents, including every inherited channel. The sole code
# change is codex_transport's service-error classification (3b83a6fc ->
# 4d690d82); successful extraction, prompts and scoring are unchanged. Retain
# the original identity. Neither reverse nor transitive compatibility applies.
DOCUMENT_TRANSITIONS = frozenset({
    ('078d75c452a1b0906d62a642542885f0ba2cfe758ade471ffe8950c664b5792c',
     'd2d18f253db9956fb5c483fa37d75b7d05312fe571a38d8ca112720f2e2ec636'),
    ('97d3ee3e23a8799c5c766be5fa5f73d2957d975f1ffd55cd6350d606b7e12d49',
     'ea52ec65cbf08dc86349db9bcc875df8862c7c50b82f3d41079d5fff9164db3e'),
    ('6bde571cb9ed1d3836255c62bee1c35074c85ba9caf1a063726facb1be9b9765',
     'c153c787f7a272c7cbe08689242b90d814a3b62fe4506ee8c5e2dcc6e77d6e9d'),
})


def _behavior(document):
    result = {key: value for key, value in document.items() if key != 'code'}
    if isinstance(result.get('inherited_channel'), dict):
        result['inherited_channel'] = _behavior(result['inherited_channel'])
    return result


def bound_channel(frozen, current, *, serving=False):
    if frozen == current:
        return frozen
    # The shared serving path omits source provenance. Compare its actual contract.
    if (serving and isinstance(frozen, dict) and isinstance(current, dict)
            and _behavior(frozen) == _behavior(current)):
        return frozen
    if (isinstance(frozen, dict) and isinstance(current, dict)
            and (digest(frozen), digest(current)) in DOCUMENT_TRANSITIONS):
        return frozen
    if (not isinstance(frozen, dict) or not isinstance(current, dict)
            or not isinstance(frozen.get('code'), dict) or not isinstance(current.get('code'), dict)
            or {key: value for key, value in frozen.items() if key != 'code'}
            != {key: value for key, value in current.items() if key != 'code'}
            or (current.get('channel'), digest(frozen['code']), digest(current['code'])) not in TRANSITIONS):
        channel = frozen.get('channel') if isinstance(frozen, dict) else None
        raise ConfigError('联合特征冻结通道与当前实现不兼容；未认证的代码或评分条件变化'
                          f'；channel={channel}；frozen={digest(frozen)}；current={digest(current)}')
    return frozen
