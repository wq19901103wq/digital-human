"""Unchanged utterance observations with the inherited ownership correction."""
from pathlib import Path

from src.infrastructure.config import sha256_file
from . import response_role_features as role, utterance_attribution_features as utterance

CHANNEL = 'utterance_attribution_correction_v1'
load_layout = utterance.load_layout
compatible_config = role.compatible_config
parse_response = utterance.parse_response
request_parts = utterance.request_parts
extract = utterance.extract
option_vectors = utterance.option_vectors


def require_policy(config, *, replay=None):
    from src.infrastructure.config import ConfigError
    if config.get('feature_channel') != CHANNEL:
        raise ConfigError('言论归属纠偏通道不匹配')
    role.require_policy({**config, 'feature_channel': role.CHANNEL}, replay=replay)


def channel_document(layout):
    inherited = utterance.channel_document(layout)
    root = Path(__file__).parents[2]
    paths = ('judge/features/utterance_correction_features.py',
             'judge/scoring/utterance_correction_runtime.py')
    return {**inherited, 'channel': CHANNEL, 'inherited_channel': inherited,
            'ownership': dict(role.OWNERSHIP),
            'code': {**inherited['code'], **{name: sha256_file(root / name) for name in paths}}}
