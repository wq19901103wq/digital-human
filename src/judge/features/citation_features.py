"""Serving layout for the certified citation supplement, with unchanged extraction."""
from pathlib import Path

import numpy as np

from src.infrastructure.config import ConfigError, sha256_file
from . import citation_cues as cues, response_role_features as role
from . import utterance_attribution_features as utterance

CHANNEL = 'citation_supplement_v1'
load_layout = utterance.load_layout
compatible_config = utterance.compatible_config
prompt_template = utterance.prompt_template
parse_response = utterance.parse_response
request_parts = utterance.request_parts
extract = utterance.extract


def require_policy(config, *, replay=None):
    if config.get('feature_channel') != CHANNEL:
        raise ConfigError('引用补样特征通道不符')
    utterance.require_policy(dict(config, feature_channel=utterance.CHANNEL), replay=replay)


def option_vectors(layout, features, blind, metadata):
    original = utterance.option_vectors(layout, features, blind, metadata)
    # The fitted layout excludes the eight utterance summary columns.
    return tuple(np.concatenate((vector[:-len(utterance.FEATURE_NAMES)], extra))
                 for vector, extra in zip(original, cues.option_additions(features, blind)))


def serving_channel(frozen, layout):
    from src.judge.scoring.identity_bindings import bound_channel
    return bound_channel(frozen, channel_document(layout, provenance=False), serving=True)


def channel_document(layout, *, provenance=True):
    inherited = utterance.channel_document(layout, provenance=provenance)
    root = Path(__file__).parents[2]
    paths = ('judge/features/citation_features.py', 'judge/features/citation_cues.py',
             'judge/scoring/citation_runtime.py')
    return dict(inherited, channel=CHANNEL,
        feature_names=[*layout['feature_names'], *role.FEATURE_NAMES, *cues.FEATURE_NAMES],
        encoding='base_response_role_and_citation_cues', inherited_channel=inherited,
        code={**inherited['code'], **{name: sha256_file(root / name) for name in paths}} if provenance else {})
