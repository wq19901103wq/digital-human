"""Inherit the certified role training set, adding only Wiki observations."""
from __future__ import annotations

import copy

from src.judge.features import wiki_conflict_features as channel
from . import training_evidence as audit
from .utterance_attribution_evidence import source_binding


def candidate_config(spec, assets):
    from .identity_training_evidence import BACKGROUND_FIELDS
    source = spec['inherited']['config']
    audit.require(spec['feature_config'] == source['feature_llm'], 'Wiki增量基础模型配置变化')
    config = {field: copy.deepcopy(source[field]) for field in (
        *BACKGROUND_FIELDS, 'mode', 'runtime_sha256', 'feature_llm', 'scorer_file')}
    config.update(feature_channel=channel.CHANNEL, decision_policy='gbdt_only',
        prompt_sha256=assets['prompt.md'],
        assets={name: digest for name, digest in assets.items() if name != 'prompt.md'})
    channel.require_policy(config)
    return config


def candidate_assets(spec):
    from .utterance_attribution_evidence import candidate_assets as verified_source_assets
    verified_source_assets(spec)
    return {'prompt.md': channel.prompt_template().encode()}
