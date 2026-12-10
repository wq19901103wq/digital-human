"""Restore the original group-pattern guidance without changing identity features."""
from __future__ import annotations

import json
from pathlib import Path

from src.infrastructure import cache, tracing
from src.infrastructure.config import ConfigError, sha256_file
from src.judge.background import validate_policy
from src.judge.features import identity_background_features as background
from src.judge.features import identity_refined_features as refined

CHANNEL = 'identity_self_background_group_v1'
GROUP_PATTERN_GUIDANCE = 'group_pattern_alignment 仅在群聊里衡量复读、队形、接力调侃等承接，私聊固定填 0。'
DEVELOPER_TEMPLATE = background.DEVELOPER_TEMPLATE
FEATURES = background.FEATURES
STATES = background.STATES
IDENTITY_NAMES = background.IDENTITY_NAMES
load_layout = background.load_layout
response_schema = background.response_schema
parse_response = background.parse_response
option_vectors = background.option_vectors
developer_for = background.developer_for


def channel_document(layout):
    value = background.channel_document(layout)
    root = Path(__file__).parents[2]
    paths = ('judge/features/identity_group_features.py', 'judge/scoring/identity_group_runtime.py')
    return {**value, 'channel': CHANNEL,
            'code': {**value['code'], **{name: sha256_file(root / name) for name in paths}}}


def require_policy(config, *, replay=None):
    refined.require_policy({**config, 'feature_channel': refined.CHANNEL}, replay=replay)
    if (config.get('feature_channel') != CHANNEL
            or any(key.startswith('ownership_') for key in config)):
        raise ConfigError('群聊承接联合特征只能由单一GBDT预测，禁止规则改判')
    validate_policy(config)


def build_input(blind):
    return {**background.build_input(blind), 'channel': CHANNEL}


def prompt_template():
    anchor = 'base沿用基础字段，整数0..3，私聊group_pattern_alignment固定0。'
    return background.prompt_template().replace(anchor, anchor + GROUP_PATTERN_GUIDANCE, 1)


def prompt_for(blind):
    return prompt_template().replace('{{case}}', json.dumps(build_input(blind), ensure_ascii=False, sort_keys=True))


def extract(client, blind, source_check=None):
    from src.judge import codex_transport
    parser = lambda raw: parse_response(raw, blind)
    if source_check:
        source_check()
    with codex_transport.instructions(developer_for(blind)), cache.validation(parser):
        raw = client.run(prompt_for(blind), response_schema(blind))
    if source_check:
        source_check()
    features = parser(raw)
    tracing.note('features', {'valid': True, 'parsed': features, 'channel': CHANNEL})
    return features
