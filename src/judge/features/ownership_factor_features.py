"""Original base extraction plus typed ownership observations, for one GBDT."""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import numpy as np

from src.infrastructure import cache, tracing
from src.infrastructure.config import ConfigError, sha256_file
from src.judge import corrected_v1 as rt, lr_retrain
from src.judge.background import feature_prompt
from src.judge.gbdt import option_vectors as base_vectors
from .identity_features import load_layout
from .ownership_semantic_factor_features import FactorChannel, FEATURE_NAMES

CHANNEL = 'base_ownership_factors_v1'
KIND = 'ownership_factor_gbdt_v1'


class OwnershipFactorChannel:
    CHANNEL = CHANNEL
    load_layout = staticmethod(load_layout)

    def __init__(self, document):
        if (not isinstance(document, dict) or set(document) != {'channel', 'examples'}
                or document['channel'] != CHANNEL or not isinstance(document['examples'], list)):
            raise ConfigError('归属增量通道必须冻结明确的训练内示例')
        self.document = deepcopy(document)
        self.factors = FactorChannel(document['examples'])

    def require_policy(self, config, *, replay=None):
        if (config.get('feature_channel') != self.document
                or config.get('decision_policy') != 'gbdt_only' or replay is not None
                or config.get('context_render') != 'speaker_roster_v1'
                or any(key in config for key in ('llm', 'ownership_correction', 'contribution_correction',
                    'correction_threshold', 'fusion_file', 'embedding_file', 'background'))):
            raise ConfigError('归属增量只能由单一GBDT直接预测，必须使用冻结名册及示例')

    def parse_response(self, raw, blind):
        value = json.loads(raw)
        if not isinstance(value, dict) or set(value) != {'base', 'ownership_factors'}:
            raise ValueError('归属增量必须保留原基础与归属两部分')
        return dict(base=rt.parse_feature_response(json.dumps(value['base'])),
            ownership_factors=self.factors.parse_response(json.dumps(value['ownership_factors']), blind))

    def prompt_template(self):
        return self.factors.prompt_template()

    def prompt_for(self, blind):
        """Trace identity for two requests, never a combined model prompt."""
        return dict(base=feature_prompt(rt.feature_extractor_prompt(blind), blind),
                    ownership_factors=self.factors.prompt_for(blind))

    def channel_document(self, layout):
        load_layout(layout)
        root = Path(__file__).parents[2]
        paths = ('judge/features/ownership_factor_features.py', 'judge/scoring/ownership_factor_runtime.py',
                 'judge/corrected_v1.py', 'judge/corrected.py', 'judge/lr_retrain.py', 'judge/gbdt.py')
        return dict(schema=1, channel=CHANNEL, binding=self.document,
            base_layout_sha256=cache.digest(layout),
            feature_names=[*layout['feature_names'], *FEATURE_NAMES],
            independent_base_request=True, factors=self.factors.channel_document(),
            code={name: sha256_file(root / name) for name in paths})

    def request_parts(self, blind, features):
        return dict(base=dict(prompt=feature_prompt(rt.feature_extractor_prompt(blind), blind),
            schema=rt.feature_response_json_schema(), parser=rt.parse_feature_response,
            expected=features['base'], developer=None),
            ownership_factors=dict(prompt=self.factors.prompt_for(blind),
                schema=self.factors.response_schema(blind),
                parser=lambda raw: self.factors.parse_response(raw, blind),
                expected=features['ownership_factors'],
                developer={'role': 'developer', 'content': self.factors.DEVELOPER}))

    def extract(self, client, blind, source_check=None):
        with tracing.step('feature_part', {'part': 'base'}) as event:
            original = lr_retrain.extract(client, blind, source_check)
            event['response'] = {'parsed': original}
        with tracing.step('feature_part', {'part': 'ownership_factors'}) as event:
            factors = self.factors.extract(client, blind, source_check)
            event['response'] = {'parsed': factors}
        features = dict(base=original, ownership_factors=factors)
        tracing.note('features', dict(valid=True, parsed=features, channel=CHANNEL))
        return features

    def option_vectors(self, layout, features, blind, metadata):
        parsed = self.parse_response(json.dumps(features), blind)
        original = base_vectors(layout, parsed['base'], blind, metadata)
        additions = self.factors.option_additions(parsed['ownership_factors'])
        return tuple(np.concatenate((base, extra)) for base, extra in zip(original, additions))
