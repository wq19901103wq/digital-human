"""Base-plus-role GBDT with the inherited independent ownership correction."""
from __future__ import annotations

import json
from pathlib import Path

from src.infrastructure.config import ConfigError
from src.judge.features import response_role_features as role
from src.judge.gbdt import GBDTJudge, GBDTScorer
from src.judge.lr_retrain import LRJudge
from .identity_bindings import bound_channel
from .ownership_dialogue import DialogueClaimOwnershipJudge


class ResponseRoleScoring(GBDTJudge):
    def __init__(self, config, version_dir, *args, **kwargs):
        LRJudge.__init__(self, config, version_dir, *args, **kwargs)
        directory = Path(version_dir)
        if not {'base_layout.json', 'feature_channel.json', 'scorer.json'} <= config['assets'].keys():
            raise ConfigError('独立回复角色缺少冻结布局、通道或GBDT资产')
        layout = json.loads((directory / 'base_layout.json').read_text())
        self.channel = bound_channel(json.loads((directory / 'feature_channel.json').read_text()),
                                     role.channel_document(layout))
        self.model = role.load_layout(layout)
        self.scorer = GBDTScorer(json.loads((directory / 'scorer.json').read_text()))
        if self.scorer.dimensions != len(self.channel['feature_names']):
            raise ConfigError('回复角色GBDT必须匹配原基础布局加四维状态')

    def extract_features(self, blind):
        return role.extract(self.feature_client, blind, self._check_sources)

    def probability_a(self, features, blind, metadata):
        left, right = role.option_vectors(self.model, features, blind, metadata)
        return float(self.scorer.probability_a(left[None, :], right[None, :])[0])


class ResponseRoleJudge(DialogueClaimOwnershipJudge, ResponseRoleScoring):
    def __init__(self, config, version_dir, *args, replay=None, **kwargs):
        role.require_policy(config, replay=replay)
        super().__init__(role.compatible_config(config), version_dir, *args, **kwargs)
        self.config = config
