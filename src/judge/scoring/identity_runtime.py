"""Single feature client and single GBDT inference for joint identity features."""
from __future__ import annotations

import json
from pathlib import Path

from src.infrastructure.config import ConfigError
from src.infrastructure.config import sha256_file
from src.iteration.materials.seals import MaterialSeal
from src.judge.corrected import CodexJudgeClient
from src.judge.corrected import RUNTIME_PATH
from src.judge.gbdt import GBDTScorer
from src.judge.features.identity_features import channel_document
from src.judge.features.identity_features import extract
from src.judge.features.identity_features import load_layout
from src.judge.features.identity_features import option_vectors
from src.judge.features.identity_features import require_policy
from src.judge.lr_retrain import LRJudge


class IdentityGBDTJudge(LRJudge):
    decision_policy = 'gbdt_only'

    def __init__(self, config, version_dir, *, feature_client=None, replay=None):
        require_policy(config, replay=replay)
        from src.share.versions import require_runtime
        require_runtime(config)
        directory = Path(version_dir)
        self.config = config
        self.replay = None
        self.source_check = None
        self.on_progress = None
        self.last_verdict = {}
        self._material_seal = MaterialSeal(directory)
        if sha256_file(RUNTIME_PATH) != config.get('runtime_sha256'):
            raise ConfigError('联合特征基础runtime与冻结版本不符')
        assets = config.get('assets', {})
        if not {'base_layout.json', 'feature_channel.json', 'scorer.json'} <= assets.keys():
            raise ConfigError('联合特征缺少冻结布局、通道或GBDT资产')
        if config.get('scorer_file') != 'scorer.json':
            raise ConfigError('联合特征只能使用冻结的单一GBDT资产')
        for name, digest in assets.items():
            if Path(name).name != name or name in ('', '.', '..') or sha256_file(directory / name) != digest:
                raise ConfigError('联合特征冻结资产不匹配：' + name)
        layout = json.loads((directory / 'base_layout.json').read_text())
        self.model = load_layout(layout)
        self.channel = channel_document(layout)
        if json.loads((directory / 'feature_channel.json').read_text()) != self.channel:
            raise ConfigError('联合特征prompt/schema/parser/encoding/布局或runtime变化')
        self.scorer = GBDTScorer(json.loads((directory / 'scorer.json').read_text()))
        if self.scorer.dimensions != len(self.channel['feature_names']):
            raise ConfigError('联合GBDT评分模型必须匹配完整367维布局')
        self.feature_client = feature_client or CodexJudgeClient(config['feature_llm'])
        self._check_sources()

    def extract_features(self, blind):
        return extract(self.feature_client, blind, self._check_sources)

    def probability_a(self, features, blind, metadata):
        left, right = option_vectors(self.model, features, blind, metadata)
        if len(left) != self.scorer.dimensions or len(right) != self.scorer.dimensions:
            raise ConfigError('联合GBDT推理向量维度不符')
        return float(self.scorer.probability_a(left[None, :], right[None, :])[0])
