"""Frozen additive extraction and one GBDT; no initial verdict or correction."""
from __future__ import annotations

import json
from pathlib import Path

from src.infrastructure.config import ConfigError, sha256_file
from src.iteration.materials.seals import MaterialSeal
from src.judge.corrected import CodexJudgeClient, RUNTIME_PATH
from src.judge.features.ownership_factor_features import OwnershipFactorChannel
from src.judge.gbdt import GBDTScorer
from src.judge.lr_retrain import LRJudge


class OwnershipFactorGBDTJudge(LRJudge):
    decision_policy = 'gbdt_only'

    def __init__(self, config, version_dir, *, feature_client=None, replay=None):
        self.extractor = OwnershipFactorChannel(config['feature_channel'])
        self.extractor.require_policy(config, replay=replay)
        from src.share.versions import require_runtime
        require_runtime(config)
        directory = Path(version_dir)
        self.config, self.replay = config, None
        self.source_check = self.on_progress = None
        self.last_verdict = {}
        self._material_seal = MaterialSeal(directory)
        if sha256_file(RUNTIME_PATH) != config.get('runtime_sha256'):
            raise ConfigError('归属增量基础runtime与冻结版本不符')
        assets = config.get('assets', {})
        if (not {'base_layout.json', 'feature_channel.json', 'scorer.json'} <= assets.keys()
                or config.get('scorer_file') != 'scorer.json'):
            raise ConfigError('归属增量缺少冻结布局、通道或单一GBDT')
        for name, fingerprint in assets.items():
            if (Path(name).name != name or name in ('', '.', '..')
                    or sha256_file(directory / name) != fingerprint):
                raise ConfigError('归属增量冻结资产不匹配：' + name)
        layout = json.loads((directory / 'base_layout.json').read_text())
        self.model = self.extractor.load_layout(layout)
        self.channel = self.extractor.channel_document(layout)
        if json.loads((directory / 'feature_channel.json').read_text()) != self.channel:
            raise ConfigError('归属增量提示、示例、编码或runtime变化')
        self.scorer = GBDTScorer(json.loads((directory / 'scorer.json').read_text()))
        if self.scorer.dimensions != len(self.channel['feature_names']):
            raise ConfigError('归属增量GBDT维度不符')
        self.feature_client = feature_client or CodexJudgeClient(config['feature_llm'])
        self._check_sources()

    def extract_features(self, blind):
        return self.extractor.extract(self.feature_client, blind, self._check_sources)

    def probability_a(self, features, blind, metadata):
        left, right = self.extractor.option_vectors(self.model, features, blind, metadata)
        return float(self.scorer.probability_a(left[None, :], right[None, :])[0])
