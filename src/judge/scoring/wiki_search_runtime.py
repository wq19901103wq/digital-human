"""Frozen content-search features with the GBDT as sole decision maker."""
import json
from pathlib import Path

from src.infrastructure.config import ConfigError, sha256_file
from src.iteration.materials.seals import MaterialSeal
from src.judge.corrected import CodexJudgeClient, RUNTIME_PATH
from src.judge.features import wiki_search_features as channel
from src.judge.gbdt import GBDTScorer
from src.judge.lr_retrain import LRJudge
from src.judge.wiki_search import SearchBackground


class WikiSearchGBDTJudge(LRJudge):
    decision_policy = 'gbdt_only'

    def __init__(self, config, version_dir, *, feature_client=None, replay=None):
        channel.require_policy(config, replay=replay)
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
            raise ConfigError('Wiki search 基础 runtime 与冻结版本不符')
        assets = config.get('assets', {})
        if not {'base_layout.json', 'feature_channel.json', 'scorer.json'} <= assets.keys():
            raise ConfigError('Wiki search 缺少冻结资产')
        for name, fingerprint in assets.items():
            if Path(name).name != name or name in ('', '.', '..') or sha256_file(directory / name) != fingerprint:
                raise ConfigError('Wiki search 冻结资产不匹配：' + name)
        layout = json.loads((directory / 'base_layout.json').read_text())
        self.model = channel.load_layout(layout)
        from .identity_bindings import bound_channel
        self.channel = bound_channel(json.loads((directory / 'feature_channel.json').read_text()),
                                     channel.channel_document(layout))
        self.scorer = GBDTScorer(json.loads((directory / 'scorer.json').read_text()))
        if self.scorer.dimensions != len(self.channel['feature_names']):
            raise ConfigError('Wiki search GBDT 必须匹配完整特征布局')
        self.background = SearchBackground(config)
        self.feature_client = feature_client or CodexJudgeClient(config['feature_llm'])
        self._check_sources()

    def extract_features(self, blind):
        return channel.extract(self.feature_client, blind, self._check_sources)

    def probability_a(self, features, blind, metadata):
        left, right = channel.option_vectors(self.model, features, blind, metadata)
        if len(left) != self.scorer.dimensions or len(right) != self.scorer.dimensions:
            raise ConfigError('Wiki search GBDT 推理向量维度不符')
        return float(self.scorer.probability_a(left[None, :], right[None, :])[0])
