"""Add utterance features without removing the predecessor's correction path."""
import json
from pathlib import Path

from src.infrastructure.config import ConfigError
from src.judge.features import utterance_correction_features as channel
from src.judge.gbdt import GBDTJudge, GBDTScorer
from src.judge.lr_retrain import LRJudge
from .identity_bindings import bound_channel
from .ownership_dialogue import DialogueClaimOwnershipJudge


class UtteranceCorrectionScoring(GBDTJudge):
    def __init__(self, config, version_dir, *args, **kwargs):
        LRJudge.__init__(self, config, version_dir, *args, **kwargs)
        directory = Path(version_dir)
        if not {'base_layout.json', 'feature_channel.json', 'scorer.json'} <= config['assets'].keys():
            raise ConfigError('言论归属纠偏缺少冻结布局、通道或GBDT资产')
        layout = json.loads((directory / 'base_layout.json').read_text())
        self.channel = bound_channel(json.loads((directory / 'feature_channel.json').read_text()),
                                     channel.channel_document(layout))
        self.model = channel.load_layout(layout)
        self.scorer = GBDTScorer(json.loads((directory / 'scorer.json').read_text()))
        if self.scorer.dimensions != len(self.channel['feature_names']):
            raise ConfigError('言论归属GBDT维度与冻结通道不匹配')

    def extract_features(self, blind):
        return channel.extract(self.feature_client, blind, self._check_sources)

    def probability_a(self, features, blind, metadata):
        left, right = channel.option_vectors(self.model, features, blind, metadata)
        return float(self.scorer.probability_a(left[None, :], right[None, :])[0])


class UtteranceCorrectionJudge(DialogueClaimOwnershipJudge, UtteranceCorrectionScoring):
    def __init__(self, config, version_dir, *args, replay=None, **kwargs):
        channel.require_policy(config, replay=replay)
        super().__init__(channel.compatible_config(config), version_dir, *args, **kwargs)
        self.config = config
