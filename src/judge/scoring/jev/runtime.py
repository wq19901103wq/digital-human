"""Use the same blind draw and Luna feature requests as the other paired Judges."""
import math
from threading import RLock

from src.data.history.sources import digest
from src.infrastructure import cache
from src.infrastructure.config import ConfigError
from src.infrastructure.predictions import ScoreCache
from src.infrastructure.storage import read_json
from src.judge import codex_transport
from src.judge.background import Background
from src.judge.features import citation_features as channel
from src.judge.lr_retrain import LRJudge
from src.share.versions import require_runtime
from . import SCORE_PROTOCOL
from .adapter import LocalJudge, validate


class SharedJudge(LRJudge):
    mode = 'jev_mlx'
    decision_policy = 'paired_logits'
    source_check = on_progress = replay = None

    def __init__(self, info):
        config, directory = info['config'], info['dir']
        self.config = config['extractor']
        require_runtime(self.config)
        assets = config['assets']
        self.instance = directory.parent.parent
        self.feature_client = codex_transport.client(self.config['feature_llm'])
        self.background = Background(channel.compatible_config(self.config))
        self.channel = channel.serving_channel(read_json(directory / 'feature_channel.json'),
                                               read_json(directory / 'base_layout.json'))
        profile = dict(config['runtime'], question=str(directory / 'question.json'))
        # Preserve old cache namespaces without reading or comparing source files.
        protocol = config.get('score_protocol', config.get('implementation', SCORE_PROTOCOL))
        identity = [profile['model_sha256'], assets, protocol]
        self.extractor = channel
        if 'extraction_protocol' in config:
            from . import combined
            if config['extraction_protocol'] != combined.PROTOCOL:
                raise ConfigError('未知 JEV 特征请求协议')
            self.extractor = combined
            identity.append(combined.PROTOCOL)
        self.cache = ScoreCache(self.instance / '.cache' / 'judge-scores', identity)
        local = dict(profile=profile, cache=self.cache, layout=directory / 'base_layout.json',
                     layout_sha256=assets['base_layout.json'])
        self.scorer = LocalJudge(dict(offline_judge=local), info)
        self._material_seal = self.scorer._material_seal
        self.lock = RLock()
        self.last_verdict = {}

    def extract_features(self, blind):
        return self.extractor.extract(self.feature_client, blind, self._check_sources)

    def probability_a(self, features, blind, metadata):
        inputs = self.scorer.inputs_for(self.case, blind, features, metadata)
        key = digest(inputs)
        raw = self.cache.resolve({key: inputs}, self.scorer.predict, validate)[key]
        margin = raw['margin']
        return 1.0 / (1.0 + math.exp(-max(-700.0, min(700.0, margin))))

    def is_ai(self, case, candidate_replies):
        with self.lock:
            self.case = case
            try:
                if cache._scope.get() is not None:
                    return super().is_ai(case, candidate_replies)
                trace = dict(case_id=case['case_id'], trace_ref=digest([case, candidate_replies]),
                             versions=dict(dataset='judge_service'))
                with cache.scope(self.instance / 'judges' / 'paired', trace, dict(kind='judge'), 0):
                    return super().is_ai(case, candidate_replies)
            finally:
                self.case = None
