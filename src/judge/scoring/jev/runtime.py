"""Use the same blind draw and Luna feature requests as the other paired Judges."""
import math
import os
from pathlib import Path
from threading import RLock

from src.data.history.sources import digest
from src.infrastructure import cache
from src.infrastructure.predictions import ScoreCache
from src.infrastructure.config import sha256_file
from src.infrastructure.storage import read_json
from src.judge import codex_transport
from src.judge.background import Background
from src.judge.features import citation_features as channel
from src.judge.lr_retrain import LRJudge
from src.judge.scoring.identity_bindings import bound_channel
from src.share.versions import require_runtime
from .adapter import LocalJudge, require, validate


def feature_client(config, binary):
    executable = Path(binary)
    require(executable.name == 'codex' and executable.is_file(), '冻结的抽取客户端缺失')
    paths = os.environ.get('PATH', '').split(os.pathsep)
    if paths[0] != str(executable.parent):
        os.environ['PATH'] = os.pathsep.join([str(executable.parent), *paths])
    return codex_transport.client(config)


class SharedJudge(LRJudge):
    mode = 'jev_mlx'
    decision_policy = 'paired_logits'
    source_check = on_progress = replay = None

    def __init__(self, info):
        config, directory = info['config'], info['dir']
        require(all(sha256_file(Path(__file__).with_name(k)) == v for k, v in config['implementation'].items()),
                '实际评分策略与冻结版本不同')
        self.config = config['extractor']
        require_runtime(self.config)
        assets = config['assets']
        self.instance = directory.parent.parent
        self.feature_client = feature_client(self.config['feature_llm'], config['runtime']['client'])
        self.background = Background(channel.compatible_config(self.config))
        self.channel = bound_channel(read_json(directory / 'feature_channel.json'),
                                     channel.channel_document(read_json(directory / 'base_layout.json')))
        profile = dict(config['runtime'], question=str(directory / 'question.json'))
        identity = [profile['model_sha256'], assets, config['implementation']]
        self.cache = ScoreCache(self.instance / '.cache' / 'judge-scores', identity)
        local = dict(profile=profile, cache=self.cache, layout=directory / 'base_layout.json',
                     layout_sha256=assets['base_layout.json'])
        self.scorer = LocalJudge(dict(offline_judge=local), info)
        self._material_seal = self.scorer._material_seal
        self.lock = RLock()
        self.last_verdict = {}

    def extract_features(self, blind):
        return channel.extract(self.feature_client, blind, self._check_sources)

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
