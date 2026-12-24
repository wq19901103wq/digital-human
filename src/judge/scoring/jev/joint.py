"""Blind, redacted joint extraction followed by local JEV author and fusion scoring."""
import json
import math
from pathlib import Path
import random
import re
from threading import RLock

import numpy as np

from src.data.history.sources import digest
from src.infrastructure import cache, tracing
from src.infrastructure.config import sha256_file
from src.infrastructure.json_worker import JsonWorker
from src.infrastructure.predictions import ScoreCache
from src.infrastructure.storage import read_json
from src.iteration.materials.seals import RunSeal
from src.judge.background import Background
from src.judge.corrected import blind_case
from src.judge.features import citation_features as channel
from src.llm import ChatClient, LLMError, LLMRefusal
from src.share.versions import require_runtime

from . import combined
from .adapter import echo, require, state, validate
from .joint_archive import verify  # noqa: F401  adapter contract

_worker = JsonWorker()
MASK = re.compile(r'(?i)https?://\S+|www\.\S+|wxid_[\w\-]+|[\w.+-]+@[\w.-]+\.[a-z]{2,}|\d+@chatroom|(?:\+?\d[ \-]?){7,}[xX]?|(?:sk-|ghp_|bearer\s+)[a-z0-9_\-]{12,}')
SENSITIVE = re.compile(r'(?:验证码|密码|口令|私钥|银行卡|身份证|收货地址|密钥|access[_ -]?token|api[_ -]?key)', re.I)


def prepare(case, states, identity):
    """Match the training window and send only the local subject's anonymous role."""
    require(identity['role']=='self' and identity['speaker_id']=='P1', 'Invalid subject role')
    turns = states[0]['messages']
    original = case['context'][-len(turns):]
    names, others = {}, {}
    for m, t in zip(original, turns, strict=True):
        who = '本人' if m['is_self'] else others.setdefault(t['speaker'], '成员'+str(len(others)+2))
        if m.get('sender'):
            names[str(m['sender'])] = who

    def clean(text):
        if SENSITIVE.search(text):
            raise LLMRefusal('Sensitive Judge input withheld before extraction')
        text = MASK.sub('[已遮盖]', text)
        for name in sorted(names, key=len, reverse=True):
            if len(name) >= 2:
                text = text.replace(name, names[name])
        return re.sub(r'@[^\s，。！？：；、]{1,40}', '@成员', text)

    context = [dict(timestamp=m['timestamp'], is_self=m['is_self'],
                    sender='本人' if m['is_self'] else others[t['speaker']], text=clean(t['text']))
               for t, m in zip(turns, original, strict=True)]
    replies = [[clean(v) for v in s['draft']] for s in states]
    if replies[0] == replies[1] and states[0]['draft'] != states[1]['draft']:
        raise LLMRefusal('Redaction made the two drafts indistinguishable')
    blind, meta = blind_case(dict(context=context, chat_type=case['chat_type']), *replies,
                             config={'context_render':'speaker_roster_v1'})
    blind['background'] = dict(self_identity=dict(speaker_id='P1', role='self', name='本人', account='P1'))
    return blind, meta


def messages(blind, instructions):
    wire = combined.request(blind)
    schema = json.dumps(wire['schema'], ensure_ascii=False, separators=(',', ':'))
    return [dict(role='system', content=wire['developer']+instructions+schema),
            dict(role='user', content=wire['prompt'])]


def parse(raw, blind):
    raw = raw.strip()
    if raw.startswith('```') and raw.endswith('```'):
        raw = raw[3:-3].removeprefix('json').strip()
    return channel.parse_response(raw, blind)


class JointJudge:
    mode = 'jev_joint_mlx'
    decision_policy = 'paired_logits'
    source_check = on_progress = None

    def __init__(self, settings, info):
        self.weights = info['dir']
        cfg = info['config']
        self.config = cfg['extractor']
        require_runtime(self.config)
        self.background = Background(channel.compatible_config(self.config))
        self.lock = RLock()
        self.last_verdict = {}
        self.runtime = cfg['runtime']
        model = Path(self.runtime['model'])
        files = [model / k for k in self.runtime['files']]
        self._material_seal = RunSeal(files=[*files, *(self.weights / name for name in cfg['assets']),
                                             self.weights / 'config.json'])
        require(all(sha256_file(self.weights / k)==v for k,v in cfg['assets'].items())
                and all(sha256_file(Path(__file__).with_name(k))==v for k,v in cfg['implementation'].items()),
                'Joint Judge assets or runtime changed')
        self.instructions = (self.weights/'prompt.md').read_text()
        self.layout = channel.load_layout(read_json(self.weights/'base_layout.json'))
        self.command = [self.runtime['python'], '-I', '-B', str(Path(__file__).with_name('joint_worker.py')),
                        str(model), str(self.weights)]
        self.cache = ScoreCache(self.weights.parent.parent/'.cache'/'judge-scores', [self.mode, cfg])
        opts = dict(settings, llm=dict(settings['llm'], max_retries=0))
        self.feature_client = ChatClient(opts, self.config['feature_llm'])
        self.long_client = ChatClient(opts, self.config['after_truncation'])
        require(self.feature_client.cache_identity()==self.config['client']
                and self.long_client.cache_identity()==dict(self.config['client'],
                    max_tokens=self.config['after_truncation']['max_tokens']),
                'Unexpected Judge route or feature protocol')

    def _check_sources(self):
        self._material_seal.check()
        self.background.check()
        if self.source_check:
            self.source_check()

    def extract(self, blind, meta):
        prompt = messages(blind, self.instructions)
        client = self.feature_client
        for attempt in range(2):
            self._check_sources()
            try:
                with cache.validation(lambda raw: parse(raw, blind)):
                    raw = client.chat(prompt, json_mode=True)
                features = parse(raw, blind)
                vectors = np.asarray(channel.option_vectors(self.layout, features, blind, meta))
                if vectors.shape!=(2,392) or not np.isfinite(vectors).all():
                    raise ValueError('Invalid feature vector')
            except LLMRefusal:
                raise
            except LLMError as exc:
                if attempt:
                    raise
                if 'max_tokens' in str(exc):
                    client = self.long_client
                elif not exc.retryable:
                    raise
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                if attempt:
                    raise LLMError('Invalid paired Judge features') from exc
            else:
                tracing.note('features', dict(valid=True, parsed=features, channel=combined.PROTOCOL))
                return vectors.tolist()

    def predict(self, inputs):
        for key, row in inputs.items():
            payload = dict(row, echo=[self.runtime['echo'] if echo(s) else 0. for s in row['states']])
            score, = _worker.request(self.command, payload)
            yield key, score

    def is_ai(self, case, candidate_replies):
        with self.lock:
            if cache._scope.get() is not None:
                return self._judge(case, candidate_replies)
            trace = dict(case_id=case['case_id'], trace_ref=digest([case,candidate_replies]),
                         versions=dict(dataset='judge_service'))
            with cache.scope(self.weights.parent.parent/'judges'/'paired', trace, dict(kind='judge'), 0):
                return self._judge(case, candidate_replies)

    def _judge(self, case, candidate_replies):
        self._check_sources()
        if self.on_progress:
            self.on_progress('extracting')
        subject = self.background.query(case)['self_identity']
        identity = dict(case=case, candidate_replies=candidate_replies, client=self.feature_client.cache_identity())
        swap = cache.memo('blind_order', identity, lambda: random.random() < .5)
        drafts = [case['human_reply'], candidate_replies]
        if swap:
            drafts.reverse()
        states = [state(case, draft) for draft in drafts]
        blind, meta = prepare(case, states, subject)
        truth = 'B' if swap else 'A'
        candidate = 'A' if swap else 'B'
        tracing.note('blind_mapping', dict(human_option=truth, candidate_option=candidate, blind_case=blind,
                                           context_metadata=meta))
        if states[0] == states[1]:
            margin = 0.
            tracing.note('identical_options', dict(tie='A'))
        else:
            vectors = self.extract(blind, meta)
            self._check_sources()
            if self.on_progress:
                self.on_progress('predicting')
            row = dict(states=states, vectors=vectors)
            key = digest(row)
            margin = self.cache.resolve({key:row}, self.predict, validate)[key]['margin']
        self._check_sources()
        chosen = 'A' if margin>=0 else 'B'
        self.last_verdict = dict(human_option=chosen, candidate_option=candidate, identified_ai=chosen==truth,
                                 decision_policy=self.decision_policy, margin=margin,
                                 small_model_probability_a=1./(1.+math.exp(-max(-700.,min(700.,margin)))))
        tracing.note('correction', self.last_verdict)
        return self.last_verdict['identified_ai']


def build(settings, info):
    require('offline_judge' not in settings, 'Joint JEV requires its own extraction protocol')
    return JointJudge(settings, info)
