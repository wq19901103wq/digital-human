"""Judge scores from blind replies and the frozen shared feature channel."""
import json
import math
import os
from pathlib import Path
import re
import subprocess
import atexit
from threading import Lock
import unicodedata

from src.data.history.sources import digest
from src.infrastructure import tracing
from src.infrastructure.config import ConfigError, sha256_file
from src.infrastructure.storage import read_json
from src.iteration.materials.seals import RunSeal
from src.judge.features import citation_features as channel


_worker_lock = Lock()
_worker = None


def close_worker():
    global _worker
    if _worker is not None:
        _worker.terminate()
        _worker.wait()
        _worker = None


atexit.register(close_worker)


def require(value, reason):
    if not value:
        raise ConfigError(reason)


def clean(text):
    text = re.sub(r"(?i)(?:https?://|www\.)\S+", "[链接]", unicodedata.normalize("NFC", text))
    return re.sub(r"\s+", " ", text).strip()[:360]


def normalize(text):
    return re.sub(r'[\W_]+', '', unicodedata.normalize('NFKC', text).casefold())


def state(case, replies):
    speakers, messages = {}, []
    for m in case['context'][-8:]:
        who = 'self' if m['is_self'] else speakers.setdefault(m['sender'], 'p' + str(len(speakers) + 1))
        messages.append(dict(speaker=who, text=clean(m['text'])))
    draft = [clean(s) for s in replies if clean(s)]
    history = [(m['speaker'], normalize(m['text'])) for m in messages]
    words = [normalize(s) for s in draft]
    joined = ''.join(words)
    last = history[-1][1]

    def bigrams(s):
        return set(zip(s, s[1:]))

    pairs = set().union(*(bigrams(s) for s in words))
    known = set().union(*(bigrams(s) for _, s in history))
    repeats = {who for who, s in history if joined and who != 'self' and joined == s}
    overlap = len(pairs & bigrams(last))/len(pairs) if pairs else float(joined == last) if joined else None
    stats = dict(末句重合=None if overlap is None else round(overlap, 2), 同文群友=len(repeats),
                 新字对=len(pairs - known) if pairs else None, 字数=sum(map(len, draft)),
                 上条本人=int(history[-1][0] == 'self'), 问号=int(any('?' in s or '？' in s for s in draft)))
    return dict(messages=messages, draft=draft, 文字特征=stats)


def echo(state):
    last = state['messages'][-1]
    stats = state['文字特征']
    return (last['speaker'] != 'self' and stats['同文群友'] == 1 and stats['新字对'] == 0
            and ''.join(map(normalize, state['draft'])) == normalize(last['text']))


def validate(score):
    a, b = score['logits']
    require(math.isfinite(a - b) and score['margin'] == a - b, '本机分数无效')


class LocalJudge:
    mode = 'jev_mlx'
    source_check = None

    def __init__(self, settings, info):
        self.config = info['config']
        self.weights = Path(info['dir'])
        local = settings['offline_judge']
        self.profile, self.cache = local['profile'], local['cache']
        self.model = Path(self.profile['model'])
        layout = Path(local['layout'])
        assets = self.config['assets']
        inputs = [self.weights / name for name in assets]
        manifest = self.model / 'manifest.json'
        self._material_seal = RunSeal(files=[*inputs, layout, manifest, Path(self.profile['question'])])
        require(all(sha256_file(self.weights / k) == v for k, v in assets.items())
                and sha256_file(layout) == local['layout_sha256']
                and sha256_file(manifest) == self.profile['model_sha256'], '本机评分资产变化')
        self.layout = channel.load_layout(read_json(layout))
        self.paired = read_json(self.weights / 'paired.json')
        self.question = read_json(self.profile['question'])
        require(self.paired['question'] == digest(self.question)
                and self.paired['revision'] == self.profile['revision'], '本机评分问题或底模版本变化')
        self.bound, self.inputs, self.scores = {}, {}, {}

    def inputs_for(self, case, blind, features, metadata):
        vectors = channel.option_vectors(self.layout, features, blind, metadata)
        require(len(vectors) == 2 and all(len(v) == 392 for v in vectors), '共享特征维度不符')
        return dict(states=[state(case, blind['option_' + side]) for side in 'AB'],
                    vectors=[v.tolist() for v in vectors])

    def bind(self, case, replies, mapping, parsed):
        blind = mapping['blind_case']
        human, ai = mapping['human_option'], mapping['candidate_option']
        require({human, ai} == {'A', 'B'} and blind['relationship'] == case['chat_type']
                and replies and blind['option_' + human] == case['human_reply']
                and blind['option_' + ai] == replies, '同题盲序或回复不符')
        features = channel.parse_response(json.dumps(parsed), blind)
        inputs = self.inputs_for(case, blind, features, mapping['context_metadata'])
        key = digest(inputs)
        self.inputs[key] = inputs
        self.bound[digest([case, replies])] = (key, human)
        return key

    def predict(self, inputs):
        worker = Path(__file__).with_name('worker.py')
        program = self.model / 'jev_style_decision_mlx.py'
        require(sha256_file(program) == read_json(self.model / 'manifest.json')['files'][program.name]['sha256'],
                '本机推理实现与发布清单不符')
        payload = {k: dict(value, echo=[self.paired['echo'] if echo(s) else 0.0 for s in value['states']])
                   for k, value in inputs.items()}
        cmd = [self.profile['python'], '-I', '-B', str(worker), str(self.model), str(self.weights)]
        env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                   HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false')
        global _worker
        with _worker_lock:
            if _worker is None or _worker.poll() is not None or _worker.args != cmd:
                close_worker()
                _worker = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
            try:
                _worker.stdin.write(json.dumps(dict(question=self.question, inputs=payload), allow_nan=False) + '\n')
                _worker.stdin.flush()
                for _ in inputs:
                    line = _worker.stdout.readline()
                    require(line, '本机 MLX 推理中断，保留已完成断点')
                    self._material_seal.check()
                    yield json.loads(line)
            except BaseException:
                close_worker()
                raise

    def complete(self):
        self._material_seal.check()
        self.scores.update(self.cache.resolve({k: v for k, v in self.inputs.items() if k not in self.scores},
                                              self.predict, validate))

    def is_ai(self, case, candidate_replies):
        self._material_seal.check()
        if self.source_check:
            self.source_check()
        pair = self.bound.get(digest([case, candidate_replies]))
        if pair is None:
            raise ConfigError('缺少本题同稿共享特征，禁止请求外部模型')
        key, human = pair
        if key not in self.scores:
            self.complete()
        margin = self.scores[key]['margin']
        self.last_verdict = dict(human_option='A' if margin >= 0 else 'B',
                                 candidate_option='B' if human == 'A' else 'A',
                                 decision_policy=self.mode, margin=margin,
                                 identified_ai=(margin >= 0) == (human == 'A'))
        tracing.note('correction', self.last_verdict)
        return self.last_verdict['identified_ai']
