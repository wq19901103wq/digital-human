"""Opt-in local review of one final draft using the production Judge's author head."""

from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import threading
import time

from src.infrastructure.config import sha256_file, valid_name
from src.infrastructure.json_worker import JsonWorker
from src.infrastructure.storage import read_json
from src.iteration import versions
from src.iteration.materials.seals import RunSeal
from src.judge.scoring.jev import adapter

from . import _trace


class PointwiseReview:
    def __init__(self, directory, digest, threshold):
        if type(threshold) not in (float, int) or not 0 < threshold < 1:
            raise ValueError('Invalid pointwise threshold')
        config = directory / 'config.json'
        raw = config.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError('Uncalibrated Judge configuration')
        cfg = json.loads(raw)
        if cfg['mode'] != 'jev_joint_mlx' or cfg['score_protocol'] != 'joint_single_rank_v1':
            raise ValueError('No compatible standalone score')
        self.judge = directory.name
        self.threshold = threshold
        runtime = cfg['runtime']
        self.echo = runtime['echo']
        model = Path(runtime['model'])
        source = Path(adapter.__file__).parent
        self.command = [runtime['python'], '-I', '-B', str(source / 'joint_worker.py'), str(model), str(directory)]
        files = {directory / k: cfg['assets'][k] for k in ('adapter.safetensors', 'paired.json', 'question.json')}
        files.update({source / k: cfg['implementation'][k] for k in ('adapter.py', 'joint_worker.py')})
        self.seal = RunSeal(files=[config, *files, *(model / k for k in runtime['files'])])
        if any(sha256_file(path) != expected for path, expected in files.items()):
            raise ValueError('Standalone Judge material changed')
        self.worker = JsonWorker(timeout=30)
        self._warmup = None

    def warm(self):
        """预加载并常驻 MLX 进程，避免线上首个请求等冷启动.

        后台用长超时发一次 dummy 预测，模型加载完成后进程驻留在
        worker 内供后续 review 复用；失败不影响正常 review 兜底。
        """
        if self._warmup is not None and self._warmup.is_alive():
            return
        self._warmup = threading.Thread(target=self._warm_up, daemon=True)
        self._warmup.start()

    def _warm_up(self):
        dummy = dict(states=[{}, {}], echo=[0.0, 0.0], vectors=[[0.0] * 392, [0.0] * 392])
        try:
            response, = self.worker.request(self.command, dummy, timeout=600)
        except Exception:
            self.worker.close()

    def review(self, online_input, replies, *, trace=_trace, timeout=None):
        started = time.monotonic()
        try:
            self.seal.check()
            state = adapter.state(online_input, replies)
            if not replies or len(state['draft']) != len(replies):
                raise ValueError('Incomplete draft')
            # The frozen worker has two independent slots. Mirror the draft and ignore the paired head.
            echo = self.echo if adapter.echo(state) else 0.
            payload = dict(states=[state, state], echo=[echo, echo], vectors=[[0.] * 392] * 2)
            response, = self.worker.request(self.command, payload, timeout=timeout)
            logit, duplicate = response['standalone']
            if type(logit) not in (int, float) or not math.isfinite(logit) or logit != duplicate:
                raise ValueError('Invalid standalone score')
            self.seal.check()
            score = 1 / (1 + math.exp(-max(-700., min(700., logit))))
        except Exception as exc:
            self.worker.close()
            trace.note('review.pointwise_fallback', dict(judge=self.judge, error=type(exc).__name__), status='failed')
            return None
        blocked = score < self.threshold
        result = dict(decision='block' if blocked else 'allow', model=self.judge,
                      policy='pointwise', score=score, threshold=self.threshold,
                      seconds=time.monotonic() - started, parallel=False,
                      issues=[dict(category='other_ai_trait', reason='整组草稿的拟人分低于阈值')] if blocked else [])
        trace.note('review.pointwise', result)
        return result


@lru_cache(maxsize=1)
def _load(directory, digest, threshold):
    return PointwiseReview(directory, digest, threshold)


def bound(policy):
    """Use the generator's calibration, independent of mutable production pointers."""
    return _load(versions.JUDGE_ROOT / valid_name(policy['ref']),
                 policy['config_sha256'], policy['threshold'])


def select(*, trace=_trace):
    """Resolve the opt-in calibration once per live draft. None keeps both original reviews."""
    try:
        policies = read_json(versions.PRIVATE / 'send-review.json', default={})
        if not policies:
            _load.cache_clear()
            return None
        judge = valid_name(versions.load_pointers()['production_judge'])
        policy = policies[judge]
        return _load(versions.JUDGE_ROOT / judge, policy['config_sha256'], policy['threshold'])
    except Exception as exc:
        _load.cache_clear()
        trace.note('review.pointwise_fallback', dict(error=type(exc).__name__), status='failed')
        return None


def preheat(*, trace=_trace):
    """预载线上生产 Judge 的本地推理进程，使首条草稿免于冷启动."""
    guard = select(trace=trace)
    if guard is not None:
        guard.warm()
    return guard is not None
