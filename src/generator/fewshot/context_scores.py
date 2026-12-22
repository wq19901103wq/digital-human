"""Content-bound, local scoring of anonymous historical or generated drafts."""
import atexit
import json
import math
import os
from pathlib import Path
import subprocess
from threading import RLock

from src.data.history.sources import digest, require
from src.infrastructure.config import sha256_file
from src.infrastructure.predictions import ScoreCache
from src.infrastructure.storage import read_json
from src.iteration.materials.seals import RunSeal

LOGIC = dict(t='choice', ins='messages 是按时间排列的聊天记录，self 表示本人，其他代号表示不同的发言人。draft 是待评回复。结合回复对象、当前话题和上文中的事实，这条回复与上文是否连贯、匹配、符合逻辑？',
             crit=dict(match='回复与上文连贯、匹配，符合逻辑', mismatch='回复与上文不连贯、不匹配或存在逻辑矛盾'))
STYLE = dict(t='choice', ins='messages 是按时间排列的聊天记录，self 代表本人，其他代号代表不同的人。结合互动对象、前后衔接、表达习惯和回复内容，判断 draft 这份回复更像由谁写出。只判断提供的这一份。',
             crit=dict(human='本人在聊天中真实写出的回复', ai='数字人根据聊天上文生成的候选回复'))


def validate(scores):
    require(isinstance(scores, list) and all(type(s) in (int, float) and math.isfinite(s) for s in scores),
            'Invalid local ranking scores')


class Scorer:
    def __init__(self, runtime, release, cache_dir):
        root = Path(runtime['model'])
        manifest = root / 'manifest.json'
        program = root / 'jev_style_decision_mlx.py'
        worker = Path(__file__).with_name('context_worker.py')
        self.seal = RunSeal(files=[manifest, program, worker])
        require(sha256_file(manifest) == runtime['model_sha256'] == release and
                sha256_file(program) == read_json(manifest)['files'][program.name]['sha256'],
                'Unknown ranking model release')
        self.cache = ScoreCache(cache_dir, [release, sha256_file(worker)])
        self.cmd = [runtime['python'], '-I', '-B', str(worker), str(root)]
        self.lock = RLock()
        self.process = None
        atexit.register(self.close)

    def close(self):
        with self.lock:
            if self.process is not None:
                self.process.terminate()
                self.process.wait()
                self.process = None

    def predict(self, inputs):
        if self.process is None or self.process.poll() is not None:
            env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
            self.process = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            text=True, env=env)
        try:
            for key, request in inputs.items():
                self.process.stdin.write(json.dumps(request, allow_nan=False) + '\n')
                self.process.stdin.flush()
                line = self.process.stdout.readline()
                require(line, 'Ranking worker interrupted')
                scores = json.loads(line)
                require(len(scores) == len(request['states']), 'Incomplete ranking scores')
                self.seal.check()
                yield key, scores
        except BaseException:
            self.close()
            raise

    def score(self, states, question=LOGIC):
        if not states:
            return []
        request = dict(states=states, question=question)
        key = digest(request)
        with self.lock:
            self.seal.check()
            scores = self.cache.resolve({key: request}, self.predict, validate)[key]
            require(len(scores) == len(states), 'Incomplete cached ranking scores')
            return scores
