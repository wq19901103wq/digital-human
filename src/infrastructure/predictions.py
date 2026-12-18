"""Content-addressed predictions for local scoring tasks."""
from src.data.history.sources import digest
from src.infrastructure.config import ConfigError
from src.infrastructure.storage import read_json, write_once_json


class ScoreCache:
    """Import verified historical scores by input, checkpoint only new predictions."""

    def __init__(self, directory, identity):
        self.directory = directory / digest(identity)
        self.saved = {}
        self.counts = dict(archive=0, resumed=0, computed=0)

    def include(self, scores):
        for key, score in scores.items():
            if self.saved.setdefault(key, score) != score:
                raise ConfigError('同条件历史分数有冲突')

    def resolve(self, inputs, predict, validate):
        result, pending = {}, {}
        for key, value in inputs.items():
            if key != digest(value):
                raise ConfigError('判分输入摘要不符')
            if key in self.saved:
                result[key] = self.saved[key]
                self.counts['archive'] += 1
            else:
                path = self.directory / (key + '.json')
                record = read_json(path, default=None)
                if record is None:
                    pending[key] = value
                    continue
                if record['binding'] != digest([self.directory.name, key, record['score']]):
                    raise ConfigError('本机判分断点与输入不符')
                result[key] = record['score']
                self.counts['resumed'] += 1
            validate(result[key])
        if pending:
            for key, score in predict(dict(pending)):
                if key not in pending:
                    raise ConfigError('本机判分返回未请求的输入')
                validate(score)
                write_once_json(self.directory / (key + '.json'),
                                dict(binding=digest([self.directory.name, key, score]), score=score))
                self.counts['computed'] += 1
                result[key] = score
                del pending[key]
            if pending:
                raise ConfigError('本机判分中断，保留已完成断点')
        return result
