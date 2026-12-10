"""Full provenance seals at validation; fixed direct-input watches during execution.

实现自 src/iteration/learning_guard.py 迁入（检索/历史来源/材料验证三线模块化设计 §3）。
"""
import json
from pathlib import Path

from src.infrastructure.config import ConfigError


def _require(value, message):
    # 与 validation._require 刻意重复：seals 被 validation 顶层依赖，反向引用会成环。
    if not value:
        raise ConfigError(message)


class MaterialSeal:
    """Capture the complete material and provenance inventory for validation."""
    def __init__(self, directory):
        self.directory = Path(directory)
        from src.data.history.sources import stamp
        record = self.directory / 'learning.json'
        before = stamp(record) if record.exists() else None
        try:
            evidence = json.loads(record.read_text()).get('evidence_files', {}) if before else {}
        except (OSError, ValueError, AttributeError) as exc:
            raise ConfigError('学习来源记录无法读取，禁止继续') from exc
        _require(isinstance(evidence, dict), '学习来源证据格式无效，禁止继续')
        from ..runtime import evidence_path
        paths = [evidence_path(p, h) for p, h in evidence.items()]
        self.evidence = {p: stamp(p) for p in paths}
        self.stamps = self._stamps()
        _require(before == (stamp(record) if record.exists() else None), '读取期间学习来源发生变化')

    def _stamps(self):
        from src.data.history.sources import stamp
        return {str(p.relative_to(self.directory)): stamp(p)
                for p in self.directory.rglob('*') if p.is_file()
                and p.relative_to(self.directory) != Path('meta.json')}

    def check(self):
        from ..control import check
        check()
        from src.data.history.sources import stamp
        _require(self.stamps == self._stamps(), '运行中学习材料变化；禁止继续请求或复用缓存')
        _require(all(stamp(p) == value for p, value in self.evidence.items()),
                 '运行中学习证据变化；禁止继续请求或复用缓存')


class RunSeal:
    """Watch the dependency set captured *before* validation and loading.

    File stamps detect changes after complete provenance validation. Resumed
    executors may reuse its receipt only for identical inventories and dependencies.
    """
    def __init__(self, directories=(), files=()):
        from src.data.history.sources import stamp
        self.materials = [MaterialSeal(d) for d in directories]
        self.files = {Path(p): stamp(Path(p)) for p in files}

    def check(self):
        from ..control import check
        check()
        from src.data.history.sources import stamp
        for seal in self.materials:
            seal.check()
        _require(all(stamp(p) == saved for p, saved in self.files.items()),
                 '运行中冻结输入变化；禁止继续请求、写入有效结果或晋级')


class InputSeal:
    """Watch only captured direct inputs, without traversing provenance or directories."""

    def __init__(self, files):
        self.files = dict(files)

    def check(self):
        from src.iteration.control import check
        check()
        from src.data.history.sources import stamp
        _require(all(stamp(path) == saved for path, saved in self.files.items()),
                 '运行中冻结输入变化；禁止继续请求、写入有效结果或晋级')


def runtime_inputs(seal):
    """Reuse pre-validation stamps; evidence is checked at entry, not per request.

    Loaded model assets and data inputs remain watched. Historical evidence is
    not read during inference and is checked again by creation/adoption gates.
    """
    if isinstance(seal, InputSeal):
        return seal
    if hasattr(seal, 'materials'):
        files = dict(seal.files)
        materials = seal.materials
    elif hasattr(seal, 'stamps'):
        files = {}
        materials = [seal]
    else:
        files = dict(seal.files)
        materials = []
    for material in materials:
        for name, saved in material.stamps.items():
            path = material.directory / name
            _require(path not in files or files[path] == saved,
                     '同一冻结输入的来源封印不一致；禁止继续')
            files[path] = saved
    result = InputSeal(files)
    if hasattr(seal, 'generation_permits'):
        result.generation_permits = seal.generation_permits
    return result
