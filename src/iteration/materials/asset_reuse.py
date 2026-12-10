"""Reuse independent asset receipts without creating combination receipts."""
from contextlib import contextmanager
from functools import wraps
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]


def settings_seal_record(seal, record):
    """Keep unchanged settings portable between their source and frozen copy.

    Only the active runtime settings may alias a unique, content-bound config
    file. The actual seal continues watching the settings bytes being read.
    """
    from src.infrastructure.cache import digest
    from src.infrastructure.config import ConfigError, settings_path, sha256_file
    from src.data.history.sources import stamp
    from src.iteration import versions

    active = settings_path()
    if str(active) not in record['files']:
        return record
    snapshot = active.parent
    if (active.name != 'settings.snapshot.yaml'
            or snapshot.parent != versions.PRIVATE / 'runtimes'):
        return record
    manifest_path = snapshot / 'manifest.json'
    if snapshot.is_symlink() or manifest_path.is_symlink():
        raise ConfigError('材料核验的配置快照不能是符号链接')
    manifest = json.loads(manifest_path.read_text())
    if digest(manifest) != snapshot.name:
        raise ConfigError('材料核验的配置快照身份变化')
    expected = manifest['settings_sha256']
    names = [Path(name) for name, checksum in manifest['files'].items()
             if checksum == expected and Path(name).parent == Path('config')]
    if len(names) != 1:
        return record
    source = ROOT / names[0]
    if not source.is_file() or source.is_symlink():
        return record
    before = stamp(source)
    if sha256_file(source) != expected:
        return record
    if (tuple(seal.files[active]) != stamp(active)
            or sha256_file(active) != expected or stamp(source) != before
            or tuple(seal.files[active]) != stamp(active)):
        raise ConfigError('材料核验期间配置输入变化')
    files = dict(record['files'])
    files.pop(str(active))
    if str(source) in files and tuple(files[str(source)]) != before:
        raise ConfigError('材料核验的配置来源封印不一致')
    files[str(source)] = before
    return dict(record, files=files)


def per_asset(require_materials):
    @wraps(require_materials)
    def require(data_ref, directories, role='development'):
        directories = tuple(directories)
        if len(directories) <= 1:
            return require_materials(data_ref, directories, role)
        audits = [require_materials(data_ref, [directory], role) for directory in directories]
        return dict(audits[0],
                    promotion_eligible=all(audit.get('promotion_eligible') is True for audit in audits),
                    assets=[asset for audit in audits for asset in audit.get('assets', [])])
    return require


@contextmanager
def verified_assets(validation):
    original = validation.require_materials
    original_record = getattr(validation, 'seal_record', None)
    validation.require_materials = per_asset(original)
    if original_record is not None:
        validation.seal_record = lambda seal: settings_seal_record(seal, original_record(seal))
    try:
        yield
    finally:
        validation.require_materials = original
        if original_record is not None:
            validation.seal_record = original_record
