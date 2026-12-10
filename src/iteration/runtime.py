"""Content-addressed executable snapshots and separate historical code evidence."""
from __future__ import annotations

import importlib.metadata
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

from src.infrastructure.cache import digest
from src.infrastructure.config import ConfigError
from src.infrastructure.config import ROOT
from src.infrastructure.config import settings_path
from src.infrastructure.config import sha256_file
from . import versions
from src.infrastructure.storage import file_lock
from src.infrastructure.storage import write_json


def environment():
    packages = ('numpy', 'scipy', 'scikit-learn', 'openai', 'python-dotenv', 'PyYAML')
    return {'python': sys.version, 'executable': str(Path(sys.executable).resolve()),
            'python_sha256': sha256_file(Path(sys.executable).resolve()),
            'packages': {p: importlib.metadata.version(p) for p in packages}}


def files(root):
    paths = []
    for folder in ('src', 'scripts', 'config', 'prompts'):
        for p in (root / folder).rglob('*'):
            if p.is_symlink():
                raise ConfigError('runtime source must not contain symlinks')
            if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc':
                paths.append(p)
    return paths


def freeze(directory, *, root=ROOT):
    """Called at creation, before any requests; never re-sign an old run."""
    path = Path(directory) / 'runtime.json'
    if path.exists():
        return verify(path)
    root = Path(root)
    value = {'schema': 1, 'files': {str(p.relative_to(root)): sha256_file(p) for p in files(root)},
             'environment': environment(), 'settings_sha256': sha256_file(settings_path())}
    ref = digest(value)
    store = versions.PRIVATE / 'runtimes'
    with file_lock(store / '.lock'):
        target = store / ref
        if not target.exists():
            temporary = Path(tempfile.mkdtemp(prefix='.snapshot-', dir=store))
            try:
                for name, expected in value['files'].items():
                    dest = temporary / name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(root / name, dest)
                    if sha256_file(dest) != expected:
                        raise ConfigError('source changed while freezing runtime')
                shutil.copy2(settings_path(), temporary / 'settings.snapshot.yaml')
                if sha256_file(temporary / 'settings.snapshot.yaml') != value['settings_sha256']:
                    raise ConfigError('settings changed while freezing')
                write_json(temporary / 'manifest.json', value)
                os.rename(temporary, target)
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary)
        descriptor = {'schema': 1, 'ref': ref, 'manifest_sha256': sha256_file(target / 'manifest.json')}
        write_json(path, descriptor)
    return verify(path)


def verify_archive(root, *, check_environment=True):
    """Verify an authenticated snapshot directory itself: manifest digest == directory
    name, plus every listed file byte and the frozen settings. Callers that execute
    archived code (e.g. the retrieval compare baseline) use this to reject tampered
    archives before any import; environment pinning stays opt-in.
    """
    root = Path(root)
    from .runtime_auth import authenticate
    try:
        value = authenticate(root)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        raise ConfigError(str(exc)) from exc
    if check_environment and environment() != value['environment']:
        raise ConfigError('runtime interpreter or dependency versions changed; use the pinned environment')
    return root


def verify(path, *, check_environment=True):
    """Verify frozen bytes; execution additionally requires the pinned environment.

    Historical receipts may be inspected on a new host without executing their code.
    """
    record = json.loads(Path(path).read_text())
    ref = record['ref']
    if len(ref) != 64 or any(c not in '0123456789abcdef' for c in ref):
        raise ConfigError('invalid runtime identifier')
    root = versions.PRIVATE / 'runtimes' / ref
    if sha256_file(root / 'manifest.json') != record['manifest_sha256']:
        raise ConfigError('runtime manifest changed')
    return verify_archive(root, check_environment=check_environment)


def verify_historical_implementation(directory, implementation):
    """Resolve a completed receipt against its original, authenticated executor."""
    root = verify(Path(directory) / 'runtime.json', check_environment=False)
    manifest = json.loads((root / 'manifest.json').read_text())
    if not implementation:
        raise ConfigError('historical receipt has no implementation binding')
    for name, expected in implementation.items():
        if not any(manifest['files'].get(prefix + name) == expected
                   for prefix in ('src/', 'src/digital_human/')):
            raise ConfigError('historical implementation does not match frozen runtime')


def archive_inputs(inputs):
    """Archive only exact, still-verifiable historical inputs; no new attestation."""
    root = versions.PRIVATE / 'evidence_blobs'
    with file_lock(root / '.lock'):
        for name, expected in inputs.items():
            p = Path(name)
            if not p.is_file() or sha256_file(p) != expected:
                raise ConfigError('cannot archive a missing or changed historical input')
            # Only code is portable historical evidence. Data must remain at its bound path.
            if p.suffix != '.py':
                continue
            target = root / expected
            if not target.exists():
                shutil.copy2(p, target)
            if sha256_file(target) != expected:
                raise ConfigError('historical evidence blob changed')


def evidence_path(name, expected):
    if not isinstance(expected, str) or len(expected) != 64 or any(c not in '0123456789abcdef' for c in expected):
        raise ConfigError('invalid historical evidence digest')
    p = Path(name)
    if p.is_file() and sha256_file(p) == expected:
        return p
    from src.generator.fewshot.runtime_layout import relocated_file
    relocated = relocated_file(ROOT, name)
    if (relocated is not None and relocated.is_file() and not relocated.is_symlink()
            and sha256_file(relocated) == expected):
        return relocated
    archived = versions.PRIVATE / 'evidence_blobs' / expected
    if p.suffix == '.py' and archived.is_file() and sha256_file(archived) == expected:
        return archived
    from .pack_transport import snapshot_code_evidence
    archived = snapshot_code_evidence(sys.modules[__name__], name, expected)
    if archived is not None:
        return archived
    raise ConfigError(f'frozen input changed or missing: {p.name}; path={p}; expected={expected}')


def training_material_paths(directory):
    directory = Path(directory)
    names = ('proposal.json', 'sources.json', 'reference.json', 'profile.json',
             'model_template.json', 'prompt.md', 'source_audit.json')
    paths = [directory / name for name in names]
    if (directory / 'isolation.json').exists():
        paths.append(directory / 'isolation.json')
    return paths


def material_inputs(inputs):
    """Project accidentally frozen training bookkeeping, without rewriting its spec."""
    from src.data.history.sources import stamp
    root = (versions.PRIVATE / 'judge_training').resolve()
    lock_names = {'.' + path.name + '.lock' for path in training_material_paths(root)}
    lock_names.add('.isolation.json.lock')
    operational = lock_names | {'memory_lane.json', '.run.lock', '.state.lock'}
    candidates = set()
    for name in inputs:
        path = Path(name)
        if path.name not in operational or path.parent.parent != root:
            continue
        if path.is_symlink():
            raise ConfigError('training bookkeeping must not be a symlink')
        directory = path.parent
        if directory.is_symlink() or directory.resolve() != directory:
            raise ConfigError('training input projection requires a canonical study directory')
        candidates.add(directory)
    owners = []
    for directory in sorted(candidates):
        spec_path = directory / 'spec.json'
        if not spec_path.is_file():
            continue
        if spec_path.is_symlink():
            raise ConfigError('training input projection requires its unchanged frozen specification')
        before = stamp(spec_path)
        spec = json.loads(spec_path.read_text())
        if (spec.get('id') != directory.name
                or spec.get('kind') not in ('history_lr_training', 'history_gbdt_training')
                or spec.get('inputs') != inputs):
            continue
        required = training_material_paths(directory)
        if spec.get('isolation_policy'):
            required.append(directory / 'isolation.json')
        if any(str(material) not in inputs or not material.is_file() or material.is_symlink()
               for material in required):
            raise ConfigError('training input projection requires all frozen learning materials')
        if stamp(spec_path) != before:
            raise ConfigError('training specification changed while projecting bookkeeping')
        owners.append(directory)
    if len(owners) > 1:
        raise ConfigError('training input projection requires a unique owning study')
    excluded = {str(directory / entry) for directory in owners for entry in operational}
    return {name: expected for name, expected in inputs.items() if name not in excluded}


def verify_inputs(inputs):
    return [evidence_path(name, expected) for name, expected in material_inputs(inputs).items()]


def require_current(directory):
    path = Path(directory) / 'runtime.json'
    if not path.exists():
        raise ConfigError('legacy run has no frozen runtime; resume with its original archived executor')
    snapshot = verify(path)
    manifest = json.loads((snapshot / 'manifest.json').read_text())
    expected = manifest['files']
    if sha256_file(settings_path()) != manifest['settings_sha256']:
        raise ConfigError('settings changed; use the frozen runtime')
    if {str(p.relative_to(ROOT)): sha256_file(p) for p in files(ROOT)} != expected:
        raise ConfigError('executor changed; use the scheduler to resume the frozen runtime')
    return files(ROOT)
