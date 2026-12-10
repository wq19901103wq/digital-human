"""Protect reused feature inputs without sealing active task outputs."""
from __future__ import annotations

import ast
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import time
import uuid


class CheckpointSeal:
    def __init__(self, directory):
        from src.iteration.materials.seals import RunSeal
        self.path = Path(directory) / 'features.json'
        self.existed = self.path.exists()
        files = [self.path] if self.existed else []
        files.extend(self.path.parent.joinpath('traces').glob('*.json'))
        self.inputs = RunSeal(files=files)

    def check(self):
        from src.infrastructure.config import ConfigError
        if self.path.exists() != self.existed:
            raise ConfigError('核验期间特征检查点存在性变化；禁止继续请求或复用缓存')
        self.inputs.check()


def verified_checkpoint(directory, spec, rows, checkpoint, verify):
    """Rebuild admitted Wiki sessions before parsing persisted feature evidence.

    Saved entries are passed only to the existing source verifier. It rebuilds
    canonical cases, authenticates the checkpoint and verifies every saved trace
    before returning. No persisted search handle grants admission by itself.
    """
    if spec.get('kind') in ('wiki_search_gbdt_v1', 'wiki_search_supplement_gbdt_v1'):
        from src.infrastructure.storage import read_json
        path = Path(directory) / 'features.json'
        entries = read_json(path)['entries'] if path.exists() else {}
        seal = verify(directory, spec, rows, entries)
        return checkpoint(directory, spec, rows), seal
    value = checkpoint(directory, spec, rows)
    return value, verify(directory, spec, rows, value['entries'])


@contextmanager
def supplement_fit(snapshot, directory, training=None):
    """Restore sources before parsing saved evidence during cold publication."""
    from src.infrastructure.config import ConfigError, sha256_file
    from src.infrastructure.storage import write_once_json

    snapshot = Path(snapshot).resolve()
    relative = 'src/iteration/citation_training.py'
    archived = snapshot / relative
    if not archived.exists():
        yield
        return
    if training is None:
        from src.iteration import citation_training as training
    manifest = json.loads((snapshot / 'manifest.json').read_text())['files']
    if (Path(training.__file__).resolve() != archived
            or sha256_file(archived) != manifest.get(relative)):
        raise ConfigError('supplement fit transport requires authenticated archive training')
    definitions = [node for node in ast.parse(archived.read_bytes()).body
                   if isinstance(node, ast.FunctionDef) and node.name == 'verified_fit']
    if len(definitions) != 1:
        raise ConfigError('supplement fit transport entrypoint changed')
    definition = definitions[0]
    old = ast.parse("entries = audit.checkpoint(directory, spec, rows)['entries']").body[0]
    matches = [i for i, node in enumerate(definition.body) if ast.dump(node) == ast.dump(old)]
    if not matches:
        yield
        return
    verifier = ast.parse('seal = verify_training(directory, spec, rows, entries, complete=True)').body[0]
    if (len(matches) != 1 or matches[0] + 1 >= len(definition.body)
            or ast.dump(definition.body[matches[0] + 1]) != ast.dump(verifier)):
        raise ConfigError('supplement fit source verification order changed')
    definition.body[matches[0]] = ast.parse("entries = read(directory / 'features.json')['entries']").body[0]
    namespace = dict(training.__dict__)
    code = ast.fix_missing_locations(ast.Module(body=[definition], type_ignores=[]))
    exec(compile(code, str(archived), 'exec'), namespace)
    original = training.verified_fit
    write_once_json(Path(directory) / 'checkpoint_transports' / (uuid.uuid4().hex + '.json'),
        dict(schema=1, policy='supplement_sources_before_checkpoint_v1',
             runtime_ref=snapshot.name, archive_training_sha256=sha256_file(archived),
             implementation_sha256=sha256_file(Path(__file__)),
             request_identity='unchanged', created_at=time.time()))
    training.verified_fit = namespace['verified_fit']
    try:
        yield
    finally:
        training.verified_fit = original


@contextmanager
def candidate_dependencies(snapshot, directory, evidence=None):
    from src.infrastructure.config import ConfigError, sha256_file
    from src.infrastructure.storage import write_once_json

    snapshot = Path(snapshot).resolve()
    relative = 'src/iteration/identity_training_evidence.py'
    archived = snapshot / relative
    if not archived.exists():
        yield
        return
    if evidence is None:
        from src.iteration import identity_training_evidence as evidence
    manifest = json.loads((snapshot / 'manifest.json').read_text())['files']
    if (Path(evidence.__file__).resolve() != archived
            or sha256_file(archived) != manifest.get(relative)):
        raise ConfigError('candidate dependency transport requires authenticated archive evidence')
    original = evidence.dependencies

    def dependencies(target):
        directories, files, packages = original(target)
        study = evidence.candidate_study(target)
        if study not in directories:
            return directories, files, packages
        spec = evidence.read(study / 'spec.json')
        return ([path for path in directories if path != study],
                [*files, *(Path(path) for path in evidence.proof_files(study, spec))], packages)

    write_once_json(Path(directory) / 'checkpoint_transports' / (uuid.uuid4().hex + '.json'),
        dict(schema=1, policy='candidate_static_training_proof_dependencies_v1',
             runtime_ref=snapshot.name, archive_evidence_sha256=sha256_file(archived),
             implementation_sha256=sha256_file(Path(__file__)),
             request_identity='unchanged', created_at=time.time()))
    evidence.dependencies = dependencies
    try:
        yield
    finally:
        evidence.dependencies = original


@contextmanager
def install(snapshot, operations, directory):
    from src.infrastructure.config import ConfigError, sha256_file
    from src.infrastructure.storage import write_once_json

    snapshot = Path(snapshot).resolve()
    relative = 'src/iteration/training_operations.py'
    archived = snapshot / relative
    manifest = json.loads((snapshot / 'manifest.json').read_text())['files']
    if (Path(operations.__file__).resolve() != archived
            or sha256_file(archived) != manifest.get(relative)):
        raise ConfigError('training checkpoint transport requires authenticated archive operations')
    source = archived.read_bytes()
    definitions = [node for node in ast.parse(source).body
                   if isinstance(node, ast.FunctionDef) and node.name == 'train_features']
    if len(definitions) != 1:
        raise ConfigError('training checkpoint transport entrypoint changed')
    definition = definitions[0]
    legacy = ast.parse('previous = RunSeal([directory])').body[0]
    matches = [index for index, node in enumerate(definition.body)
               if ast.dump(node) == ast.dump(legacy)]
    if len(matches) > 1:
        raise ConfigError('training checkpoint transport guard is ambiguous')
    if matches:
        replacement = ast.parse('previous = _feature_checkpoint_seal(directory)').body[0]
        definition.body[matches[0]] = replacement
    # Older workers parse saved Wiki handles before the verifier can recreate
    # their process-local admission. Preserve the verifier and call it once.
    old_value = ast.parse('value = checkpoint(directory, spec, rows)').body[0]
    old_seal = ast.parse("seal = validation.verify_training(directory, spec, rows, value['entries'])").body[0]
    values = [node for node in ast.walk(definition) if ast.dump(node) == ast.dump(old_value)]
    verifiers = [node for node in definition.body if ast.dump(node) == ast.dump(old_seal)]
    if values or verifiers:
        if len(values) != 1 or len(verifiers) != 1:
            raise ConfigError('training checkpoint transport verification order is ambiguous')
        replacement = ast.parse('value, seal = _verified_training_checkpoint('
            'directory, spec, rows, checkpoint, validation.verify_training)').body[0]
        values[0].targets, values[0].value = replacement.targets, replacement.value
        definition.body.remove(verifiers[0])
    if not matches and not values:
        yield
        return
    namespace = dict(operations.__dict__, _feature_checkpoint_seal=CheckpointSeal,
                     _verified_training_checkpoint=verified_checkpoint)
    code = ast.fix_missing_locations(ast.Module(body=[definition], type_ignores=[]))
    exec(compile(code, str(archived), 'exec'), namespace)
    original = operations.train_features
    write_once_json(Path(directory) / 'checkpoint_transports' / (uuid.uuid4().hex + '.json'),
        dict(schema=1, policy='existing_feature_checkpoint_and_traces_only_v1',
             runtime_ref=snapshot.name, archive_operations_sha256=hashlib.sha256(source).hexdigest(),
             implementation_sha256=sha256_file(Path(__file__)),
             wiki_session_restore='source_verification_before_saved_feature_parsing_v1',
             request_identity='unchanged', created_at=time.time()))
    operations.train_features = namespace['train_features']
    try:
        yield
    finally:
        operations.train_features = original
