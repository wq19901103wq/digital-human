"""Recorded selection-policy adaptation for authenticated, frozen training workers."""
from __future__ import annotations

import ast
from contextlib import contextmanager
import hashlib
import importlib
import json
from pathlib import Path
import sys
from types import FunctionType
import uuid


@contextmanager
def install(snapshot, runtime, directory):
    directory = Path(directory)
    if not (directory / 'training_selection.json').exists():
        yield
        return
    if directory.parent.resolve() != (runtime.versions.PRIVATE / 'judge_training').resolve():
        raise runtime.ConfigError('training selection transport requires the owning study')
    snapshot = Path(snapshot).resolve()
    source_root = Path(__file__).parent
    manifest = json.loads((snapshot / 'manifest.json').read_text())['files']
    definitions = {
        'training': ('run',),
        'training_operations': ('generate',),
        'training_evidence': ('generations', 'training'),
        'gbdt_training': ('proof_paths', 'fit_candidate', 'verify_fit'),
    }
    replacements, sources = [], {}
    for module_name, names in definitions.items():
        owner = importlib.import_module('src.iteration.' + module_name)
        relative = 'src/iteration/' + module_name + '.py'
        archived = snapshot / relative
        if (Path(owner.__file__).resolve() != archived or relative not in manifest
                or runtime.sha256_file(archived) != manifest[relative]):
            raise runtime.ConfigError('training selection transport requires authenticated archive modules')
        path = source_root / (module_name + '.py')
        source = path.read_bytes()
        sources[str(path)] = hashlib.sha256(source).hexdigest()
        selected = {node.name: node for node in ast.parse(source).body
                    if isinstance(node, ast.FunctionDef) and node.name in names}
        if set(selected) != set(names):
            raise runtime.ConfigError('training selection transport entrypoints changed')
        namespace = dict(owner.__dict__)
        exec(compile(ast.Module(body=[selected[name] for name in names], type_ignores=[]),
                     str(path), 'exec'), namespace)
        for name in names:
            replacement = namespace[name]
            function = FunctionType(replacement.__code__, owner.__dict__, name,
                                    replacement.__defaults__, replacement.__closure__)
            function.__kwdefaults__ = replacement.__kwdefaults__
            replacements.append((owner, name, function))
    from src.iteration.pack_transport import load_external_module
    from src.infrastructure.storage import write_once_json
    helper_path = source_root / 'training_selection.py'
    helper = load_external_module('src.iteration.training_selection', helper_path)
    helper.load(directory, json.loads((directory / 'spec.json').read_text()))
    for path in (helper_path, Path(__file__)):
        sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    write_once_json(directory / 'recall_transport_overrides' / (uuid.uuid4().hex + '.json'),
        dict(schema=1, kind='approved_training_selection_transport_v1', runtime_ref=snapshot.name,
             selection_sha256=runtime.sha256_file(directory / 'training_selection.json'),
             archive_modules={name: manifest[name] for name in manifest
                              if name in {'src/iteration/' + key + '.py' for key in definitions}},
             implementation=sources))
    missing = object()
    prior_module = sys.modules.get(helper.__name__, missing)
    originals = [(owner, name, getattr(owner, name)) for owner, name, function in replacements]
    try:
        sys.modules[helper.__name__] = helper
        for owner, name, function in replacements:
            setattr(owner, name, function)
        yield
    finally:
        for owner, name, original in reversed(originals):
            setattr(owner, name, original)
        if prior_module is missing:
            sys.modules.pop(helper.__name__, None)
        else:
            sys.modules[helper.__name__] = prior_module
