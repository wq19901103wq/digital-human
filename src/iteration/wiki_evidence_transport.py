"""Repair event-detail field resolution in the affected authenticated archive.

Only the field lookup changes. The archived parser retains every span, subject,
time and state check; prompts, vectors, source admission and files stay intact.
"""
from __future__ import annotations

import ast
from contextlib import contextmanager
import importlib
from pathlib import Path
import time
import uuid


LEGACY_SHA256 = '3a0bdc24c6d61dfab09d93295d08e1fd54cd19b10550ea9c6fbb417730e0daac'


@contextmanager
def install(snapshot, directory):
    from src.infrastructure.config import sha256_file
    from src.infrastructure.storage import write_once_json
    from src.iteration.pack_transport import load_external_module

    archived = Path(snapshot) / 'src/judge/features/wiki_conflict_features.py'
    if not archived.is_file() or sha256_file(archived) != LEGACY_SHA256:
        yield
        return
    module = importlib.import_module('src.judge.features.wiki_conflict_features')
    if Path(module.__file__).resolve() != archived.resolve():
        raise ValueError('Wiki evidence repair requires the authenticated archive module')
    definitions = [node for node in ast.parse(archived.read_bytes()).body
                   if isinstance(node, ast.FunctionDef) and node.name == 'parse_wiki_response']
    if len(definitions) != 1:
        raise ValueError('Wiki evidence parser entrypoint changed')
    definition = definitions[0]
    old = ast.parse("field = fact.get(claim['wiki_field']) if fact else None").body[0]
    matches = [node for node in ast.walk(definition) if ast.dump(node) == ast.dump(old)]
    if len(matches) != 1:
        raise ValueError('Wiki evidence field lookup is ambiguous')
    matches[0].value = ast.parse("_wiki_evidence_field(fact, claim['wiki_field'])", mode='eval').body
    helper_path = Path(__file__).parents[1] / 'share/knowledge_view.py'
    helper = load_external_module('_digital_human_wiki_evidence_field', helper_path)
    namespace = dict(module.__dict__, _wiki_evidence_field=helper.evidence_field)
    code = ast.fix_missing_locations(ast.Module(body=[definition], type_ignores=[]))
    exec(compile(code, str(archived), 'exec'), namespace)
    original = module.parse_wiki_response
    write_once_json(Path(directory) / 'wiki_evidence_transports' / (uuid.uuid4().hex + '.json'),
        dict(schema=1, policy='unique_event_detail_literal_field_v1',
             runtime_ref=Path(snapshot).name, archive_parser_sha256=LEGACY_SHA256,
             implementation_sha256=sha256_file(Path(__file__)),
             field_resolver_sha256=sha256_file(helper_path),
             request_identity='unchanged', feature_encoding='unchanged',
             source_subject_time_checks='unchanged', created_at=time.time()))
    module.parse_wiki_response = namespace['parse_wiki_response']
    try:
        yield
    finally:
        module.parse_wiki_response = original
