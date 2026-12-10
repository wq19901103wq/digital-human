"""Archive repairs must preserve requests and reject unsupported evidence."""
import ast
import copy
import json
from pathlib import Path

import pytest

from src.infrastructure.config import sha256_file
from src.iteration import wiki_evidence_transport as transport
from src.judge.features import wiki_conflict_features as wiki
from tests.judge.test_wiki_conflict_features import (
    background_pair, case, pair, controlled_blind, claim, event_claim_pair,
)


@pytest.fixture
def archive(tmp_path, monkeypatch):
    snapshot = tmp_path / 'archive'
    path = snapshot / 'src/judge/features/wiki_conflict_features.py'
    path.parent.mkdir(parents=True)
    source = Path(wiki.__file__).read_text().replace(
        "field = evidence_field(fact, claim['wiki_field'])",
        "field = fact.get(claim['wiki_field']) if fact else None")
    path.write_text(source)
    definition, = [node for node in ast.parse(source).body
                   if isinstance(node, ast.FunctionDef) and node.name == 'parse_wiki_response']
    namespace = dict(wiki.__dict__)
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(path), 'exec'), namespace)
    legacy = namespace['parse_wiki_response']
    monkeypatch.setattr(wiki, 'parse_wiki_response', legacy)
    monkeypatch.setattr(wiki, '__file__', str(path))
    monkeypatch.setattr(transport, 'LEGACY_SHA256', sha256_file(path))
    return snapshot, path, legacy


def test_archive_fix_preserves_valid_results_requests_and_files(archive, tmp_path, background_pair):
    snapshot, path, legacy = archive
    blind = controlled_blind(background_pair)
    value = {'option_A': {'claims': [claim(blind)]}, 'option_B': {'claims': []}}
    event, event_value = event_claim_pair(background_pair)
    request = wiki.prompt_for(event), wiki.response_schema(event)
    before, source = copy.deepcopy(event), path.read_bytes()
    expected = legacy(json.dumps(value), blind)
    with pytest.raises(ValueError):
        legacy(json.dumps(event_value), event)
    with transport.install(snapshot, tmp_path):
        assert wiki.parse_wiki_response(json.dumps(value), blind) == expected
        assert wiki.parse_wiki_response(json.dumps(event_value), event) == event_value
        assert (wiki.prompt_for(event), wiki.response_schema(event)) == request
        event_value['option_A']['claims'][0]['subject_id'] = 'foreign-person'
        with pytest.raises(ValueError):
            wiki.parse_wiki_response(json.dumps(event_value), event)
    assert wiki.parse_wiki_response is legacy
    assert event == before and path.read_bytes() == source
    receipt, = (tmp_path / 'wiki_evidence_transports').glob('*.json')
    assert json.loads(receipt.read_text())['request_identity'] == 'unchanged'


def test_repair_is_limited_to_known_archive_and_restores_on_error(archive, tmp_path, monkeypatch):
    snapshot, path, legacy = archive
    with pytest.raises(RuntimeError):
        with transport.install(snapshot, tmp_path):
            raise RuntimeError('worker error')
    assert wiki.parse_wiki_response is legacy
    monkeypatch.setattr(wiki, '__file__', str(tmp_path / 'live.py'))
    with pytest.raises(ValueError, match='authenticated archive'):
        with transport.install(snapshot, tmp_path):
            pytest.fail('untrusted module admitted')
    path.write_text('# unrelated runtime\n')
    with transport.install(snapshot, tmp_path):
        assert wiki.parse_wiki_response is legacy
