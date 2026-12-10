"""Transport support for archived relation extractors stays isolated from live Gen."""
import json
import sys
from types import ModuleType

import pytest

from src.generator.history import HistoryError
from src.infrastructure import cache
from src.iteration import pack_transport
from tests.iteration.test_pack_transport import concern_cache_scope
from tests.judge.test_codex_transport import retry_client


@pytest.fixture
def frozen_extractor(tmp_path, monkeypatch):
    snapshot = tmp_path / 'archive'
    path = snapshot / 'src/generator/fewshot/relation_extraction.py'
    path.parent.mkdir(parents=True)
    path.write_text('# archived extractor fixture\n')
    module = ModuleType('src.generator.fewshot.relation_extraction')
    module.__file__ = str(path)
    module.VERSION = 'archived-fixture'

    def request(record, identity, *, example=False):
        return dict(prompt='archived request', schema={'type': 'object'},
                    data={'case_id': record['case_id']}, identity=identity, example=example)

    def validate(value, task):
        if value != {'valid': True}:
            raise HistoryError('invalid archived response')
        return value

    def extract(record, directory, client, *, example=False):
        task = request(record, client.cache_identity(), example=example)
        return validate(json.loads(client.run(task['prompt'], task['schema'])), task)

    module.request, module.validate, module.extract = request, validate, extract
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return snapshot, module


def client_for(tmp_path, responses):
    responses = iter(responses)
    calls = []
    _, client = retry_client(tmp_path,
        lambda prompt, schema: calls.append((prompt, schema)) or next(responses))
    client.cache_identity = lambda: {'model': 'synthetic'}
    return client, calls


@pytest.mark.parametrize('invalid', ['not-json', json.dumps({'valid': False})])
def test_archived_invalid_response_uses_existing_retry(tmp_path, frozen_extractor, invalid):
    snapshot, module = frozen_extractor
    good = {'valid': True}
    record = {'case_id': 'target'}
    client, calls = client_for(tmp_path, [invalid, json.dumps(good)])
    task = module.request(record, client.cache_identity())
    original = module.extract
    with concern_cache_scope(tmp_path), pack_transport.relation_response_transport(snapshot, tmp_path):
        assert module.extract(record, tmp_path / 'features', client) == good
        assert module.extract(record, tmp_path / 'features', client) == good
    assert calls == [(task['prompt'], task['schema'])] * 2
    assert module.extract is original
    assert cache._validator.get() is None
    receipt = json.loads(next((tmp_path / 'relation_response_transports').glob('*.json')).read_text())
    assert receipt['request_identity'] == 'unchanged'
    failure, = (tmp_path / 'relation_response_failures').glob('*.json')
    evidence = json.loads(failure.read_text())
    assert evidence['request'] == task and evidence['response'] == invalid
    assert evidence['example'] is False


def test_archived_repeated_invalid_response_keeps_existing_limit(tmp_path, frozen_extractor):
    snapshot, module = frozen_extractor
    client, calls = client_for(tmp_path, [json.dumps({'valid': False})] * 3)
    original = module.extract
    with concern_cache_scope(tmp_path), pack_transport.relation_response_transport(snapshot, tmp_path):
        with pytest.raises(ValueError, match='invalid archived response'):
            module.extract({'case_id': 'target'}, tmp_path / 'features', client)
    assert len(calls) == 2
    assert module.extract is original and cache._validator.get() is None


def test_relation_adapter_does_not_import_retired_live_modules(tmp_path, monkeypatch):
    def unexpected_import(name):
        raise AssertionError('live relation module imported: ' + name)
    monkeypatch.setattr(pack_transport.importlib, 'import_module', unexpected_import)
    with pack_transport.relation_response_transport(tmp_path, tmp_path):
        pass
    assert not (tmp_path / 'relation_response_transports').exists()
