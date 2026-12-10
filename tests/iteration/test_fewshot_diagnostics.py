"""Saved-query diagnostics use the online path without model calls or pointer writes."""
from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import check
from src.generator.history import HistoryError
from src.iteration import fewshot_diagnostics, versions
from src.llm import ChatClient


def test_saved_queries_use_runtime_policy_and_close(tmp_path, monkeypatch):
    source = tmp_path / 'source.json'
    queries = [{'incoming': 'incoming', 'response': 'response'}]
    source.write_text(json.dumps({'case': {'request': {'request_id': 'request', 'input': {}}},
        'operations': [{'events': [{'kind': 'fewshot_query', 'data': {'queries': queries}}]}]}))
    received, closed = [], []
    row = {'id': 'example', 'reply': ['reply'], 'context_messages': [], 'source_span': {}}
    session = SimpleNamespace(pool=SimpleNamespace(rows=[row], incoming_turn_texts=lambda row: ['incoming']),
                              retrieve=lambda **options: received.append(options))
    runtime = SimpleNamespace(generator=SimpleNamespace(_retriever=session,
                              _cfg={'retriever': {'source_overlap_policy': 'policy'}}),
        inputs=SimpleNamespace(create=lambda payload: {'case_id': 'case'},
                               generation=lambda case, **options: nullcontext()),
        source_overlap=True, binding={'generator': 'candidate'}, close=lambda: closed.append(True))
    monkeypatch.setattr(fewshot_diagnostics, 'DraftRuntime', lambda *args, **kwargs: runtime)
    def recall(retriever, case, **options):
        assert options == {'queries': queries, 'source_overlap_policy': 'policy', 'same_sender_recall': None}
        retriever.retrieve(query='incoming')
        return [row]
    monkeypatch.setattr(fewshot_diagnostics, 'recall', recall)
    result = fewshot_diagnostics.inspect('instance', 'candidate', source, ['example'], tmp_path / 'output')
    assert received == [{'query': 'incoming', 'diagnostic_ids': ('example',)}]
    assert result['recalled_ids'] == ['example'] and closed == [True]
    assert json.loads(Path(result['trace_path']).read_text())['status'] == 'ok'


def test_cli_keeps_offline_and_pointer_guards(tmp_path, monkeypatch, capsys):
    pointer = tmp_path / 'pointers.json'
    pointer.write_text('{}')
    monkeypatch.setattr(versions, 'switch_instance', lambda name: None)
    monkeypatch.setattr(versions, 'POINTERS_PATH', pointer)
    def inspect(*args, **kwargs):
        with pytest.raises(RuntimeError, match='禁止请求'):
            ChatClient.chat(None)
        return {'recalled_ids': []}
    monkeypatch.setattr(fewshot_diagnostics, 'inspect', inspect)
    assert check.main(['fewshot-recall', '--instance', 'instance', '--generator', 'candidate',
        '--source-trace', 'trace', '--example-ids', 'example', '--trace-dir', str(tmp_path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert [item['name'] for item in report['checks']] == ['fewshot_recall', 'unchanged_pointers']
    assert report['model_requests_prohibited'] and pointer.read_text() == '{}'


def test_saved_input_binds_original_data_and_closes_on_failure(tmp_path, monkeypatch):
    inputs, sent = tmp_path / 'inputs.jsonl', tmp_path / 'sent.json'
    inputs.write_text(json.dumps({'id': 'case', 'input': {'key': 'original'}}) + '\n')
    sent.write_text('[{"text":"sent"}]')
    received, closed = [], []
    runtime = SimpleNamespace(generator=SimpleNamespace(_retriever=object(), _cfg={}),
        inputs=SimpleNamespace(create=lambda payload: received.append(payload) or {},
            generation=lambda case, **options: nullcontext()),
        source_overlap=True, close=lambda: closed.append(True))
    def build(*args, **kwargs):
        received.append(kwargs)
        return runtime
    def recall(*args, **kwargs):
        assert kwargs == {'queries': None, 'same_sender_recall': None, 'source_overlap_policy': None}
        raise RuntimeError('recall failed')
    monkeypatch.setattr(fewshot_diagnostics, 'DraftRuntime', build)
    monkeypatch.setattr(fewshot_diagnostics, 'recall', recall)
    with pytest.raises(RuntimeError, match='recall failed'):
        fewshot_diagnostics.inspect('instance', 'candidate', None, ['example'], tmp_path / 'output',
            saved_inputs=inputs, case_id='case', data_ref='data', sent_replies=sent)
    assert received == [{'generator_ref': 'candidate', 'data_ref': 'data',
                         'sent_replies': [{'text': 'sent'}]}, {'key': 'original'}]
    assert closed == [True]
    for content in ('', inputs.read_text() * 2):
        inputs.write_text(content)
        with pytest.raises(HistoryError, match='唯一匹配'):
            fewshot_diagnostics.inspect('instance', 'candidate', None, [], tmp_path / 'invalid',
                saved_inputs=inputs, case_id='case')
