import json

import pytest

from src.infrastructure import tracing
from src.infrastructure.config import ConfigError
from src.infrastructure.storage import read_json
from src.judge.diagnostics import direct_api as api
from src.llm import LLMError


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(api.versions, 'PRIVATE', tmp_path)
    source = tmp_path / 'experiment'
    source.mkdir()
    cases = {}
    for index in range(4):
        key = 'case' + str(index)
        cases[key] = dict(case=dict(case_id=key, chat_type='group' if index < 3 else 'private'),
            baseline_correct=True, source_trace='old', source_trace_sha256='old-hash',
            baseline_real_request_ms=[],
            decision=dict(human_option='A', blind={}, metadata={}),
            parts={name: dict(prompt=name, schema={'type': 'object'}, parser=json.loads,
                              expected={'secret_label': 'NEVER_SEND_ANSWER'},
                              developer=dict(content='Observe only'))
                   for name in ('base', 'role')})
    class Seal:
        def check(self):
            pass
    monkeypatch.setattr(api, '_load_inputs', lambda *args: (
        cases, {}, {}, {}, None, None, {}, Seal()))
    monkeypatch.setattr(api, '_probability', lambda scorer, layout, features, decision:
                        features['base']['probability_a'])
    monkeypatch.setattr(api, 'load_settings', lambda: {'llm': {}})

    class Client:
        model = 'test-flash'
        invalid_role = False
        fatal = False
        def __init__(self):
            self.calls = []
        def cache_identity(self):
            return {'model': self.model}
        def chat(self, messages, json_mode=False):
            self.calls.append(messages)
            prompt = messages[-1]['content']
            with tracing.step('llm', {'test': True}):
                if self.fatal:
                    raise LLMError('permission denied')
                return 'bad json' if self.invalid_role and prompt.startswith('role') else '{"probability_a": 0.8}'
    client = Client()
    output = tmp_path / 'analysis' / 'probe'
    def run(**kwargs):
        return api.probe(source, 'judge', output, sample=4, workers=1, client=client, **kwargs)
    return client, run, output


def test_blind_messages_and_completed_resume(setup):
    client, run, output = setup
    report = run()
    assert report['paired']['candidate_correct'] == 4
    assert report['paired']['baseline_correct'] == 4
    assert report['real_requests']['count'] == 8
    assert report['cached_parts'] == 0
    assert all('NEVER_SEND_ANSWER' not in json.dumps(messages) for messages in client.calls)
    assert report['projected_1000_wall_hours'] is not None
    resumed = run()
    assert len(client.calls) == 8
    assert resumed['projected_1000_wall_hours'] is None
    client.model = 'another-model'
    with pytest.raises(ConfigError, match='条件变化'):
        run()
    assert read_json(output / 'report.json')['status'] == 'complete'


def test_thinking_conditions_cannot_mix_saved_results(setup):
    client, run, output = setup
    run(thinking='disabled')
    assert read_json(output / 'manifest.json')['execution']['thinking'] == {'type': 'disabled'}
    count = len(client.calls)
    with pytest.raises(ConfigError, match='条件变化'):
        run()
    assert len(client.calls) == count


def test_effort_is_frozen_and_requires_adaptive_thinking(setup):
    client, run, output = setup
    with pytest.raises(ConfigError, match='adaptive'):
        run(effort='low')
    assert not client.calls
    run(thinking='adaptive', effort='low')
    assert read_json(output / 'manifest.json')['execution']['output_config'] == {'effort': 'low'}
    count = len(client.calls)
    with pytest.raises(ConfigError, match='条件变化'):
        run(thinking='adaptive', effort='high')
    assert len(client.calls) == count


def test_bad_format_has_shared_retry_budget_and_reuses_good_parts(setup):
    client, run, _ = setup
    client.invalid_role = True
    report = run()
    assert report['completed'] == 0
    assert report['format_failures'] == 8
    assert len(client.calls) == 12
    client.invalid_role = False
    report = run()
    assert report['completed'] == 0  # A restart does not replenish exhausted retries.
    assert len(client.calls) == 12


def test_nonretryable_api_failure_stops_new_calls(setup):
    client, run, _ = setup
    client.fatal = True
    with pytest.raises(LLMError):
        run()
    assert len(client.calls) == 1


def test_selection_uses_chat_type_not_saved_correctness(tmp_path, monkeypatch):
    traces = {str(i): dict(case={'chat_type': 'private' if i % 4 == 0 else 'group'})
              for i in range(16)}
    monkeypatch.setattr(api.tracing, 'read', lambda directory, ref: traces[ref])
    records = {key: dict(case_id=key, trace_ref=key, status='ok', baseline_correct=True)
               for key in traces}
    first = api._select(tmp_path, records, 8)
    for record in records.values():
        record['baseline_correct'] = False
    second = api._select(tmp_path, records, 8)
    assert [record['case_id'] for record, _ in first] == [record['case_id'] for record, _ in second]
    assert sum(trace['case']['chat_type'] == 'group' for _, trace in first) == 6
