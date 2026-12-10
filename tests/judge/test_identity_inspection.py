import json

import pytest

from src.infrastructure import tracing
from src.infrastructure.config import ConfigError
from src.infrastructure.config import sha256_file
from src.infrastructure.storage import read_json
from src.infrastructure.storage import write_json
from src.judge.diagnostics import identity_inspection as inspection
from test_corrected_judge import case, features
from test_identity_features import layout, pair
from test_identity_refined_features import observations


@pytest.fixture
def source(tmp_path, monkeypatch, case, pair, layout):
    experiment = tmp_path / 'experiment'
    experiment.mkdir()
    (experiment / 'cases.jsonl').write_text('{}\n')
    directory = tmp_path / 'judge'
    directory.mkdir()
    write_json(directory / 'base_layout.json', layout)
    config = dict(feature_llm=dict(provider='codex_cli', model='test', reasoning_effort='low'),
                  assets={'base_layout.json': sha256_file(directory / 'base_layout.json')})
    write_json(directory / 'config.json', config)
    judge = dict(dir=directory, config=config)
    monkeypatch.setattr(inspection.versions, 'judge_dir', lambda ref: judge)
    trace = tracing.CaseTrace(experiment, case, {})
    trace.finish('ok')
    saved = dict(case=case, mapping=dict(blind_case=pair[0], human_option='option_A',
        candidate_option='option_B'), versions={}, source_trace=trace.ref, old_features={'old': True})
    monkeypatch.setattr(inspection, 'saved_case', lambda *args: saved)
    return experiment, tmp_path / 'diagnostic', saved, config


class Client:
    def __init__(self, blind, failures=0, permission=False):
        self.blind, self.failures, self.permission = blind, failures, permission
        self.calls = []

    def cache_identity(self):
        return dict(provider='test', model='test', reasoning_effort='low')

    def run(self, prompt, schema):
        self.calls.append((prompt, schema))
        with tracing.step('codex', dict(prompt=prompt, schema=schema)) as event:
            if self.permission:
                raise PermissionError('test environment denied')
            if self.failures:
                self.failures -= 1
                return '{}'
            event['result'] = json.dumps(observations(self.blind))
            return event['result']


def run(source, client, **kwargs):
    experiment, output, _, _ = source
    return inspection.inspect_cases(experiment, ['example'], 'j-example', output, client=client, **kwargs)


def test_blind_diagnostic_never_receives_answers_or_predicts(source):
    _, output, saved, _ = source
    client = Client(saved['mapping']['blind_case'])
    report = run(source, client)
    assert len(client.calls) == 1
    payload = json.loads(client.calls[0][0].split('\n输入：', 1)[1])
    assert set(payload) == {'channel', 'relationship', 'context_original', 'context', 'option_A', 'option_B'}
    assert 'human_option' not in payload and 'old_features' not in payload
    assert report['status'] == 'complete' and report['formal_accuracy_evidence'] is False
    assert report['summary']['requests'] == 1
    assert report['entries'][0]['option_origins'] == dict(human_option='option_A', candidate_option='option_B')
    trace = tracing.read(output, report['entries'][0]['attempts'][0]['trace_ref'])
    assert [op['kind'] for op in trace['operations']] == ['feature_diagnostic']
    assert all(event['kind'] not in ('judge', 'generator') for event in trace['operations'][0]['events'])
    assert (output / 'report.md').exists()


def test_successful_resume_zero_requests(source):
    client = Client(source[2]['mapping']['blind_case'])
    first = run(source, client)
    second = run(source, client)
    assert len(client.calls) == 1
    assert first['entries'] == second['entries']
    assert len(second['runs']) == 2
    assert 'diagnostic_overrides' not in second['conditions']


@pytest.mark.parametrize('arguments', [dict(reasoning_effort='medium'), dict(model='alternative'),
                                     dict(model='alternative', reasoning_effort='medium')])
def test_execution_override_preserves_frozen_config_and_binds_resume(source, monkeypatch, arguments):
    experiment, output, saved, config = source
    created = []

    class ExecutionClient(Client):
        def __init__(self, execution):
            super().__init__(saved['mapping']['blind_case'])
            self.execution = execution
            created.append(self)

        def cache_identity(self):
            return self.execution

    monkeypatch.setattr(inspection, 'feature_client', ExecutionClient)
    first = inspection.inspect_cases(experiment, ['example'], 'j-example', output, **arguments)
    second = inspection.inspect_cases(experiment, ['example'], 'j-example', output, **arguments)
    assert first['conditions']['diagnostic_overrides'] == arguments
    assert first['conditions']['client'] == {**config['feature_llm'], **arguments}
    assert config['feature_llm']['model'] == 'test'
    assert config['feature_llm']['reasoning_effort'] == 'low'
    assert first['conditions']['judge_config']['feature_llm']['reasoning_effort'] == 'low'
    assert read_json(experiment.parent / 'judge' / 'config.json') == config
    assert first['entries'] == second['entries']
    assert [len(client.calls) for client in created] == [1, 0]
    for changed in ({**arguments, 'reasoning_effort': 'high'},
                    {**arguments, 'model': 'changed'}, {}):
        with pytest.raises(ConfigError, match='条件变化'):
            inspection.inspect_cases(experiment, ['example'], 'j-example', output, **changed)
    assert not any(client.calls for client in created[1:])


@pytest.mark.parametrize('effort', ['invalid', 'medium'])
def test_effort_override_rejects_invalid_or_ambiguous_client(source, effort):
    client = Client(source[2]['mapping']['blind_case'])
    with pytest.raises(ValueError, match='诊断思考深度|不能同时使用'):
        run(source, client, reasoning_effort=effort)
    assert not client.calls


@pytest.mark.parametrize('model', ['', ' ', ' alternative', 1, 'alternative'])
def test_model_override_rejects_invalid_or_ambiguous_client(source, model):
    client = Client(source[2]['mapping']['blind_case'])
    with pytest.raises(ValueError, match='诊断模型|不能同时使用'):
        run(source, client, model=model)
    assert not client.calls


def test_changed_model_or_input_refuses_reuse(source):
    client = Client(source[2]['mapping']['blind_case'])
    run(source, client)
    source[3]['feature_llm']['model'] = 'changed'
    with pytest.raises(ConfigError, match='条件变化'):
        run(source, client)
    assert len(client.calls) == 1


def test_retry_contract_error_keeps_traces_and_loss(source):
    client = Client(source[2]['mapping']['blind_case'], failures=1)
    report = run(source, client)
    assert len(client.calls) == 2
    assert report['status'] == 'complete'
    assert report['summary']['failed_or_interrupted_attempts'] == 1
    assert report['summary']['failed_or_interrupted_ms'] > 0
    assert [item['status'] for item in report['entries'][0]['attempts']] == ['failed', 'ok']


def test_retry_budget_cumulative_and_exhaustion_preserved(source):
    client = Client(source[2]['mapping']['blind_case'], failures=10)
    assert run(source, client)['status'] == 'incomplete'
    assert run(source, client)['status'] == 'incomplete'
    assert len(client.calls) == 3


def test_permission_error_stops_new_cases(source):
    experiment, output, saved, _ = source
    client = Client(saved['mapping']['blind_case'], permission=True)
    with pytest.raises(PermissionError):
        inspection.inspect_cases(experiment, ['one', 'two', 'three'], 'j-example', output,
                                 client=client, workers=1)
    report = read_json(output / 'report.json')
    assert len(client.calls) == 1
    assert report['status'] == 'incomplete'
    assert report['summary']['requests'] == 1


def test_environment_failure_can_resume_without_erasing_loss(source):
    client = Client(source[2]['mapping']['blind_case'], permission=True)
    with pytest.raises(PermissionError):
        run(source, client, attempts=1)
    client.permission = False
    report = run(source, client, attempts=1)
    assert len(client.calls) == 2
    assert report['status'] == 'complete'
    assert report['summary']['failed_or_interrupted_attempts'] == 1
    assert report['summary']['failed_or_interrupted_ms'] > 0
    assert [item['status'] for item in report['entries'][0]['attempts']] == ['failed', 'ok']


def test_preflight_exit_stops_before_retry_and_can_resume(source, monkeypatch):
    client = Client(source[2]['mapping']['blind_case'])
    original = client.run

    def unavailable(prompt, schema):
        client.calls.append((prompt, schema))
        raise RuntimeError('Codex configuration preflight exited during initialize')

    monkeypatch.setattr(client, 'run', unavailable)
    with pytest.raises(RuntimeError, match='preflight exited'):
        run(source, client, attempts=1)
    monkeypatch.setattr(client, 'run', original)
    report = run(source, client, attempts=1)
    assert len(client.calls) == 2
    assert report['status'] == 'complete'
    assert len(report['entries'][0]['attempts']) == 2


def test_tampered_success_not_silently_reused(source):
    client = Client(source[2]['mapping']['blind_case'])
    run(source, client)
    path = source[1] / 'example' / 'report.json'
    entry = read_json(path)
    entry['parsed']['identity']['option_A']['self_fact']['reason'] = 'modified'
    write_json(path, entry)
    with pytest.raises(ConfigError, match='实录不符'):
        run(source, client)
    assert len(client.calls) == 1


def test_cli_has_fixed_identity_diagnostic_entry(monkeypatch, tmp_path):
    from scripts import evaluate_judge
    called = []
    monkeypatch.setattr(evaluate_judge, 'cmd_identity_features', lambda args: called.append(args))
    monkeypatch.setattr('sys.argv', ['evaluate_judge.py', 'identity-features', '--experiment', 'example',
        '--case', 'one', '--judge', 'j-example', '--output', str(tmp_path),
        '--reasoning-effort', 'medium', '--model', 'alternative'])
    evaluate_judge.main()
    assert called[0].case == ['one'] and called[0].channel == 'identity_joint_v2'
    assert called[0].reasoning_effort == 'medium'
    assert called[0].model == 'alternative'
