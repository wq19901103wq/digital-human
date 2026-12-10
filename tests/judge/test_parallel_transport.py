import copy
import json
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Barrier, Event, get_ident
from types import SimpleNamespace

import pytest

from src.infrastructure import cache, tracing
from src.iteration import control
from src.judge import codex_transport, parallel_transport
from src.judge.features import background_features, response_role_features as role
from tests.judge.test_response_role_features import (
    background_pair, bundle, case, feature_observation, layout, offline_clients,
    pair, response, role_observation, runtime_candidate,
)


@pytest.fixture
def developer_context(monkeypatch):
    current = ContextVar('test_developer', default=None)

    @contextmanager
    def instructions(content):
        token = current.set(content)
        try:
            yield
        finally:
            current.reset(token)

    monkeypatch.setattr(codex_transport, 'instructions', instructions)
    return current


def test_three_requests_overlap_and_preserve_context_and_trace(
        runtime_candidate, case, tmp_path, monkeypatch, developer_context):
    judge, _ = runtime_candidate
    barrier = Barrier(3)
    calls = []
    parent_thread = get_ident()
    request_context = ContextVar('request_context', default=None)
    token = request_context.set('parent-instructions')
    trace = tracing.CaseTrace(tmp_path / 'experiments' / 'current', case,
                              {'dataset': 'development'})
    saved = trace.save

    def save():
        assert get_ident() == parent_thread
        saved()

    monkeypatch.setattr(trace, 'save', save)
    expected_scope = None

    def check_context():
        assert request_context.get() == 'parent-instructions'
        assert cache._scope.get() is expected_scope
        assert control.job_directory() == tmp_path.resolve()

    def extract_base(client, blind, guard):
        check_context()
        assert developer_context.get() is None
        barrier.wait(timeout=5)
        return feature_observation(blind)['base']

    def extract_role(prompt, schema):
        check_context()
        assert developer_context.get() is not None
        barrier.wait(timeout=5)
        return json.dumps(role_observation())

    def extract_proposal(client, payload):
        check_context()
        assert developer_context.get() is None
        calls.append(copy.deepcopy(payload))
        barrier.wait(timeout=5)
        tracing.note('proposal_test_request', {'case_id': case['case_id']})
        return response()

    monkeypatch.setattr(role.lr_retrain, 'extract', extract_base)
    monkeypatch.setattr(judge.feature_client, 'run', extract_role)
    monkeypatch.setattr(background_features, 'extract', extract_proposal)
    job_token = control._job_directory.set(tmp_path)
    try:
        with trace.operation('judge', 'candidate', 0, {}) as operation:
            expected_scope = cache._scope.get()
            judge.is_ai(case, ['九点'])
    finally:
        control._job_directory.reset(job_token)
        request_context.reset(token)
    assert len(calls) == 1
    events = operation['events']
    proposal = next(event for event in events if event['kind'] == 'ownership_stage')
    assert proposal['request']['input'] == calls[0]
    assert proposal['status'] == 'ok'
    parts = [event for event in events if event['kind'] == 'feature_part']
    assert {event['request']['part'] for event in parts} == {'base', 'response_role'}
    assert all(event['status'] == 'ok' for event in parts)
    assert sum(event['kind'] == 'proposal_test_request' for event in events) == 1
    assert next(i for i, event in enumerate(events) if event['kind'] == 'ownership_stage') < next(
        i for i, event in enumerate(events) if event['kind'] == 'ownership_features')
    assert json.loads(trace.path.read_text())['operations'][0]['status'] == 'ok'


def test_serial_and_parallel_reuse_same_requests_and_verdict(
        runtime_candidate, case, background_pair, tmp_path, monkeypatch, developer_context):
    judge, _ = runtime_candidate
    produced = []
    requests, checks = [], []
    features = feature_observation(background_pair[0])
    original_check = judge._check_sources

    def check():
        checks.append(True)
        original_check()

    monkeypatch.setattr(judge, '_check_sources', check)

    def memo(part, payload, result):
        def produce():
            produced.append((part, copy.deepcopy(payload)))
            return result
        return cache.memo('llm_request', {'part': part, 'input': payload}, produce)

    def request(prompt, schema):
        part = ('base' if schema == role.lr_retrain.rt.feature_response_json_schema()
                else 'response_role')
        payload = {'prompt': prompt, 'schema': schema, 'developer': developer_context.get()}
        requests.append((part, copy.deepcopy(payload)))
        return memo(part, payload, json.dumps(features[part]))

    monkeypatch.setattr(judge.feature_client, 'run', request)
    monkeypatch.setattr(background_features, 'extract', lambda client, payload:
        memo('proposal', payload, response()))
    trace = tracing.CaseTrace(tmp_path / 'experiments' / 'current', case,
                              {'dataset': 'development'})
    with trace.operation('judge', 'baseline', 0, {}):
        expected = judge.is_ai.__wrapped__(case, ['九点'])
        expected_verdict = copy.deepcopy(judge.last_verdict)
    assert len(produced) == 3
    expected_requests = dict(requests)
    expected_checks = len(checks)
    requests.clear()
    checks.clear()
    with trace.operation('judge', 'candidate', 0, {}):
        actual = judge.is_ai(case, ['九点'])
    assert actual == expected
    assert judge.last_verdict == expected_verdict
    assert len(produced) == 3
    assert dict(requests) == expected_requests
    assert len(requests) == 2
    assert len(checks) == expected_checks
    assert expected_requests['base']['developer'] is None
    assert expected_requests['response_role']['developer'] is not None


@pytest.mark.parametrize('failed_part', ['base', 'response_role', 'proposal'])
def test_failure_propagates_drains_worker_and_does_not_poison_next_call(
        runtime_candidate, case, monkeypatch, failed_part, developer_context):
    judge, _ = runtime_candidate
    completed = {part: Event() for part in ('base', 'response_role', 'proposal')}
    fail = True
    calls = []

    def finish(part, value):
        calls.append(part)
        try:
            if fail and failed_part == part:
                raise ValueError(part + ' failed')
            return value
        finally:
            completed[part].set()

    monkeypatch.setattr(role.lr_retrain, 'extract', lambda client, blind, guard:
        finish('base', feature_observation(blind)['base']))
    monkeypatch.setattr(judge.feature_client, 'run', lambda prompt, schema:
        finish('response_role', json.dumps(role_observation())))
    monkeypatch.setattr(background_features, 'extract', lambda client, payload:
        finish('proposal', response()))
    with pytest.raises(ValueError, match=failed_part + ' failed'):
        judge.is_ai(case, ['九点'])
    assert all(event.is_set() for event in completed.values())
    assert judge.last_verdict == {}
    fail = False
    judge.is_ai(case, ['十点'])
    assert all(calls.count(part) == 2 for part in completed)
    assert 'small_model_probability_a' in judge.last_verdict


def test_archive_builder_installs_once_after_original_validation(runtime_candidate):
    judge, _ = runtime_candidate
    original_ai = judge.is_ai
    calls = []
    module = SimpleNamespace(_build_judge=lambda *args:
                             calls.append(args) or judge)
    parallel_transport.install_builder(module)
    installed = module._build_judge
    parallel_transport.install_builder(module)
    assert module._build_judge is installed
    assert module._build_judge('settings', 'info') is judge
    assert calls == [('settings', 'info')]
    assert judge.is_ai is original_ai
    other = SimpleNamespace(config={'feature_channel': 'other'})
    assert parallel_transport.install(other) is other
