"""Service recovery preserves worker results, cooldowns, and explicit stops."""
import json
from threading import Barrier, Event
from types import SimpleNamespace

import pytest

from src.iteration import control, jobs, pack_transport, runner, scheduler, versions
from src.judge import codex_transport


@pytest.fixture
def recovery(tmp_path, monkeypatch):
    root = tmp_path / 'instance'
    directory = root / 'experiments' / 'existing'
    directory.mkdir(parents=True)
    monkeypatch.setattr(versions, 'PRIVATE', root)
    active_job = scheduler._active
    monkeypatch.setattr(scheduler, '_active', lambda *args: False)
    monkeypatch.setattr(scheduler.task_state, 'process_start', lambda pid: 'owner')
    monkeypatch.setattr(scheduler.runtime, 'verify', lambda path: tmp_path / 'snapshot')
    monkeypatch.setattr(control, 'check', lambda *args: None)
    job = dict(kind='experiment', id=directory.name)
    scheduler.write_json(jobs.metadata_path(job), dict(job=job, attempts=5, status='needs_attention'))
    now = [1000.0]
    monkeypatch.setattr(scheduler.time, 'time', lambda: now[0])
    monkeypatch.setattr(scheduler.time, 'sleep', lambda seconds: now.__setitem__(0, now[0] + seconds))
    return SimpleNamespace(directory=directory, job=job, now=now, active_job=active_job,
                           metadata=lambda: scheduler._load(jobs.metadata_path(job)))


def run(recovery, **kwargs):
    return scheduler.wait_for_service(recovery.directory.name, workers=1, seconds=180,
                                      retry_seconds=10, **kwargs)


def test_rate_limit_waits_then_resumes_same_experiment_without_resetting_attempts(recovery, monkeypatch):
    calls = []

    def launch(directory, **kwargs):
        calls.append((directory, kwargs, recovery.now[0]))
        scheduler.write_json(directory / 'state.json',
            dict(status='needs_attention', reason='service_rate_limited') if len(calls) == 1
            else dict(status='finished', verdict='reject'))
        return 75 if len(calls) == 1 else 0

    monkeypatch.setattr(pack_transport, 'launch', launch)
    assert run(recovery) == 0
    assert [item[2] for item in calls] == [1000, 1010]
    assert all(path == recovery.directory and options['stop_on_service_failure']
               and options['cooperative_history'] for path, options, _ in calls)
    metadata = recovery.metadata()
    assert metadata['attempts'] == 7
    assert metadata['status'] == 'finished'
    assert metadata['service_recovery']['retries_used'] == 1
    assert len(metadata['service_recovery']['waits']) == 1
    assert json.loads((recovery.directory / 'state.json').read_text())['verdict'] == 'reject'


def test_cooldown_and_consumed_retries_survive_waiter_restart(recovery, monkeypatch):
    metadata = recovery.metadata()
    metadata['service_recovery'] = dict(started_at=900, retries_used=2, max_retries=3,
        status='waiting', reason='service_unavailable', next_retry_at=1030)
    scheduler.write_json(jobs.metadata_path(recovery.job), metadata)
    calls = []

    def launch(directory, **kwargs):
        calls.append(recovery.now[0])
        scheduler.write_json(directory / 'state.json', dict(status='finished'))
        return 0

    monkeypatch.setattr(pack_transport, 'launch', launch)
    assert run(recovery) == 0
    assert calls == [1030]
    assert recovery.metadata()['service_recovery']['retries_used'] == 3


def test_repeated_service_failures_exhaust_durable_allowance(recovery, monkeypatch):
    calls = []

    def launch(directory, **kwargs):
        calls.append(recovery.now[0])
        scheduler.write_json(directory / 'state.json', dict(status='needs_attention', reason='service_rate_limited'))
        return 75

    monkeypatch.setattr(pack_transport, 'launch', launch)
    assert run(recovery) == 75
    assert calls == [1000, 1010, 1030, 1070]
    metadata = recovery.metadata()
    assert metadata['attempts'] == 9
    assert metadata['reason'] == 'service_retry_exhausted'
    assert metadata['service_recovery']['status'] == 'exhausted'
    assert run(recovery) == 75
    assert len(calls) == 4


def test_user_cancellation_during_cooldown_does_not_auto_resume(recovery, monkeypatch):
    calls = []
    resumes = []
    monkeypatch.setattr(control, 'resume', lambda path: resumes.append(path))

    def launch(directory, **kwargs):
        calls.append(directory)
        scheduler.write_json(directory / 'state.json', dict(status='needs_attention', reason='service_rate_limited'))
        return 75

    def check(*args):
        if recovery.now[0] > 1000:
            raise control.StopRequested('cancelled')

    monkeypatch.setattr(control, 'check', check)
    monkeypatch.setattr(pack_transport, 'launch', launch)
    assert run(recovery, resume=True) == 75
    assert resumes == [recovery.directory]
    assert calls == [recovery.directory]
    assert recovery.metadata()['reason'] == 'cancelled'
    assert recovery.metadata()['service_recovery']['retries_used'] == 0


@pytest.mark.parametrize('due', [None, 1030])
def test_explicit_resume_after_cancel_preserves_cooldown_and_allowance(recovery, monkeypatch, due):
    metadata = recovery.metadata()
    metadata['service_recovery'] = dict(started_at=900, retries_used=1, max_retries=3,
                                        status='stopped', reason='cancelled')
    if due is not None:
        metadata['service_recovery']['next_retry_at'] = due
    scheduler.write_json(jobs.metadata_path(recovery.job), metadata)
    events = []
    monkeypatch.setattr(scheduler.runtime, 'verify', lambda path: events.append('verify'))
    monkeypatch.setattr(control, 'resume', lambda path: events.append('resume'))

    def launch(directory, **kwargs):
        events.append((recovery.now[0], kwargs['workers']))
        scheduler.write_json(directory / 'state.json', dict(status='finished'))
        return 0

    monkeypatch.setattr(pack_transport, 'launch', launch)
    assert scheduler.wait_for_service(recovery.directory.name, workers=4, seconds=180,
                                      retry_seconds=10, resume=True) == 0
    assert events == ['verify', 'resume', (due or 1000, 4)]
    metadata = recovery.metadata()
    assert metadata['attempts'] == 6
    assert metadata['service_recovery']['started_at'] == 900
    assert metadata['service_recovery']['retries_used'] == (2 if due else 1)


@pytest.mark.parametrize('resume,reason,used', [
    (False, 'cancelled', 1), (True, 'cancelled', 3),
    (True, 'service_blocked', 1), (True, 'unknown_error', 1),
])
def test_stopped_recovery_requires_explicit_cancel_resume_and_remaining_allowance(
        recovery, monkeypatch, resume, reason, used):
    metadata = recovery.metadata()
    metadata['service_recovery'] = dict(started_at=900, retries_used=used, max_retries=3,
                                        status='stopped', reason=reason)
    scheduler.write_json(jobs.metadata_path(recovery.job), metadata)
    calls = []
    monkeypatch.setattr(pack_transport, 'launch', lambda *args, **kwargs: calls.append('launch'))
    monkeypatch.setattr(control, 'resume', lambda path: calls.append('resume'))
    assert run(recovery, resume=resume) == 75
    assert calls == []
    assert recovery.metadata()['service_recovery']['retries_used'] == used


@pytest.mark.parametrize('used,expected', [(1, 0), (3, 75)])
def test_interrupted_admission_does_not_reset_allowance(recovery, monkeypatch, used, expected):
    metadata = recovery.metadata()
    metadata['service_recovery'] = dict(started_at=900, retries_used=used,
                                        max_retries=3, status='running')
    scheduler.write_json(jobs.metadata_path(recovery.job), metadata)
    calls = []

    def launch(directory, **kwargs):
        calls.append(recovery.now[0])
        scheduler.write_json(directory / 'state.json', dict(status='finished'))
        return 0

    monkeypatch.setattr(pack_transport, 'launch', launch)
    assert run(recovery) == expected
    assert calls == ([1020] if used == 1 else [])
    assert recovery.metadata()['service_recovery']['retries_used'] == (2 if used == 1 else 3)


@pytest.mark.parametrize('reason,code', [('service_blocked', 75), ('cancelled', 1), ('unknown_error', 1)])
def test_permanent_or_unclassified_failure_stops_without_waiting(recovery, monkeypatch, reason, code):
    calls = []

    def launch(directory, **kwargs):
        calls.append(directory)
        scheduler.write_json(directory / 'state.json', dict(status='needs_attention', reason=reason))
        return code

    monkeypatch.setattr(pack_transport, 'launch', launch)
    assert run(recovery) == code
    assert len(calls) == 1
    assert recovery.now[0] == 1000
    assert recovery.metadata()['service_recovery']['status'] == 'stopped'
    assert run(recovery) == code
    assert len(calls) == 1


@pytest.mark.parametrize('workers', [1, 4])
@pytest.mark.parametrize('detail,reason', [
    ({'terminal_signals': ['rate_limit']}, 'service_rate_limited'),
    ({'exit_code': 1, 'terminal_signals': ['stream_disconnected'],
      'connection_errors': {'terminal': ['request_send_failure']}}, 'service_unavailable'),
])
def test_service_pause_drains_admitted_results_before_yielding(
        tmp_path, monkeypatch, workers, detail, reason):
    barrier = Barrier(workers)
    blocked = Event()
    adapter = SimpleNamespace(CodexServiceBlocked=codex_transport.CodexServiceBlocked,
                              service_failure_reason=codex_transport.service_failure_reason)

    def available(module):
        if blocked.is_set():
            raise adapter.CodexServiceBlocked(detail)

    adapter.check_available = available
    monkeypatch.setattr(control, 'check', lambda *args: None)
    original = runner.completed_map
    saved = []

    def evaluate(index):
        barrier.wait(timeout=5)
        blocked.set()
        return dict(index=index, status='failed' if index == 0 else 'ok')

    with pytest.raises(control.StopRequested, match=reason):
        with pack_transport.service_pause_transport(adapter, tmp_path):
            for record in runner.completed_map(evaluate, range(100), workers):
                saved.append(record)
    assert {item['index'] for item in saved} == set(range(workers))
    assert runner.completed_map is original


def test_service_pause_detects_failure_on_last_case(tmp_path, monkeypatch):
    def available(module):
        if saved:
            raise codex_transport.CodexServiceBlocked(dict(service_errors=[dict(http_statuses=[503])]))
    adapter = SimpleNamespace(check_available=available,
        CodexServiceBlocked=codex_transport.CodexServiceBlocked,
        service_failure_reason=codex_transport.service_failure_reason)
    monkeypatch.setattr(control, 'check', lambda *args: None)
    saved = []
    with pytest.raises(control.StopRequested, match='service_unavailable'):
        with pack_transport.service_pause_transport(adapter, tmp_path):
            saved.extend(runner.completed_map(lambda item: item, ['last'], 1))
    assert saved == ['last']


def test_service_pause_flag_reaches_authenticated_worker(tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler.runtime, 'verify', lambda path: tmp_path)
    monkeypatch.setattr(pack_transport, 'snapshot_generation', lambda *args: 'fewshot')
    transport = tmp_path / 'src/iteration/pack_transport.py'
    transport.parent.mkdir(parents=True)
    transport.write_text('archive')
    calls = []
    monkeypatch.setattr(pack_transport.subprocess, 'call', lambda command, **kwargs: calls.append(command) or 75)
    assert pack_transport.launch(tmp_path, instance='test', job='existing', workers=1, seconds=180,
        kind='experiment', stop_on_service_failure=True) == 75
    assert '--stop-on-service-failure' in calls[0]


def test_pack_recovery_uses_pack_completion_and_omits_experiment_history(recovery, monkeypatch):
    directory = versions.PRIVATE / 'judge_eval' / 'pack-existing'
    directory.mkdir(parents=True)
    calls = []
    def launch(path, **options):
        calls.append((path, options, recovery.now[0]))
        if len(calls) == 1:
            scheduler.write_json(path / 'state.json', dict(status='needs_attention', reason='service_unavailable'))
            return 75
        scheduler.write_json(path / 'pack.json', {'rows': ['preserved', 'remaining']})
        return 0
    monkeypatch.setattr(pack_transport, 'launch', launch)
    assert scheduler.wait_for_service(directory.name, kind='pack', workers=1, seconds=180, retry_seconds=10) == 0
    assert [t for _, _, t in calls] == [1000, 1010]
    assert all(path == directory and opts['kind'] == 'pack' and not opts['cooperative_history']
               and opts['stop_on_service_failure'] for path, opts, _ in calls)
    assert scheduler.wait_for_service(directory.name, kind='pack', workers=1, seconds=180, retry_seconds=10) == 0
    assert len(calls) == 2


def test_preflight_recovery_returns_after_probe_then_full_run_keeps_retry_budget(recovery, monkeypatch):
    monkeypatch.setattr(scheduler, '_active', recovery.active_job)
    monkeypatch.setattr(scheduler.task_state, 'active',
        lambda value: value.get('status') == 'running' and bool(value.get('process_start')))
    calls = []
    def launch(directory, **options):
        recovery.now[0] += jobs.START_GRACE_SECONDS + 1
        calls.append(options)
        if len(calls) == 1:
            state, code = dict(status='needs_attention', reason='service_unavailable'), 75
        elif options.get('preflight_cases'):
            state, code = dict(status='needs_attention', reason='time_slice_complete'), 75
        else:
            state, code = dict(status='finished'), 0
        scheduler.write_json(directory / 'state.json', state)
        return code
    monkeypatch.setattr(pack_transport, 'launch', launch)
    assert run(recovery, preflight_cases=4, time_slice_seconds=3600) == 0
    assert len(calls) == 2 and all(c['preflight_cases'] == 4 and not c['cooperative_history'] for c in calls)
    assert recovery.metadata()['service_recovery']['retries_used'] == 1
    assert not recovery.active_job(recovery.job, recovery.metadata())
    assert run(recovery) == 0
    assert len(calls) == 3 and calls[-1]['cooperative_history']
    assert recovery.metadata()['service_recovery']['retries_used'] == 1


@pytest.mark.parametrize('workers', [1, 4])
def test_pack_service_pause_saves_other_admitted_rows_and_does_not_save_failed_generation(tmp_path, monkeypatch, workers):
    from src.iteration import branch_packs
    from src.llm import LLMError
    barrier = Barrier(workers)
    monkeypatch.setattr(control, 'check', lambda *a: None)
    original = branch_packs.completed_map
    saved = []
    admitted = []
    def generate(index):
        admitted.append(index)
        if index < workers:
            barrier.wait(timeout=5)
        if index == 0:
            raise LLMError('temporary provider failure', retryable=True)
        return {'case_id': index}
    with pytest.raises(control.StopRequested, match='service_unavailable'):
        with pack_transport.service_pause_transport(None, tmp_path, kind='pack'):
            saved.extend(branch_packs.completed_map(generate, range(100), workers))
    assert {row['case_id'] for row in saved} == set(admitted) - {0}
    assert branch_packs.completed_map is original


def test_pack_validation_or_permanent_failure_is_not_retried(tmp_path):
    from src.iteration import branch_packs
    from src.llm import LLMError
    def invalid(_):
        raise LLMError('permanent error', retryable=False)
    with pytest.raises(LLMError, match='permanent error'):
        with pack_transport.service_pause_transport(None, tmp_path, kind='pack'):
            list(branch_packs.completed_map(invalid, ['case'], 1))
