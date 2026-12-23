from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
from threading import Barrier

import pytest

from src import llm
from src.infrastructure import cache
from src.iteration import control, worker_budget


@pytest.fixture
def requests(monkeypatch):
    calls = []

    @contextmanager
    def request():
        control.check()
        calls.append(True)
        yield
        control.check()

    monkeypatch.setattr(control, 'check', lambda: None)
    monkeypatch.setattr(control, 'request', request)
    monkeypatch.setattr(llm, 'request', request)
    return calls


def saved_budget(directory):
    return json.loads(next((directory / 'worker_budgets').glob('*.json')).read_text())


@pytest.mark.parametrize('interval,adaptive,expected', [(10, False, 10), (10, True, 20),
                                                        (40, True, 60), (90, True, 90)])
def test_cooldown_defers_already_waiting_judge_without_delaying_llm(
        tmp_path, requests, monkeypatch, interval, adaptive, expected):
    clock = [0.0]
    monkeypatch.setattr(worker_budget.time, 'monotonic', lambda: clock[0])

    def sleep(seconds):
        if clock[0] == 0:
            control.request.defer(60, slow_down=adaptive)
            with llm.request():
                assert clock[0] == 0
        clock[0] += seconds

    monkeypatch.setattr(worker_budget.time, 'sleep', sleep)
    with worker_budget.limited(tmp_path, min_interval=interval, llm_min_interval=3):
        with control.request():
            pass
        with control.request():
            assert clock[0] == max(60, interval)
        with control.request():
            assert clock[0] == max(60, interval) + expected
    report = saved_budget(tmp_path)
    assert report['judge_429_cooldown_seconds'] == 60
    if adaptive:
        assert report['judge_backoffs'][0]['interval_seconds'] == expected
    else:
        assert 'judge_backoffs' not in report


def test_judge_speedup_resets_on_errors_and_ignores_pre_cooldown_results(tmp_path, requests, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(worker_budget.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(worker_budget.time, 'sleep', lambda s: clock.__setitem__(0, clock[0] + s))

    def succeed(n):
        for _ in range(n):
            with control.request():
                pass

    with worker_budget.limited(tmp_path, min_interval=20.5, llm_min_interval=3):
        control.request.adaptive_429 = True
        succeed(9)
        with pytest.raises(RuntimeError):
            with control.request():
                raise RuntimeError('transport failed')
        succeed(9)
        with llm.request():
            pass
        assert 'judge_speedups' not in saved_budget(tmp_path)
        with control.request():
            control.request.defer(60, slow_down=True)
            clock[0] += 61
        succeed(9)
        assert 'judge_speedups' not in saved_budget(tmp_path)
        succeed(1)
        assert saved_budget(tmp_path)['judge_speedups'][0]['interval_seconds'] == pytest.approx(32.8)
        succeed(90)
        before = clock[0]
        succeed(1)
        assert clock[0] - before == pytest.approx(6)
        control.request.defer(60, slow_down=True)
        assert saved_budget(tmp_path)['judge_backoffs'][-1]['interval_seconds'] == 12


def test_parallel_attempts_and_retries_share_allowance_without_holding_model_lock(tmp_path, requests):
    simultaneous = Barrier(4, timeout=5)

    def attempt(index):
        try:
            with control.request():
                if index < 4:
                    simultaneous.wait()
                return True
        except control.StopRequested as error:
            assert error.reason == 'worker_request_budget_exhausted'
            return False

    with worker_budget.limited(tmp_path, max_requests=16):
        with ThreadPoolExecutor(max_workers=4) as pool:
            assert sum(pool.map(attempt, range(40))) == 16
    assert len(requests) == 16
    assert saved_budget(tmp_path)['admitted_requests'] == 16


def test_failed_attempts_are_not_refunded_and_alias_is_restored(tmp_path, requests):
    original_request, original_alias, original_check = control.request, llm.request, control.check
    with pytest.raises(control.StopRequested, match='worker_request_budget_exhausted'):
        with worker_budget.limited(tmp_path, max_requests=1):
            with pytest.raises(RuntimeError, match='format failure'):
                with llm.request():
                    raise RuntimeError('format failure')
            with control.request():
                pytest.fail('a retry must consume another allowance')
    assert (control.request, llm.request, control.check) == (original_request, original_alias, original_check)
    assert saved_budget(tmp_path)['status'] == 'worker_request_budget_exhausted'


def test_preparation_uses_wall_clock_but_admitted_request_drains(tmp_path, requests, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(worker_budget.time, 'monotonic', lambda: clock[0])
    with worker_budget.limited(tmp_path, max_requests=2, seconds=60):
        clock[0] = 59
        with control.request():
            clock[0] = 61
            control.check()
        with pytest.raises(control.StopRequested, match='worker_wall_clock_exhausted'):
            control.check()
        with pytest.raises(control.StopRequested, match='worker_wall_clock_exhausted'):
            with control.request():
                pytest.fail('the deadline must prevent new admission')
    assert len(requests) == 1


def test_preparation_cannot_reset_deadline(tmp_path, requests, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(worker_budget.time, 'monotonic', lambda: clock[0])
    with pytest.raises(control.StopRequested, match='worker_wall_clock_exhausted'):
        with worker_budget.limited(tmp_path, seconds=60):
            clock[0] = 60
            control.check()
    assert not requests


def test_cache_hits_do_not_consume_allowance(tmp_path, requests):
    context = dict(case_id='case', trace_ref='trace', versions=dict(data_ref='d-0001', dataset='development'))
    with cache.scope(tmp_path, context, dict(branch='candidate', round=0), 0):
        cache.memo('llm_request', dict(prompt='fixed'), lambda: 'saved')
        with worker_budget.limited(tmp_path, max_requests=0):
            assert cache.memo('llm_request', dict(prompt='fixed'), lambda: pytest.fail('cache miss')) == 'saved'
    assert saved_budget(tmp_path)['admitted_requests'] == 0
    assert not requests


@pytest.mark.parametrize('options', [dict(max_requests=-1), dict(max_requests=True), dict(seconds=0),
                                    dict(seconds=float('inf')), dict(seconds=float('nan'))])
def test_invalid_allowances_fail_before_request(tmp_path, requests, options):
    with pytest.raises(ValueError):
        with worker_budget.limited(tmp_path, **options):
            pytest.fail('invalid allowance accepted')
    assert not requests


def test_default_is_a_noop(tmp_path, requests):
    original_request, original_check = control.request, control.check
    with worker_budget.limited(tmp_path):
        assert control.request is original_request
        assert control.check is original_check
    assert not (tmp_path / 'worker_budgets').exists()


def test_request_spacing_includes_retries_and_keeps_inflight_work_parallel(tmp_path, requests, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(worker_budget.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(worker_budget.time, 'sleep', lambda delay: clock.__setitem__(0, clock[0] + delay))
    together = Barrier(2, timeout=5)

    def call(fn):
        with fn():
            together.wait()

    with worker_budget.limited(tmp_path, min_interval=13):
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(call, [llm.request, control.request]))
        assert clock[0] == 13
        with pytest.raises(RuntimeError):
            with llm.request():
                raise RuntimeError('format')
        with control.request():
            assert clock[0] == 39
    assert len(requests) == 4
    assert saved_budget(tmp_path)['min_interval_seconds'] == 13


def test_deadline_during_admission_wait_does_not_send(tmp_path, requests, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(worker_budget.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(worker_budget.time, 'sleep', lambda delay: clock.__setitem__(0, clock[0] + delay))
    with worker_budget.limited(tmp_path, seconds=2, min_interval=13):
        with control.request():
            pass
        with pytest.raises(control.StopRequested, match='worker_wall_clock_exhausted'):
            with llm.request():
                pytest.fail('request after deadline')
    assert len(requests) == 1
    assert saved_budget(tmp_path)['admitted_requests'] == 1


@pytest.mark.parametrize('value', [0, -1, True, float('nan'), float('inf')])
def test_invalid_spacing_fails_before_admission(tmp_path, requests, value):
    with pytest.raises(ValueError):
        with worker_budget.limited(tmp_path, min_interval=value):
            pytest.fail('invalid spacing accepted')
    assert not requests


def test_independent_llm_spacing_keeps_one_total_budget(tmp_path, requests, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(worker_budget.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(worker_budget.time, 'sleep', lambda delay: clock.__setitem__(0, clock[0] + delay))
    original = (control.request, llm.request)
    with worker_budget.limited(tmp_path, max_requests=4, min_interval=10, llm_min_interval=2):
        with control.request():
            assert clock[0] == 0
        with pytest.raises(RuntimeError):
            with llm.request():
                assert clock[0] == 0
                raise RuntimeError('retry')
        with llm.request():
            assert clock[0] == 2
        with control.request():
            assert clock[0] == 10
        with pytest.raises(control.StopRequested, match='worker_request_budget_exhausted'):
            with llm.request():
                pytest.fail('both transports must charge the same budget')
    assert (control.request, llm.request) == original
    report = saved_budget(tmp_path)
    assert report['admitted_requests'] == len(requests) == 4
    assert report['llm_min_interval_seconds'] == 2 and report['min_interval_seconds'] == 10


@pytest.mark.parametrize('value', [0, -1, True, float('nan'), float('inf')])
def test_invalid_llm_interval_fails_before_admission(tmp_path, requests, value):
    with pytest.raises(ValueError):
        with worker_budget.limited(tmp_path, llm_min_interval=value):
            pytest.fail('invalid interval accepted')
    assert not requests
