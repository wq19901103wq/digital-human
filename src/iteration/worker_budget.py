"""Worker-local allowances for real requests, independent of shared quotas."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import math
from threading import Lock, local
import time
import uuid


@contextmanager
def limited(directory, *, max_requests=None, seconds=None, min_interval=None, llm_min_interval=None):
    from src import llm
    from src.infrastructure.storage import write_json
    from src.iteration import control

    if max_requests is not None and (type(max_requests) is not int or max_requests < 0):
        raise ValueError('worker request allowance must be a non-negative integer')
    if seconds is not None and (not isinstance(seconds, (int, float)) or isinstance(seconds, bool)
                                or not math.isfinite(seconds) or seconds <= 0):
        raise ValueError('worker wall-clock allowance must be positive and finite')
    for interval in (min_interval, llm_min_interval):
        if interval is not None and (not isinstance(interval, (int, float)) or isinstance(interval, bool)
                                     or not math.isfinite(interval) or interval <= 0):
            raise ValueError('minimum request interval must be positive and finite')
    if max_requests is None and seconds is None and min_interval is None and llm_min_interval is None:
        yield
        return
    original_request, original_check = control.request, control.check
    original_llm_request = llm.request
    started = time.monotonic()
    deadline = started + seconds if seconds is not None else None
    lock, worker = Lock(), local()
    report = dict(schema=1, mode='worker_request_allowance_v1', max_requests=max_requests,
                  wall_clock_seconds=seconds, admitted_requests=0, started_at=time.time(),
                  status='running')
    path = directory / 'worker_budgets' / (uuid.uuid4().hex + '.json')

    def check_time():
        if deadline is not None and time.monotonic() >= deadline:
            raise control.StopRequested('worker_wall_clock_exhausted')

    def check(*args, **kwargs):
        original_check(*args, **kwargs)
        if not getattr(worker, 'request_active', False):
            check_time()

    @contextmanager
    def request():
        with lock:
            check_time()
            if max_requests is not None and report['admitted_requests'] >= max_requests:
                raise control.StopRequested('worker_request_budget_exhausted')
            report['admitted_requests'] += 1
        worker.request_active = True
        try:
            with original_request():
                yield
        finally:
            worker.request_active = False

    def paced(interval):
        if interval is None:
            return request
        pace_lock = Lock()
        last_start = -math.inf
        cooldown_until = started
        successes = 0

        def defer(seconds, *, slow_down=False):
            nonlocal cooldown_until, interval, successes
            with lock:
                successes = 0
                cooldown_until = max(cooldown_until, time.monotonic() + seconds)
                report['judge_429_cooldown_seconds'] = seconds
                if slow_down:
                    interval = max(interval, min(60, interval * 2))
                    report.setdefault('judge_backoffs', []).append(dict(
                        at=time.time(), cooldown_seconds=seconds, interval_seconds=interval))
                    write_json(path, report)
                    print(f'Judge HTTP 429: pause {seconds}s, then space requests by {interval:g}s', flush=True)

        def completed(issued, ok):
            nonlocal successes, interval
            with lock:
                if issued < cooldown_until:
                    return
                successes = successes + 1 if ok else 0
                if successes == 10:
                    successes = 0
                    if interval > 6:
                        interval = max(6, interval * 0.8)
                        report.setdefault('judge_speedups', []).append(dict(
                            at=time.time(), interval_seconds=interval))
                        write_json(path, report)
                        print(f'Judge 10 successes: space requests by {interval:g}s', flush=True)

        @contextmanager
        def paced_request():
            nonlocal last_start
            # Serialize admission only. Network calls and local scoring may overlap.
            with ExitStack() as active:
                with pace_lock:
                    while True:
                        check()
                        with lock:
                            remaining = max(last_start + interval, cooldown_until) - time.monotonic()
                        if remaining <= 0:
                            break
                        time.sleep(min(remaining, 0.5))
                    active.enter_context(request())
                    issued = last_start = time.monotonic()
                ok = False
                try:
                    yield
                    ok = True
                finally:
                    if paced_request.adaptive_429:
                        completed(issued, ok)

        paced_request.defer = defer
        paced_request.adaptive_429 = False
        return paced_request

    if min_interval is not None:
        report['min_interval_seconds'] = min_interval
    if llm_min_interval is not None:
        report['llm_min_interval_seconds'] = llm_min_interval
    try:
        write_json(path, report)
        control.request = paced(min_interval)
        llm.request = control.request if llm_min_interval is None else paced(llm_min_interval)
        control.check = check
        yield
        report['status'] = 'completed'
    except BaseException as error:
        report['status'] = getattr(error, 'reason', 'interrupted')
        raise
    finally:
        control.request, control.check = original_request, original_check
        llm.request = original_llm_request
        report.update(ended_at=time.time(), elapsed_seconds=time.monotonic() - started)
        write_json(path, report)
        print(f'Worker request allowance: {path}; admitted={report["admitted_requests"]}', flush=True)
