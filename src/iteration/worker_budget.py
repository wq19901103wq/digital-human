"""Worker-local allowances for real requests, independent of shared quotas."""
from __future__ import annotations

from contextlib import contextmanager
import math
from threading import Lock, local
import time
import uuid


@contextmanager
def limited(directory, *, max_requests=None, seconds=None):
    from src import llm
    from src.infrastructure.storage import write_json
    from src.iteration import control

    if max_requests is not None and (type(max_requests) is not int or max_requests < 0):
        raise ValueError('worker request allowance must be a non-negative integer')
    if seconds is not None and (not isinstance(seconds, (int, float)) or isinstance(seconds, bool)
                                or not math.isfinite(seconds) or seconds <= 0):
        raise ValueError('worker wall-clock allowance must be positive and finite')
    if max_requests is None and seconds is None:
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

    try:
        write_json(path, report)
        control.request = llm.request = request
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
