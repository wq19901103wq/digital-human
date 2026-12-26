"""Scheduling for frozen case workers. Resolve business imports inside the active archive."""
from contextlib import ExitStack, contextmanager
import fcntl
from functools import wraps
from itertools import islice
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
import time


DEVELOPMENT_CHECKPOINT = 200


def development_screen(spec):
    return (spec.get('kind') == 'gen_ab' and spec.get('dataset') == 'development'
            and spec.get('branch_round') and spec.get('branch_stage') == 'development'
            and not spec.get('smoke') and spec.get('protocol', {}).get('flip_extra_rounds') == 0
            and len(spec.get('record_contract', {}).get('case_ids', ())) > DEVELOPMENT_CHECKPOINT)


def stop_nonpositive_development(directory, spec, successful):
    """Check once, after the last admitted pair has been journaled."""
    from src.infrastructure.storage import read_json
    from src.iteration import branches, control, runner, versions
    if len(successful) != DEVELOPMENT_CHECKPOINT:
        return
    net = runner._metrics(successful, attempted=len(successful), failures=0)['net_win_confirmed']
    print(f'Development checkpoint: {len(successful)} pairs, net={net:+d}', flush=True)
    if net > 0:
        return

    @versions.transaction
    def pause_current():
        record = branches.round_of(spec['branch_round'])
        name = record['name']
        state = read_json(branches._root(name) / 'state.json')
        if (state['rounds'][-1:] == [record['id']] and state['revision'] == record['revision']
                and record['phase'] == 'development' and directory.name == branches._trial_id(record, 'development')):
            branches.set_paused(name, True)

    pause_current()
    raise control.StopRequested('development_nonpositive_at_200')


@contextmanager
def development_budget(directory):
    """Bound the pool inside the archive's time slice, without changing the frozen evaluation."""
    from src.infrastructure.storage import read_json
    spec = read_json(directory / 'spec.json', default={})
    if not development_screen(spec):
        yield
        return
    from src.iteration import runner
    original = runner.completed_map

    def completed(function, items, workers=1):
        records, _ = runner._final_records(directory / 'cases.jsonl')
        ok = [row for row in records.values() if row['status'] == 'ok']
        pending = iter(items)
        if os.environ.get('DH_RETAIN_REFUSALS') == '1':
            from src.config import valid_name
            refused = set()
            for cid, row in records.items():
                if row['status'] != 'failed' or not row.get('trace_ref'):
                    continue
                trace = read_json(directory / 'traces' / (valid_name(row['trace_ref']) + '.json'))
                if any((op.get('error') or {}).get('type') == 'LLMRefusal' for op in trace['operations']):
                    refused.add(cid)
            print(f'Development resume: retained {len(refused)} refusals as failures', flush=True)
            pending = (item for item in items if str(item[1]['case_id']) not in refused)
        while len(ok) < DEVELOPMENT_CHECKPOINT:
            # Do not even submit case 201 until every in-flight pair is saved.
            batch = islice(pending, DEVELOPMENT_CHECKPOINT - len(ok))
            received = False
            for row in original(function, batch, workers):
                yield row
                received = True
                if row['status'] == 'ok':
                    ok.append(row)
            if not received:
                return
        stop_nonpositive_development(directory, spec, ok)
        yield from original(function, pending, workers)

    runner.completed_map = completed
    try:
        yield
    finally:
        runner.completed_map = original


@contextmanager
def history_queue_waiter():
    """A kernel-owned shared lock witnesses waiting, without stale PID files."""
    from src.iteration import versions
    path = versions.PRIVATE.parent / '.history_memory.waiters.lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as stream:
        fcntl.flock(stream, fcntl.LOCK_SH)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


@contextmanager
def history_admission_turn(output):
    """Only the oldest live waiter may compete for a history slot."""
    from src.iteration import control, versions
    from src.iteration.storage import file_lock

    queue = versions.PRIVATE.parent / '.history_memory.queue'
    with ExitStack() as lifetime:
        # Register atomically. Later arrivals cannot appear in this snapshot.
        with file_lock(queue / 'register.lock'):
            ahead = list(queue.glob('*.ticket'))
            ticket = lifetime.enter_context(NamedTemporaryFile(dir=queue, suffix='.ticket', delete=False))
            lifetime.callback(Path(ticket.name).unlink, missing_ok=True)
            fcntl.flock(ticket, fcntl.LOCK_EX)
        for path in ahead:
            try:
                predecessor = path.open('r+b')
            except FileNotFoundError:
                continue
            with predecessor:
                while True:
                    control.check(output)
                    try:
                        fcntl.flock(predecessor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        time.sleep(.1)
                    else:
                        # An unlinked ticket is normal. A crash can leave its name.
                        path.unlink(missing_ok=True)
                        break
        yield


def history_queue_contended():
    """Probe only the queue witness, never material directories or provenance."""
    from src.iteration import versions
    path = versions.PRIVATE.parent / '.history_memory.waiters.lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(stream, fcntl.LOCK_UN)
    return False


def time_slice_value(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError('time slice must be finite and positive')
    return value


def preflight_case_order(items, count):
    if type(count) is not int or count < 4:
        raise ValueError('preflight cases must be an integer of at least four')
    groups = {}
    for item in items:
        groups.setdefault(item[1]['chat_type'], []).append(item)
    selected = []
    for chat_type, share in (('group', .75), ('private', .25)):
        pool = groups.get(chat_type, [])
        quota = min(len(pool), int(count * share))
        longest = sorted(pool, key=lambda item: len(item[1]['context']), reverse=True)[:min(2, quota)]
        selected.extend(longest)
        selected_ids = {item[0] for item in selected}
        remaining = [item for item in pool if item[0] not in selected_ids]
        needed = quota - len(longest)
        selected.extend(remaining[index * len(remaining) // needed] for index in range(needed))
    selected_ids = {item[0] for item in selected}
    remaining = [item for item in items if item[0] not in selected_ids]
    return selected + remaining


@contextmanager
def case_time_slice(seconds, *, profile=None, unattempted_results=None, preflight_cases=None,
                    retry_failed_results=None, retained_failed_results=None, yield_when=None):
    """Start the work budget after lazy preparation, then drain all results."""
    if preflight_cases is not None and (seconds is None or type(preflight_cases) is not int or preflight_cases < 4):
        raise ValueError('preflight cases require a time slice and an integer of at least four')
    if retry_failed_results is not None and (seconds is None or preflight_cases is not None
                                             or unattempted_results is not None
                                             or retained_failed_results is not None):
        raise ValueError('failed-only retries require an exclusive experiment time slice')
    if retained_failed_results is not None and (seconds is None or preflight_cases is not None
                                                or unattempted_results is not None):
        raise ValueError('retaining failed records requires an exclusive experiment time slice')
    if seconds is None:
        yield
        return
    from src.iteration import control, progress, runner
    seconds = time_slice_value(seconds)
    original = runner.completed_map
    attempted = set(runner._final_records(Path(unattempted_results))[0]) if unattempted_results is not None else None
    failed = None
    if retry_failed_results is not None:
        records, _ = runner._final_records(Path(retry_failed_results))
        failed = {case_id for case_id, record in records.items() if record.get('status') == 'failed'}
    retained = set()
    if retained_failed_results is not None:
        records, _ = runner._final_records(Path(retained_failed_results))
        retained = {case_id for case_id, record in records.items() if record.get('status') == 'failed'}

    def completed(function, items, workers=1):
        selection_drained = False
        if retained:
            items = [item for item in items if str(item[1]['case_id']) not in retained]
        if failed is not None:
            pending = list(items)
            items = [item for item in pending if str(item[1]['case_id']) in failed]
            selection_drained = len(items) < len(pending)
        if attempted is not None:
            items = sorted(items, key=lambda item: str(item[1]['case_id']) in attempted)
        if preflight_cases is not None:
            items = preflight_case_order(list(items), preflight_cases)
        started = time.monotonic()
        deadline = started + seconds
        drained = False
        ready = False
        warmup = 0.0
        saved = failures = 0
        lock = Lock()

        def stage_wrapper(original_stage):
            @wraps(original_stage)
            def stage(instance, phase, **fields):
                nonlocal deadline, ready, warmup
                if phase in {'generating', 'judging'}:
                    with lock:
                        if not ready:
                            warmup = time.monotonic() - started
                            deadline = started + warmup + seconds
                            ready = True
                            print(f'Time slice ready: lazy preparation={warmup:.3f}s; '
                                  f'credited={warmup:.3f}s; '
                                  f'work budget={seconds:g}s', flush=True)
                return original_stage(instance, phase, **fields)
            return stage

        def bounded():
            nonlocal drained
            submitted = 0
            for item in items:
                with lock:
                    drained = bool(submitted and ((time.monotonic() >= deadline and
                        (yield_when is None or yield_when())) or
                        (preflight_cases is not None and submitted >= preflight_cases)))
                if drained:
                    return
                submitted += 1
                yield item

        stages = {kind: kind.stage for kind in (progress.RunProgress, progress.ParallelCaseProgress)}
        try:
            for kind, original_stage in stages.items():
                kind.stage = stage_wrapper(original_stage)
            for result in original(function, bounded(), workers):
                yield result
                if isinstance(result, dict):
                    saved += result.get('status') == 'ok'
                    failures += result.get('status') == 'failed'
        finally:
            for kind, original_stage in stages.items():
                kind.stage = original_stage
            drained = drained or selection_drained
            elapsed = time.monotonic() - started
            if profile is not None:
                profile.record_slice(elapsed_seconds=elapsed, lazy_preparation_seconds=warmup,
                    budget_seconds=seconds, success=saved, failed=failures, workers=workers,
                    drain_requested=drained, preflight_cases=preflight_cases)
            print(f'Time slice ended: elapsed={elapsed:.3f}s; lazy preparation={warmup:.3f}s; '
                  f'persisted success={saved}; failed={failures}', flush=True)
        if drained:
            raise control.StopRequested('time_slice_complete')

    runner.completed_map = completed
    try:
        yield
    finally:
        runner.completed_map = original
