"""Contention-driven handoff, with real locks and no model requests."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
import json
import multiprocessing
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from src.infrastructure.storage import read_json, write_json
from src.iteration import control, pack_transport, runner, versions


@pytest.fixture
def queue_root(tmp_path, monkeypatch):
    monkeypatch.setattr(versions, 'PRIVATE', tmp_path / 'instances/demo')
    monkeypatch.setenv('DH_HISTORY_MEMORY_LANES', '1')
    return versions.PRIVATE


def _waiter_process(ready):
    with pack_transport.history_queue_waiter(), pack_transport._scheduling.history_admission_turn(versions.PRIVATE):
        ready.set()
        Event().wait(30)


def test_waiter_witness_counts_all_processes_and_clears_after_crash(queue_root):
    context = multiprocessing.get_context('fork')
    ready = context.Event()
    process = context.Process(target=_waiter_process, args=(ready,))
    process.start()
    try:
        assert ready.wait(5)
        with pack_transport.history_queue_waiter():
            assert pack_transport.history_queue_contended()
        assert pack_transport.history_queue_contended()
    finally:
        process.terminate()
        process.join(5)
    assert not process.is_alive()
    assert not pack_transport.history_queue_contended()


def test_later_worker_cannot_take_a_free_slot_before_the_older_waiter(queue_root, monkeypatch):
    first, second = queue_root / 'first', queue_root / 'second'
    waiting, release, checked, overtook = Event(), Event(), Event(), Event()
    original = control.check
    order = []

    def check(directory=None):
        if directory == first:
            waiting.set()
            assert release.wait(5)
        elif directory == second:
            checked.set()
        original(directory)

    def run(directory):
        with pack_transport.history_memory_lane(directory):
            order.append(directory)
            if directory == second:
                overtook.set()

    monkeypatch.setattr(control, 'check', check)
    with ThreadPoolExecutor(max_workers=2) as pool:
        older = pool.submit(run, first)
        try:
            assert waiting.wait(5)
            later = pool.submit(run, second)
            assert checked.wait(5)
            assert not overtook.wait(.2)
        finally:
            release.set()
        older.result(timeout=5)
        later.result(timeout=5)
    assert order == [first, second]
    assert not pack_transport.history_queue_contended()


def test_cancel_behind_waiter_and_recover_after_its_process_exits(queue_root):
    context = multiprocessing.get_context('fork')
    ready = context.Event()
    process = context.Process(target=_waiter_process, args=(ready,))
    process.start()
    try:
        assert ready.wait(5)
        cancelled = queue_root / 'cancelled'
        cancelled.mkdir(parents=True)
        control.cancel(cancelled)
        with pytest.raises(control.StopRequested, match='cancelled'):
            with pack_transport.history_memory_lane(cancelled):
                pytest.fail('cancelled worker took a slot')
        assert read_json(cancelled / 'memory_lane.json')['phase'] == 'idle'
    finally:
        process.terminate()
        process.join(5)
    assert not process.is_alive()
    with pack_transport.history_memory_lane(queue_root / 'resumed'):
        assert not pack_transport.history_queue_contended()
    assert not list((queue_root.parent / '.history_memory.queue').glob('*.ticket'))


@pytest.mark.parametrize('contended', [False, True])
def test_cooperative_slice_continues_alone_or_hands_off_after_saving(
        queue_root, monkeypatch, contended):
    clock = [0.0]
    monkeypatch.setattr(pack_transport.time, 'monotonic', lambda: clock[0])
    registered, second_entered = Event(), Event()
    original_waiter = pack_transport.history_queue_waiter

    @contextmanager
    def waiter():
        with original_waiter():
            registered.set()
            yield

    monkeypatch.setattr(pack_transport, 'history_queue_waiter', waiter)
    def second():
        with pack_transport.history_memory_lane(queue_root / 'second'):
            second_entered.set()
            assert not pack_transport.history_queue_contended()

    saved = []
    def work(number):
        clock[0] += 2
        return number

    with ThreadPoolExecutor(max_workers=1) as pool:
        with pack_transport.history_memory_lane(queue_root / 'first'):
            assert not pack_transport.history_queue_contended()
            registered.clear()
            if contended:
                future = pool.submit(second)
                assert registered.wait(5)
                assert not second_entered.is_set()
            expected = pytest.raises(control.StopRequested, match='time_slice_complete') if contended else nullcontext()
            with expected, pack_transport.case_time_slice(1, yield_when=pack_transport.history_queue_contended):
                saved.extend(runner.completed_map(work, range(4), 1))
            assert saved == ([0] if contended else [0, 1, 2, 3])
        if contended:
            future.result(timeout=5)
    assert not pack_transport.history_queue_contended()


@pytest.mark.parametrize('code,reason', [(0, 'finished'), (1, 'error'), (75, 'cancelled')])
def test_queued_launch_resumes_many_handoffs_but_returns_real_exit(tmp_path, monkeypatch, code, reason):
    calls = []
    checkpoint = tmp_path / 'cases.jsonl'
    checkpoint.write_bytes(b'existing successful record\n')
    def launch(directory, **options):
        calls.append(options)
        assert checkpoint.read_bytes() == b'existing successful record\n'
        write_json(directory / 'state.json', dict(
            reason='time_slice_complete' if len(calls) < 6 else reason))
        return 75 if len(calls) < 6 else code
    monkeypatch.setattr(pack_transport, 'launch', launch)
    assert pack_transport.launch_queued_experiment(tmp_path, instance='demo', job='job', workers=2, seconds=360) == code
    assert len(calls) == 6
    assert all(row['cooperative_history'] and row['kind'] == 'experiment' for row in calls)


def test_queued_launch_skips_finished_and_respects_cancel(tmp_path, monkeypatch):
    monkeypatch.setattr(pack_transport, 'launch', lambda *a, **kw: pytest.fail('must not launch'))
    write_json(tmp_path / 'state.json', {'status': 'finished'})
    assert pack_transport.launch_queued_experiment(tmp_path) == 0
    control.cancel(tmp_path)
    with pytest.raises(control.StopRequested):
        pack_transport.launch_queued_experiment(tmp_path)


def test_archived_driver_gets_queue_policy_without_changing_snapshot(queue_root, tmp_path, monkeypatch):
    directory, snapshot = queue_root / 'experiment', tmp_path / 'snapshot'
    driver_path = snapshot / 'src/iteration/pack_transport.py'
    driver_path.parent.mkdir(parents=True)
    frozen = b'# archived driver\n'
    driver_path.write_bytes(frozen)
    write_json(directory / 'spec.json', {'kind': 'gen_ab'})
    original_lane, original_slice = lambda *a, **kw: nullcontext(), lambda *a, **kw: nullcontext()
    driver = SimpleNamespace(__file__=str(driver_path), history_memory_lane=original_lane,
                             case_time_slice=original_slice)
    args = SimpleNamespace(kind='experiment', time_slice_seconds=1, cooperative_history=True)
    clock = [0.0]
    monkeypatch.setattr(pack_transport.time, 'monotonic', lambda: clock[0])
    def work(number):
        clock[0] += 2
        return number
    with pack_transport.history_queue_transport(args, snapshot, directory, driver):
        assert driver.history_memory_lane is pack_transport.history_memory_lane
        with pack_transport.history_queue_waiter(), pytest.raises(control.StopRequested, match='time_slice_complete'):
            with driver.case_time_slice(1):
                assert list(runner.completed_map(work, range(4), 1)) == [0]
    assert driver.history_memory_lane is original_lane and driver.case_time_slice is original_slice
    assert driver_path.read_bytes() == frozen
    receipt = read_json(next((directory / 'queue_transports').glob('*.json')))
    assert receipt['policy'] == 'fifo_history_handoff_v2'
    assert receipt['cooperative'] and receipt['runtime_ref'] == snapshot.name


@pytest.mark.parametrize('stopped', [False, True])
def test_saved_training_archive_skips_recall_lane_but_preserves_cancellation(queue_root, tmp_path, stopped):
    from src.infrastructure.storage import file_lock
    directory, snapshot = queue_root / 'training', tmp_path / 'snapshot'
    driver_path = snapshot / 'src/iteration/pack_transport.py'
    driver_path.parent.mkdir(parents=True)
    frozen = b'# archived driver with unconditional training lane\n'
    driver_path.write_bytes(frozen)
    write_json(directory / 'proposal.json', {'kind': 'wiki_search_gbdt_v1'})
    original = lambda *args: True
    driver = SimpleNamespace(__file__=str(driver_path), needs_history_memory=original)
    args = SimpleNamespace(kind='training')
    if stopped:
        control.cancel(directory)
    expected = pytest.raises(control.StopRequested, match='cancelled') if stopped else nullcontext()
    with file_lock(queue_root.parent / '.history_memory.lock'), expected:
        with pack_transport.history_queue_transport(args, snapshot, directory, driver):
            required = driver.needs_history_memory(directory, 'training')
            assert not required
            with pack_transport.history_memory_lane(directory, required=required):
                assert not stopped
                assert not (directory / 'memory_lane.json').exists()
    assert driver.needs_history_memory is original
    assert driver_path.read_bytes() == frozen
    receipt = read_json(next((directory / 'queue_transports').glob('*.json')))
    assert receipt['policy'] == 'saved_training_history_admission_v1'
    assert not receipt['history_memory_required']
