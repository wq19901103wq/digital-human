"""Exercise real pipes without loading inference software or model weights."""
import sys

import pytest

from src.infrastructure.config import ConfigError
from src.infrastructure.json_worker import JsonWorker


@pytest.fixture
def worker():
    instance = JsonWorker(timeout=3)
    try:
        yield instance
    finally:
        instance.close()


def test_multi_line_reuse_and_command_switch(worker):
    echo = [sys.executable, '-u', '-c', 'import sys\nfor line in sys.stdin: print(line * 2, end="")']
    value = ['example' * 20000]
    assert list(worker.request(echo, value, 2)) == [value, value]
    proc = worker._process
    assert list(worker.request(echo, 1, 2)) == [1, 1]
    assert worker._process is proc
    assert list(worker.request(['cat'], [1])) == [[1]]
    assert proc.poll() is not None


@pytest.mark.parametrize('script,value', [
    ('input(); print("[", end=""); time.sleep(30)', 1),
    ('time.sleep(30)', 'x' * 2000000),
], ids=['partial-response', 'blocked-write'])
def test_timeout_reaps_worker_and_next_call_starts_clean(worker, script, value):
    worker.timeout = .5
    with pytest.raises(TimeoutError):
        list(worker.request([sys.executable, '-u', '-c', 'import time; ' + script], value))
    assert worker._process is None
    assert list(worker.request(['cat'], 2)) == [2]


def test_interrupted_stream_preserves_completed_results(worker):
    received = []
    with pytest.raises(ConfigError, match='closed'):
        received.extend(worker.request([sys.executable, '-c', 'input(); print(1)'], {}, 2))
    assert received == [1]
    assert worker._process is None
