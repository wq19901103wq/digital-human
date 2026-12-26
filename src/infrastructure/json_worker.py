"""Serialized JSON lines for persistent, local inference processes on POSIX."""
import json
import os
from selectors import DefaultSelector, EVENT_READ, EVENT_WRITE
import subprocess
from threading import Lock
import time
import weakref

from .config import ConfigError


def _stop(process):
    try:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=2)
    finally:
        process.stdin.close()
        process.stdout.close()


def _ready(selector, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0 or not selector.select(remaining):
        raise TimeoutError('Local inference worker timed out')


class JsonWorker:
    """One request at a time. Bound both the write and each complete response."""

    def __init__(self, timeout=300):
        self.timeout = timeout
        self._lock = Lock()
        self._process = None

    def _close(self):
        if self._process is not None:
            self._process = None
            self._cleanup()

    def close(self):
        with self._lock:
            self._close()

    def request(self, command, value, count=1, *, timeout=None):
        timeout = self.timeout if timeout is None else timeout
        data = memoryview((json.dumps(value, allow_nan=False) + '\n').encode())
        with self._lock, DefaultSelector() as selector:
            proc = self._process
            if proc is None or proc.poll() is not None or proc.args != command:
                self._close()
                env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                           HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false')
                proc = self._process = subprocess.Popen(command, stdin=subprocess.PIPE,
                                                       stdout=subprocess.PIPE, bufsize=0, env=env)
                self._cleanup = weakref.finalize(self, _stop, proc)
            try:
                os.set_blocking(proc.stdin.fileno(), False)
                selector.register(proc.stdin, EVENT_WRITE)
                deadline = time.monotonic() + timeout
                while data:
                    _ready(selector, deadline)
                    try:
                        data = data[os.write(proc.stdin.fileno(), data[:65536]):]
                    except BlockingIOError:
                        continue
                selector.unregister(proc.stdin)
                selector.register(proc.stdout, EVENT_READ)
                buffer = bytearray()
                for _ in range(count):
                    deadline = time.monotonic() + timeout
                    while b'\n' not in buffer:
                        _ready(selector, deadline)
                        chunk = os.read(proc.stdout.fileno(), 65536)
                        if not chunk:
                            raise ConfigError('Local inference worker closed before a complete response')
                        buffer.extend(chunk)
                    line, _, buffer = buffer.partition(b'\n')
                    yield json.loads(line)
                if buffer:
                    raise ConfigError('Unexpected trailing worker output')
            except BaseException:
                self._close()
                raise
