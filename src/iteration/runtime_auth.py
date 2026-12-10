"""Standard-library authentication before importing executable snapshot code."""
from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import contextmanager
from importlib.machinery import SourceFileLoader
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
from threading import RLock
from time import perf_counter
from unittest.mock import patch


_HASH_CHUNK_SIZE = 1024 * 1024
_MESSAGE_WINDOW_ROWS = 64
_MESSAGE_WINDOW_CAPACITY = 4


def _stream_digest(stream):
    checksum = hashlib.sha256()
    while chunk := stream.read(_HASH_CHUNK_SIZE):
        checksum.update(chunk)
    return checksum.hexdigest()


def file_digest(path):
    with Path(path).open('rb') as stream:
        return _stream_digest(stream)


class _FileDigests:
    def __init__(self, error, progress):
        self.error = error
        self.progress = progress
        self.cache = {}
        self.lock = RLock()
        self.files_hashed = self.cache_hits = self.bytes_hashed = 0
        self.hash_seconds = 0.0

    def _signature(self, metadata):
        if not stat.S_ISREG(metadata.st_mode):
            raise self.error('证据哈希仅接受普通文件，不能使用符号链接')
        return (metadata.st_dev, metadata.st_ino, metadata.st_size,
                metadata.st_mtime_ns, metadata.st_ctime_ns)

    def _stamp(self, path):
        try:
            return self._signature(path.lstat())
        except OSError as exc:
            raise self.error('证据哈希文件缺失或无法读取') from exc

    def _unchanged(self, path, expected):
        if self._stamp(path) != expected:
            raise self.error('核验期间证据哈希文件发生变化')

    def digest(self, path):
        path = Path(path).absolute()
        with self.lock:
            before = self._stamp(path)
            cached = self.cache.get(path)
            if cached is not None:
                self._unchanged(path, cached[0])
                self.cache_hits += 1
                return cached[1]
            started = perf_counter()
            if self.progress is not None and before[2] >= 64 * 1024 * 1024:
                self.progress(path, before[2], 'start')
            with path.open('rb') as stream:
                if self._signature(os.fstat(stream.fileno())) != before:
                    raise self.error('打开期间证据哈希文件发生变化')
                value = _stream_digest(stream)
                if self._signature(os.fstat(stream.fileno())) != before:
                    raise self.error('读取期间证据哈希文件发生变化')
            self._unchanged(path, before)
            self.cache[path] = before, value
            self.files_hashed += 1
            self.bytes_hashed += before[2]
            self.hash_seconds += perf_counter() - started
            if self.progress is not None and before[2] >= 64 * 1024 * 1024:
                self.progress(path, before[2], 'complete')
            return value

    def check(self):
        with self.lock:
            for path, (saved, _) in self.cache.items():
                self._unchanged(path, saved)

    def summary(self):
        return dict(files_hashed=self.files_hashed, cache_hits=self.cache_hits,
            bytes_hashed=self.bytes_hashed, hash_seconds=round(self.hash_seconds, 3),
            scope='worker_process', unchanged_files_verified=True)


@contextmanager
def reusable_file_digests(config, *, progress=None):
    """Stream identical SHA256 checks once per unchanged file in an isolated audit."""
    digests = _FileDigests(config.ConfigError, progress)
    with patch.object(config, 'sha256_file', digests.digest):
        try:
            yield digests
        finally:
            digests.check()


@contextmanager
def bounded_index_builds(storage, *, progress=None):
    """Bound build page caches while keeping the archived builder and publication checks."""
    original = storage.database
    builds = []

    def database(source, binding, build):
        def bounded_build(connection):
            connection.execute('PRAGMA cache_size=-8192')
            started = perf_counter()
            item = dict(source=str(source), cache_kib=8192, completed=False)
            builds.append(item)
            if progress is not None:
                progress(Path(source), 'start', None)
            build(connection)
            item.update(completed=True, seconds=round(perf_counter() - started, 3))
            if progress is not None:
                progress(Path(source), 'complete', item['seconds'])

        return original(source, binding, bounded_build)

    with patch.object(storage, 'database', database):
        yield builds


class _MessageFields(Mapping):
    __slots__ = ('chat', 'position')

    def __init__(self, chat, position):
        self.chat, self.position = chat, position

    def __getitem__(self, field):
        if field not in self.chat.message._fields:
            raise KeyError(field)
        return getattr(self.chat[self.position], field)

    def __iter__(self):
        return iter(self.chat.message._fields)

    def __len__(self):
        return len(self.chat.message._fields)


class _DeferredMessage:
    __slots__ = ('fields',)

    def __init__(self, chat, position):
        self.fields = _MessageFields(chat, position)

    def _asdict(self):
        return self.fields

    def __getattr__(self, name):
        return getattr(self.fields.chat[self.fields.position], name)

    def __iter__(self):
        return iter(self.fields.chat[self.fields.position])

    def __getitem__(self, index):
        return self.fields.chat[self.fields.position][index]

    def __len__(self):
        return len(self.fields.chat.message._fields)

    def __eq__(self, other):
        return self.fields.chat[self.fields.position] == other


@contextmanager
def indexed_history_sources(sources, storage, *, progress=None):
    """Use the authenticated snapshot offset loader without altering source guards."""
    loaded = []
    windows = OrderedDict()
    window_lock = RLock()
    original_item = storage.Chat.__getitem__
    sources._load.cache_clear()

    def initialize(subject, directory):
        if progress is not None:
            progress(Path(directory), 'start')
        storage.load_sources(subject, directory, sources)
        loaded.append(subject)
        if progress is not None:
            progress(Path(directory), 'complete')

    def messages(chat):
        return (_DeferredMessage(chat, position) for position in range(len(chat)))

    def message_at(chat, index):
        if not isinstance(index, int):
            return original_item(chat, index)
        if index < 0:
            index += len(chat)
        if not 0 <= index < len(chat):
            raise IndexError(index)
        first = index // _MESSAGE_WINDOW_ROWS * _MESSAGE_WINDOW_ROWS
        key = (chat.reader, chat.name, first)
        with chat.reader.reading(), window_lock:
            if key not in windows:
                windows[key] = original_item(chat, slice(first, first + _MESSAGE_WINDOW_ROWS))
                if len(windows) > _MESSAGE_WINDOW_CAPACITY:
                    windows.popitem(last=False)
            windows.move_to_end(key)
            return windows[key][index - first]

    try:
        with patch.object(sources.HistorySources, '__init__', initialize), \
                patch.object(storage.Chat, '__iter__', messages), \
                patch.object(storage.Chat, '__getitem__', message_at):
            try:
                yield loaded
            finally:
                for subject in loaded:
                    subject.check()
    finally:
        windows.clear()
        sources._load.cache_clear()
        for subject in loaded:
            subject._disk_reader.close()


@contextmanager
def indexed_evidence_lines(evidence, storage, sources):
    """Keep frozen pool reconstruction intact using checksummed, bounded offset rows."""
    original = evidence.lines
    readers = {}

    def lines(path):
        path = Path(path)
        subject = next((source for source in sources if path == source.files[2]), None)
        if subject is None:
            return original(path)
        subject.check()
        reader = readers.get(path)
        if reader is None:
            def build(connection):
                connection.execute('CREATE TABLE rows(position INTEGER PRIMARY KEY, '
                    'offset INTEGER, size INTEGER, header TEXT)')
                with path.open('rb') as stream:
                    offset, position = 0, 0
                    for line in stream:
                        if line.strip():
                            row = json.loads(line)
                            connection.execute('INSERT INTO rows VALUES(?,?,?,?)',
                                (position, offset, len(line), storage.encoded({'id': row['id']})))
                            position += 1
                        offset += len(line)
                subject.check()

            connection = storage.database(path, dict(kind='evidence_pool_offsets_v1',
                sha256=subject.hashes[path.name]), build)
            try:
                reader = storage.BoundedReader(path, connection)
            except BaseException:
                connection.close()
                raise
            readers[path] = reader
        subject.check()
        return (storage.Row(reader, offset, size, json.loads(header))
                for offset, size, header in reader.query(
                    'SELECT offset,size,header FROM rows ORDER BY position'))

    with patch.object(evidence, 'lines', lines):
        try:
            yield readers
        finally:
            try:
                for source in sources:
                    source.check()
            finally:
                for reader in readers.values():
                    reader.close()


@contextmanager
def source_only_imports(root=None):
    """Keep historical bytecode intact without using it to execute source modules."""
    previous_prefix, previous_write = sys.pycache_prefix, sys.dont_write_bytecode
    if root is not None:
        root = Path(root).resolve()
        original = SourceFileLoader.get_code
        def get_code(loader, fullname):
            path = Path(loader.get_filename(fullname))
            if path.resolve().is_relative_to(root):
                return loader.source_to_code(loader.get_data(str(path)), str(path))
            return original(loader, fullname)
        sys.dont_write_bytecode = True
        try:
            with patch.object(SourceFileLoader, 'get_code', get_code):
                yield
        finally:
            sys.dont_write_bytecode = previous_write
        return
    with tempfile.TemporaryDirectory(prefix='digital-human-source-only-') as directory:
        sys.pycache_prefix, sys.dont_write_bytecode = directory, True
        try:
            yield
        finally:
            sys.pycache_prefix, sys.dont_write_bytecode = previous_prefix, previous_write


def authenticate(root):
    root = Path(root)
    if root.is_symlink() or (root / 'manifest.json').is_symlink():
        raise ValueError('runtime source must not contain symlinks')
    value = json.loads((root / 'manifest.json').read_text())
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(',', ':'), allow_nan=False).encode()
    if hashlib.sha256(encoded).hexdigest() != root.name:
        raise ValueError('runtime content identifier changed')
    expected = value['files']
    for name, checksum in expected.items():
        relative = Path(name)
        path = root / relative
        if relative.is_absolute() or '..' in relative.parts or not relative.parts:
            raise ValueError('invalid runtime source path')
        if '__pycache__' in relative.parts or relative.suffix in {'.pyc', '.pyo'}:
            raise ValueError('runtime manifest must bind source, not bytecode')
        if any(part.is_symlink() for part in (path, *path.parents)
               if part == root or root in part.parents):
            raise ValueError('runtime source must not contain symlinks')
        if file_digest(path) != checksum:
            raise ValueError('runtime source changed')
    actual = set()
    for path in root.rglob('*'):
        if path.is_symlink():
            raise ValueError('runtime source must not contain symlinks')
        if path.is_file():
            relative = path.relative_to(root)
            if relative == Path('manifest.json'):
                continue
            if (relative == Path('settings.snapshot.yaml')
                    and value.get('settings_sha256') is not None):
                continue
            if '__pycache__' in relative.parts and path.suffix == '.pyc':
                continue
            actual.add(str(relative))
    if actual != set(expected):
        raise ValueError('runtime source inventory changed')
    settings = root / 'settings.snapshot.yaml'
    if value.get('settings_sha256') is not None and (
            settings.is_symlink() or file_digest(settings) != value['settings_sha256']):
        raise ValueError('frozen instance settings changed')
    return value
