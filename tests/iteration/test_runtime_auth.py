import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from leakage_support import historical
from src.data.history import sources as history_sources
from src.generator import disk_history
from src.iteration import runtime_auth


def config_module():
    return SimpleNamespace(ConfigError=RuntimeError,
        sha256_file=lambda path: hashlib.sha256(path.read_bytes()).hexdigest())


def test_reusable_digests_are_streamed_equal_and_reused(tmp_path, monkeypatch):
    path = tmp_path / 'evidence'
    content = bytes(range(256)) * 10
    path.write_bytes(content)
    expected = hashlib.sha256(content).hexdigest()
    config = config_module()
    original = config.sha256_file
    opened = []
    read_sizes = []
    real_open = Path.open
    monkeypatch.setattr(runtime_auth, '_HASH_CHUNK_SIZE', 17)

    class Reader:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return self.stream.__exit__(*args)

        def read(self, size):
            read_sizes.append(size)
            return self.stream.read(size)

        def fileno(self):
            return self.stream.fileno()

    def tracked_open(target, *args, **kwargs):
        stream = real_open(target, *args, **kwargs)
        if target == path and args == ('rb',):
            opened.append(target)
            return Reader(stream)
        return stream

    monkeypatch.setattr(Path, 'open', tracked_open)
    with runtime_auth.reusable_file_digests(config) as digests:
        assert config.sha256_file(path) == expected
        assert config.sha256_file(path) == expected
    assert config.sha256_file is original
    assert opened == [path]
    assert len(read_sizes) > 1 and set(read_sizes) == {17}
    assert digests.summary()['files_hashed'] == 1
    assert digests.summary()['cache_hits'] == 1
    assert digests.summary()['bytes_hashed'] == len(content)
    assert runtime_auth.file_digest(path) == expected


@pytest.mark.parametrize('change', ['rewrite', 'replace', 'delete', 'symlink'])
def test_reusable_digests_fail_closed_when_cached_file_changes(tmp_path, change):
    path = tmp_path / 'evidence'
    path.write_bytes(b'first')
    config = config_module()
    original = config.sha256_file
    with pytest.raises(RuntimeError):
        with runtime_auth.reusable_file_digests(config):
            config.sha256_file(path)
            if change == 'rewrite':
                path.write_bytes(b'other')
                os.utime(path, ns=(1_000_000_000, 1_000_000_000))
            elif change == 'replace':
                replacement = tmp_path / 'replacement'
                replacement.write_bytes(b'first')
                replacement.replace(path)
            elif change == 'delete':
                path.unlink()
            else:
                target = tmp_path / 'target'
                target.write_bytes(b'first')
                path.unlink()
                path.symlink_to(target)
            config.sha256_file(path)
    assert config.sha256_file is original


def test_reusable_digests_recheck_files_on_context_exit(tmp_path):
    path = tmp_path / 'evidence'
    path.write_bytes(b'first')
    config = config_module()
    original = config.sha256_file
    with pytest.raises(RuntimeError, match='发生变化'):
        with runtime_auth.reusable_file_digests(config):
            config.sha256_file(path)
            path.write_bytes(b'other')
            os.utime(path, ns=(1_000_000_000, 1_000_000_000))
    assert config.sha256_file is original


def test_reusable_digests_reject_changes_during_streaming(tmp_path, monkeypatch):
    path = tmp_path / 'evidence'
    path.write_bytes(b'first')
    config = config_module()
    original = config.sha256_file
    original_stream_digest = runtime_auth._stream_digest

    def changing_digest(stream):
        value = original_stream_digest(stream)
        path.write_bytes(b'other')
        os.utime(path, ns=(1_000_000_000, 1_000_000_000))
        return value

    monkeypatch.setattr(runtime_auth, '_stream_digest', changing_digest)
    with pytest.raises(RuntimeError, match='读取期间'):
        with runtime_auth.reusable_file_digests(config) as digests:
            config.sha256_file(path)
    assert digests.summary()['files_hashed'] == 0
    assert config.sha256_file is original


def test_reusable_digests_restore_after_error_and_do_not_cross_contexts(tmp_path):
    path = tmp_path / 'evidence'
    path.write_bytes(b'first')
    config = config_module()
    original = config.sha256_file
    with pytest.raises(ValueError, match='gate failure'):
        with runtime_auth.reusable_file_digests(config):
            config.sha256_file(path)
            raise ValueError('gate failure')
    assert config.sha256_file is original
    path.write_bytes(b'other')
    with runtime_auth.reusable_file_digests(config) as digests:
        assert config.sha256_file(path) == hashlib.sha256(b'other').hexdigest()
    assert digests.summary()['cache_hits'] == 0
    assert config.sha256_file is original


def test_reusable_digests_reject_symlinks_before_reading(tmp_path):
    target = tmp_path / 'target'
    target.write_bytes(b'evidence')
    path = tmp_path / 'symlink'
    path.symlink_to(target)
    config = config_module()
    with pytest.raises(RuntimeError, match='符号链接'):
        with runtime_auth.reusable_file_digests(config):
            config.sha256_file(path)


def test_bounded_index_builds_preserve_builder_binding_and_reuse(tmp_path):
    path = tmp_path / 'data' / 'messages.jsonl'
    path.parent.mkdir()
    path.write_bytes(b'raw source')
    binding = dict(kind='bounded_build_test', sha256=runtime_auth.file_digest(path))
    original = disk_history.database
    caches, events = [], []

    def build(connection):
        caches.append(connection.execute('PRAGMA cache_size').fetchone()[0])
        connection.execute('CREATE TABLE entries(value INTEGER)')
        connection.execute('INSERT INTO entries VALUES(37)')

    with runtime_auth.bounded_index_builds(disk_history,
            progress=lambda *event: events.append(event)) as builds:
        connection = disk_history.database(path, binding, build)
        connection.close()
        connection = disk_history.database(path, binding, build)
        assert connection.execute('SELECT value FROM entries').fetchone() == (37,)
        connection.close()
    assert disk_history.database is original
    assert caches == [-8192]
    assert len(builds) == 1 and builds[0]['completed']
    assert builds[0]['source'] == str(path) and builds[0]['cache_kib'] == 8192
    assert [event[:2] for event in events] == [(path, 'start'), (path, 'complete')]
    connection = original(path, binding, build)
    assert connection.execute('SELECT value FROM entries').fetchone() == (37,)
    connection.close()
    assert caches == [-8192]


def test_bounded_index_builds_restore_after_failed_original_build(tmp_path):
    path = tmp_path / 'data' / 'messages.jsonl'
    path.parent.mkdir()
    path.write_bytes(b'raw source')
    original = disk_history.database

    def build(connection):
        assert connection.execute('PRAGMA cache_size').fetchone()[0] == -8192
        raise ValueError('source guard failed')

    with pytest.raises(ValueError, match='source guard failed'):
        with runtime_auth.bounded_index_builds(disk_history) as builds:
            disk_history.database(path, dict(kind='failed_build_test'), build)
    assert disk_history.database is original
    assert len(builds) == 1 and not builds[0]['completed']
    assert not list((tmp_path / '.cache' / 'disk-history').glob('*.sqlite3'))


def test_indexed_sources_preserve_guards_and_reuse_authenticated_offsets(tmp_path, monkeypatch):
    source = historical(tmp_path / 'data')
    baseline = history_sources.HistorySources(source.directory)
    expected = {role: baseline.role(role) for role in source.roles}
    original = history_sources.HistorySources.__init__
    events = []
    with runtime_auth.indexed_history_sources(history_sources, disk_history,
            progress=lambda path, event: events.append((path, event))) as loaded:
        indexed = history_sources.load(source.directory)
        assert history_sources.load(source.directory) is indexed
        assert {role: indexed.role(role) for role in source.roles} == expected
        assert indexed.hashes == baseline.hashes
        for chat, messages in baseline.chats.items():
            assert indexed.chats[chat][:] == messages
            assert indexed.chats[chat][-1] == messages[-1]
        assert loaded == [indexed]
        assert not indexed._disk_reader.closed
    assert indexed._disk_reader.closed
    assert history_sources.HistorySources.__init__ is original
    assert history_sources._load.cache_info().currsize == 0
    assert events == [(source.directory, 'start'), (source.directory, 'complete')]

    def unexpected_rebuild(message):
        raise AssertionError('authenticated message index was not reused')

    monkeypatch.setattr(history_sources, 'message_identity', unexpected_rebuild)
    with runtime_auth.indexed_history_sources(history_sources, disk_history):
        reused = history_sources.load(source.directory)
        assert reused.role('development') == expected['development']
    assert reused._disk_reader.closed


def test_deferred_message_fields_preserve_values_without_loading_history(tmp_path, monkeypatch):
    source = historical(tmp_path / 'data')
    baseline = history_sources.HistorySources(source.directory)
    expected = {chat: [message._asdict() for message in messages]
        for chat, messages in baseline.chats.items()}
    original_iter = disk_history.Chat.__iter__
    with runtime_auth.indexed_history_sources(history_sources, disk_history):
        indexed = history_sources.load(source.directory)
        original_row = indexed._disk_reader.row
        reads = []

        def row(offset, size):
            reads.append((offset, size))
            return original_row(offset, size)

        monkeypatch.setattr(indexed._disk_reader, 'row', row)
        deferred = {chat: [message._asdict() for message in messages]
            for chat, messages in indexed.chats.items()}
        assert not reads
        assert {chat: [dict(message) for message in messages]
            for chat, messages in deferred.items()} == expected
        assert reads
        chat = next(iter(indexed.chats))
        message = next(iter(indexed.chats[chat]))
        assert message == baseline.chats[chat][0]
        assert tuple(message) == tuple(baseline.chats[chat][0])
        assert message[0] == baseline.chats[chat][0][0]
        assert message.text == expected[chat][0]['text']
        assert len(message) == len(expected[chat][0])
        with pytest.raises(KeyError):
            message._asdict()['unknown_field']
    assert disk_history.Chat.__iter__ is original_iter


def test_indexed_message_windows_preserve_boundaries_and_batch_scalar_reads(tmp_path, monkeypatch):
    source = historical(tmp_path / 'data')
    baseline = history_sources.HistorySources(source.directory)
    original_item = disk_history.Chat.__getitem__
    with runtime_auth.indexed_history_sources(history_sources, disk_history):
        indexed = history_sources.load(source.directory)
        chat_name = next(iter(indexed.chats))
        chat, expected = indexed.chats[chat_name], baseline.chats[chat_name]
        statements = []
        query = chat.reader.query

        def observed_query(statement, parameters=()):
            statements.append(statement)
            return query(statement, parameters)

        monkeypatch.setattr(chat.reader, 'query', observed_query)
        for position in range(min(64, len(chat))):
            assert chat[position] == expected[position]
            assert chat[position].text == expected[position].text
        assert len(statements) == 1
        assert 'BETWEEN' in statements[0]
        assert chat[-1] == expected[-1]
        assert chat[::-1] == expected[::-1]
        assert chat[4:19:3] == expected[4:19:3]
        rule = history_sources.conversations.policy()
        for middle in range(1, len(chat)):
            for max_context in (1, 10, 30, 65):
                assert history_sources.conversations.context_start(chat, middle, max_context, rule) == \
                    history_sources.conversations.context_start(expected, middle, max_context, rule)
        for position in (-len(chat) - 1, len(chat)):
            with pytest.raises(IndexError):
                chat[position]
    assert disk_history.Chat.__getitem__ is original_item
    with pytest.raises(ValueError, match='closed'):
        chat[0]


def test_indexed_message_windows_evict_and_restore_after_failure(tmp_path, monkeypatch):
    source = historical(tmp_path / 'data')
    monkeypatch.setattr(runtime_auth, '_MESSAGE_WINDOW_ROWS', 4)
    monkeypatch.setattr(runtime_auth, '_MESSAGE_WINDOW_CAPACITY', 2)
    original_item = disk_history.Chat.__getitem__
    with pytest.raises(RuntimeError, match='gate failed'):
        with runtime_auth.indexed_history_sources(history_sources, disk_history) as loaded:
            indexed = history_sources.load(source.directory)
            chat = next(iter(indexed.chats.values()))
            statements = []
            chat.reader.connection.set_trace_callback(statements.append)
            for position in (0, 4, 0, 8, 0, 4):
                chat[position]
            assert len(statements) == 4
            raise RuntimeError('gate failed')
    assert disk_history.Chat.__getitem__ is original_item
    assert all(subject._disk_reader.closed for subject in loaded)


def evidence_lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def test_indexed_pool_preserves_rows_without_full_pool_reads_and_reuses_index(tmp_path, monkeypatch):
    source = historical(tmp_path / 'data')
    evidence = SimpleNamespace(lines=evidence_lines)
    path = source.directory / 'fewshot_pool.jsonl'
    expected = {row['id']: row for row in evidence.lines(path)}
    with runtime_auth.indexed_history_sources(history_sources, disk_history) as loaded:
        history_sources.load(source.directory)
        with runtime_auth.indexed_evidence_lines(evidence, disk_history, loaded) as readers:
            rows = {row['id']: row for row in evidence.lines(path)}
            reader = readers[path]
            assert not reader.cache
            assert {identity: dict(row) for identity, row in rows.items()} == expected
            assert evidence.lines(source.directory / 'judge_training.jsonl') == source.roles['judge_training']
            assert not reader.closed
        assert reader.closed
        assert evidence.lines is evidence_lines

    original_database = disk_history.database

    def reuse_only(path, binding, build):
        def unexpected_build(connection):
            raise AssertionError('authenticated pool index was not reused')
        return original_database(path, binding, unexpected_build)

    monkeypatch.setattr(disk_history, 'database', reuse_only)
    with runtime_auth.indexed_history_sources(history_sources, disk_history) as loaded:
        history_sources.load(source.directory)
        with runtime_auth.indexed_evidence_lines(evidence, disk_history, loaded) as readers:
            assert {row['id']: dict(row) for row in evidence.lines(path)} == expected
    assert all(reader.closed for reader in readers.values())


@pytest.mark.parametrize('failure', ['gate', 'source_change', 'index_corruption'])
def test_indexed_pool_fails_closed_and_restores_resources(tmp_path, failure):
    source = historical(tmp_path / 'data')
    evidence = SimpleNamespace(lines=evidence_lines)
    path = source.directory / 'fewshot_pool.jsonl'
    with runtime_auth.indexed_history_sources(history_sources, disk_history) as loaded:
        history_sources.load(source.directory)
        with runtime_auth.indexed_evidence_lines(evidence, disk_history, loaded) as readers:
            list(evidence.lines(path))
            filename = Path(readers[path].connection.execute('PRAGMA database_list').fetchone()[2])
    if failure == 'index_corruption':
        with filename.open('ab') as stream:
            stream.write(b'corrupted')
    readers = {}
    expected = 'gate failure' if failure == 'gate' else '发生变化|checksum mismatch'
    with pytest.raises((ValueError, RuntimeError), match=expected):
        with runtime_auth.indexed_history_sources(history_sources, disk_history) as loaded:
            history_sources.load(source.directory)
            with runtime_auth.indexed_evidence_lines(evidence, disk_history, loaded) as readers:
                list(evidence.lines(path))
                if failure == 'gate':
                    raise ValueError('gate failure')
                if failure == 'source_change':
                    with path.open('ab') as stream:
                        stream.write(b'\n')
    assert evidence.lines is evidence_lines
    assert all(reader.closed for reader in readers.values())


@pytest.mark.parametrize('failure', ['gate', 'source_change', 'index_corruption'])
def test_indexed_sources_fail_closed_and_restore_resources(tmp_path, failure):
    source = historical(tmp_path / 'data')
    original = history_sources.HistorySources.__init__
    with runtime_auth.indexed_history_sources(history_sources, disk_history):
        indexed = history_sources.load(source.directory)
    if failure == 'index_corruption':
        index = next((tmp_path / '.cache' / 'disk-history').glob('*.sqlite3'))
        with index.open('ab') as stream:
            stream.write(b'corrupted')
    expected = 'gate failure' if failure == 'gate' else '发生变化|checksum mismatch'
    with pytest.raises((ValueError, RuntimeError), match=expected):
        with runtime_auth.indexed_history_sources(history_sources, disk_history) as loaded:
            indexed = history_sources.load(source.directory)
            if failure == 'gate':
                raise ValueError('gate failure')
            if failure == 'source_change':
                path = source.directory / 'messages.jsonl'
                with path.open('ab') as stream:
                    stream.write(b'\n')
    assert history_sources.HistorySources.__init__ is original
    assert history_sources._load.cache_info().currsize == 0
    assert all(subject._disk_reader.closed for subject in loaded)
