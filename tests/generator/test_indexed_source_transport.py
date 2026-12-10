import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from leakage_support import historical
from src.generator import disk_history, disk_source_reads, fewshot, history_sources
from src.generator.history import HistoryError
from src.iteration import pack_transport


def build_sources(directory):
    source = history_sources.HistorySources.__new__(history_sources.HistorySources)
    disk_history.load_sources(source, directory, history_sources)
    binding = dict(kind='messages', hashes=source.hashes,
                   source_code=disk_history.checksum(history_sources.__file__))
    target, manifest = fewshot.recall_engines.index_target(source.files[0], binding)
    source._disk_reader.close()
    return target, manifest


def test_indexed_sources_preserve_messages_validation_guards_and_cleanup(tmp_path):
    data = historical(tmp_path / 'data')
    expected = history_sources.HistorySources(data.directory)
    build_sources(data.directory)
    initializer = history_sources.HistorySources.__init__
    validator = history_sources.HistorySources.validate
    database = disk_history.database
    observations = []
    with disk_source_reads.source_reads(disk_history), \
            pack_transport.indexed_source_transport(fewshot, observations=observations):
        actual = history_sources.load(data.directory)
        assert actual.hashes == expected.hashes
        assert {key: list(value) for key, value in actual.chats.items()} == dict(expected.chats)
        for row in data.examples:
            assert actual.validate(row, example=True) == expected.validate(row, example=True)
        for row in data.cases:
            assert actual.validate(row) == expected.validate(row)
        changed = {**data.examples[0], 'reply': ['changed']}
        with pytest.raises(HistoryError, match='来源'):
            actual.validate(changed, example=True)
        (data.directory / 'messages.jsonl').write_text('changed source')
        with pytest.raises(HistoryError, match='历史输入发生变化'):
            actual.check()
        reader = actual._disk_reader
    assert reader.closed
    assert history_sources._load.cache_info().currsize == 0
    assert history_sources.HistorySources.__init__ is initializer
    assert history_sources.HistorySources.validate is validator
    assert disk_history.database is database
    assert observations[0]['mode'] == 'authenticated_source_offsets'


def test_clean_source_index_miss_builds_once_and_reuses_offsets(tmp_path, monkeypatch):
    data = historical(tmp_path / 'data')
    expected = history_sources.HistorySources(data.directory)

    def no_full_memory_load(*args, **kwargs):
        pytest.fail('source preparation must not load all raw messages into memory')

    monkeypatch.setattr(history_sources.HistorySources, '__init__', no_full_memory_load)
    observations = []
    for unused in range(2):
        with disk_source_reads.source_reads(disk_history), \
                pack_transport.indexed_source_transport(fewshot, observations=observations):
            source = history_sources.load(data.directory)
            assert hasattr(source, '_disk_reader')
            assert {key: list(value) for key, value in source.chats.items()} == dict(expected.chats)
            for row in data.examples:
                assert source.validate(row, example=True) == expected.validate(row, example=True)
    assert [item['mode'] for item in observations] == [
        'authenticated_source_offsets_built', 'authenticated_source_offsets']
    assert len(list(tmp_path.rglob('*.sqlite3'))) == 1


@pytest.mark.parametrize('damage', ['missing_manifest', 'checksum', 'dangling_symlink'])
def test_source_index_damage_never_falls_back_to_memory(tmp_path, damage):
    data = historical(tmp_path / 'data')
    target, manifest = build_sources(data.directory)
    if damage == 'missing_manifest':
        manifest.unlink()
    elif damage == 'checksum':
        receipt = json.loads(manifest.read_text())
        receipt['sha256'] = '0' * 64
        manifest.write_text(json.dumps(receipt))
    else:
        target.unlink()
        manifest.unlink()
        target.symlink_to(target.with_name('absent'))
    with pack_transport.indexed_source_transport(fewshot):
        with pytest.raises(ValueError, match='index'):
            history_sources.load(data.directory)


def test_decoded_message_window_bounds_memory_and_reuses_neighbours(tmp_path, monkeypatch):
    data = historical(tmp_path / 'data')
    build_sources(data.directory)
    decoded = []
    original_row = disk_history.BoundedReader.row

    def row(reader, offset, size):
        decoded.append(offset)
        return original_row(reader, offset, size)

    monkeypatch.setattr(disk_history.BoundedReader, 'row', row)
    with disk_source_reads.source_reads(disk_history, capacity=4), \
            pack_transport.indexed_source_transport(fewshot):
        source = history_sources.load(data.directory)
        chat = source.chats['chat-0']
        values = chat[:4]
        assert [chat[1], chat[0], chat[1], chat[2]] == [values[1], values[0], values[1], values[2]]
        assert len(decoded) == 4
        for index in range(4, len(chat)):
            chat[index]
        current = source._disk_reader.local.source_read_state[1]
        assert len(current['messages']) == 4
    assert not current['messages']


def test_neighbour_slices_share_offsets_without_changing_order_or_bounds(tmp_path, monkeypatch):
    data = historical(tmp_path / 'data')
    expected = history_sources.HistorySources(data.directory).chats['chat-0']
    original_connect = disk_source_reads.sqlite3.connect
    queries = []

    def connect(*args, **kwargs):
        connection = original_connect(*args, **kwargs)
        connection.set_trace_callback(queries.append)
        return connection

    with disk_source_reads.source_reads(disk_history, capacity=8), \
            pack_transport.indexed_source_transport(fewshot):
        source = history_sources.load(data.directory)
        monkeypatch.setattr(disk_source_reads.sqlite3, 'connect', connect)
        chat = source.chats['chat-0']
        for selection in (slice(2, 5), slice(4, 7), 3, slice(6, 1, -2)):
            assert chat[selection] == expected[selection]
        assert len([sql for sql in queries if sql.startswith('SELECT position')]) == 1
        for selection in (slice(-8, -2), slice(-2, -8, -1), slice(None, None, -1),
                          slice(30, 5, -3), slice(2, 40, 2), slice(4, 4), -1):
            assert chat[selection] == expected[selection]
            current = source._disk_reader.local.source_read_state[1]
            assert len(current['window'][1]) <= 8
            assert len(current['messages']) <= 8
        with pytest.raises(ValueError, match='step'):
            chat[::0]
        for index in (len(chat), -len(chat) - 1):
            with pytest.raises(IndexError):
                chat[index]
        source._disk_reader.close()
        for selection in (3, slice(2, 5)):
            with pytest.raises(ValueError, match='closed'):
                chat[selection]


def test_close_waits_for_full_source_validation_and_cached_reads(tmp_path, monkeypatch):
    data = historical(tmp_path / 'data')
    expected = history_sources.HistorySources(data.directory).validate(data.examples[0], example=True)
    original_validate = history_sources.HistorySources.validate
    started, released, closing = Event(), Event(), Event()

    def validate(source, *args, **kwargs):
        reader = source._disk_reader
        assert reader.local.reading and reader.active_reads == 1
        started.set()
        assert released.wait(timeout=5)
        assert reader.closing and not reader.closed
        return original_validate(source, *args, **kwargs)

    def close(reader):
        with reader.guard():
            reader.closing = True
            closing.set()
        reader.close()

    monkeypatch.setattr(history_sources.HistorySources, 'validate', validate)
    with disk_source_reads.source_reads(disk_history), \
            pack_transport.indexed_source_transport(fewshot):
        source = history_sources.load(data.directory)
        reader = source._disk_reader
        chat = source.chats['chat-0']
        chat[:4]
        with ThreadPoolExecutor(max_workers=2) as pool:
            result = pool.submit(source.validate, data.examples[0], example=True)
            try:
                assert started.wait(timeout=5)
                stopped = pool.submit(close, reader)
                assert closing.wait(timeout=5)
                assert not stopped.done()
                with pytest.raises(ValueError, match='closed'):
                    chat[0]
            finally:
                released.set()
            assert result.result(timeout=5) == expected
            stopped.result(timeout=5)
        assert reader.closed and reader.active_reads == 0
        with pytest.raises(ValueError, match='closed'):
            source.validate(data.examples[0], example=True)
    assert history_sources.HistorySources.validate is validate
