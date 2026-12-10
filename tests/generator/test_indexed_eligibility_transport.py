from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from src.generator import fewshot
from src.generator.disk_history import BoundedReader
from src.generator.fewshot import InMemoryRecallEngine
from src.generator.history import HistoryError
from src.iteration.pack_transport import indexed_eligibility_transport
from tests.generator.test_fewshot_package import _eligibility_engine


@pytest.fixture
def eligibility(tmp_path):
    engine, pool, case = _eligibility_engine(tmp_path, eligibility_cache_entries=0)
    try:
        yield engine, pool, case
    finally:
        engine.close()


@pytest.mark.parametrize('changed', [
    {},
    dict(input_cutoff=dict(timestamp=3, index=1, order_verified=True)),
    dict(input_cutoff=dict(timestamp=2, index=2, order_verified=True)),
    dict(input_cutoff=dict(timestamp=2, index=1, order_verified=False)),
    dict(input_cutoff=dict(timestamp=2, index=1, order_verified=1)),
    dict(source_span=dict(chat_id='other')),
    dict(history_excluded_chat_ids=['chat']),
    dict(history_excluded_chat_ids=['other', 'chat']),
    dict(reply_message_ids=['reply-0']),
])
def test_indexed_eligibility_transport_preserves_boundaries_and_exclusions(eligibility, changed):
    engine, pool, case = eligibility
    boundary = {**case, **changed}
    request = SimpleNamespace(history_case=boundary, exclude_ids={'explicit'})
    expected = engine.excluded_ids(pool, request)
    assert expected == InMemoryRecallEngine().excluded_ids(pool, request)
    with indexed_eligibility_transport(fewshot):
        result = engine.excluded_ids(pool, request)
        assert result == expected
        result.add('pollution')
        request.exclude_ids = {'different', 'duplicate'}
        assert engine.excluded_ids(pool, request) == InMemoryRecallEngine().excluded_ids(pool, request)


def test_indexed_eligibility_transport_uses_no_sql_and_restores_methods(eligibility):
    engine, pool, case = eligibility
    statements = []
    original_query = BoundedReader.query
    original_excluded = fewshot.SqliteIndexedRecallEngine.excluded_ids
    original_freeze = fewshot.PreparedPool._freeze
    engine._reader.connection.set_trace_callback(statements.append)
    request = SimpleNamespace(history_case=case, exclude_ids=None)
    with indexed_eligibility_transport(fewshot):
        engine.excluded_ids(pool, request)
        engine.excluded_ids(pool, request)
        assert statements == []
        assert engine._reader.query('SELECT COUNT(*) FROM examples') == [(len(pool.rows),)]
        assert statements == ['SELECT COUNT(*) FROM examples']
    assert BoundedReader.query is original_query
    assert fewshot.SqliteIndexedRecallEngine.excluded_ids is original_excluded
    assert fewshot.PreparedPool._freeze is original_freeze
    statements.clear()
    engine.excluded_ids(pool, request)
    assert statements[0].startswith('SELECT DISTINCT id FROM examples WHERE id NOT IN (')


def test_indexed_eligibility_transport_does_not_mix_parallel_pools(eligibility):
    engine, pool, case = eligibility
    other_pool = SimpleNamespace(rows=pool.rows + [{**pool.rows[2], 'id': 'other-only'}])

    def retrieve(position):
        selected_pool = other_pool if position % 2 else pool
        request = SimpleNamespace(history_case=case, exclude_ids={f'explicit-{position}'})
        result = engine.excluded_ids(selected_pool, request)
        expected = InMemoryRecallEngine().excluded_ids(pool, request)
        if position % 2:
            expected.add('other-only')
        assert result == expected
        result.add('pollution')

    with indexed_eligibility_transport(fewshot), ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(retrieve, range(24)))


def test_indexed_eligibility_transport_preserves_invalid_case_and_closed_reader_errors(eligibility):
    engine, pool, case = eligibility
    original_query = BoundedReader.query
    original_excluded = fewshot.SqliteIndexedRecallEngine.excluded_ids
    with pytest.raises(HistoryError), indexed_eligibility_transport(fewshot):
        engine.excluded_ids(pool, SimpleNamespace(history_case={**case, 'context_message_ids': []},
                                                exclude_ids=None))
    assert BoundedReader.query is original_query
    assert fewshot.SqliteIndexedRecallEngine.excluded_ids is original_excluded
    with indexed_eligibility_transport(fewshot):
        engine.excluded_ids(pool, SimpleNamespace(history_case=case, exclude_ids=None))
        engine.close()
        with pytest.raises(ValueError, match='closed'):
            engine.excluded_ids(pool, SimpleNamespace(history_case=case, exclude_ids=None))


def test_indexed_eligibility_transport_prepares_headers_at_freeze_without_disk_or_locks(eligibility, monkeypatch):
    from src.generator.disk_history import Row

    engine, pool, case = eligibility
    request = SimpleNamespace(history_case=case, exclude_ids=None)
    expected = engine.excluded_ids(pool, request)
    resident = fewshot.PreparedPool(engine._reader.source)
    resident.history_policy = pool.history_policy
    resident._rows = [Row(engine._reader, 0, 0, row) for row in pool.rows]

    def forbidden(*args, **kwargs):
        raise AssertionError('memory eligibility must not read disk or acquire the reader lock')

    monkeypatch.setattr(engine._reader, 'query', forbidden)
    monkeypatch.setattr(engine._reader, 'row', forbidden)
    monkeypatch.setattr(engine._reader, 'reading', forbidden)
    with indexed_eligibility_transport(fewshot):
        resident._freeze()
        # The metadata must already be prepared; filtering cannot revisit rows.
        monkeypatch.setattr(fewshot.PreparedPool, 'rows', property(forbidden))
        with monkeypatch.context() as active:
            active.setattr(engine._reader, 'guard', forbidden)
            with ThreadPoolExecutor(max_workers=4) as executor:
                results = list(executor.map(lambda _: engine.excluded_ids(resident, request), range(24)))
        assert all(result == expected for result in results)
        assert not engine._eligibility_cache

