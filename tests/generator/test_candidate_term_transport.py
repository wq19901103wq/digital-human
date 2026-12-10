from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import sqlite3

import pytest

from leakage_support import historical
from src.generator import disk_history, disk_source_reads, fewshot
from src.iteration import candidate_term_transport as adapter
from src.iteration import retrieval_compare, retrieval_profile


@pytest.fixture
def reader(tmp_path):
    source = tmp_path / 'pool.jsonl'
    source.touch()
    connection = sqlite3.connect(tmp_path / 'index.sqlite3', check_same_thread=False)
    connection.executescript('''
        CREATE TABLE terms(term TEXT, id TEXT, count INTEGER, PRIMARY KEY(term,id)) WITHOUT ROWID;
        CREATE INDEX term_ids ON terms(id);
        CREATE TABLE examples(position INTEGER PRIMARY KEY, id TEXT, context_length INTEGER);
    ''')
    connection.executemany('INSERT INTO terms VALUES (?,?,?)',
        [('common', str(i), i % 4 + 1) for i in range(600)] +
        [(f'term-{i}', '1', 2) for i in range(260)])
    connection.executemany('INSERT INTO examples VALUES (?,?,?)',
        [(i, str(i), i + 10) for i in range(600)] + [(600, '1', 999)])
    connection.commit()
    subject = disk_history.BoundedReader(source, connection)
    try:
        yield subject
    finally:
        subject.close()


@pytest.mark.parametrize('terms', [Counter(), Counter(common=3, absent=1),
    Counter({'common': 2, **{f'term-{i}': i % 5 for i in range(260)}})])
def test_exact_overlap_batches_duplicates_missing_and_mapping_fallback(reader, terms):
    engine = fewshot.SqliteIndexedRecallEngine(reader)
    expected = engine.term_features(None, terms)
    observations = []
    with adapter.candidate_terms(fewshot, observations=observations):
        features = engine.term_features(None, terms)
        features.prepare([{'id': str(i)} for i in range(515)] + [{'id': '1'}, {'id': 'missing'}], {'3'})
        for identity in (*features.ids, '3', '599', 'absent'):
            assert features.get(identity) == expected.get(identity)
        assert dict(features) == dict(expected)
        assert len(features) == len(expected)
        assert observations[0]['candidates'] == 515


def test_resident_queries_share_one_load_without_sql_or_reader_lock(reader, monkeypatch):
    engine = fewshot.SqliteIndexedRecallEngine(reader)
    original_terms = type(engine).term_features
    original_rank = fewshot.rank.score_and_select
    observations = []
    statements = []
    reader.connection.set_trace_callback(statements.append)
    resident = adapter.prepare_terms(reader)
    assert adapter.prepare_terms(reader) is resident
    assert not any('FROM terms' in statement for statement in statements)
    with ThreadPoolExecutor(max_workers=4) as executor:
        loads = list(executor.map(lambda _: resident.ensure(('common', 'absent')), range(20)))
    assert sum(loads) == 1
    assert sum('FROM terms' in statement for statement in statements) == 1
    assert set(resident.blocks) == {'common', 'absent'}
    def unexpected(*args, **kwargs):
        pytest.fail('prepared term reads must not use SQL or the reader lock')
    monkeypatch.setattr(reader, 'query', unexpected)
    monkeypatch.setattr(reader, 'guard', unexpected)
    reader.connection.set_authorizer(lambda *args: sqlite3.SQLITE_DENY)
    with disk_source_reads.source_reads(disk_history), adapter.candidate_terms(
            fewshot, observations=observations), ThreadPoolExecutor(max_workers=4) as executor:
        def run(number):
            features = engine.term_features(None, Counter(common=number % 3 + 1))
            features.prepare([{'id': str(number)}], None)
            return features[str(number)][0]
        assert list(executor.map(run, range(20))) == [min(i % 3 + 1, i % 4 + 1) for i in range(20)]
    assert len(observations) == 20
    assert all(item['candidates'] == item['postings'] == 1 for item in observations)
    assert all(item['queries'] == 0 and item['storage'] == 'memory' for item in observations)
    assert type(engine).term_features is original_terms
    assert fewshot.rank.score_and_select is original_rank


@pytest.mark.parametrize('resident', [False, True])
def test_large_candidate_set_matches_offline_counts(reader, resident):
    with adapter.candidate_terms(fewshot, resident=resident):
        features = fewshot.SqliteIndexedRecallEngine(reader).term_features(None, Counter(common=2))
        features.prepare([{'id': str(i)} for i in range(24000)], None)
    assert features.overlaps == {str(i): min(2, i % 4 + 1) for i in range(600)}


def test_empty_candidate_set_does_not_read_postings(reader, monkeypatch):
    adapter.prepare_terms(reader)
    def unexpected(*args, **kwargs):
        pytest.fail('empty candidate set must not read term postings')

    monkeypatch.setattr(reader, 'query', unexpected)
    with adapter.candidate_terms(fewshot):
        features = fewshot.SqliteIndexedRecallEngine(reader).term_features(None, Counter(common=2))
        features.prepare([{'id': '1'}], {'1'})
    assert features.overlaps == {}


def test_closed_reader_error_restores_methods(reader):
    original = fewshot.rank.score_and_select
    with pytest.raises(ValueError, match='closed'), adapter.candidate_terms(fewshot):
        features = fewshot.SqliteIndexedRecallEngine(reader).term_features(None, Counter(common=1))
        reader.close()
        features.prepare([{'id': '1'}], None)
    assert fewshot.rank.score_and_select is original


@pytest.mark.parametrize('flags', [{}, {'prioritize_latest_turn': False},
    {'enable_information_gap_response_move': False}])
def test_real_sessions_preserve_full_rows_trace_and_render(tmp_path, flags):
    fixture = historical(tmp_path / 'data')
    before = fewshot.open_session(fixture.directory / 'fewshot_pool.jsonl', flags=flags)
    after = fewshot.RecallSession(before.pool, fewshot.SqliteIndexedRecallEngine(before._engine._reader))
    try:
        with disk_source_reads.source_reads(disk_history):
            result = retrieval_profile.compare_candidate_terms(
                {'before': before, 'after': after}, fewshot, adapter, retrieval_compare.drive,
                fixture.cases[:3], repeats=2)
        assert result['equivalent'] and result['model_calls'] == 0
        assert len(result['samples']) == 6
        assert len(result['term_reads']) == 24
        assert result['comparison'] == 'candidate_scoped_sql_vs_resident_postings'
        assert any(item['queries'] > 0 for item in result['term_reads'] if item['storage'] == 'memory')
        assert all(item['queries'] == 0 for sample in result['samples'] if sample['repeat'] == 1
                   for item in sample['term_reads']['after'])
        assert result['samples'][0]['order'] == ('before', 'after')
        assert result['samples'][1]['order'] == ('after', 'before')
        assert len(result['outputs']) == 3
    finally:
        before.close()


def test_frozen_profile_loads_dataset_through_external_module(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from src.iteration import datasets, pack_transport, versions
    fixture = historical(tmp_path / 'data')
    original = fewshot.open_session(fixture.directory / 'fewshot_pool.jsonl')
    original.close()
    directory = tmp_path / 'experiments' / 'saved'
    directory.mkdir(parents=True)
    (directory / 'spec.json').write_text(json.dumps(dict(data_ref='d-0001', dataset='dev')))
    cases = tmp_path / 'cases.jsonl'
    cases.write_text(''.join(json.dumps(case) + '\n' for case in fixture.cases))
    pointer = tmp_path / 'pointers.json'
    pointer.write_text('{}')
    monkeypatch.setattr(versions, 'PRIVATE', tmp_path)
    monkeypatch.setattr(versions, 'POINTERS_PATH', pointer)
    monkeypatch.setattr(versions, 'data_version_dir', lambda ref: fixture.directory)
    monkeypatch.setattr(datasets, 'case_path', lambda *args: cases)
    monkeypatch.setattr(retrieval_profile, '_frozen_modern', lambda *args: dict(runtime_ref='snapshot'))
    result = retrieval_profile._frozen_candidate_terms(
        SimpleNamespace(instance='demo', experiment='saved', cases=2, repeats=1, full_history=True),
        tmp_path, directory, pack_transport)
    assert result['equivalent'] and result['cases'] == 2
    # The ordinary session builds the example index; the transport separately
    # creates its authenticated message-offset index on the first profile run.
    assert result['preparation_includes_index_build'] is True
    full = result['full_history']
    assert full['model_calls'] == 0 and full['cases'] == 2
    assert len(full['routes']) == 4
    assert full['samples'][0]['order'] == ('current', 'full_history')
    assert full['samples'][1]['order'] == ('full_history', 'current')
    for route in full['routes']:
        current, expanded = (route['observations'][name] for name in ('current', 'full_history'))
        assert expanded['candidates'] >= current['candidates']
        assert expanded['exclusions_sha256'] == current['exclusions_sha256']
    reference = tmp_path / 'reference.json'
    reference.write_text(json.dumps(result))
    paired = retrieval_profile._frozen_candidate_terms(
        SimpleNamespace(instance='demo', experiment='saved', cases=2, repeats=1, full_history=True,
                        retrieval_detail='timing', preparation_reference=reference),
        tmp_path, directory, pack_transport)
    assert paired['equivalent'] and not paired['profile_overhead_included']
    assert paired['samples'][0]['order'] == ('before', 'after')
    assert paired['samples'][1]['order'] == ('after', 'before')
