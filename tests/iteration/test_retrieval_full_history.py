from collections import Counter
from types import SimpleNamespace

import pytest

from scripts import check
from src.iteration import candidate_term_transport as adapter
from src.iteration import retrieval_full_history as diagnostic
from src.iteration import retrieval_profile, versions


def subject():
    rows = [dict(id=identity, retrieval_features={}) for identity in ('original', 'missed', 'future')]
    pool = SimpleNamespace(rows=rows, history_policy='complete_before_input_v1',
        prefer_same_chat_after_situation=False, prefer_same_chat_after_exact_move=False,
        _rows_by_group_precise_situation={(False, 'question'): [rows[0]]})
    query = SimpleNamespace(exclude_ids={'future'}, history_case={'case_id': 'target'},
        precise_situation='question', candidate_pool_situation_filtered=True,
        candidate_pool_precise_situation=True, candidate_pool_exhaustion_fallback=False,
        candidate_pool_sparse_portable=False)
    calls = []
    from src.generator.fewshot import PreparedPool
    package = SimpleNamespace(PreparedPool=PreparedPool)

    def score(pool, q, candidates, indexed_features, *args, **kwargs):
        identities = [r['id'] for r in candidates]
        calls.append((identities, q.precise_situation, q.candidate_pool_precise_situation))
        assert indexed_features.ids == frozenset(identities)
        assert not set(identities) & q.exclude_ids
        return package.rank._ranked_candidates(list(candidates), lambda row: row['id'])

    class Engine:
        def term_features(self, pool, query_terms):
            raise AssertionError('unexpected full postings fallback')

    package.rank = SimpleNamespace(score_and_select=score, _ranked_candidates=lambda rows, key: sorted(rows, key=key))
    package.recall_engines = SimpleNamespace(SqliteIndexedRecallEngine=Engine)
    return package, pool, query, calls


def test_expansion_precedes_postings_preserves_exclusions_and_restores_query():
    package, pool, query, calls = subject()
    original = package.rank.score_and_select
    observations = []
    reader = SimpleNamespace(closing=False, closed=False)
    features = adapter.CandidateTerms(reader, Counter(), lambda: pytest.fail('fallback'))
    with adapter.candidate_terms(package), diagnostic.candidate_scope(
            package, full_history=True, observations=observations):
        selected = package.rank.score_and_select(pool, query, [pool.rows[0], pool.rows[2]], features)
    assert calls == [(['original', 'missed'], '', False)]
    assert [row['id'] for row in selected] == ['missed', 'original']
    assert [row['retrieval_features']['production_precise_situation_match'] for row in selected] == [False, True]
    assert pool.rows[0]['retrieval_features'] == {}
    assert query.precise_situation == 'question' and query.candidate_pool_precise_situation
    assert package.rank.score_and_select is original
    assert observations[0]['selected_outside_original_candidates'] == ['missed']
    assert observations[0]['candidates'] == 2 and observations[0]['excluded'] == 1
    assert observations[0]['sorting'][0]['rows'] == 2


@pytest.mark.parametrize('invalid', ['missing_cutoff', 'unsupported_priority', 'excluded_output'])
def test_diagnostic_fails_closed_and_restores_scorer(invalid):
    package, pool, query, _ = subject()
    if invalid == 'missing_cutoff':
        query.history_case = None
    elif invalid == 'unsupported_priority':
        pool.prefer_same_chat_after_situation = True
    else:
        package.rank.score_and_select = lambda *args, **kwargs: [pool.rows[2]]
    original = package.rank.score_and_select
    with pytest.raises(ValueError), diagnostic.candidate_scope(package, full_history=True, observations=[]):
        package.rank.score_and_select(pool, query, pool.rows[:1])
    assert package.rank.score_and_select is original


def test_check_dispatches_full_history_without_changing_production(tmp_path, monkeypatch, capsys):
    pointer = tmp_path / 'pointers.json'
    pointer.write_text('{}')
    monkeypatch.setattr(versions, 'switch_instance', lambda name: tmp_path)
    monkeypatch.setattr(versions, 'POINTERS_PATH', pointer)
    calls = []
    monkeypatch.setattr(retrieval_profile, 'inspect', lambda *args, **kwargs:
        calls.append(kwargs) or dict(equivalent=True, model_calls=0))
    assert check.main(['retrieval', '--instance', 'demo', '--exp', 'saved',
                       '--candidate-terms', '--full-history']) == 0
    assert calls == [dict(cases=3, repeats=1, candidate_terms=True, full_history=True)]
    assert pointer.read_text() == '{}'


def test_full_history_requires_authenticated_profile_entry():
    with pytest.raises(SystemExit):
        check.main(['retrieval', '--instance', 'demo', '--exp', 'saved', '--full-history'])
