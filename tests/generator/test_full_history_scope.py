"""Versioned full-history recall keeps source qualification and frozen scoring."""
from types import SimpleNamespace

import pytest

from leakage_support import historical
from src.generator.fewshot import open_session, rank
from src.generator.generator import ReplyGenerator, _CandidateScopeRetriever, _ConstrainedRetriever
from src.generator.history import HistoryError, eligible
from src.infrastructure.config import ConfigError
from src.iteration.retrieval_full_history import candidate_scope

POLICY = 'all_eligible_history_v1'


@pytest.mark.parametrize('index_policy', ['build', 'use_if_present'])
def test_all_history_matches_diagnostic_and_keeps_qualification(tmp_path, index_policy):
    source = historical(tmp_path / 'data')
    session = open_session(source.directory / 'fewshot_pool.jsonl', index_policy=index_policy)
    case = source.roles['development'][-1]
    excluded = {source.examples[0]['id']}
    options = dict(query='你今天怎么这么牛逼', chat_name=case['chat_name'], is_group=True,
                   limit=100, history_case=case, exclude_ids=excluded,
                   include_retrieval_features=True)
    try:
        original = session.retrieve(**options)
        with candidate_scope(SimpleNamespace(rank=rank), full_history=True, observations=[]):
            expected = session.retrieve(**options)
        actual = session.retrieve(**options, candidate_scope=POLICY)
        assert actual == expected and actual and not original
        assert all(eligible(row, case) and row['id'] not in excluded for row in actual)
        assert {r['id'] for r in actual} == {
            r['id'] for r in source.examples if eligible(r, case) and r['id'] not in excluded}
        assert all(not r['retrieval_features']['production_candidate_pool_precise_situation']
                   for r in actual)
        assert session.retrieve(**options) == original
        with pytest.raises(HistoryError):
            session.retrieve(**{**options, 'history_case': None}, candidate_scope=POLICY)
        forged = {**case, 'context_message_ids': []}
        with pytest.raises(HistoryError):
            session.retrieve(**{**options, 'history_case': forged}, candidate_scope=POLICY)
    finally:
        session.close()


def test_full_history_rejects_unknown_scope_and_unsupported_priority(tmp_path):
    source = historical(tmp_path / 'data')
    with pytest.raises(ValueError, match='Retired heuristic flags'):
        open_session(source.directory / 'fewshot_pool.jsonl', index_policy='use_if_present',
                     flags={'prefer_same_chat_after_situation': True})
    session = open_session(source.directory / 'fewshot_pool.jsonl', index_policy='use_if_present')
    options = dict(query='hello', chat_name='example', is_group=False,
                   history_case=source.roles['development'][0])
    with pytest.raises(HistoryError, match='未知历史候选范围'):
        session.retrieve(**options, candidate_scope='typo')
    session.close()


@pytest.mark.parametrize('switches', [
    {'candidate_scope': 'typo', 'learned': 'pairwise_xgb_v1'},
    {'candidate_scope': POLICY},
    {'candidate_scope': POLICY, 'learned': 'pairwise_xgb_v1', 'enabled': False},
])
def test_generator_rejects_invalid_full_history_config(monkeypatch, switches):
    from src.generator import generator
    monkeypatch.setattr(generator, 'PersonaPromptBuilder', lambda *a, **kw: object())
    settings = {'evaluation': {'few_shots_per_case': 3, 'few_shots_char_budget': 2500}}
    with pytest.raises(ConfigError, match='candidate_scope requires'):
        ReplyGenerator(settings, {'retriever': switches}, llm=None)


def test_policy_is_per_generator_and_preserves_request_constraints():
    calls = []
    class Shared:
        history_policy = 'complete_before_input_v1'

        def retrieve(self, **kwargs):
            calls.append(kwargs)
            return [{'id': 'allowed'}]

        def render_selected(self, rows, max_chars):
            return 'examples', [r['id'] for r in rows]

    shared = Shared()
    full = _CandidateScopeRetriever(shared, POLICY)
    checks = []
    constrained = _ConstrainedRetriever(full, {'forbidden'}, lambda: checks.append(True))
    rows = constrained.retrieve(query='hello', exclude_ids={'target'})
    shared.retrieve(query='hello', exclude_ids={'target'})
    assert calls == [dict(query='hello', exclude_ids={'target', 'forbidden'}, candidate_scope=POLICY),
                     dict(query='hello', exclude_ids={'target'})]
    assert checks == [True, True]
    assert constrained.render_selected(rows, max_chars=100) == ('examples', ['allowed'])
    with pytest.raises(ConfigError, match='被排除'):
        constrained.render_selected([{'id': 'forbidden'}], max_chars=100)
