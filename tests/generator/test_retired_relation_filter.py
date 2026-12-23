"""Retired relation rules cannot silently alter new generation."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from src.generator.fewshot import extraction, learned_selection
from src.generator.generator import ReplyGenerator
from src.infrastructure.config import ConfigError


def record(key, *, self_speaking=False, timestamp=100):
    messages = [dict(sender='person', text=f'{key} question?', is_self=self_speaking,
                     timestamp=timestamp)]
    return dict(id=key, case_id=key, context=messages, context_messages=deepcopy(messages),
                context_message_ids=[key + '-context'], reply_message_ids=[key + '-reply'],
                reply=['example reply ' + key], chat_type='private', relationship='private',
                chat_name='chat', input_cutoff={'timestamp': timestamp},
                source_span={'end_timestamp': timestamp + 1})


def test_learned_selection_does_not_filter_by_inferred_question_direction(tmp_path, monkeypatch):
    pytest.importorskip('xgboost')
    from src.generator.fewshot import boosting

    target = record('target', timestamp=1000)
    rows = [record('opposing', self_speaking=True), record('same'), record('lower')]
    selector = learned_selection.LearnedSelector.__new__(learned_selection.LearnedSelector)
    selector.model, selector.proof = {}, {'feature_identity': {'model': 'test'}}
    selector.client, selector.cache = object(), tmp_path
    monkeypatch.setattr(extraction, 'extract_one', lambda cache, key, task, client:
                        {field: 'unknown' for field in task['schema']['properties']})
    monkeypatch.setattr(boosting, 'score_document', lambda model, features: [3, 2, 1])
    renderer = SimpleNamespace(render_selected=lambda rows, max_chars:
                              ('|'.join(row['id'] for row in rows), [row['id'] for row in rows]))
    assert selector.select(target, rows, count=2, budget=100,
                           retriever=renderer, check=lambda: None) == rows[:2]


@pytest.mark.parametrize('policy', ['opposite_question_roles_v1', 'typo'])
def test_retired_generator_policy_requires_frozen_runtime(monkeypatch, policy):
    from src.generator import generator
    monkeypatch.setattr(generator, 'PersonaPromptBuilder', lambda *a, **kw: object())
    with pytest.raises(ConfigError, match='Relation conflict filters are retired'):
        ReplyGenerator({'evaluation': {'few_shots_per_case': 3, 'few_shots_char_budget': 2500}},
                       {'retriever': {'relation_conflict_policy': policy}}, llm=None)
