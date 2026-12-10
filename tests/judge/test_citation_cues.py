from copy import deepcopy

import numpy as np
import pytest

from src.judge.features import citation_cues as cues


def item(text, *, source='原话', kind='direct', attributed='other'):
    return dict(reply_span=text, source_span=source, source_kind=kind,
                attributed_role=attributed, context_message_refs=['context:0:0'])


def active(mentions, context=None):
    if context is None:
        context = [dict(role='self', text='原话')]
    vector = cues.observation_vector(dict(mentions=mentions), context)
    return {name for name, value in zip(cues.OBSERVATIONS, vector) if value}


@pytest.mark.parametrize('source,attributed', [('self', 'self'), ('self', 'other'),
                                            ('other', 'self'), ('other', 'other')])
def test_quote_and_prose_have_separate_channels_without_scoring(source, attributed):
    context = [dict(role=source, text='原话')]
    quote = item('[引用 某人：原话]', attributed=attributed)
    assert active([quote], context) == {f'quote_source_{source}_attributed_{attributed}'}
    pronoun = '我' if attributed == 'self' else '你'
    assert active([item(pronoun + '刚才说原话', attributed=attributed)], context) == {
        f'speech_{attributed}_source_{source}'}


def test_surface_pronoun_can_disagree_with_extracted_role_without_overriding_it():
    mention = item('看你说的原话', attributed='self')
    original = deepcopy(mention)
    assert active([mention]) == {'speech_other_source_self', 'surface_extraction_disagreement'}
    assert mention == original


def test_quoted_first_person_is_not_the_reply_authors_own_attribution():
    context = [dict(role='other', text='我说原话')]
    mention = item('[引用 某人：我说原话]', source='我说原话')
    assert active([mention], context) == {'quote_source_other_attributed_other'}
    assert active([item('他说“你说原话”')]) == {'speech_mixed_or_nested'}
    assert active([item('你说的不是我说的')]) == {'speech_mixed_or_nested'}


@pytest.mark.parametrize('context,kind,span', [
    ([dict(role='self', text='原话')], 'ambiguous', ''),
    ([dict(role='self', text='原话')], 'quoted_or_reported', '原话'),
    ([dict(role='self', text='原话'), dict(role='other', text='原话')], 'direct', '原话'),
    ([dict(role='self', text='[引用 某人：原话]')], 'direct', '原话'),
])
def test_unknown_repeated_and_reported_sources_never_acquire_a_known_owner(context, kind, span):
    assert active([item('你说原话', source=span, kind=kind)], context) == {'speech_other_source_unknown'}
    assert active([item('[引用 某人：原话]', source=span, kind=kind)], context) == {'quote_source_unknown'}


def test_absent_mentions_and_no_cue_are_distinct_and_reasons_are_not_features():
    assert active([]) == set()
    assert active([item('原话')]) == {'no_explicit_cue'}
    mention = item('你说原话')
    before = active([mention])
    mention.update(reason='真人应该得胜', alternative_reading='生成回复不好')
    assert active([mention]) == before
    assert len(cues.FEATURE_NAMES) == len(set(cues.FEATURE_NAMES)) == 16


def test_negation_hypothetical_and_question_are_cues_not_error_labels():
    for text in ('你没说原话', '如果你说原话', '你不是说原话吗'):
        assert active([item(text)]) == {'speech_other_source_self'}
    assert not hasattr(cues, 'probability_a')
