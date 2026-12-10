"""Implicit observations preserve direction without claiming semantic errors."""
from copy import deepcopy

import numpy as np
import pytest

from src.judge.features import implicit_attribution_crosses as crosses


def mention(**changes):
    return dict(reply_span='明天不还要去看房嘛', source_span='明天看房', source_kind='direct',
                attributed_role='other', **changes)


def active(items, context):
    vector = crosses.observation_vector(dict(mentions=items), context)
    return {name for name, value in zip(crosses.OBSERVATIONS, vector) if value}


@pytest.mark.parametrize('source', ['self', 'other'])
@pytest.mark.parametrize('target', ['self', 'other', 'unknown'])
def test_implicit_role_directions_are_distinct_without_using_error_states(source, target):
    item = mention()
    item['attributed_role'] = target
    assert active([item], [dict(role=source, text='明天看房')]) == {
        f'source_{source}_attributed_{target}'}


@pytest.mark.parametrize('text', ['你说过明天看房', '我没说过明天看房',
    '[引用 某人：明天看房]', '他说要看房', '“明天看房”', '你说的不是我说的'])
def test_explicit_and_nested_speech_stays_in_existing_channels(text):
    item = mention()
    item['reply_span'] = text
    assert active([item], [dict(role='self', text='明天看房')]) == set()


@pytest.mark.parametrize('context,kind', [
    ([dict(role='self', text='明天看房')], 'ambiguous'),
    ([dict(role='self', text='明天看房')], 'quoted_or_reported'),
    ([dict(role='self', text='明天看房'), dict(role='other', text='明天看房')], 'direct'),
    ([dict(role='self', text='[引用 别人：明天看房]')], 'direct'),
    ([dict(role='self', text='没有匹配原文')], 'direct'),
])
def test_uncertain_sources_stay_unknown(context, kind):
    item = mention()
    item['source_kind'] = kind
    assert active([item], context) == {'source_unknown'}


def test_inputs_are_independent_of_labels_reasons_and_option_order(monkeypatch):
    context = [dict(role='self', text='明天看房')]
    monkeypatch.setattr(crosses.base, 'build_input', lambda blind: dict(context=context))
    a, b = dict(mentions=[mention()]), dict(mentions=[])
    features = dict(utterance_attribution=dict(option_A=a, option_B=b), human_option='A')
    original = deepcopy(features)
    left, right = crosses.option_additions(features, {})
    assert features == original and left.sum() == 1 and right.sum() == 0
    features['human_option'] = 'B'
    a.update(state='aligned', reason='真人', alternative_reading='new guess')
    a['mentions'][0].update(reason='opposite guess', alternative_reading='another guess')
    np.testing.assert_array_equal(crosses.option_additions(features, {})[0], left)
    swapped = dict(utterance_attribution=dict(option_A=b, option_B=a))
    np.testing.assert_array_equal(crosses.option_additions(swapped, {})[1], left)
    assert len(left) == len(set(crosses.FEATURE_NAMES)) == 7
