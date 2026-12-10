"""Subject overlap supplies observations, never a clarification verdict."""
from copy import deepcopy

import numpy as np
import pytest

from src.judge.features import clarification_crosses as crosses


def features(context, response, state='shifted'):
    value = dict(context_subject=context, response_subject=response, state=state)
    return dict(response_role={option: deepcopy(value) for option in ('option_A', 'option_B')})


def test_directional_retention_distinguishes_extension_from_replacement_without_a_verdict():
    value = features('北区公寓', '新北区公寓')
    value['response_role']['option_B'].update(response_subject='南区宿舍', state='aligned')
    a, b = crosses.option_additions(value, {})
    np.testing.assert_allclose(a, [1, .75, 1, .75])
    np.testing.assert_array_equal(b, np.zeros(4))
    # Changing an owner can retain nearly all text; no rule converts overlap to
    # correctness, and the saved state is not changed.
    value = features('甲的公寓', '乙的公寓')
    np.testing.assert_allclose(crosses.option_additions(value, {})[0], [2/3] * 4)
    assert value['response_role']['option_A']['state'] == 'shifted'


@pytest.mark.parametrize('context,response', [('', ''), ('甲', '甲'), ('abcd', ''),
    ('ab cd', 'bc'), ('ab_cd', 'bc'), ('不重合', 'abcd')])
def test_empty_short_disjoint_and_punctuation_boundaries_have_no_overlap(context, response):
    for vector in crosses.option_additions(features(context, response), {}):
        np.testing.assert_array_equal(vector, np.zeros(4))


def test_normalization_set_denominators_symmetry_and_independence_from_labels_and_reasons():
    value = features('ＡＢＡＢ', 'ab', state='unknown')
    value['response_role']['option_B'].update(context_subject='ab', response_subject='abab', state='aligned')
    original = deepcopy(value)
    a, b = crosses.option_additions(value, {})
    np.testing.assert_allclose(a, [.5, 1, 0, 0])
    np.testing.assert_allclose(b, [1, .5, 0, 0])
    assert value == original
    value['response_role']['option_A'], value['response_role']['option_B'] = (
        value['response_role']['option_B'], value['response_role']['option_A'])
    for option in ('option_A', 'option_B'):
        value['response_role'][option].update(reason='错误', alternative_reading='补充澄清')
    value.update(human_option='B', winner='A')
    swapped = crosses.option_additions(value, dict(human_option='A', winner='B'))
    np.testing.assert_array_equal(swapped[0], b)
    np.testing.assert_array_equal(swapped[1], a)
