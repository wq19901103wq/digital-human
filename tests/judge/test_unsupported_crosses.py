"""Fact-risk inputs stay symmetric and never treat missing context as a verdict."""
from copy import deepcopy

import numpy as np

from src.judge.features import unsupported_crosses as crosses


def test_fact_interactions_preserve_option_symmetry_without_using_answer_labels():
    features = dict(base=dict(
        option_A=dict(unsupported_fact_signal=3, specificity=2, context_fit=3,
                      conversational_naturalness=3, depends_on_unstated_fact=True),
        option_B=dict(unsupported_fact_signal=0, specificity=3, context_fit=3,
                      conversational_naturalness=3, depends_on_unstated_fact=False)))
    original = deepcopy(features)
    a, b = crosses.option_additions(features, dict(human_option='A'))
    np.testing.assert_allclose(a, [2/3, 2/3, 1])
    np.testing.assert_array_equal(b, [0, 0, 0])
    swapped = dict(base=dict(option_A=features['base']['option_B'], option_B=features['base']['option_A']))
    reverse = crosses.option_additions(swapped, dict(human_option='A', winner='A'))
    np.testing.assert_array_equal(reverse[0], b)
    np.testing.assert_array_equal(reverse[1], a)
    assert features == original


def test_unstated_dependency_remains_observable_when_unsupported_signal_is_zero():
    value = dict(unsupported_fact_signal=0, specificity=3, context_fit=3,
                 conversational_naturalness=3, depends_on_unstated_fact=True)
    vectors = crosses.option_additions(dict(base=dict(option_A=value, option_B=value)), {})
    for vector in vectors:
        np.testing.assert_array_equal(vector, [0, 1, 0])
