"""Cached role/fact interactions for an offline GBDT comparison."""
import numpy as np

VERSION = 'cached_ownership_crosses_v1'
FEATURE_NAMES = (
    'shifted_unsupported_fact',
    'shifted_unstated_fact',
    'shifted_low_context_fit',
    'shifted_low_addressee_fit',
)


def option_additions(features):
    """Supply observations, without treating unknown ownership as an error."""
    vectors = []
    for option in ('option_A', 'option_B'):
        value = features['base'][option]
        shifted = float(features['response_role'][option]['state'] == 'shifted')
        vectors.append(shifted * np.asarray((float(value['unsupported_fact_signal']) / 3,
            float(value['depends_on_unstated_fact']), 1-float(value['context_fit']) / 3,
            1-float(value['addressee_fit']) / 3), dtype=float))
    return tuple(vectors)
