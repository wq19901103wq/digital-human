"""Directional subject-text retention, not semantic or ownership verdicts.

Refinements and owner changes can both preserve text. These symmetric GBDT
inputs expose that observation without reinterpreting the saved role state.
"""
import re
import unicodedata

import numpy as np


VERSION = 'cached_clarification_crosses_v1'
TITLE = '补充澄清主体保留特征'
DESCRIPTION = '追加前后主体文本双向二元组覆盖率及其与shifted的交叉输入'
ENCODING = {
    'context_subject_retained': 'shared unique bigrams / context_subject unique bigrams; empty=0',
    'response_subject_retained': 'shared unique bigrams / response_subject unique bigrams; empty=0',
    'shifted_context_subject_retained': 'context_subject_retained * (state == shifted)',
    'shifted_response_subject_retained': 'response_subject_retained * (state == shifted)',
    'normalization': 'NFKC + casefold; alphanumeric runs; no punctuation-crossing bigrams',
}
FEATURE_NAMES = tuple(name for name in ENCODING if name != 'normalization')


def _bigrams(text):
    normalized = unicodedata.normalize('NFKC', text).casefold()
    return {run[i:i+2] for run in re.findall(r'[^\W_]+', normalized)
            for i in range(len(run) - 1)}


def option_additions(features, blind):
    """Use only saved subject fields and state; no answers or rationale text."""
    result = []
    for option in ('option_A', 'option_B'):
        value = features['response_role'][option]
        context = _bigrams(value['context_subject'])
        response = _bigrams(value['response_subject'])
        shared = len(context & response)
        retained = (shared / len(context) if context else 0.,
                    shared / len(response) if response else 0.)
        shifted = value['state'] == 'shifted'
        result.append(np.asarray((*retained, *(number * shifted for number in retained)), dtype=float))
    return tuple(result)
