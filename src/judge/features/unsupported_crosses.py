"""Cached fact-risk interactions; observations do not establish factual errors."""
import numpy as np

VERSION = 'cached_unsupported_crosses_v1'
TITLE = '无支持细节交叉特征'
DESCRIPTION = '追加无支持信号与具体程度、未说明事实依赖与具体程度、无支持信号与贴题自然度三组交叉输入'
ENCODING = {
    'unsupported_specificity': 'unsupported_fact_signal * specificity / 9',
    'unstated_specificity': 'depends_on_unstated_fact * specificity / 3',
    'unsupported_fluent_context': 'unsupported_fact_signal * context_fit * conversational_naturalness / 27',
}
FEATURE_NAMES = tuple(ENCODING)


def option_additions(features, blind):
    """Encode each side identically; GBDT learns their effect without overrides."""
    result = []
    for option in ('option_A', 'option_B'):
        value = features['base'][option]
        unsupported, specific, fit, natural = (float(value[name]) / 3 for name in
            ('unsupported_fact_signal', 'specificity', 'context_fit', 'conversational_naturalness'))
        result.append(np.asarray((unsupported * specific,
            float(value['depends_on_unstated_fact']) * specific,
            unsupported * fit * natural), dtype=float))
    return tuple(result)
