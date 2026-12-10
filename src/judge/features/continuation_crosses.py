"""Cached reference paths, not semantic ownership or continuation verdicts.

A self-authored outer message may quote somebody else. These columns describe
only which outer messages the extractor referenced; GBDT learns their effect.
"""
import numpy as np

from . import identity_features as base

VERSION = 'cached_continuation_crosses_v1'
TITLE = '本人前文引用路径特征'
DESCRIPTION = '追加他人插话前的本人外层消息引用占比及其与shifted状态的交叉输入'
ENCODING = {
    'prior_self_ref_share': 'distinct refs to self-authored outer messages before a later other message / all distinct context_message_refs; empty = 0',
    'shifted_prior_self_ref_share': 'prior_self_ref_share * (response_role.state == shifted)',
}
FEATURE_NAMES = tuple(ENCODING)


def option_additions(features, blind):
    context = base.build_input(blind)['context']
    last_other = max((i for i, row in enumerate(context) if row['role'] == 'other'), default=-1)
    prior_self = {row['ref'] for i, row in enumerate(context)
                  if row['role'] == 'self' and i < last_other}
    result = []
    for option in ('option_A', 'option_B'):
        observation = features['response_role'][option]
        refs = set(observation['context_message_refs'])
        share = len(refs & prior_self) / len(refs) if refs else 0.0
        result.append(np.asarray((share, share * (observation['state'] == 'shifted')), dtype=float))
    return tuple(result)
