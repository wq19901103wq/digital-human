"""Whether a group reply continues a self-authored thread after another speaker."""
import numpy as np

from . import identity_features as base
from . import repetition_crosses as authored_text

VERSION = 'cached_self_topic_continuation_v1'
TITLE = '群聊本人话题延续特征'
DESCRIPTION = '追加一个特征，表示群聊回复以高连续性延续他人插话前有正文的本人发言'
ENCODING = {
    'self_topic_continuation': (
        'group and stance_continuity == 3 and the option has authored text and '
        'references a self message with authored text before the last other message'
    ),
}
FEATURE_NAMES = tuple(ENCODING)
INPUT_FILES = (authored_text.__file__,)


def option_additions(features, blind):
    prior_self = set()
    if blind['relationship'] == 'group':
        context = base.build_input(blind)['context']
        last_other = max((i for i, row in enumerate(context) if row['role'] == 'other'), default=-1)
        prior_self = {row['ref'] for i, row in enumerate(context)
                      if i < last_other and row['role'] == 'self'
                      and authored_text._context_body(row['text'])[1]}
    result = []
    for option in ('option_A', 'option_B'):
        refs = features['response_role'][option]['context_message_refs']
        continues = (features['base'][option]['stance_continuity'] == 3
                     and not prior_self.isdisjoint(refs)
                     and any(authored_text._body(text) for text in blind[option]))
        result.append(np.asarray([continues], dtype=float))
    return tuple(result)
