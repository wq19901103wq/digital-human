"""Group continuations grounded in the speaker's own earlier topic."""
import numpy as np

from . import identity_features as base
from . import repetition_crosses as authored_text

VERSION = 'cached_self_topic_continuation_v2'
TITLE = '群聊本人话题延续特征'
DESCRIPTION = '追加一个特征，表示群聊回复与插话前本人原发言属于同一命题，且角色指向一致'
ENCODING = {
    'self_topic_continuation_aligned': (
        'group and response role is aligned and cites only self-authored bodies before '
        'the last other message and the option has authored text'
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
        role = features['response_role'][option]
        refs = set(role['context_message_refs'])
        continues = (role['state'] == 'aligned' and bool(refs) and refs <= prior_self
                     and any(authored_text._body(text) for text in blind[option]))
        result.append(np.asarray([continues], dtype=float))
    return tuple(result)
