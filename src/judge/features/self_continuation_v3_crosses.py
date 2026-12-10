"""Authored text that reconnects to the last self turn after a group interruption."""
from itertools import groupby

import numpy as np

from . import clarification_crosses
from . import identity_features as base
from . import repetition_crosses as authored_text

VERSION = 'self_topic_continuation_text_v3'
TITLE = '群聊本人话题正文承接'
DESCRIPTION = '追加回复中只在插话前本人最近一轮正文出现的字对占比'
ENCODING = {
    'self_topic_exclusive_bigram_share': (
        'group only; unique candidate body bigrams shared with the last self turn '
        'but absent from the following other turn, divided by all candidate body bigrams; '
        'strip quotes, media and context headers; empty or no interruption = 0'
    ),
}
FEATURE_NAMES = tuple(ENCODING)
INPUT_FILES = (authored_text.__file__, clarification_crosses.__file__)


def _body_bigrams(bodies):
    return {gram for body in bodies for gram in clarification_crosses._bigrams(body)}


def option_additions(_features, blind):
    if blind['relationship'] != 'group':
        return np.zeros(1), np.zeros(1)
    context = base.build_input(blind)['context']
    turns = [list(rows) for _, rows in groupby(context, key=lambda row: row['role'])]
    if len(turns) < 2 or turns[-1][0]['role'] != 'other':
        return np.zeros(1), np.zeros(1)
    previous, interruption = (
        _body_bigrams(authored_text._context_body(row['text'])[1] for row in turn)
        for turn in turns[-2:]
    )
    exclusive = previous - interruption
    result = []
    for option in ('option_A', 'option_B'):
        grams = _body_bigrams(authored_text._body(text) for text in blind[option])
        result.append(np.asarray([len(grams & exclusive) / len(grams) if grams else 0.]))
    return tuple(result)
