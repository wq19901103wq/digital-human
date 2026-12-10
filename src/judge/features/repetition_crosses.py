"""Authored-body repetition sources, not quality or human/AI verdicts."""
import re
import unicodedata

import numpy as np

from . import identity_features as base

VERSION = 'authored_body_repetition_v1'
TITLE = '复读来源特征'
DESCRIPTION = '追加本人旧话重复、仅跟读他人、其中多人已说过的原文气泡占比'
ENCODING = {
    'self_body_repeat_share': 'bubbles matching a self-authored context body / nonempty authored textual candidate bubbles; empty=0',
    'other_only_body_repeat_share': 'bubbles matching an other-authored context body but no self body / same denominator',
    'multi_other_body_repeat_share': 'other-only matches from at least two distinct identifiable speakers / same denominator',
    'normalization': 'NFKC + casefold + collapsed whitespace; preserve punctuation/negation/symbols; remove balanced quote spans and known media placeholders; context headers only; self takes precedence',
}
FEATURE_NAMES = tuple(name for name in ENCODING if name != 'normalization')
_HEADER = re.compile(r'^(?P<speaker>[^\n]+?)[（(]\d{4}-\d{2}-\d{2} \d{2}:\d{2}(?::\d{2})?[）)][:：]\s*')
_ROSTER_ID = re.compile(r'^P\d+(?=\s|$)')
_QUOTE = re.compile(r'\[引用(?:\s|[:：])')
_MEDIA = re.compile(r'\[(?:图片|视频|语音|文件|动画表情|表情|image|video|audio)\]')


def _body(text):
    text = unicodedata.normalize('NFKC', text).casefold()
    pieces, offset = [], 0
    while match := _QUOTE.search(text, offset):
        pieces.append(text[offset:match.start()])
        end, depth = match.start() + 1, 1
        while end < len(text) and depth:
            depth += (text[end] == '[') - (text[end] == ']')
            end += 1
        offset = end
    pieces.append(text[offset:])
    return ' '.join(_MEDIA.sub('', ''.join(pieces)).split())


def _context_body(text):
    match = _HEADER.match(text)
    if not match:
        return None, _body(text)
    speaker = match['speaker'].strip()
    roster = _ROSTER_ID.match(speaker)
    identity = ('roster', roster[0]) if roster else ('name', ' '.join(
        unicodedata.normalize('NFKC', speaker).casefold().split()))
    return identity, _body(text[match.end():])


def option_additions(features, blind):
    self_bodies, other_bodies = set(), {}
    for row in base.build_input(blind)['context']:
        speaker, body = _context_body(row['text'])
        if not body:
            continue
        if row['role'] == 'self':
            self_bodies.add(body)
        else:
            speakers = other_bodies.setdefault(body, set())
            if speaker is not None:
                speakers.add(speaker)
    result = []
    for option in ('option_A', 'option_B'):
        bodies = [body for text in blind[option] if (body := _body(text))]
        counts = np.zeros(3, dtype=float)
        for body in bodies:
            if body in self_bodies:
                counts[0] += 1
            elif body in other_bodies:
                counts[1] += 1
                counts[2] += len(other_bodies[body]) >= 2
        result.append(counts / len(bodies) if bodies else counts)
    return tuple(result)
