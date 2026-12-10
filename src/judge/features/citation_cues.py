"""Surface citation form crossed with saved, grounded utterance observations.

These are GBDT inputs, not correctness labels. In particular a speech pronoun
is only a lexical cue: negation, questions and hypotheticals remain possible.
No source is inferred from a proposition's subject or from an unknown span.
"""
from __future__ import annotations

import re

import numpy as np

from . import identity_features as base


NAME = 'citation_cues_v1'
OBSERVATIONS = (
    *(f'quote_source_{source}_attributed_{target}'
      for source in ('self', 'other') for target in ('self', 'other', 'unknown')),
    'quote_source_unknown',
    *(f'speech_{target}_source_{source}'
      for target in ('self', 'other') for source in ('self', 'other', 'unknown')),
    'speech_mixed_or_nested', 'no_explicit_cue', 'surface_extraction_disagreement',
)
FEATURE_NAMES = tuple(f'{NAME}:{name}' for name in OBSERVATIONS)
# Match syntax, not display names. Names inside this wrapper are not resolved to
# identities; the separately validated source and extracted role remain inputs.
QUOTE = re.compile(r'\[引用\s+[^\[\]\n：:]+[：:][^\[\]]*\]')
# Chinese normally has no word boundaries. These are lexical cues, including
# embedded/negated/hypothetical usages, not a parser's claim of attribution.
SPEECH_INLINE = re.compile(
    r'(?P<role>我|你|您)'
    r'(?:\s*(?:刚才|刚刚|之前|以前|当时|上次|早就|不是|曾经|已经|刚|还|也|就|都|没|没有|不是还)){0,3}'
    r'\s*(?:说|讲|提到|提过|问|写|表示)')
NESTED = re.compile(r'[“”「」『』"]|(?:他|她|他们|她们)(?:刚才|之前|曾经|也|还)?(?:说|讲|问)')


def _source(item, context):
    if item['source_kind'] != 'direct' or not item['source_span'].strip():
        return 'unknown'
    matches = [row for row in context if item['source_span'] in row['text']]
    roles = {row['role'] for row in matches}
    # A source inside an explicit quotation is not the enclosing sender's speech.
    if any(any(item['source_span'] in quoted.group() for quoted in QUOTE.finditer(row['text']))
           for row in matches):
        return 'unknown'
    return next(iter(roles)) if len(roles) == 1 and roles <= {'self', 'other'} else 'unknown'


def observation_vector(observation, context):
    """Consume already parsed observations; do not inspect labels or reasons."""
    active = set()
    for item in observation['mentions']:
        text = item['reply_span']
        source = _source(item, context)
        quotes = list(QUOTE.finditer(text))
        if quotes:
            active.add('quote_source_unknown' if source == 'unknown' else
                       f'quote_source_{source}_attributed_{item["attributed_role"]}')
        # Quoted first person belongs to the quotation, not to the reply author.
        prose = QUOTE.sub('', text)
        cues = {'self' if match['role'] == '我' else 'other'
                for match in SPEECH_INLINE.finditer(prose)}
        if cues and (len(cues) > 1 or NESTED.search(prose)):
            active.add('speech_mixed_or_nested')
        elif cues:
            target = next(iter(cues))
            active.add(f'speech_{target}_source_{source}')
            if item['attributed_role'] in ('self', 'other') and item['attributed_role'] != target:
                active.add('surface_extraction_disagreement')
        elif not quotes:
            active.add('no_explicit_cue')
    return np.asarray([float(name in active) for name in OBSERVATIONS])


def option_additions(features, blind):
    context = base.build_input(blind)['context']
    return tuple(observation_vector(features['utterance_attribution'][option], context)
                 for option in ('option_A', 'option_B'))
