"""Grounded source and attributed role for mentions without explicit speech cues.

These observations are model inputs, not attribution-error labels. Normal
corrections and paraphrases can have the same role combinations as errors.
"""
import numpy as np

from . import citation_cues as cues, identity_features as base

VERSION = 'implicit_attribution_crosses_v1'
OBSERVATIONS = (
    *(f'source_{source}_attributed_{target}'
      for source in ('self', 'other') for target in ('self', 'other', 'unknown')),
    'source_unknown',
)
FEATURE_NAMES = tuple(f'{VERSION}:{name}' for name in OBSERVATIONS)


def observation_vector(observation, context):
    active = set()
    for item in observation['mentions']:
        text = item['reply_span']
        if cues.QUOTE.search(text) or cues.SPEECH_INLINE.search(text) or cues.NESTED.search(text):
            continue
        source = cues._source(item, context)
        active.add('source_unknown' if source == 'unknown' else
                   f'source_{source}_attributed_{item["attributed_role"]}')
    return np.asarray([float(name in active) for name in OBSERVATIONS])


def option_additions(features, blind):
    context = base.build_input(blind)['context']
    return tuple(observation_vector(features['utterance_attribution'][option], context)
                 for option in ('option_A', 'option_B'))
