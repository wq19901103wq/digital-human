"""Fixed text inputs from certified role observations, without a new extractor."""
from hashlib import sha256

import numpy as np

VERSION = 'cached_ownership_proposition_text_v1'
TEXT_FIELDS = ('context_proposition', 'response_proposition')
BUCKETS = 256
GRAM_LENGTHS = (2, 3)
ENCODING = dict(fields=list(TEXT_FIELDS), buckets_per_field=BUCKETS,
    gram_lengths=list(GRAM_LENGTHS), whitespace='remove', values='l1_normalized_counts_per_field',
    hash='sha256_first_8_bytes_big_endian_mod_buckets', corpus_fit=False,
    hypothesis='Cached proposition text adds useful information conditional on all existing inputs.',
    scope='Internal ablation only; not a certified new serving channel or production candidate.',
    empty='zero_vector', placeholders='kept_as_observed',
    limitation='Hash collisions and lexical shortcuts are possible; these are not semantic truth labels.')
FEATURE_NAMES = tuple(f'ownership_text.{field}.hash_{i:03d}'
                      for field in TEXT_FIELDS for i in range(BUCKETS))


def text_vector(text):
    """Corpus-independent encoding; empty observations convey no text evidence."""
    text = ''.join(text.split())
    vector = np.zeros(BUCKETS, dtype=float)
    for length in GRAM_LENGTHS:
        for start in range(len(text) - length + 1):
            gram = text[start:start + length].encode('utf-8')
            bucket = int.from_bytes(sha256(gram).digest()[:8], 'big') % BUCKETS
            vector[bucket] += 1
    if vector.sum():
        vector /= vector.sum()
    return vector


def option_additions(features):
    """Use neither labels, extractor verdicts/reasons, nor the opposite option."""
    return tuple(np.concatenate([text_vector(features['response_role'][option][field])
                                 for field in TEXT_FIELDS])
                 for option in ('option_A', 'option_B'))
