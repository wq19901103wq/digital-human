"""Answer-blind few-shot features computed without a model or fitted vocabulary."""
from dataclasses import dataclass
import json

from . import features
from ..history_sources import require

VERSION = 'local_surface_identity_v1'


@dataclass(frozen=True)
class Context:
    values: dict
    tokens: frozenset
    latest_tokens: frozenset
    cutoff: float


@dataclass(frozen=True)
class Example:
    context: Context
    reply: dict
    reply_tokens: frozenset
    end: float


def context(record, *, example=False):
    view = features.context_view(record, example=example)
    messages = view['messages']
    return Context(features.context_local(record, example=example),
        frozenset(features.tokens('\n'.join(m['text'] for m in messages))),
        frozenset(features.tokens(messages[-1]['text'])), record['input_cutoff']['timestamp'])


def example(record):
    reply = features.reply_view(record)['reply']
    return Example(context(record, example=True), features.reply_local(record),
        frozenset(features.tokens('\n'.join(reply))), record['source_span']['end_timestamp'])


def overlap(left, right):
    union = left | right
    return features.bucket(len(left & right) / len(union) if union else 0,
                           (0, .01, .05, .1, .2, .4, .6, .8))


def combine(target, historical):
    """Combine independently prepared views; target answers are never an input."""
    age = target.cutoff - historical.end
    require(age > 0, 'Local ranker examples must be strictly earlier than target')
    previous, reply = historical.context, historical.reply
    row = {f'{prefix}.{key}': value for prefix, values in
           (('target', target.values), ('example_context', previous.values), ('example_reply', reply))
           for key, value in values.items()}
    for key in target.values.keys() & previous.values.keys():
        row[f'local.same_context.{key}'] = features.equal(target.values[key], previous.values[key])
    for key in target.values.keys() & reply.keys():
        row[f'local.context_reply.{key}'] = features.equal(target.values[key], reply[key])
    for key in ('chat_id', 'latest_speaker_id', 'explicit_addressee_id'):
        row[f'local.pair.{key}'] = json.dumps([target.values[key], previous.values[key]],
                                             ensure_ascii=False, separators=(',', ':'))
    row.update({
        'local.context_overlap': overlap(target.tokens, previous.tokens),
        'local.latest_overlap': overlap(target.latest_tokens, previous.latest_tokens),
        'local.reply_overlap': overlap(target.tokens, historical.reply_tokens),
        'local.age_bin': features.bucket(age, (60, 3600, 86400, 604800, 2592000, 31536000)),
    })
    return row


def assemble(groups):
    """Prepare each target once and reuse historical examples across targets."""
    rows = [None] * sum(len(group['indices']) for group in groups)
    examples = {}
    for group in groups:
        target = context(group['target'])
        for candidate, index in zip(group['candidates'], group['indices'], strict=True):
            record = candidate['example']
            key = record['id']
            if key not in examples:
                examples[key] = example(record)
            rows[index] = combine(target, examples[key])
    return rows
