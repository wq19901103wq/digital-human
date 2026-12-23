from math import log
from types import SimpleNamespace

import numpy as np
import pytest

from src.generator.fewshot.context_examples import (
    ContextGenerator, ContextIndex, admission, compact, followup, messages, offline_factory, peer_bonus,
    same_peer, select,
)
from src.generator.generator import ReplyGenerator
from src.generator.history import HistoryError
from src.data.history.sources import Message


def test_admission_and_whole_draft_selection():
    for mode, count in [('one', 1), ('two', 2), ('three', 3), ('first', 1), ('gate', 2), ('dynamic', 2)]:
        assert admission(mode, [2, log(4), -1]) == count
        assert admission(mode, []) == 0
    assert admission('dynamic', [-1, -2]) == 1
    assert admission('dynamic50', [1, 0]) == 2
    assert admission('first50', [0, -1]) == 1
    assert admission('gate50', [-1, -2]) == 0
    assert admission('gate', [1, -2]) == 0
    assert admission('first', [1, -2]) == 0
    assert select('logical', [2, 2, 0], []) == 0
    assert select('mixed', [-2, -log(4), 0], [8, 4, 3]) == 1
    assert select('mixed', [-2, -3], [0, 5]) == 0
    assert offline_factory({}, None, None) is ReplyGenerator
    with pytest.raises(HistoryError):
        offline_factory(dict(retriever=dict(candidate_scope={})), None, None)


def test_visible_history_only():
    msg = lambda n: Message('a', 'test', False, n, str(n), 'private', 'demo', 'test')
    history = SimpleNamespace(chats={'a': list(map(msg, [1, 2, 3, 4, 5, 6, 7, 21]))},
                              segmentation=dict(context_gap_seconds=10))
    def tail(end=2, cutoff=30, blocked=()):
        row = dict(source_span=dict(chat_id='a', end_timestamp=end, end=end))
        return [x['timestamp'] for x in followup(history, row, cutoff, blocked)]
    assert tail() == [3, 4, 5, 6]
    assert tail(cutoff=4) == [3]
    assert tail(blocked={'4'}) == [3]
    assert tail(7) == []
    assert compact('<message sender="A" identity="其他人">a\nb</message>') == '[其他人] A: a\n  b'


@pytest.mark.parametrize('mask', [False, True])
def test_three_examples_mask_numbers_after_including_followups(monkeypatch, mask):
    from src.generator.fewshot import context_examples as examples
    gen = ContextGenerator.__new__(ContextGenerator)
    gen.mode, gen.mask_numbers, gen._history_sources = 'three', mask, None
    rows = [dict(id=k) for k in 'abcd']
    gen.index = SimpleNamespace(before=15, retrieve=lambda *args: (rows, []))
    gen.scorer = SimpleNamespace(score=lambda inputs: [2, 3, -2, -1])
    phone = '139' + '0' * 8
    document = '999999' + '20000101' + '000X'
    raw = f'{phone} 20万 <historical_followup>{document} +86 139-0000-0000</historical_followup>'
    monkeypatch.setattr(examples, 'followup', lambda *args: [])
    monkeypatch.setattr(examples, 'render', lambda gen, selected, tails, group:
                        (raw, [row['id'] for row in selected]))
    observed = {}
    monkeypatch.setattr(examples.tracing, 'note', lambda key, values: observed.update(values))
    block = gen._style_block(dict(case_id='q', context=[], chat_type='group',
                                  context_message_ids=[], reply_message_ids=[], input_cutoff=dict(timestamp=10)))
    assert observed['selected_ids'] == ['b', 'a', 'd']
    assert observed['rendered'] == block
    assert block == ('[手机号] 20万 <historical_followup>[证件号] [手机号]</historical_followup>' if mask else raw)


def test_top_k_never_shows_overlapping_or_future_rows():
    case = dict(chat_type='private', source_span=dict(chat_id='same'), history_excluded_chat_ids=['other'],
                context_message_ids=['q'], reply_message_ids=['target'], input_cutoff=dict(timestamp=10))
    def row(key, end=5, chat='same', mid=None):
        return dict(id=key, reply=[key], context_message_ids=[mid or key], reply_message_ids=[key],
                    source_provenance='before_automation_cutoff', annotation_scope='example_only',
                    relationship='private', source_span=dict(end_timestamp=end, chat_id=chat))
    rows = [row('future', 11), row('same-second', 10), row('answer', mid='target'),
            row('visible', mid='q'), row('holdout', chat='other'), row('banned'), row('ok')]
    lookup = {r['id']: r for r in rows}
    index = ContextIndex.__new__(ContextIndex)
    index.bank = np.ones((len(rows), 1))
    index.ids = list(lookup)
    index.chats = np.array([r['source_span']['chat_id'] for r in rows])
    index.kinds = np.array(['private'] * len(rows))
    index.ends = np.array([r['source_span']['end_timestamp'] for r in rows])
    index.pool = 'pool'
    index.seal = SimpleNamespace(check=lambda: None)
    index.encode = lambda context: np.ones(1)
    session = SimpleNamespace(reference_examples=lambda keys: [lookup[k] for k in keys],
                              render_selected=lambda rs, max_chars: ('', [r['id'] for r in rs]))
    gen = SimpleNamespace(_history_sources=SimpleNamespace(hashes={'fewshot_pool.jsonl': 'pool'}),
                          _retriever=session, _budget=1000)
    selected, states = index.retrieve(gen, case, [], {'q', 'target'}, 10, {'banned'})
    assert [r['id'] for r in selected] == ['ok']
    assert states == [dict(messages=[], draft=['ok'])]


def test_peer_and_recent_recall_share_slots_and_keep_all_filters():
    def msg(sender):
        return dict(sender=sender, text='hi', is_self=False)

    def row(key, chat='other', end=5, sender='B'):
        return dict(id=key, reply=[key], context_messages=[msg(sender)], context_message_ids=[key],
                    reply_message_ids=[key + '-reply'], annotation_scope='example_only', relationship='group',
                    source_provenance='before_automation_cutoff', source_span=dict(chat_id=chat, end_timestamp=end))

    case = dict(chat_type='group', source_span=dict(chat_id='room'), context=[msg('A')],
                input_cutoff=dict(timestamp=100), context_message_ids=['overlap'], reply_message_ids=['answer'])
    normal = [row(str(i)) for i in range(20)]
    extra = [row('other-sender', 'room'), row('namesake', 'another', sender='A'),
             row('future', 'room', 100, 'A'), row('excluded', 'room', 99, 'A'),
             row('overlap', 'room', 99, 'A'), row('both', 'room', 95, 'A'),
             row('duplicate', 'room', 94, 'A'), row('peer', 'room', 1, 'A'), row('recent', end=90)]
    lookup = {r['id']: r for r in normal + extra}
    lookup['duplicate']['reply'] = ['both']
    index = ContextIndex.__new__(ContextIndex)
    index.ids = list(lookup)
    index.pool = 'pool'
    index.seal = SimpleNamespace(check=lambda: None)
    index.bank = np.ones((len(lookup), 1))
    index.encode = lambda _: np.ones(1)
    index.chats = np.array([r['source_span']['chat_id'] for r in lookup.values()])
    index.ends = np.array([r['source_span']['end_timestamp'] for r in lookup.values()])
    index.kinds = np.array(['group'] * len(lookup))
    session = SimpleNamespace(reference_examples=lambda keys: [lookup[k] for k in keys],
                              render_selected=lambda rs, max_chars: ('', [r['id'] for r in rs]))
    gen = SimpleNamespace(_history_sources=SimpleNamespace(hashes={'fewshot_pool.jsonl': 'pool'}),
                          _retriever=session, _budget=1000, peer_window=10)
    rows, states = index.retrieve(gen, case, [], {'overlap', 'answer'}, 100, {'excluded'})
    assert [r['id'] for r in rows] == ['both', 'peer', 'recent'] + [str(i) for i in range(17)]
    assert [s['draft'] for s in states] == [r['reply'] for r in rows]
    assert peer_bonus(case, lookup['both'], 10) == pytest.approx(.325)
    assert peer_bonus(case, lookup['peer'], 10) == .25
    assert peer_bonus(case, lookup['recent'], 10) == 0
    assert not same_peer(case, lookup['namesake'])
    assert not same_peer(case, lookup['other-sender'])
    assert same_peer(dict(case, chat_type='private'), lookup['other-sender'])
    case['context'][0]['is_self'] = True
    assert not same_peer(case, lookup['both'])
    gen.peer_window = 0
    assert index.retrieve(gen, case, [], set(), 100, set())[0] == normal


def test_focus_marks_only_selected_replies_and_never_reads_followup(monkeypatch):
    from src.generator.fewshot import context_examples as examples
    gen = ContextGenerator.__new__(ContextGenerator)
    gen.mode, gen.mask_numbers, gen.focus_reply, gen.peer_window = 'three', True, True, 10
    gen._example_instruction = None
    gen._builder = SimpleNamespace(identity=SimpleNamespace(examples=lambda block, *_: block))
    gen._budget = 5000
    rows = [dict(id=key, source_span=dict(chat_id=key, end_timestamp=9)) for key in 'abcd']
    gen.index = SimpleNamespace(before=10, retrieve=lambda *args: (rows, []))
    gen.scorer = SimpleNamespace(score=lambda _: [3, 2, 1, .9])
    gen._retriever = SimpleNamespace(render_selected=lambda rs, max_chars: (
        ''.join(f'<example><context>hi</context><response>{r["id"]}</response></example>' for r in rs),
        [r['id'] for r in rs]))
    monkeypatch.setattr(examples, 'followup', lambda *args: pytest.fail('unexpected history read'))
    observed = {}
    monkeypatch.setattr(examples.tracing, 'note', lambda key, values: observed.update(values))
    case = dict(case_id='q', context=[], chat_type='private', source_span=dict(chat_id='d'),
                context_message_ids=[], reply_message_ids=[], input_cutoff=dict(timestamp=10))
    block = gen._style_block(case)
    assert observed['selected_ids'] == ['a', 'b', 'd']
    assert observed['followups'] == {'a': [], 'b': [], 'd': []}
    assert observed['bonuses']['d'] > observed['bonuses']['c']
    assert block.count('<response focus="selected">') == 3
    assert 'historical_followup' not in block and 'c</response>' not in block
    assert block.count('<context>hi</context>') == 3


def test_picker_only_observes_anonymous_context_and_complete_drafts(monkeypatch):
    gen = ContextGenerator.__new__(ContextGenerator)
    gen.mode = 'logical'
    seen = []
    def score(inputs):
        seen.extend(inputs)
        return [1, 2]
    gen.scorer = SimpleNamespace(score=score)
    gen._check_request_sources = lambda constraints: None
    options = []
    def generate(self, case, forced, **kwargs):
        options.append(kwargs)
        return dict(replies=['a'] if self.mode == 'base' else ['b', 'c'])
    monkeypatch.setattr(ReplyGenerator, 'generate', generate)
    case = dict(context=[dict(sender='example', text='hi', is_self=False)] * 10, human_reply=['hidden'])
    output = gen.generate(case, constraints='guard', review_prompt='review')
    assert len(options) == 3 and all(opt == dict(constraints='guard', review_prompt='review') for opt in options)
    assert output['replies'] == ['b', 'c']
    assert len(seen) == 2 and len(seen[0]['messages']) == 8
    assert seen[0] == dict(messages=messages(case['context']), draft=['a'])
    assert seen[1]['draft'] == ['b', 'c'] and 'hidden' not in str(seen)
