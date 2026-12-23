from math import log
from types import SimpleNamespace

import numpy as np
import pytest

from src.generator.fewshot.context_examples import (
    ContextGenerator, ContextIndex, admission, compact, followup, messages, offline_factory, peer_bonus,
    same_peer, select, supplemental_recall,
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
    gen.policy = 'context_jev_v2'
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


@pytest.mark.parametrize('kind,limit,expected', [
    ('group', '', 'abd'), ('private', '', 'abc'), ('group', 'd', 'abc'), ('group', 'c', 'ab'),
])
def test_third_coverage_preserves_context_and_budget(monkeypatch, kind, limit, expected):
    from src.generator.fewshot import context_examples as examples
    options = dict(skip_terms='杂音', skip_initial='', skip_final='')
    with pytest.raises(HistoryError):
        examples.coverage_options(dict(mode='two', third_coverage=options))
    gen = ContextGenerator.__new__(ContextGenerator)
    gen.third_coverage = examples.coverage_options(dict(mode='three', third_coverage=options))
    gen.policy, gen.mode, gen.mask_numbers = 'context_jev_v1', 'three', False
    gen.index, gen._history_sources = SimpleNamespace(before=20), None
    rows = [dict(id=k, reply=[txt], context_messages=[]) for k, txt in
            zip('abcdef', ['公园', '游泳', '公园 杂音', '开门', '开门', '开门 票价'])]
    ranked = [(6-i, r) for i, r in enumerate(rows)]
    gen._rank_examples = lambda *args: (ranked, {})
    monkeypatch.setattr(examples, 'followup', lambda _, r, *args: [dict(message_id=r['id'])])

    def show(_, selected, tails, group):
        ids = [r['id'] for r in selected if r['id'] != limit]
        return ''.join(ids), ids
    monkeypatch.setattr(examples, 'render', show)
    observed = {}
    monkeypatch.setattr(examples.tracing, 'note', lambda key, values: observed.update(values))
    case = dict(case_id='q', context=[dict(text='公园 游泳 开门 票价 杂音')], chat_type=kind,
                context_message_ids=[], reply_message_ids=[], input_cutoff=dict(timestamp=10))
    assert gen._style_block(case) == expected
    assert observed['followups'] == {k: [k] for k in expected}
    assert [k for k, _ in observed['ranked']] == list('abcdef')
    assert examples.coverage_rank([dict(text='杂音')], ranked, options) == 2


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
                          _retriever=session, _budget=1000, policy='context_jev_v2')
    selected, states = index.retrieve(gen, case, [], {'q', 'target'}, 10, {'banned'})
    assert [r['id'] for r in selected] == ['ok']
    assert states == [dict(messages=[], draft=['ok'])]


def test_peer_and_recent_recall_share_slots_and_keep_all_filters(monkeypatch):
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
                          _retriever=session, _budget=1000, peer_window=10, policy='context_jev_v1')
    rows, states = index.retrieve(gen, case, [], {'overlap', 'answer'}, 100, {'excluded'})
    assert [r['id'] for r in rows] == ['both', 'peer', 'recent'] + [str(i) for i in range(17)]
    assert [s['draft'] for s in states] == [r['reply'] for r in rows]
    gen.policy = 'context_jev_v2'
    rows, states = index.retrieve(gen, case, [], {'overlap', 'answer'}, 100, {'excluded'})
    assert [r['id'] for r in rows] == ['both', 'duplicate'] + [str(i) for i in range(18)]
    assert states[0] == states[1]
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
    case['context'][0]['is_self'] = False
    case['input_cutoff']['timestamp'] = 86490
    gen.policy = 'context_jev_v1'
    gen.supplemental = supplemental_recall(dict(supplemental_recall=dict(peer=2, recent=2, days=1)))
    observed = {}
    monkeypatch.setattr('src.generator.fewshot.context_examples.tracing.note', observed.__setitem__)
    rows, states = index.retrieve(gen, case, [], {'overlap', 'answer'}, 100, {'excluded'})
    assert rows[:20] == normal
    assert [r['id'] for r in rows[20:]] == ['both', 'peer', 'recent']
    assert observed['supplemental_recall'] == dict(semantic=[r['id'] for r in normal],
                                                  peer=['both', 'peer'], recent=['recent'])
    assert [s['draft'] for s in states] == [r['reply'] for r in rows]
    gen.policy = 'context_jev_v2'
    rows, _ = index.retrieve(gen, case, [], {'overlap', 'answer'}, 100, {'excluded'})
    assert [r['id'] for r in rows[20:]] == ['both', 'duplicate', 'recent']
    assert 'namesake' not in observed['supplemental_recall']['peer']


def test_supplemental_recall_preserves_score_batch_and_ranks_together():
    gen = ContextGenerator.__new__(ContextGenerator)
    rows = [dict(id=str(i)) for i in range(24)]
    calls = []
    gen.index = SimpleNamespace(retrieve=lambda *a: (rows, list(range(24))))
    gen.scorer = SimpleNamespace(score=lambda batch: calls.append(batch) or batch)
    ranked, bonuses = gen._rank_examples(dict(context=[]), set(), 0, set())
    assert calls == [list(range(20)), list(range(20, 24))]
    assert ranked[0] == (23, rows[23]) and not bonuses
    assert supplemental_recall({}) is None
    for extra in [None, {}, dict(peer=True, recent=2, days=1), dict(peer=1, recent=2, days=0),
                  dict(peer=1, recent=-1, days=1)]:
        with pytest.raises(HistoryError):
            supplemental_recall(dict(supplemental_recall=extra))
    with pytest.raises(HistoryError):
        supplemental_recall(dict(peer_recent_days=1, supplemental_recall=dict(peer=1, recent=1, days=1)))


def test_focus_marks_only_selected_replies_and_never_reads_followup(monkeypatch):
    from src.generator.fewshot import context_examples as examples
    gen = ContextGenerator.__new__(ContextGenerator)
    gen.mode, gen.mask_numbers, gen.focus_reply, gen.peer_window = 'three', True, True, 10
    gen.policy = 'context_jev_v2'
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


def test_two_admissions_share_only_one_questions_ranking(monkeypatch):
    from src.generator.fewshot import context_examples as examples
    gen = ContextGenerator.__new__(ContextGenerator)
    gen.mode, gen.policy = 'mixed', 'context_jev_v2'
    gen.mask_numbers, gen.focus_reply = False, True
    gen._check_request_sources = lambda _: None
    calls, rendered = [], []
    seal = SimpleNamespace(check=lambda: None)

    def retrieve(branch, case, messages, blocked, cutoff, excluded):
        calls.append((case['case_id'], blocked, cutoff, excluded))
        return [dict(id='a'), dict(id='b')], ['rank']

    def score(inputs, *question):
        if inputs == ['rank']:
            calls.append('rank')
            return [3, 2]
        return [0, 1, 2]

    def generate(branch, case, forced, **options):
        if branch.mode == 'base':
            return dict(replies=['base'])
        block = branch._style_block(case, constraints=options['constraints'])
        rendered.append(block)
        return dict(replies=[block])

    gen.index = SimpleNamespace(before=20, retrieve=retrieve, seal=seal)
    gen.scorer = SimpleNamespace(score=score, seal=seal)
    monkeypatch.setattr(ReplyGenerator, 'generate', generate)
    monkeypatch.setattr(examples, 'render', lambda gen, rows, *_: (''.join(r['id'] for r in rows), []))
    for key in ('q1', 'q2'):
        case = dict(case_id=key, context=[], context_message_ids=[key], reply_message_ids=['hidden'],
                    input_cutoff=dict(timestamp=12), chat_type='private')
        assert gen.generate(case, constraints=SimpleNamespace(excluded_ids={'skip'}))['replies'] == ['ab']
    assert calls == [item for key in ('q1', 'q2')
                     for item in ((key, {key, 'hidden'}, 12, {key, 'skip'}), 'rank')]
    assert rendered == ['a', 'ab', 'a', 'ab']


def test_context_ranking_rejects_unloaded_adapter():
    policy = dict(policy='context_jev_v2', mode='mixed', resources=dict(adapter='unused'))
    with pytest.raises(HistoryError, match='base JEV'):
        offline_factory(dict(retriever=dict(candidate_scope=policy)), None, None)


def test_base_scorer_traces_actual_questions_on_cache_hits(monkeypatch, tmp_path):
    import json
    from src.generator.fewshot import context_scores as scores
    from src.infrastructure.config import sha256_file

    program = tmp_path / 'jev_style_decision_mlx.py'
    program.write_text('')
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps(dict(files={program.name: dict(sha256=sha256_file(program))})))
    release = sha256_file(manifest)
    scorer = scores.Scorer(dict(model=tmp_path, python='unused', model_sha256=release), release, tmp_path)
    events = []
    monkeypatch.setattr(scores.tracing, 'note', lambda key, data: events.append(data))
    monkeypatch.setattr(scorer.worker, 'request', lambda cmd, request: [[1.]])
    for question in (scores.LOGIC, scores.STYLE, scores.LOGIC):
        assert scorer.score([{}], question) == [1.]
    assert scorer.cache.counts['computed'] == 2
    assert scorer.cache.counts['resumed'] == 1
    assert events[0] == events[2] and events[0]['question_sha256'] != events[1]['question_sha256']
    assert all(event['release'] == release and event['adapter'] is None for event in events)
