"""Synthetic unit tests for group_strategy (no model calls, no network, no private data)."""
import json
from types import SimpleNamespace

import pytest

from src.generator import group_strategy as gs
from src.infrastructure import tracing


SYNTH_PROMPTS = {
    'read': 'SYS_READ',
    'plan_prompt': 'SYS_PLAN',
    'first': 'SYS_FIRST',
    'wide': 'SYS_WIDE',
    'next': 'SYS_NEXT',
    'guide_old': 'GUIDE_OLD',
    'guide_live': 'GUIDE_LIVE',
    'query_suffix': ' QUERY_HINT',
    'review': 'SYS_PRIVACY',
    'select': 'SYS_SELECT',
    'recheck': 'SYS_RECHECK',
    'narrow': 'SYS_NARROW',
    'writer': 'SYS_WRITER',
    'revision': ' REVISION_HINT',
}


def make_cfg(**overrides):
    cfg = dict(
        enabled=True, wall_budget_seconds=90, threshold=0.015, edits=3,
        base_gen_ref='g-synth', judge_ref='j-synth', judge_config_sha256='0' * 64,
        self_name='本人', model=dict(model='synthetic-model', timeout_seconds=60, max_tokens=1000, temperature=0),
        prompts=dict(SYNTH_PROMPTS), memory=dict(account='acct1', history_db='/nonexistent', chat_aliases={}),
    )
    cfg.update(overrides)
    return cfg


def make_row():
    context = [
        dict(sender='成员甲', text='我们今晚讨论方案', is_self=False, timestamp=1700000000),
        dict(sender='本人', text='好啊', is_self=True, timestamp=1700000010),
        dict(sender='成员甲', text='你有什么想法', is_self=False, timestamp=1700000020),
    ]
    return dict(case_id='case-synth-1', chat_name='合成群', chat_type='group',
                source_chat_id='syn-raw-1', context=context, input_cutoff=dict(timestamp=1700000030),
                source_span=dict(chat_id='group:acct1:syn-raw-1'))


def make_t_body():
    second = ('<style_examples>示例</style_examples>\n<skill>技巧</skill>\n'
              '<force_reply>按规则作答。</force_reply>')
    return dict(system='SYS_BASE<output_schema>schema', messages=[dict(role='user', content=second)])


def good_draft(text='我觉得这个方案可行'):
    return json.dumps(dict(keep=False, replies=[text], source='C1', evidence='讨论', phrase='方案'),
                      ensure_ascii=False)


def happy_chat(plan_scores, state):
    def chat(turns, timeout_s):
        sys0 = turns[0]['content']
        if sys0.startswith('SYS_READ'):
            return json.dumps(dict(situation='日常讨论', roles='朋友交流', open='聊方案'), ensure_ascii=False)
        if sys0.startswith('SYS_FIRST'):
            return json.dumps(dict(keep=[]), ensure_ascii=False)
        if sys0.startswith('SYS_WIDE'):
            return json.dumps(dict(searches=[dict(tool='history', query='方案')]), ensure_ascii=False)
        if sys0.startswith('SYS_NEXT'):
            return json.dumps(dict(keep=['1.1']), ensure_ascii=False)
        if sys0.startswith('SYS_PLAN'):
            return json.dumps(dict(topics=[dict(target=1, topic='聊方案角度', keep=['1.1'])]), ensure_ascii=False)
        if 'SYS_WRITER' in sys0:
            idx = state.get('draft_n', 0)
            state['draft_n'] = idx + 1
            text = f'新方案版本{idx}'
            return good_draft(text)
        raise AssertionError('unexpected system prompt: ' + sys0[:40])
    return chat


def test_valid_stage_and_privacy():
    assert gs.valid_stage('read', dict(situation='a', roles='b', open='c'), {})
    assert not gs.valid_stage('read', dict(situation=''), {})
    assert gs.valid_stage('privacy1', dict(terms=['公开']), {})
    assert not gs.valid_stage('privacy1', dict(terms=['x'] * 6), {})
    assert gs.valid_stage('wide', dict(searches=[dict(tool='wiki', query='量子')]), {})
    assert not gs.valid_stage('wide', dict(searches=[dict(tool='bad', query='量子')]), {})
    assert gs.valid_stage('pick0', dict(tool='self', query=''), dict(ids=[], left=3))
    assert gs.valid_stage('pickNext0', dict(keep=['1.1']), dict(ids={'1.1'}, left=1))
    assert not gs.valid_stage('pickNext0', dict(tool='web', query='x'), dict(ids=set(), left=0))
    # Privacy: public terms only, no private marker or names
    assert gs.GroupStrategyRunner.approved_terms('上海交通大学 专业', ['上海', '交通大学'], set())
    assert not gs.GroupStrategyRunner.approved_terms('个人微信号 12345', ['微信号'], set())
    assert not gs.GroupStrategyRunner.approved_terms('张三 住址', ['住址'], {'张三'})


def test_happy_path_pass_first_draft():
    state = {}
    eng = gs.GroupStrategyEngine(
        make_cfg(), chat_fn=happy_chat(None, state),
        score_fn=lambda row, draft, t: 0.42,
        mem_search=lambda tool, q, row: [dict(text='旧聊天材料')],
    )
    replies, info = eng.run(make_row(), make_t_body(), ['原Base稿'], deadline=10**9)
    assert replies == ['新方案版本0']
    assert info['route'] == 'pass' and info['budget_hit'] is False and info['attempts_n'] == 1
    assert info['best_score'] == 0.42


def test_revision_passes_after_first_below_threshold():
    state = {}
    scores = iter([0.01, 0.3])
    eng = gs.GroupStrategyEngine(
        make_cfg(), chat_fn=happy_chat(None, state),
        score_fn=lambda row, draft, t: next(scores),
        mem_search=lambda tool, q, row: [dict(text='旧聊天材料')],
    )
    replies, info = eng.run(make_row(), make_t_body(), ['原Base稿'], deadline=10**9)
    assert replies == ['新方案版本1']
    assert info['route'] == 'pass' and info['selected_n'] == 1 and info['attempts_n'] == 2


def test_budget_exceeded_returns_best_partial_draft():
    fake_clock = [1000.0]
    state = {'draft_n': 0, 'scores': iter([0.01, 0.012])}

    def chat(turns, timeout_s):
        if 'SYS_WRITER' in turns[0]['content']:
            n = state['draft_n']
            state['draft_n'] = n + 1
            return good_draft(f'方案部分稿{n}')
        return happy_chat(None, {}) (turns, timeout_s)

    def score(row, draft, t):
        fake_clock[0] += 44.0
        return next(state['scores'])

    eng = gs.GroupStrategyEngine(
        make_cfg(), chat_fn=chat, clock=lambda: fake_clock[0], score_fn=score,
        mem_search=lambda tool, q, row: [dict(text='旧聊天材料')],
    )
    base = ['原Base稿']
    replies, info = eng.run(make_row(), make_t_body(), base, deadline=fake_clock[0] + 90)
    assert info['budget_hit'] is True and info['route'] == 'best_budget'
    assert replies == ['方案部分稿1']
    assert info['attempts_n'] == 2


def test_budget_before_any_score_returns_base():
    fake_clock = [100.0]

    def chat(turns, timeout_s):
        fake_clock[0] += 20.0
        return happy_chat(None, {}) (turns, timeout_s)

    eng = gs.GroupStrategyEngine(
        make_cfg(), chat_fn=chat, clock=lambda: fake_clock[0],
        score_fn=lambda row, draft, t: 0.9,
        mem_search=lambda tool, q, row: [dict(text='旧聊天材料')],
    )
    base = ['原Base稿']
    replies, info = eng.run(make_row(), make_t_body(), base, deadline=fake_clock[0] + 50)
    assert info['budget_hit'] is True and info['route'] == 'keep_budget'
    assert replies == base


def test_unlimited_wall_budget_never_cuts_off():
    fake_clock = [1000.0]
    state = {}

    def chat(turns, timeout_s):
        fake_clock[0] += 300.0
        assert timeout_s == 60, timeout_s  # base model timeout from make_cfg, unclamped when no wall budget
        return happy_chat(None, {}) (turns, timeout_s)

    cfg = make_cfg(wall_budget_seconds=None)
    eng = gs.GroupStrategyEngine(
        cfg, chat_fn=chat, clock=lambda: fake_clock[0],
        score_fn=lambda row, draft, t: 150.0 and 0.5,
        mem_search=lambda tool, q, row: [dict(text='旧聊天材料')],
    )
    base = ['原Base稿']
    replies, info = eng.run(make_row(), make_t_body(), base, deadline=None)
    assert info['budget_hit'] is False and info['route'] == 'pass'
    assert replies == ['新方案版本0']


def test_stage_invalid_falls_back_to_base():
    def bad_chat(turns, timeout_s):
        return 'not-json'

    eng = gs.GroupStrategyEngine(make_cfg(), chat_fn=bad_chat)
    base = ['原Base稿']
    replies, info = eng.run(make_row(), make_t_body(), base, deadline=10**9)
    assert replies == base and info['route'] == 'keep_invalid' and info['failed_stage'] == 'read'


def _fake_runtime():
    emitted = []

    def generate(case, forced_reply=False, review_prompt=None):
        with tracing.step('llm', {'protocol': 'anthropic', 'body': {
                'messages': [
                    dict(role='system', content='SYS_BASE'),
                    dict(role='user', content='<style_examples>例</style_examples>\n'
                                        '<skill>技</skill>\n<force_reply>回</force_reply>'),
                ]}}) as ev:
            ev['response'] = {'text': '{}'}
        emitted.append(forced_reply)
        return dict(replies=['Base线上草稿'], latency_ms=120.0, extra='keep')

    runtime = SimpleNamespace(generator=SimpleNamespace(generate=generate), binding={'generator': 'g-base'})
    return runtime, emitted


def test_hook_disabled_and_private_unchanged(monkeypatch):
    runtime, emitted = _fake_runtime()
    called = []
    monkeypatch.setattr(gs, '_engine_for', lambda cfg: called.append(1))

    monkeypatch.setattr(gs, '_config_for', lambda p: {'enabled': False})
    case = dict(make_row(), chat_type='group')
    out = gs.generate_group_draft(runtime, case)
    assert out['replies'] == ['Base线上草稿'] and called == []

    monkeypatch.setattr(gs, '_config_for', lambda p: {'enabled': True, 'wall_budget_seconds': 90})
    priv = dict(make_row(), chat_type='private')
    out_priv = gs.generate_group_draft(runtime, priv)
    assert out_priv['replies'] == ['Base线上草稿'] and called == []


def test_hook_all_groups_and_fallback_on_engine_error(monkeypatch, tmp_path):
    runtime, emitted = _fake_runtime()
    log_file = tmp_path / 'metrics.jsonl'
    cfg = make_cfg(enabled=True, wall_budget_seconds=90, log_path=str(log_file))
    monkeypatch.setattr(gs, '_config_for', lambda p: cfg)

    class FakeEngine:
        def run(self, row, t_body, base, deadline, ds_index=0):
            assert ds_index == 0 and base == ['Base线上草稿']
            return ['群策略候选稿'], dict(route='pass', budget_hit=False, attempts_n=1)

    monkeypatch.setattr(gs, '_engine_for', lambda c: FakeEngine())
    for cid in ('group-A', 'group-B', 'group-C'):
        case = dict(make_row(), case_id=cid, source_chat_id=cid, chat_type='group')
        binding_before = dict(runtime.binding)
        out = gs.generate_group_draft(runtime, case)
        assert out['replies'] == ['群策略候选稿'] and out['extra'] == 'keep'
        assert runtime.binding == binding_before

    lines = log_file.read_text().splitlines()
    assert len(lines) == 3
    for line in lines:
        assert '群策略候选稿' not in line and '我们今晚讨论方案' not in line
        rec = json.loads(line)
        assert rec['route'] == 'pass' and rec['changed'] is True

    class BrokenEngine:
        def run(self, *a, **kw):
            raise RuntimeError('internal failure')

    monkeypatch.setattr(gs, '_engine_for', lambda c: BrokenEngine())
    out_err = gs.generate_group_draft(runtime, make_row())
    assert out_err['replies'] == ['Base线上草稿']
