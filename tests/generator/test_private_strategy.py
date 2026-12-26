"""Synthetic unit tests for private_strategy (no model calls, no network, no private data)."""
import json
from types import SimpleNamespace

from src.generator import private_strategy as ps


def make_cfg():
    return dict(
        enabled=True, base_gen_ref='g-synth', judge_ref='j-synth', judge_config_sha256='0' * 64,
        self_name='本人', model=dict(model='synthetic', timeout_seconds=20, max_tokens=100),
        score_timeout_seconds=150, score_advantage_min=0.0,
        rewrite_prompt='REWRITE_SYS',
        memory=dict(account='acct1', index_path='/nonexistent', model_path='/nonexistent', history_db='/nonexistent'),
    )


def make_row():
    ctx = [
        dict(sender='好友甲', text='自嘲一下', is_self=False, timestamp=1700000000),
        dict(sender='本人', text='别这样', is_self=True, timestamp=1700000005),
        dict(sender='好友甲', text='开个玩笑', is_self=False, timestamp=1700000010),
    ]
    return dict(case_id='p1', chat_type='private', source_chat_id='contact1', context=ctx,
                input_cutoff=dict(timestamp=1700000020))


def test_valid_rewrite():
    ctx = make_row()['context']
    assert ps.valid_rewrite({'replies': ['别客气嘛', '哈哈']}, ctx) == ['别客气嘛', '哈哈']
    assert ps.valid_rewrite({'replies': []}, ctx) is None
    assert ps.valid_rewrite({'replies': ['a', 'b', 'c', 'd']}, ctx) is None
    # Verbatim copy of an other-speaker bubble is rejected
    ctx2 = [dict(sender='好友甲', text='今天天气真不错啊', is_self=False, timestamp=1)]
    assert ps.valid_rewrite({'replies': ['今天天气真不错啊']}, ctx2) is None


def test_silence_never_becomes_speech():
    called = []
    r = ps.PrivateStrategyRunner(make_cfg(), chat_fn=lambda t, to: called.append(1),
                                 history_fn=lambda row: {}, score_fn=lambda r, w, to: 0.9)
    out = r.run_one(make_row(), [])
    assert out['route'] == 'keep_silence' and out['replies'] == [] and called == []


def test_relative_score_replaces_only_when_better():
    def history(row):
        assert row['context'][-1]['timestamp'] <= row['input_cutoff']['timestamp']
        return dict(related_windows=[], self_recent_messages=[], cutoff=row['context'][0]['timestamp'] - 300)

    for cand_s, expected_route in [(0.8, 'replace_score'), (0.5, 'keep_score'), (0.4, 'keep_score')]:
        chat_calls = []

        def chat(turns, to):
            chat_calls.append(turns)
            return json.dumps({'replies': ['候选回应']}, ensure_ascii=False)

        scores = iter([0.5, cand_s])
        r = ps.PrivateStrategyRunner(make_cfg(), chat_fn=chat, history_fn=history,
                                     score_fn=lambda row, w, to: next(scores))
        out = r.run_one(make_row(), ['Base原稿'])
        assert out['route'] == expected_route
        if expected_route == 'replace_score':
            assert out['replies'] == ['候选回应'] and out['changed'] is True
        else:
            assert out['replies'] == ['Base原稿'] and out['changed'] is False
        # Verify history was injected into the user payload
        payload = json.loads(chat_calls[0][1]['content'])
        assert 'history' in payload and payload['base_replies'] == ['Base原稿']


def test_invalid_format_keeps_base():
    r = ps.PrivateStrategyRunner(make_cfg(), chat_fn=lambda t, to: 'bad',
                                 history_fn=lambda row: {}, score_fn=lambda r, w, to: 0.5)
    out = r.run_one(make_row(), ['Base原稿'])
    assert out['route'] == 'keep_error' and out['replies'] == ['Base原稿']


def test_hook_respects_enabled_flag_and_chat_type(monkeypatch):
    runtime = SimpleNamespace(generator=SimpleNamespace(
        generate=lambda case, forced_reply=False, review_prompt=None: dict(replies=['Base线上'], latency_ms=10)))
    case_p = make_row()
    case_g = dict(make_row(), chat_type='group')

    monkeypatch.setattr(ps, '_runner_for', lambda p: ({'enabled': False}, None))
    assert ps.generate_private_draft(runtime, case_p)['replies'] == ['Base线上']

    fake_runner = SimpleNamespace(run_one=lambda row, base: dict(replies=['私聊新稿'], route='replace_score', seconds=1.2))
    monkeypatch.setattr(ps, '_runner_for', lambda p: ({'enabled': True, 'log_path': ''}, fake_runner))
    assert ps.generate_private_draft(runtime, case_p)['replies'] == ['私聊新稿']
    assert ps.generate_private_draft(runtime, case_g)['replies'] == ['Base线上']
