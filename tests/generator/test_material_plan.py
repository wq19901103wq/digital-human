import json
from contextvars import ContextVar
from threading import Barrier
from types import SimpleNamespace

import pytest

from src.data import online
from src.generator import material_agent as agent, reply_policy
from src.generator.draft import DraftRuntime
from src.generator.group_strategy import chat_rows
from src.infrastructure.storage import write_json
from src.share.memory.wiki_library import WikiLibrary
from test_group_strategy import make_cfg, make_row, make_t_body
from test_material_agent import focus, memory
from test_online_draft import env  # noqa: F401
from test_pipeline_integration_contract import _setup_harness


@pytest.mark.parametrize('kind', ['group', 'private'])
@pytest.mark.parametrize('mode,expected_calls', [(None, 2), ('parallel', 2), ('planned', 0), ('scene', 0), ('grounded', 0)])
def test_material_routes_preserve_reviews(env, monkeypatch, kind, mode, expected_calls):
    from src.generator.context import persona
    runtime = reply_policy._implementation() if mode else reply_policy._CONTEXT_WINDOW_RUNTIME
    _, cfg, calls, raw = _setup_harness(
        env, monkeypatch, kind, runtime_target=runtime, context_text=[('收到了', False)])
    if mode:
        cfg['reply_pipeline']['material_plan'] = 'scene' if mode == 'grounded' else mode
        if mode == 'grounded':
            cfg['reply_pipeline'][kind]['prompts']['scene_context'] = '合成接话关系 + intent'
        write_json(env.gdir / 'config.json', cfg)
    calls['lookup_plan'] = dict(history=False, web='')
    if mode in ('scene', 'grounded'):
        calls['lookup_plan'].update(scene='收尾', intent='确认已知悉')
    stages = []
    ask = agent.MaterialAgent.ask

    def observe(self, stage, *args):
        stages.append(stage)
        return ask(self, stage, *args)

    monkeypatch.setattr(agent.MaterialAgent, 'ask', observe)
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    live.generator._builder._persona = '\n'.join(k for k, _ in persona._CLEAN_PERSONA_REPLACEMENTS)
    try:
        assert live.generator.pipeline.expanded_context
        result = live.draft(dict(request_id='route', input=raw))
    finally:
        live.close()
    info = result['pipeline']['retrieval']
    assert sum(item['calls'] for item in info['sources'].values()) == expected_calls
    assert ('search_prompt' in calls) == bool(expected_calls)
    assert ('history' in calls['focus_prompt']) == (mode in ('planned', 'scene', 'grounded'))
    assert stages.count('focus') == 1
    assert ('intent' in calls['focus_prompt']) == (mode in ('scene', 'grounded'))
    assert ('合成接话关系' in calls['focus_prompt']) == (mode == 'grounded')
    assert (agent.SCENE_CONTEXT in calls['focus_prompt']) == (mode == 'scene')
    assert calls['pointwise_drafts'] and calls['review_messages'] and result['replies']


@pytest.mark.parametrize('mode', ['planned', 'scene'])
def test_parallel_search_bound_context_filter_and_followup(mode):
    active = ContextVar('active')
    active.set('one')
    ready = Barrier(3, timeout=3)
    history = memory([('旧方案', .9), ('无关', .88)], [])

    def lookup():
        assert active.get() == 'one'
        ready.wait()

    def wiki(*_):
        lookup()
        return [dict(text='项目说明')]

    def web(*_):
        lookup()
        return [dict(title='合成公告', url='https://example.org/', snippet='假期关闭。', date='2023-11-15'),
                dict(title='之后', url='https://example.org/later', snippet='未来消息', date='2025-12-01')]

    def local():
        if not getattr(history, 'opened', False):
            history.opened = True
            lookup()
        return history

    actions = iter([dict(action='browse', query='W1'), dict(action='enough', primary='P5.1', extra='H1.1')])

    def decide(turns, _):
        data = json.loads(turns[1]['content'])
        if mode == 'scene':
            assert (data['scene'], data['intent']) == ('出行安排', '想确认是否开门')
        else:
            assert 'scene' not in data and 'intent' not in data
        assert '未来消息' not in str(data)
        assert [s['tool'] for s in data['steps']][:4] == ['history', 'self', 'wiki', 'web']
        return json.dumps(dict(next(actions), why='需核对原文'))

    row = make_row()
    cfg = make_cfg(direct_v3=True, quality_fixes=True, bound_target=True, source_context=True,
                   local_wiki=True, named_lookup=True, material_plan=mode)
    engine = agent.ReviewableMaterialAgent(cfg, chat_fn=decide, search_fn=web, wiki_search=wiki,
        mem_search=local, browse_fn=lambda *_: '假期暂停现场服务。')
    body = dict(make_t_body(), focus=focus(wiki='项目', history=True, web='公开项目'))
    if mode == 'scene':
        body['focus'].update(scene='出行安排', intent='想确认是否开门')
    _, pool = engine.prepare(row, body, chat_rows(row), None, 0)
    assert list(pool) == ['P5.1', 'H1.1']
    assert pool['P5.1']['data']['document'] == '假期暂停现场服务。'
    assert engine.retrieval['rounds'] == 5


def test_observed_wiki_without_message_ids_does_not_scan_chat():
    class Chats:
        def get(self, *args):
            pytest.fail('scanned unmatchable history')

    sources = SimpleNamespace(hashes={}, chats=Chats())
    owner = SimpleNamespace(sources=sources, issued=lambda c: True, validate_case=lambda c: None)
    case = online.OnlineCase(dict(case_id='test', chat_type='group', input_cutoff=dict(timestamp=500), history_excluded_chat_ids=[]),
                             owner, 'group:test:id', (), False)
    lib = SimpleNamespace(sources=sources, evidence_sources=sources, self_account='test')
    token = online._active.set(case)
    try:
        assert WikiLibrary._case(lib, case).context == ()
    finally:
        online._active.reset(token)
