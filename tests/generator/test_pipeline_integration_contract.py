"""Integration contracts for ReplyPipeline through the live DraftRuntime entry point.

Uses scripted model transports (synthetic data only) to exercise real orchestration,
review parsing, repair loops and prompt assembly end to end.
"""
import json
import math
import re
from types import SimpleNamespace

import pytest
from contextlib import nullcontext
from src.infrastructure import cache as icache

from src.generator import draft, material_agent, pipeline, reply_policy
from src.generator.draft import DraftRuntime
from src.generator.fewshot import context_logic
from src.generator.strategy_history import _StrategyHistoryCase
from src.infrastructure.storage import read_json, write_json
from src.llm import LLMError
from src.review import pointwise
from src.share.memory import wiki_library
from test_online_draft import env  # noqa: F401  (pytest fixture)
from test_reply_pipeline import Memory, setup_version


class _StubBackground:
    class _Lib:
        def self_profile(self, case):
            return dict(records=[dict(field='hometown', value='示例城市')])

    library = _Lib()

    def message(self, *a, **k):
        return {'role': 'system', 'content': ''}

    def search(self, case, query, top_k=3, project_result=None):
        raw = {'card': {'relation': '真实人物关系正文片段'}}
        return dict(results=[project_result(raw) if project_result else raw['card']])


def _install_stub_bg(live):
    stub = _StubBackground()
    live.generator._background = stub
    live.generator.pipeline.background = stub


_REPAIR_PREFIXES = ('你是微信草稿修改器', '你是本人微信回复的改稿助手')


def _synthetic_quote(text):
    s = str(text or '').strip()
    return s[:min(8, len(s))] if s else ''


def _setup_harness(env, monkeypatch, kind='private', *, first_replies=('好滴',),
                   score_map=None, default_score=0.8, review_hook=None,
                   repair_hook=None, strategy_hook=None, keep_first_candidate=False,
                   context_text=None, patches=None, runtime_target=None, writer_layout=None, peer_view=None):
    source, config = setup_version(env, monkeypatch, kind, multi=True, web=True)
    policy = config['reply_pipeline']
    policy.update(material_agent='adaptive-v4', judge=dict(policy['judge'], threshold=0.1))
    policy['group'] = dict(policy['private'])
    policy['private'] = dict(policy['private'])
    for side in ('group', 'private'):
        policy[side]['threshold'] = 0.1
        policy[side]['edits'] = 2
    policy.pop('runtime_sha256')
    policy.pop('environment_sha256', None)
    config['retriever'] = dict(enabled=True, context_logic={})
    if writer_layout is not None:
        policy['writer_layout'] = writer_layout
    if peer_view is not None:
        policy['peer_view'] = peer_view
    config = reply_policy.freeze(config)
    runtime_target = runtime_target or reply_policy._VOICE_V7_RUNTIME
    if runtime_target != reply_policy._implementation():
        config['reply_pipeline']['runtime_sha256'] = runtime_target
        if runtime_target not in reply_policy._WRITER_CONTEXT_RUNTIMES:
            config['reply_pipeline'].pop('writer_context_messages', None)
    assert config['reply_pipeline']['runtime_sha256'] == runtime_target
    write_json(env.gdir / 'config.json', config)

    case = source.roles['development'][0]
    if context_text:
        base_m = dict(case['context'][0])
        ctx = []
        for i, (text, is_self) in enumerate(context_text):
            m = dict(base_m)
            m.update(text=text, is_self=is_self)
            m['timestamp'] = base_m.get('timestamp', 1700000000.0) + i
            ctx.append(m)
        raw = dict(kind='messages', chat_name=case['chat_name'], chat_type=kind,
                   context=ctx, source_chat_id=case['source_chat_id'])
    else:
        raw = dict(kind='messages', **{k: case[k] for k in ('chat_name', 'chat_type', 'context', 'source_chat_id')})

    calls = dict(writer_systems=[], writer_users=[], revision_systems=[], review_messages=[],
                 repair_systems=[], brief_calls=0, pointwise_drafts=[], order=[])

    class Logic:
        def __init__(self, *args):
            pass

        def recall(self, rows, query):
            return []

        def rank(self, *args):
            return [], []

    class Transport:
        def __init__(self, settings, model):
            self.model_name = model['model']

        def chat(self, messages, **kwargs):
            calls['order'].append('llm')
            system = next((m['content'] for m in messages if m.get('role') == 'system'), '')
            user = str(messages[-1]['content']) if messages else ''
            udata = None
            if user.startswith('{'):
                try:
                    udata = json.loads(user)
                except ValueError:
                    udata = None
            if system.startswith(material_agent.CURRENT_TURN) or (isinstance(udata, dict) and 'targets' in udata):
                t = (udata.get('targets') or [1])[-1] if isinstance(udata, dict) else 1
                calls['focus_prompt'] = system
                return json.dumps(dict(target=t, related=[], topic=calls.get('topic', '合成话题'), anchors=[], wiki=calls.get('wiki_query', ''), **calls.get('lookup_plan', {})),
                                  ensure_ascii=False)
            if isinstance(udata, dict) and 'classify' in udata:
                assert 'turn' not in udata and len(udata['classify']) <= 10
                assert all('reply' not in e for e in udata['classify'].values())
                labels = {k: [1, 1, 1] if 'scene' in e or e['before'][0]['text'] == '上文21' else [2, 2, 2]
                          for k, e in reversed(list(udata['classify'].items()))}
                return json.dumps(dict(labels=labels, why='对应情境'))
            if isinstance(udata, dict) and 'eligible' in udata:
                calls['fit_prompt'] = system
                calls.setdefault('fit_requests', []).append(udata)
                keep = [i for i, e in enumerate(udata['eligible'], 1) if e['reply'][0] in calls['fits']]
                return json.dumps(dict(keep=keep, why='可直接借鉴'))
            if isinstance(udata, dict) and 'exchanges' in udata:
                calls['match_request'] = udata
                return json.dumps(dict(direct=[5, 3], partial=[4], why='相同接法'))
            if isinstance(udata, dict) and 'examples' in udata:
                if 'subscene' in udata:
                    calls['move_prompt'] = system
                    calls['scene_request'] = udata
                    return json.dumps(calls['method'], ensure_ascii=False)
                return json.dumps(dict(keep=[], why='无'))
            if isinstance(udata, dict) and 'steps' in udata:
                calls['search_prompt'] = system
                return json.dumps(dict(action='enough', why='合成足够'), ensure_ascii=False)
            if isinstance(udata, dict) and 'candidates' in udata:
                cands = list((udata.get('candidates') or {}).keys())
                pick = cands[0] if (keep_first_candidate and cands) else ''
                return json.dumps(dict(primary=pick, extra='', why='合成筛选'), ensure_ascii=False)
            if system.startswith('只从这段对话和入选证据里概括'):
                calls['brief_calls'] += 1
                return json.dumps(dict(brief='不应生成提示', why='合成'), ensure_ascii=False)
            if system.startswith('审阅未发送的微信草稿'):
                calls['review_messages'].append([dict(role=m['role'], content=m['content']) for m in messages])
                body = json.loads(user)
                if review_hook is not None:
                    out = review_hook(len(calls['review_messages']), body, system)
                    if out is not None:
                        return out
                checks = []
                for t in body['replies']:
                    src = body['conversation']['context'][-1]
                    q = _synthetic_quote(src.get('text'))
                    checks.append(dict(reply=t, evidence=[dict(source=src['source_id'], quote=q)] if q else [],
                                      analysis='合成核对', decision='accept', reason=''))
                return json.dumps(dict(checks=checks), ensure_ascii=False)
            if system.startswith(_REPAIR_PREFIXES) or (isinstance(udata, dict) and 'current_replies' in udata):
                calls['repair_systems'].append(system)
                if repair_hook is not None:
                    out = repair_hook(system, user)
                    if out is not None:
                        return out
            if isinstance(udata, dict) and 'previous' in udata:
                calls['revision_systems'].append(system)
                if strategy_hook is not None:
                    out = strategy_hook(system, user)
                    if out is not None:
                        return out
                return json.dumps(dict(keep=True, why='保留'), ensure_ascii=False)
            calls['writer_systems'].append(system)
            calls['writer_users'].append(user)
            return json.dumps(dict(replies=list(first_replies)), ensure_ascii=False)

    score_map = score_map or {}

    def worker(self, command, payload, *, timeout):
        draft_list = tuple(payload['states'][0]['draft'])
        calls['judge_messages'] = payload['states'][0]['messages']
        calls['pointwise_drafts'].append(draft_list)
        s = score_map.get(draft_list, default_score)
        logit = math.log(s / (1 - s))
        return [dict(standalone=[logit, logit])]

    monkeypatch.setattr(Memory, 'score', lambda self, q, texts, complete: ([0.] * len(texts), {}))
    monkeypatch.setattr(context_logic, 'ContextLogic', Logic)
    monkeypatch.setattr(pointwise.JsonWorker, 'request', worker)
    monkeypatch.setattr(pipeline, 'ChatClient', Transport)
    monkeypatch.setattr(draft, 'build_clients', Transport)
    if patches is not None:
        patches()
    return source, config, calls, raw


def test_first_draft_allow_uses_exact_reviewed_and_scored_text(env, monkeypatch):
    _, _, calls, raw = _setup_harness(env, monkeypatch, first_replies=('三点到',), default_score=0.8)
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    try:
        result = live.draft(dict(request_id='r1', input=raw))
    finally:
        live.close()
    assert result['pipeline']['decision'] == 'allow' and result['pipeline']['stage'] == 'pointwise'
    assert result['replies'] == ['三点到']
    assert calls['pointwise_drafts'][-1] == ('三点到',)
    reviewed = [json.loads(m[-1]['content'])['replies'] for m in calls['review_messages']]
    assert reviewed and all(r == ['三点到'] for r in reviewed)


def test_review_format_failure_must_be_recorded_as_failed_stage(env, monkeypatch):
    # Bracket misplacement seen in real trace: extra evidence leaks into checks list.
    broken = ('{"checks":[{"reply":"好滴","evidence":[{"source":"context:0","quote":"x"}],'
              '"analysis":"a"},{"source":"context:0","quote":"y","analysis":"b"}],'
              '"decision":"accept","reason":""}')

    def hook(n, body, system):
        return broken

    _, _, calls, raw = _setup_harness(env, monkeypatch, first_replies=('好滴',), review_hook=hook)
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    try:
        result = live.draft(dict(request_id='r2', input=raw))
    finally:
        live.close()
    assert len(calls['review_messages']) == 2
    assert result['replies'] == [] and result['pipeline']['decision'] == 'block'
    assert result['pipeline'].get('review_format_failed') is True
    assert result['pipeline'].get('failed_stage'), '审核格式失败被伪装成了正常审核拦截（failed_stage 为空）'
    assert all(m['role'] != 'assistant' for m in calls['review_messages'][1])
    # Retry user message must remain valid JSON so downstream parsers/models can read it cleanly.
    json.loads(calls['review_messages'][1][-1]['content'])


def test_repair_cannot_drop_accepted_bubbles_even_with_high_score(env, monkeypatch):
    def review(n, body, system):
        checks = []
        for t in body['replies']:
            src = body['conversation']['context'][-1]
            q = _synthetic_quote(src.get('text'))
            bad = '在哪' in t
            checks.append(dict(reply=t, evidence=[dict(source=src['source_id'], quote=q)],
                              analysis='核对', decision='revise' if bad else 'accept',
                              reason='需要确认地点' if bad else ''))
        return json.dumps(dict(checks=checks), ensure_ascii=False)

    _, _, calls, raw = _setup_harness(
        env, monkeypatch, first_replies=('好滴', '在哪？'),
        score_map={('好滴', '在哪？'): 0.05, ('马上就到',): 0.95, ('好滴',): 0.85},
        review_hook=review,
        repair_hook=lambda s, u: json.dumps(dict(replies=['马上就到']), ensure_ascii=False),
    )
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    try:
        result = live.draft(dict(request_id='r3', input=raw))
    finally:
        live.close()
    assert not (result['replies'] == ['马上就到'] and result['pipeline'].get('review_repair') == 'revised_accept')
    if result['pipeline'].get('review_repair') == 'accepted_only':
        assert '好滴' in result['replies']


def test_direct_v3_no_brief_and_direct_records_delivered(env, monkeypatch):
    _, _, calls, raw = _setup_harness(env, monkeypatch, keep_first_candidate=True, default_score=0.8)
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    try:
        result = live.draft(dict(request_id='r4', input=raw))
    finally:
        live.close()
    assert calls['brief_calls'] == 0
    m = re.search(r'<materials>\n(.*?)\n</materials>', calls['writer_users'][-1], re.S)
    assert m
    mat = json.loads(m.group(1))
    assert 'brief' not in mat and 'target' in mat and 'records' in mat
    assert result['pipeline'].get('failed_stage') is None


def test_people_wiki_context_reaches_writer_and_reviewer_safely(env, monkeypatch):
    review_bodies = []

    class FakeLib:
        def self_profile(self, case):
            return dict(records=[dict(field='hometown', value='示例市')])

    class StubBackground:
        library = FakeLib()

        def message(self, *a, **k):
            return {'role': 'system', 'content': ''}

        def search(self, case, query, top_k=3, project_result=None):
            raw = {'card': {'relation': '示例称呼关系卡'}}
            return dict(results=[project_result(raw) if project_result else raw['card']])

    def review(n, body, system):
        review_bodies.append(body)
        bg = body.get('people_background') or []
        assert bg
        src = body['conversation']['context'][-1]
        checks = [dict(reply=t, evidence=[dict(source=src['source_id'], quote=_synthetic_quote(src['text']))],
                      analysis='核对', decision='accept', reason='')
                  for t in body['replies']]
        checks[0]['evidence'].append(dict(source=bg[0]['source_id'], quote='示例市'))
        return json.dumps(dict(checks=checks), ensure_ascii=False)

    _, _, calls, raw = _setup_harness(
        env, monkeypatch, kind='private',
        context_text=[('今天心情不错', True), ('你看这个', False)],
        first_replies=('挺好的',), review_hook=review,
    )
    monkeypatch.setattr(_StrategyHistoryCase, 'lookup',
                        lambda self, t, q: [dict(role='self', time=1.0, text='老妈今天辛苦了')] if t == 'self' else [])
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    try:
        stub = StubBackground()
        live.generator._background = stub
        live.generator.pipeline.background = stub
        result = live.draft(dict(request_id='r5', input=raw))
    finally:
        live.close()
    joined = '\n'.join(calls['writer_users'])
    pc = json.loads(re.search(r'<people_context>\n(.*?)\n</people_context>', joined, re.S).group(1))
    assert pc['self_basic'], f"self_basic 为空（接口异常被静默吞掉）: {pc}"
    assert pc['peers'][0]['wiki_cards'], f"wiki_cards 为空（接口异常被静默吞掉）: {pc}"
    assert '老妈今天辛苦了' in joined
    assert review_bodies and 'people_background' in review_bodies[0]
    assert result['pipeline']['decision'] == 'allow'


def test_multi_case_same_runtime_does_not_leak_previous_people_context(env, monkeypatch):
    state = {'mode': 1}

    def fake_lookup(self, tool, query):
        if tool == 'self' and state['mode'] == 1:
            return [dict(role='self', time=1.0, text='老妈早安')]
        return []

    def patches():
        monkeypatch.setattr(_StrategyHistoryCase, 'lookup', fake_lookup)
        monkeypatch.setattr(wiki_library.WikiLibrary, 'self_profile', lambda self, case, **k: dict(records=[]))
        monkeypatch.setattr(wiki_library.WikiLibrary, 'search', lambda self, case, q, **k: dict(results=[]))

    _, _, calls, raw = _setup_harness(
        env, monkeypatch, kind='private',
        context_text=[('最近如何', True), ('刚看到消息', False)],
        first_replies=('还行',), patches=patches,
    )
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    try:
        live.draft(dict(request_id='m1', input=raw))
        first_count = len(calls['writer_users'])
        state['mode'] = 2
        raw2 = dict(raw)
        raw2['context'] = list(raw['context']) + [
            dict(raw['context'][-1], text='换个话题说晚饭', is_self=False, timestamp=float(raw['context'][-1].get('timestamp', 1700000000)) + 100)]
        live.draft(dict(request_id='m2', input=raw2))
        second_writer = calls['writer_users'][first_count:]
    finally:
        live.close()
    assert second_writer
    assert '老妈早安' not in '\n'.join(second_writer)


def test_strategy_revision_prompt_keeps_identity_and_no_empty_rule_conflict(env, monkeypatch):
    _, _, calls, raw = _setup_harness(env, monkeypatch, first_replies=('普通一句',), default_score=0.02)
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    try:
        live.draft(dict(request_id='r6', input=raw))
    finally:
        live.close()
    assert calls['revision_systems'], '未触发策略改稿请求'
    sys_prompt = calls['revision_systems'][0]
    assert '<speaker_identity>' in sys_prompt
    assert '允许不回复时也可收住' not in sys_prompt
    assert '同一备选' not in sys_prompt


def test_forced_reply_offline_prompt_contract_matches_validator(env, monkeypatch):
    _, _, calls, raw = _setup_harness(env, monkeypatch)
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    try:
        b = live.generator._builder
        case = dict(chat_type='private', chat_name='合成',
                    context=[dict(sender='对方', text='在吗', is_self=False)],
                    input_cutoff=dict(timestamp=1700000000.0), source_chat_id=raw['source_chat_id'])
        msgs = b.build_messages(
            case, '<example id="e1"><response>嗯</response></example>', True,
            draft_material=dict(direct_v3=True, rhythm_v4=True,
                                materials={'target': {'line': 1}, 'records': []}, quality_prompts=True))
    finally:
        live.close()
    assert '不得返回空数组' in msgs[0]['content'] or '至少包含一条非空消息' in msgs[0]['content']


def test_review_and_repair_requests_run_under_semantic_cache_validation(env, monkeypatch):
    seen = {}

    def review(n, body, system):
        seen['review_has_validator'] = not icache.response_valid('garbage-not-json')
        src = body['conversation']['context'][-1]
        return json.dumps(dict(checks=[dict(reply=t, evidence=[dict(source=src['source_id'], quote=_synthetic_quote(src['text']))],
                                            analysis='核对', decision='revise', reason='改写')
                                       for t in body['replies']]), ensure_ascii=False)

    def repair(system, user):
        seen['repair_has_validator'] = not icache.response_valid('garbage-not-json')
        return json.dumps(dict(replies=['换一句']), ensure_ascii=False)

    _, _, calls, raw = _setup_harness(
        env, monkeypatch, first_replies=('原句',), review_hook=review, repair_hook=repair, default_score=0.8)
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    try:
        live.draft(dict(request_id='c1', input=raw))
    finally:
        live.close()
    assert seen.get('review_has_validator') is True, '信息核对请求没有注册缓存语义校验器（坏响应会写进缓存）'
    assert seen.get('repair_has_validator') is True, '审核后改稿请求没有注册缓存语义校验器'


def test_material_ask_runs_under_semantic_cache_validation(env, monkeypatch):
    seen = {}

    class ProbeTransport:
        pass

    # Probe via patches after harness Transport defined: wrap pipeline.ChatClient / draft.build_clients
    _, _, calls, raw = _setup_harness(env, monkeypatch)

    orig_transport = pipeline.ChatClient

    class WrappingTransport:
        def __init__(self, settings, model):
            self.model_name = model['model']
            self._inner = orig_transport(settings, model)

        def chat(self, messages, **kwargs):
            calls['order'].append('llm')
            system = next((m['content'] for m in messages if m.get('role') == 'system'), '')
            if system.startswith(material_agent.CURRENT_TURN):
                seen['focus_has_validator'] = not icache.response_valid('garbage-not-json')
            return self._inner.chat(messages, **kwargs)

    monkeypatch.setattr(pipeline, 'ChatClient', WrappingTransport)
    monkeypatch.setattr(draft, 'build_clients', WrappingTransport)
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    try:
        live.draft(dict(request_id='c2', input=raw))
    finally:
        live.close()
    assert seen.get('focus_has_validator') is True, '资料阶段 ask 请求没有注册缓存语义校验器'


def test_recheck_format_failure_propagates_review_format_failed_flag(env, monkeypatch):
    calls = {'n': 0}

    def review(n, body, system):
        calls['n'] += 1
        if calls['n'] == 1:
            src = body['conversation']['context'][-1]
            return json.dumps(dict(checks=[dict(reply=t, evidence=[dict(source=src['source_id'], quote=_synthetic_quote(src['text']))],
                                                analysis='需改', decision='revise', reason='有误')
                                           for t in body['replies']]), ensure_ascii=False)
        return '{"broken": true}'

    _, _, raw_calls, raw = _setup_harness(
        env, monkeypatch, first_replies=('原稿一句',), review_hook=review,
        repair_hook=lambda s, u: json.dumps(dict(replies=['改后一句']), ensure_ascii=False), default_score=0.8)
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    try:
        result = live.draft(dict(request_id='c3', input=raw))
    finally:
        live.close()
    assert result['replies'] == []
    assert result['pipeline'].get('review_format_failed') is True, '改稿复核格式失败未透传到最终 pipeline 状态'
    assert result['pipeline'].get('failed_stage')


def test_people_metadata_fields_cannot_pass_as_verbatim_evidence(env, monkeypatch):
    # Reviewer cites metadata value (source_id string or kind) instead of actual fact content.
    def fake_search(self, case, q, **k):
        return dict(results=[{'card': {'relation': '真实人物关系正文片段'}}])

    def patches():
        monkeypatch.setattr(_StrategyHistoryCase, 'lookup', lambda self, t, q: [])
        monkeypatch.setattr(wiki_library.WikiLibrary, 'self_profile', lambda self, case, **k: dict(records=[]))
        monkeypatch.setattr(wiki_library.WikiLibrary, 'search', fake_search)

    def review(n, body, system):
        bg = body.get('people_background') or []
        src = next((s for s in bg if s.get('source_id')), None)
        q = src['source_id'] if src else 'background:0'
        checks = [dict(reply=t, evidence=[dict(source=src['source_id'] if src else 'background:0', quote=q)],
                      analysis='用编号当证据', decision='accept', reason='')
                  for t in body['replies']]
        return json.dumps(dict(checks=checks), ensure_ascii=False)

    _, _, calls, raw = _setup_harness(
        env, monkeypatch, kind='private', first_replies=('好滴',), review_hook=review, patches=patches)
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    _install_stub_bg(live)
    try:
        result = live.draft(dict(request_id='c4', input=raw))
    finally:
        live.close()
    assert result['pipeline']['decision'] != 'allow', 'source_id 元数据被当作人物事实逐字证据放行'


def test_people_kind_and_field_labels_cannot_pass_as_evidence(env, monkeypatch):
    def review(n, body, system):
        bg = body.get('people_background') or []
        b0 = bg[0] if bg else {}
        src = b0.get('source_id', 'background:0')
        # Use kind value or field label
        q = b0.get('kind') or 'field'
        checks = [dict(reply=t, evidence=[dict(source=src, quote=q)], analysis='kind当证据', decision='accept', reason='')
                  for t in body['replies']]
        return json.dumps(dict(checks=checks), ensure_ascii=False)

    def patches():
        monkeypatch.setattr(wiki_library.WikiLibrary, 'self_profile',
                            lambda self, case, **k: dict(records=[dict(field='hometown', value='示例城市')]))

    _, _, calls, raw = _setup_harness(
        env, monkeypatch, kind='private', first_replies=('好滴',), review_hook=review, patches=patches)
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    _install_stub_bg(live)
    try:
        result = live.draft(dict(request_id='c5', input=raw))
    finally:
        live.close()
    assert result['pipeline']['decision'] != 'allow', 'kind 等元数据标签被当作人物事实证据放行'


def test_case_eligibility_validate_runs_before_any_material_llm(env, monkeypatch):
    _, _, calls, raw = _setup_harness(env, monkeypatch)
    # Spy on history sources validate call order relative to LLM calls.
    import src.data.online as hs
    orig_validate = hs.validate_online
    def spy_validate(sources, row, **kw):
        calls['order'].append('validate_case')
        return orig_validate(sources, row, **kw)
    monkeypatch.setattr(hs, 'validate_online', spy_validate)
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    try:
        live.draft(dict(request_id='c6', input=raw))
    finally:
        live.close()
    assert 'validate_case' in calls['order'], '未捕获逐题来源校验'
    assert calls['order'].index('validate_case') < calls['order'].index('llm'), (
        f"第一次 LLM 请求早于逐题资格校验，调用顺序前 8 项: {calls['order'][:8]}")


def test_direct_v3_keeps_confirmed_aliases_and_wiki_corrections(env, monkeypatch):
    def patches():
        from src.generator.context.persona import PersonaPromptBuilder
        monkeypatch.setattr(PersonaPromptBuilder, '_confirmed_aliases_layer',
                            lambda self, case, ctx: '\n<confirmed_aliases>合成别名标记XYZ</confirmed_aliases>')
        monkeypatch.setattr(PersonaPromptBuilder, '_wiki_corrections_layer',
                            lambda self, case, ctx: '\n<wiki_corrections>合成Wiki纠正标记ABC</wiki_corrections>')

    _, _, calls, raw = _setup_harness(env, monkeypatch, patches=patches)
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    try:
        live.draft(dict(request_id='c7', input=raw))
    finally:
        live.close()
    all_prompt_text = '\n'.join(calls['writer_systems'] + calls['writer_users'])
    assert '合成别名标记XYZ' in all_prompt_text, '确认别名层在 direct_v3 中被丢弃'
    assert '合成Wiki纠正标记ABC' in all_prompt_text, 'Wiki 纠正层在 direct_v3 中被丢弃'


def test_build_prompt_direct_call_uses_same_draft_material_branch(env, monkeypatch):
    source, _, calls, raw = _setup_harness(env, monkeypatch)
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    try:
        gen = live.generator
        case = dict(source.roles['development'][0])
        msgs = gen.build_prompt(case, True)
    finally:
        live.close()
    sys_text = '\n'.join(m['content'] for m in msgs if m['role'] == 'system')
    assert 'own_voice' in sys_text, '独立 build_prompt 未走与正式生成一致的 direct_v3 提示分支'


def test_people_quotes_pick_most_recent_five(env, monkeypatch):
    # lookup('self') returns newest-first (time 20..1)
    rows = [dict(role='self', time=float(i), text=f'老妈第{i}次') for i in range(20, 0, -1)]
    def patches():
        monkeypatch.setattr(_StrategyHistoryCase, 'lookup', lambda self, t, q: rows if t == 'self' else [])
        monkeypatch.setattr(wiki_library.WikiLibrary, 'self_profile', lambda self, case, **k: dict(records=[]))
        monkeypatch.setattr(wiki_library.WikiLibrary, 'search', lambda self, case, q, **k: dict(results=[]))

    _, _, calls, raw = _setup_harness(
        env, monkeypatch, kind='private', context_text=[('最近聊', False), ('说说', False)], patches=patches)
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    try:
        live.draft(dict(request_id='c8', input=raw))
    finally:
        live.close()
    m = re.search(r'<people_context>\n(.*?)\n</people_context>', calls['writer_users'][-1], re.S)
    assert m, '未注入 people_context'
    pc = json.loads(m.group(1))
    q_list = (pc['peers'][0].get('self_address_quotes') or pc['peers'][0].get('kinship_mentions') or [])
    joined = '\n'.join(q_list)
    assert '老妈第20次' in joined and '老妈第1次' not in joined, f'未按最近优先选取: {q_list}'


def test_strategy_revision_receives_people_context(env, monkeypatch):
    def patches():
        monkeypatch.setattr(_StrategyHistoryCase, 'lookup', lambda self, t, q: [])
        monkeypatch.setattr(wiki_library.WikiLibrary, 'self_profile',
                            lambda self, case, **k: dict(records=[dict(field='hometown', value='示例家乡')]))
        monkeypatch.setattr(wiki_library.WikiLibrary, 'search', lambda self, case, q, **k: dict(results=[]))

    seen_rev = []
    def strategy(system, user):
        seen_rev.append(json.loads(user))
        return json.dumps(dict(keep=True, why='保留'), ensure_ascii=False)

    _, _, calls, raw = _setup_harness(
        env, monkeypatch, default_score=0.02, strategy_hook=strategy, patches=patches)
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    try:
        live.draft(dict(request_id='c9', input=raw))
    finally:
        live.close()
    assert seen_rev, '未触发策略改稿'
    assert 'people_context' in seen_rev[0], '低分策略改稿没有收到初稿所依赖的 people_context'


def test_strict_accepted_bubble_position_must_stay_fixed(env, monkeypatch):
    def review(n, body, system):
        checks = []
        for t in body['replies']:
            src = body['conversation']['context'][-1]
            bad = '在哪' in t
            checks.append(dict(reply=t, evidence=[dict(source=src['source_id'], quote=_synthetic_quote(src['text']))],
                              analysis='核对', decision='revise' if bad else 'accept', reason='问句退回' if bad else ''))
        return json.dumps(dict(checks=checks), ensure_ascii=False)

    # Original: ['好滴'(accept), '在哪？'(revise)]. Revised moves 好滴 to index 1 and puts explanation first.
    _, _, calls, raw = _setup_harness(
        env, monkeypatch, first_replies=('好滴', '在哪？'),
        score_map={('好滴', '在哪？'): 0.05, ('补充说明', '好滴'): 0.95, ('好滴',): 0.8},
        review_hook=review,
        repair_hook=lambda s, u: json.dumps(dict(replies=['补充说明', '好滴']), ensure_ascii=False),
    )
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    try:
        result = live.draft(dict(request_id='c10', input=raw))
    finally:
        live.close()
    assert not (result['replies'] == ['补充说明', '好滴'] and result['pipeline'].get('review_repair') == 'revised_accept')


def test_group_phrase_trim_to_empty_in_forced_mode_does_not_crash(env, monkeypatch):
    source, _, calls, raw = _setup_harness(env, monkeypatch, kind='group', first_replies=('哈哈哈',), default_score=0.8)
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    try:
        pipe = live.generator.pipeline
        class EmptyPhrases:
            def blocked(self, *a):
                return []
            def prompt(self, *a):
                return nullcontext()
            def trim(self, replies, blocked):
                return []
        pipe.phrases = EmptyPhrases()
        oc = dict(source.roles['development'][0])
        out = pipe.generate(oc, forced_reply=True, constraints=None, review_prompt=None)
    finally:
        live.close()
    assert out['pipeline']['decision'] in ('draft', 'silence')


def test_kinship_mentions_not_presented_as_assertive_relationship(env, monkeypatch):
    def patches():
        monkeypatch.setattr(_StrategyHistoryCase, 'lookup',
                            lambda self, t, q: [dict(role='self', time=2.0, text='我妈妈去旅行了')] if t == 'self' else [])
        monkeypatch.setattr(wiki_library.WikiLibrary, 'self_profile', lambda self, case, **k: dict(records=[]))
        monkeypatch.setattr(wiki_library.WikiLibrary, 'search', lambda self, case, q, **k: dict(results=[]))

    _, _, calls, raw = _setup_harness(
        env, monkeypatch, kind='private', context_text=[('嗨', False), ('嗯', False)], patches=patches)
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    try:
        live.draft(dict(request_id='k1', input=raw))
    finally:
        live.close()
    full = '\n'.join(calls['writer_users'])
    m = re.search(r'<people_context>\n(.*?)\n</people_context>', full, re.S)
    assert m
    pc = json.loads(m.group(1))
    peer = pc['peers'][0]
    assert 'kinship_mentions' in peer and 'self_address_quotes' not in peer
    assert '判断' in full and '关系以此证据为准' not in full


def test_permit_rejection_triggers_zero_llm_requests(env, monkeypatch):
    source, _, calls, raw = _setup_harness(env, monkeypatch, kind='private')
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    try:
        pipe = live.generator.pipeline
        oc = dict(source.roles['development'][0])
        with pytest.raises(Exception):
            pipe.generate(oc, forced_reply=True, constraints=SimpleNamespace(generation_permit=object()),
                          review_prompt=None)
    finally:
        live.close()
    assert 'llm' not in calls['order'], f'许可校验拒绝前已发生模型调用: {calls["order"][:5]}'


def test_people_real_content_string_passes_as_evidence(env, monkeypatch):
    # Control counterpart to the two metadata-rejection tests above: quoting real value '示例城市' must allow.
    def review(n, body, system):
        checks = []
        for t in body['replies']:
            src = body['conversation']['context'][-1]
            checks.append(dict(reply=t, evidence=[dict(source=src['source_id'], quote=_synthetic_quote(src['text'])),
                                               dict(source='background:0', quote='示例城市')],
                              analysis='核对', decision='accept', reason=''))
        return json.dumps(dict(checks=checks), ensure_ascii=False)

    _, _, calls, raw = _setup_harness(env, monkeypatch, kind='private', first_replies=('好滴',), review_hook=review)
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    _install_stub_bg(live)
    try:
        result = live.draft(dict(request_id='c5b', input=raw))
    finally:
        live.close()
    assert result['pipeline']['decision'] == 'allow'


def test_people_wiki_filters_out_pure_attribute_cards(env, monkeypatch):
    class FilterBg(_StubBackground):
        def search(self, case, query, top_k=3, project_result=None):
            items = [
                {'card': {'facts': [{'kind': 'attribute', 'field': 'preference', 'value': '爱吃芒果'}], 'identities': []}},
                {'card': {'facts': [{'kind': 'relation', 'predicate': '称呼', 'detail': '亲属称呼证据'}], 'identities': []}},
            ]
            return dict(results=[project_result(x) if project_result else x['card'] for x in items])

    _, _, calls, raw = _setup_harness(env, monkeypatch, kind='private', first_replies=('好滴',))
    monkeypatch.setattr(_StrategyHistoryCase, 'lookup', lambda self, t, q: [])
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    try:
        bg = FilterBg()
        live.generator._background = bg
        live.generator.pipeline.background = bg
        live.draft(dict(request_id='fw1', input=raw))
    finally:
        live.close()
    pc = json.loads(re.search(r'<people_context>\n(.*?)\n</people_context>', calls['writer_users'][-1], re.S).group(1))
    cards = pc['peers'][0]['wiki_cards']
    assert len(cards) == 1 and cards[0]['facts'][0]['kind'] == 'relation', f'纯属性卡未被过滤: {cards}'


def test_orig_clean_baseline_uses_original_persona_and_lean_inputs(env, monkeypatch):
    from src.generator.context import persona as persona_mod

    seen_review_systems = []
    captured_writer_msgs = []

    def review(n, body, system):
        seen_review_systems.append(system)
        return None

    boiler = persona_mod._OCR_BOILER
    ctx_texts = [(f'合成日常闲聊内容第{i}句用来填充测试上下文窗口', i % 3 == 0) for i in range(40)]
    ctx_texts.insert(5, ('[图片]\n' + boiler + '描述：一张猫咪照片', False))
    source, config, calls, raw = _setup_harness(
        env, monkeypatch, kind='private', context_text=ctx_texts, first_replies=('哈哈行',), review_hook=review,
        runtime_target=reply_policy._RECOVERY_RUNTIME)
    # Synthetic persona carrying the original anchor sentences so orig_clean applies its 5 minimal edits.
    anchors_blob = '<role>\n' + '\n'.join(old for old, _ in persona_mod._CLEAN_PERSONA_REPLACEMENTS) + '\n</role>\n<!--合成锚点骨架标记-->'
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    live.generator._builder._persona = anchors_blob
    monkeypatch.setattr(_StrategyHistoryCase, 'lookup', lambda self, t, q: [
        dict(text='老妈，这个视频太好笑了'), dict(text='我妈昨天去跳舞了'),
        dict(text='哈哈，老妈说的对'), dict(text='老妈今天又买了菜'),
        dict(text='老妈你辛苦了'), dict(text='老妈，晚上吃啥'),
    ] if t == 'self' else [])
    try:
        builder_cls = type(live.generator._builder)
        orig_bm = builder_cls.build_messages

        def capture_bm(self, case, style_block, forced_reply, **kw):
            msgs = orig_bm(self, case, style_block, forced_reply, **kw)
            if msgs and any('<history>' in str(m.get('content', '')) for m in msgs) and not captured_writer_msgs:
                captured_writer_msgs.append(msgs)
            return msgs

        monkeypatch.setattr(builder_cls, 'build_messages', capture_bm)
        result = live.draft(dict(request_id='clean-1', input=raw))
    finally:
        live.close()

    assert result['pipeline']['decision'] == 'allow'
    assert captured_writer_msgs
    wmsgs = captured_writer_msgs[0]
    assert len(wmsgs) == 2 and wmsgs[0]['role'] == 'system' and wmsgs[1]['role'] == 'user'
    wsys, wuser = wmsgs[0]['content'], wmsgs[1]['content']
    # Minimal edits applied on persona skeleton; zero V4-V7 / scenario / duplicate identity blocks.
    assert '合成锚点骨架标记' in wsys and '<message ' not in wuser
    assert '不编造本人' in wsys and '直接给本人的反应、看法或判断，不要换词复述' in wsys and '别用含糊措辞、套话或反问回避表态' in wsys
    assert '成语俗语' not in wsys
    assert '自然说明不清楚或顺着问' not in wsys and '代本人表态' not in wsys and '要求回复时至少包含一条非空消息' not in wsys
    assert '<own_voice>' not in wsys and '<rhythm>' not in wsys and '<scenario_rules>' not in wuser and wuser.count('<identity>') == 0
    for leak in ('杀鸡儆猴', '那确实肥', '拿这么有名的开刀', '公告送达都上了'):
        assert leak not in wsys and leak not in seen_review_systems[0]
    # Review uses original INFORMATION_PROMPT abstract rule 3.
    assert seen_review_systems and '换词交还对方' in seen_review_systems[0] and '只硬查这两类' not in seen_review_systems[0]
    assert '是不肯让步还是重罚' not in seen_review_systems[0]
    # Lean history (last 16), short stamps, no boilerplate.
    assert '首次观察时间' not in wuser and '发送时间未知' not in wuser and boiler not in wuser
    h_block = wuser.split('<history>\n', 1)[1].split('\n</history>', 1)[0]
    assert len(h_block.splitlines()) == 8 and re.match(r'^\[\d{2}-\d{2} \d{2}:\d{2}\] ', h_block.splitlines()[0])
    # Plain examples without per-message XML tags; materials pure records without brief/topic.
    assert '<message ' not in wuser and 'consumed_self_replies' not in wuser and '<style_examples' not in wuser
    assert calls['brief_calls'] == 0 and '"brief"' not in wuser and '"topic"' not in wuser and '<materials>' in wuser
    # Minimal private-chat direct-address hint: at most 3 vocative-start quotes, zero wiki/self_basic, no third-person narration.
    assert '<people_context>' not in wuser and '"wiki_cards"' not in wuser and '"self_basic"' not in wuser
    ah = wuser.split('<address_hint>\n', 1)[1].split('\n</address_hint>', 1)[0]
    ah_items = [line[2:] for line in ah.splitlines() if line.startswith('- ')]
    assert len(ah_items) == 3 and all(pipeline.ReplyPipeline._DIRECT_ADDRESS_RE.match(x) for x in ah_items)
    assert '我妈昨天去跳舞了' not in ah and '老妈今天又买了菜' not in ah


def test_plain_examples_text_renders_lines_and_separator_without_xml():
    from src.generator.context.persona import PersonaPromptBuilder
    xml = ('<style_examples><purpose>长规则</purpose><example id="e1"><context>'
           '<message sender="甲" identity="其他人">最近忙啥呢</message></context><response>'
           '<message identity="本人">忙加班</message><message identity="本人">你呢</message></response></example>'
           '<example id="e2"><context><message sender="乙" identity="其他人">吃饭了没</message></context>'
           '<response><message identity="本人">吃过了</message></response></example></style_examples>')
    out = PersonaPromptBuilder._plain_examples_text(xml)
    assert '最近忙啥呢' in out and '甲：最近忙啥呢' in out
    assert '本人当时回复：\n本人：忙加班\n本人：你呢' in out and '\n\n---\n\n' in out and '乙：吃饭了没' in out
    assert '<message' not in out and '<example' not in out and 'purpose' not in out


def test_orig_clean_leakage_gate_blocks_case_sentence_and_time_spam():
    from src.generator.generator import _check_orig_clean_prompt
    from src.infrastructure.config import ConfigError

    ctx_sentence = '这是一句用来验证泄漏门禁的十四字以上上下文原话'
    case = dict(context=[dict(text=ctx_sentence)])
    clean_msgs = [dict(role='system', content='通用写稿规则，不含任何聊天原句。'),
                  dict(role='user', content='[12-27 09:00] 张三: 你好')]
    _check_orig_clean_prompt(clean_msgs, case)
    with pytest.raises(ConfigError):
        _check_orig_clean_prompt([dict(role='system', content='规则里塞了例句：' + ctx_sentence),
                                 dict(role='user', content='[12-27 09:00] 张三: 你好')], case)
    with pytest.raises(ConfigError):
        _check_orig_clean_prompt([dict(role='system', content='通用规则'),
                                 dict(role='user', content='[首次观察时间；发送时间未知 2026-12-27] 张三: 你好')], case)


def test_people_wiki_self_basic_excludes_residence(env, monkeypatch):
    class HomeLib:
        def self_profile(self, case):
            return dict(records=[
                dict(field='residence', value='某市某小区3号楼501室'),
                dict(field='hometown', value='示例市'),
                dict(field='occupation', value='设计'),
            ])

    class HomeBg(_StubBackground):
        library = HomeLib()

    _, _, calls, raw = _setup_harness(env, monkeypatch, kind='private', first_replies=('好',))
    monkeypatch.setattr(_StrategyHistoryCase, 'lookup', lambda self, t, q: [])
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    try:
        bg = HomeBg()
        live.generator._background = bg
        live.generator.pipeline.background = bg
        live.draft(dict(request_id='home-1', input=raw))
    finally:
        live.close()
    pc = json.loads(re.search(r'<people_context>\n(.*?)\n</people_context>', calls['writer_users'][-1], re.S).group(1))
    fields = {f['field'] for f in pc['self_basic']}
    assert 'residence' not in fields and fields == {'hometown', 'occupation'}
    assert '501室' not in json.dumps(pc, ensure_ascii=False)


@pytest.mark.parametrize('runtime,expected', [
    ('3c71aef93639ac91aa383dfa81a620d50dce9685462f60bc687748ab92860f9c',
     dict(direct_v3=False, rhythm_v4=False, people_wiki=False, voice_v5=False, voice_v6=False, voice_v7=False, prompt='legacy')),
    (reply_policy._DIRECT_V3_FIRST_RUNTIME,
     dict(direct_v3=True, rhythm_v4=False, people_wiki=False, voice_v5=False, voice_v6=False, voice_v7=False, prompt='v1')),
    (reply_policy._DIRECT_V3_SECOND_RUNTIME,
     dict(direct_v3=True, rhythm_v4=True, people_wiki=False, voice_v5=False, voice_v6=False, voice_v7=False, prompt='v4')),
    (reply_policy._PEOPLE_WIKI_RUNTIME,
     dict(direct_v3=True, rhythm_v4=True, people_wiki=True, voice_v5=False, voice_v6=False, voice_v7=False, prompt='v4')),
    (reply_policy._VOICE_V5_RUNTIME,
     dict(direct_v3=True, rhythm_v4=True, people_wiki=True, voice_v5=True, voice_v6=False, voice_v7=False, prompt='v5')),
    (reply_policy._VOICE_V6_RUNTIME,
     dict(direct_v3=True, rhythm_v4=True, people_wiki=True, voice_v5=False, voice_v6=True, voice_v7=False, prompt='v6')),
    (reply_policy._VOICE_V7_RUNTIME,
     dict(direct_v3=True, rhythm_v4=True, people_wiki=True, voice_v5=False, voice_v6=False, voice_v7=True, prompt='v7')),
    (reply_policy._RECOVERY_RUNTIME,
     dict(direct_v3=False, rhythm_v4=False, people_wiki=False, voice_v5=False, voice_v6=False, voice_v7=False, prompt='clean')),
    (reply_policy._WRITER_RUNTIME,
     dict(direct_v3=False, rhythm_v4=False, people_wiki=False, voice_v5=False, voice_v6=False, voice_v7=False, prompt='bound')),
    (reply_policy._NAMED_WIKI_RUNTIME,
     dict(direct_v3=False, rhythm_v4=False, people_wiki=False, voice_v5=False, voice_v6=False, voice_v7=False, prompt='bound')),
    (reply_policy._LOCAL_WIKI_RUNTIME,
     dict(direct_v3=False, rhythm_v4=False, people_wiki=False, voice_v5=False, voice_v6=False, voice_v7=False, prompt='bound')),
    (reply_policy._RHYTHM_RUNTIME,
     dict(direct_v3=False, rhythm_v4=False, people_wiki=False, voice_v5=False, voice_v6=False, voice_v7=False, prompt='bound')),
    (reply_policy._BOUND_RUNTIME,
     dict(direct_v3=False, rhythm_v4=False, people_wiki=False, voice_v5=False, voice_v6=False, voice_v7=False, prompt='bound')),
])
def test_reply_pipeline_runtime_flag_isolation(monkeypatch, runtime, expected):
    class DummyLogic:
        def __init__(self, *a, **k):
            pass

    monkeypatch.setattr(context_logic, 'ContextLogic', DummyLogic)
    monkeypatch.setattr(pipeline, 'resolve', lambda cfg, s: (SimpleNamespace(judge={}, threshold=0.5), None, None))
    monkeypatch.setattr(pipeline.ReplyPipeline, 'bind_sources', lambda self, **kw: None)
    gen = SimpleNamespace(_settings={}, _background=None, _retriever=SimpleNamespace(pool=None))
    cfg = dict(reply_pipeline=dict(material_agent='adaptive-v4', runtime_sha256=runtime, edit_chats=['private'],
                                   schema=1, max_shots_per_case=3, shots_char_budget=5000),
               retriever=dict(enabled=True, context_logic={}, switches={}), background={'policy': 'none'})
    rp = pipeline.ReplyPipeline(gen, cfg)
    assert (rp.direct_v3, rp.rhythm_v4, rp.people_wiki, rp.voice_v5, rp.voice_v6, rp.voice_v7) == (
        expected['direct_v3'], expected['rhythm_v4'], expected['people_wiki'],
        expected['voice_v5'], expected['voice_v6'], expected['voice_v7'])
    assert rp.bound_target == (expected['prompt'] == 'bound')
    assert rp.orig_clean == (expected['prompt'] in ('bound', 'clean'))
    assert rp.short_group_examples == (runtime in reply_policy._THREE_TURN_RUNTIMES)
    want_prompt = {'v1': pipeline.DIRECT_REVIEW_PROMPT, 'v4': pipeline.DIRECT_REVIEW_PROMPT_V4,
                   'v5': pipeline.DIRECT_REVIEW_PROMPT_V5, 'v6': pipeline.DIRECT_REVIEW_PROMPT_V6,
                   'v7': pipeline.DIRECT_REVIEW_PROMPT_V7}.get(expected['prompt'])
    if want_prompt is not None:
        assert rp.information_prompt == want_prompt
    elif expected['prompt'] in ('clean', 'bound'):
        assert ('网页引用须来自正文或摘要' in rp.information_prompt) == (expected['prompt'] == 'bound')
        assert '换词交还对方' in rp.information_prompt
        assert all(x not in rp.information_prompt for x in ('杀鸡儆猴', '那确实肥', '拿这么有名的开刀', '是不肯让步还是重罚'))
    else:
        assert rp.information_prompt not in (pipeline.DIRECT_REVIEW_PROMPT_V4, pipeline.DIRECT_REVIEW_PROMPT_V5,
                                             pipeline.DIRECT_REVIEW_PROMPT_V6, pipeline.DIRECT_REVIEW_PROMPT_V7)


@pytest.mark.parametrize('kind', ['group', 'private'])
def test_current_target_reaches_writer_and_review_once(env, monkeypatch, kind):
    from src.generator.context import persona

    photo = '[图片]\n' + persona._OCR_BOILER + '描述：紫色折纸风筝'
    _, _, calls, raw = _setup_harness(
        env, monkeypatch, kind=kind, runtime_target=reply_policy._implementation(),
        context_text=[('周末出门吗', False), (photo, False), ('我的上一句', True)])
    raw["kind"] = "observed"
    monkeypatch.setattr("src.data.online.time.time", lambda: 1700000500)
    for i, row in enumerate(raw['context']):
        row.update(timestamp=1700000000 + i * 60, time_basis='first_observed')
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    live.generator._builder._persona = '\n'.join(a for a, _ in persona._CLEAN_PERSONA_REPLACEMENTS)
    try:
        live.draft(dict(request_id='bound', input=raw))
    finally:
        live.close()
    user = calls['writer_users'][0]
    unread = user.split('<unread>')[1].split('</unread>')[0]
    assert '紫色折纸风筝' in unread and '我的上一句' not in unread
    assert '11-15 06:14' in unread and '观察' in unread and 'UTC+8' in user
    assert user.count('紫色折纸风筝') == 1 and persona._OCR_BOILER not in user
    assert '"replies"' in user.split('</materials>')[-1]
    review = json.loads(calls['review_messages'][0][-1]['content'])
    assert review['conversation']['target'] == 'context:1'


def test_example_uses_display_name_without_account_prefix():
    from src.generator.context.persona import PersonaPromptBuilder

    xml = ('<style_examples><example><context><message sender="甲">123456789@openim:\n'
           '想试试</message></context><response><message>支持</message></response></example></style_examples>')
    for value in (xml, xml.replace('123456789', 'team_a-99')):
        assert '甲：想试试' in PersonaPromptBuilder._plain_examples_text(value)


def test_bound_writer_handles_no_other_speaker_without_target_instruction(env, monkeypatch):
    from src.generator.context import persona

    _, _, calls, raw = _setup_harness(
        env, monkeypatch, runtime_target=reply_policy._implementation(), context_text=[('我的上一句', True)])
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    live.generator._builder._persona = '\n'.join(a for a, _ in persona._CLEAN_PERSONA_REPLACEMENTS)
    try:
        live.draft(dict(request_id='self-tail', input=raw))
    finally:
        live.close()
    assert '我的上一句' not in calls['writer_users'][0].split('<unread>')[1].split('</unread>')[0]
    assert '只接 unread' not in calls['writer_systems'][0]
    assert 'conversation.target' not in calls['review_messages'][0][0]['content']


@pytest.mark.parametrize('kind', ['group', 'private'])
@pytest.mark.parametrize('runtime,configured,enabled', [
    (reply_policy._RECOVERY_RUNTIME, ('group', 'private'), ()),
    (reply_policy._BOUND_RUNTIME, ('group', 'private'), ()),
    (reply_policy._RHYTHM_RUNTIME, ('group', 'private'), ('group', 'private')),
    (reply_policy._LOCAL_WIKI_RUNTIME, ('group', 'private'), ('group', 'private')),
    (reply_policy._implementation(), (), ()),
    (reply_policy._implementation(), ('group',), ('group',)),
    (reply_policy._implementation(), ('private',), ('private',)),
    (reply_policy._implementation(), ('group', 'private'), ('group', 'private'))])
def test_rhythm_reaches_writing_and_both_edits_only(env, monkeypatch, kind, runtime, configured, enabled):
    from src.generator.context import persona

    def review(n, body, system):
        if n == 1:
            src = body['conversation']['context'][-1]
            return json.dumps(dict(checks=[dict(reply=t, decision='revise', reason='修改', analysis='核对',
                evidence=[dict(source=src['source_id'], quote=_synthetic_quote(src['text']))])
                for t in body['replies']]), ensure_ascii=False)

    active = kind in enabled
    _, config, calls, raw = _setup_harness(
        env, monkeypatch, kind=kind, runtime_target=runtime, default_score=0.02, review_hook=review,
        repair_hook=lambda s, u: json.dumps(dict(replies=['另一句'])))
    if configured:
        for side in configured:
            cfg = config['reply_pipeline'][side]
            cfg['prompts'] = dict(cfg['prompts'], message_rhythm='合成节奏' + side)
        write_json(env.gdir / 'config.json', config)
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    live.generator._builder._persona = ('\n'.join(a for a, _ in persona._CLEAN_PERSONA_REPLACEMENTS)
        + '\n<message_rhythm>\n原节奏\n</message_rhythm>\n<tail>保留</tail>')
    try:
        live.draft(dict(request_id='rhythm', input=raw))
    finally:
        live.close()
    for stage in ('writer_systems', 'revision_systems', 'repair_systems'):
        assert calls[stage], stage
        for prompt in calls[stage]:
            assert prompt.count('合成节奏') == prompt.count('合成节奏' + kind) == int(active), stage
            if stage != 'repair_systems':
                assert prompt.count('原节奏') == int(not active)
                assert prompt.count('<message_rhythm>') == 1 and '<tail>保留</tail>' in prompt
    assert [json.loads(m[-1]['content'])['replies'] for m in calls['review_messages']] == [['好滴'], ['另一句']]
    assert '合成节奏' not in str(calls['review_messages'])


@pytest.mark.parametrize('value', ['  ', 12])
def test_invalid_rhythm_rejected_before_writing(env, monkeypatch, value):
    from src.infrastructure.config import ConfigError

    _, config, _, _ = _setup_harness(env, monkeypatch, runtime_target=reply_policy._implementation())
    config['reply_pipeline']['group']['prompts']['message_rhythm'] = value
    with pytest.raises(ConfigError, match='message_rhythm'):
        reply_policy.freeze(config)


@pytest.mark.parametrize('runtime,attempts', [(reply_policy._BOUND_RUNTIME, 3), (reply_policy._implementation(), 2)])
def test_repeated_revision_keeps_best_valid_draft(env, monkeypatch, runtime, attempts):
    from src.generator.context import persona

    def revise(system, user):
        return json.dumps(dict(keep=False, replies=['周六去'], source='C1', evidence='周六', phrase='周六去'))

    _, cfg, calls, raw = _setup_harness(
        env, monkeypatch, first_replies=('周六去吧',), default_score=0.03,
        score_map={('周六去',): 0.07}, strategy_hook=revise, runtime_target=runtime,
        context_text=[('周六去不去', False)])
    policy = cfg['reply_pipeline']['private']
    policy['edits'] = 3
    policy['prompts'] = dict(policy['prompts'], message_rhythm='合成节奏')
    write_json(env.gdir / 'config.json', cfg)
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    live.generator._builder._persona = ('\n'.join(a for a, _ in persona._CLEAN_PERSONA_REPLACEMENTS)
                                        + '\n<message_rhythm>合成</message_rhythm>')
    try:
        live.draft(dict(request_id='repeat-edit', input=raw))
    finally:
        live.close()
    assert len(calls['revision_systems']) == attempts
    assert json.loads(calls['review_messages'][0][-1]['content'])['replies'] == ['周六去']


@pytest.mark.parametrize('kind', ['private', 'group'])
@pytest.mark.parametrize('runtime,query,keep,lookup', [
    (reply_policy._RHYTHM_RUNTIME, '本人 residence', True, False),
    (reply_policy._LOCAL_WIKI_RUNTIME, '本人 residence', True, True),
    (reply_policy._implementation(), '本人 residence', True, True),
    (reply_policy._implementation(), '本人 school', False, True),
    (reply_policy._implementation(), '本人 hometown', False, True),
    (reply_policy._implementation(), '', False, False),
])
def test_local_personal_lookup_through_writer(env, monkeypatch, kind, runtime, query, keep, lookup):
    from src.generator.context import persona
    queries = []

    class Library(_StubBackground):
        def search(self, case, q, top_k=3, project_result=None):
            queries.append(q)
            if q == '本人 hometown':
                return dict(results=[])
            row = dict(card=dict(facts=[dict(field='residence', value='合成南岸')]))
            return dict(results=[project_result(row)])

    _, cfg, calls, raw = _setup_harness(
        env, monkeypatch, kind=kind, runtime_target=runtime, keep_first_candidate=keep,
        context_text=[({'本人 residence': '你平时住哪边呀', '本人 school': '从哪个学校毕业的',
                        '本人 hometown': '你老家在哪呀', '': '哈哈哈'}[query], False)])
    monkeypatch.setattr(_StrategyHistoryCase, 'lookup', lambda *args: [])
    cfg['reply_pipeline'][kind]['prompts']['search_turn'] = '旧版检索配置'
    write_json(env.gdir / 'config.json', cfg)
    calls['wiki_query'] = query
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    live.generator._builder._persona = '\n'.join(k for k, _ in persona._CLEAN_PERSONA_REPLACEMENTS)
    live.generator.pipeline.background = live.generator._background = Library()
    try:
        live.draft(dict(request_id='local', input=raw))
    finally:
        live.close()
    assert queries == ([query] if lookup else [])
    assert ('合成南岸' in calls['writer_users'][0]) == (lookup and keep)
    legacy = runtime == reply_policy._RHYTHM_RUNTIME
    latest = runtime == reply_policy._implementation()
    if latest:
        assert 'self_name' not in calls['focus_prompt']
        assert '「' + cfg['self_name'] + '」' in calls['focus_prompt'] and '新线索' in calls['search_prompt']
    assert ('本人资料' in calls['focus_prompt']) == (not legacy)
    assert ('本地 Wiki' in calls['search_prompt']) == (not legacy)
    assert ('个人事实要有依据' in calls['writer_systems'][0]) == legacy
    assert ('他人情况须有依据' in calls['review_messages'][0][0]['content']) == legacy

@pytest.mark.parametrize('kind', ['private', 'group'])
@pytest.mark.parametrize('outcome', ['allow', 'block', 'silence', 'information', 'error'])
@pytest.mark.parametrize('layout', [None, 'priority-v2', 'priority-v3'])
def test_single_codex_writer_in_live_pipeline(env, monkeypatch, kind, outcome, layout):
    from src.generator import codex_writer
    from src.generator.context import persona

    def review(_, body, system):
        if outcome == 'information':
            return json.dumps(
                dict(
                    checks=[
                        dict(
                            reply='三点到',
                            evidence=[],
                            analysis='与原话冲突',
                            decision='revise',
                            reason='与原话冲突',
                        )
                    ]
                ),
                ensure_ascii=False,
            )

    _, config, calls, raw = _setup_harness(
        env, monkeypatch, kind, review_hook=review, default_score=0.01 if outcome == 'block' else 0.8,
        context_text=[(f'合成近况{i}', False) for i in range(21)] if outcome == 'allow' else None,
    )
    policy = config['reply_pipeline']
    policy.pop('runtime_sha256')
    policy['first_draft'] = codex_writer.profile('test-writer')
    if layout:
        policy['writer_layout'] = layout
    requests = []
    monkeypatch.setattr(codex_writer, 'provider', lambda: {})

    def respond(self, prompt):
        requests.append(prompt)
        if outcome == 'error':
            raise LLMError('synthetic writer unavailable')
        return json.dumps({'replies': [] if outcome == 'silence' else ['三点到']}, ensure_ascii=False)

    monkeypatch.setattr(codex_writer.Writer, '_request', respond)
    write_json(env.gdir / 'config.json', reply_policy.freeze(config))
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    live.generator._builder._persona = '\n'.join(k for k, _ in persona._CLEAN_PERSONA_REPLACEMENTS)
    try:
        assert live.binding['reply_pipeline']['first_draft']['model'] == 'test-writer'
        assert live.binding['reply_pipeline']['writer_context_messages'] == 20
        if outcome == 'error':
            with pytest.raises(LLMError, match='synthetic writer unavailable'):
                live.draft(dict(request_id='single', input=raw))
        else:
            result = live.draft(dict(request_id='single', input=raw))
            assert result['pipeline']['decision'] == ('block' if outcome == 'information' else outcome)
            assert result['replies'] == (['三点到'] if outcome == 'allow' else [])
    finally:
        live.close()
    assert len(requests) == 1 and not calls['writer_systems']
    if layout:
        assert '"messages"' not in requests[0] and '"records"' not in requests[0]
        assert requests[0].count('replies') == 1 and requests[0].endswith('</unread>')
        assert requests[0].index('<history>') < requests[0].index('<unread>')
        assert '<materials>' not in requests[0]
    else:
        messages = json.loads(requests[0].split('\n', 1)[1])['messages']
        assert [m['role'] for m in messages] == ['system', 'user']
        assert messages[0]['content'].endswith('只输出合法 JSON，不要输出任何其他文字。')
        assert '<unread>' in messages[1]['content'] and '<materials>' in messages[1]['content']
    if outcome == 'allow':
        prompt = requests[0] if layout else messages[1]['content']
        history = prompt.split('<history>\n')[1].split('\n</history>')[0].splitlines()
        assert len(history) == 20 and '合成近况1' in history[0] and '合成近况0' not in prompt
        assert '合成近况20' in prompt.split('<unread>')[1]
        assert [m['text'] for m in calls['judge_messages']] == [f'合成近况{i}' for i in range(13, 21)]
    assert not calls['revision_systems'] and not calls['repair_systems']
    assert bool(calls['review_messages']) == (outcome not in ('error', 'silence'))
    assert calls['pointwise_drafts'] == ([('三点到',)] if outcome in ('allow', 'block') else [])


def test_priority_evidence_preserves_titles_names_quotes_and_complete_replies():
    from src.generator.context.persona import PersonaPromptBuilder, priority_materials
    page = dict(source='web', data=dict(title='展览时间', site='example.org', date='2026-02-01',
                                      excerpt='周末照常开放', document='前言。周末照常开放。附表。'))
    context = dict(group_addresses=[dict(term='小橘', name='小北')],
                   peers=[dict(name='小南', wiki_cards=[dict(date='2025-11-06', peer='吃过了？', me='等你呢')])])
    text = priority_materials(dict(people_context=context, materials=dict(records=[page])))
    for s in ('展览时间', 'example.org', '2026-02-01', '小橘', '小北', '小南', '2025-11-06', '吃过了？', '等你呢'):
        assert s in text
    assert text.count('周末照常开放') == 1 and '"records"' not in text
    xml = '<style_examples>' + ''.join(
        f'<example><context><message sender="甲">{"例" * 200}</message><message sender="乙">第{i}句</message>'
        f'</context><response><message>回答{i}</message></response></example>' for i in range(3)) + '</style_examples>'
    examples = PersonaPromptBuilder._plain_examples_text(xml, budget=100)
    assert len(examples) <= 100
    for i in range(3):
        assert f'回答{i}' in examples and f'第{i}句' in examples
    compact = PersonaPromptBuilder._plain_examples_text(xml, budget=21, paired=True)
    for i in range(3):
        assert f'乙：第{i}句\n本人回：回答{i}' in compact
    assert '例' not in compact
    wiki = dict(source='wiki', data=dict(origin='群资料', text='一起上过学', source='page'))
    brief = priority_materials(dict(materials=dict(records=[wiki, page, page])), compact=True)
    assert '一起上过学' in brief and 'text=' not in brief and brief.count('展览时间') == 1


@pytest.mark.parametrize('window', [None, 8, 20.0])
def test_frozen_writer_window_cannot_silently_revert(env, monkeypatch, window):
    from src.infrastructure.config import ConfigError
    _, cfg, _, _ = _setup_harness(env, monkeypatch, runtime_target=reply_policy._implementation())
    if window is None:
        del cfg['reply_pipeline']['writer_context_messages']
    else:
        cfg['reply_pipeline']['writer_context_messages'] = window
    with pytest.raises(ConfigError, match='写稿上文窗口'):
        reply_policy.freeze(cfg)


@pytest.mark.parametrize('version,limit', [
    ('writer', 8), ('context-window', 20), ('adjacent-unread', 7),
    ('address-v3', 8), ('address-v5', 8), ('scene-example', 8), ('interaction', 8),
    ('writer-context', 20), ('current', 20)])
@pytest.mark.parametrize('kind', ['private', 'group'])
def test_writer_history_and_example_turns(env, monkeypatch, version, limit, kind):
    from src.generator.context import persona
    from src.generator.fewshot.session import RecallSession

    runtime = {'writer': reply_policy._WRITER_RUNTIME, 'context-window': reply_policy._CONTEXT_WINDOW_RUNTIME,
               'address-v3': reply_policy._ADDRESS_RUNTIME, 'address-v5': reply_policy._REPLY_ADDRESS_RUNTIME,
               'scene-example': reply_policy._SCENE_EXAMPLE_RUNTIME, 'current': reply_policy._implementation(),
               'interaction': reply_policy._INTERACTION_RUNTIME, 'writer-context': reply_policy._WRITER_CONTEXT_RUNTIME,
               'adjacent-unread': reply_policy._HISTORY_UNREAD_RUNTIME}[version]
    _, cfg, calls, raw = _setup_harness(
        env, monkeypatch, kind=kind, runtime_target=runtime,
        peer_view='address-v3' if version == 'address-v3' else (
            'address-v5' if version in ('address-v5', 'scene-example', 'interaction', 'writer-context', 'current') else None),
        context_text=[(f'近况第{i}句', False) for i in range(23)] + [('刚补充过', True)])
    example = dict(id='sample', context_messages=[
        dict(sender=name, is_self=name == '我', text=text)
        for name, text in [('乙', '早先的话'), ('我', '旧话'), ('乙', '头句'), ('乙', '连发'),
                           ('我', '哪天'), ('乙', '周日'), ('乙', '晚上')]], reply=['好啊', '见面聊'])
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    live.generator._builder._persona = '\n'.join(a for a, _ in persona._CLEAN_PERSONA_REPLACEMENTS)
    monkeypatch.setattr(live.generator.pipeline.logic, 'rank', lambda *args: ([example], []))
    monkeypatch.setattr(material_agent.ReviewableMaterialAgent, 'choose_examples',
                        lambda self, context, ranked, rows, count, deadline: rows)
    monkeypatch.setattr(type(live.generator._retriever), 'render_selected',
                        lambda self, rows, max_chars: RecallSession.render(rows, max_chars))
    try:
        live.draft(dict(request_id='history-window', input=raw))
    finally:
        live.close()
    user = calls['writer_users'][0]
    history = user.split('<history>\n')[1].split('\n</history>')[0]
    between = user.split('</history>')[1].split('<unread>')[0]
    examples = user.split('</history>')[1].split('<materials>')[0]
    assert len(history.splitlines()) == limit
    first_expected = '近况第4句' if limit == 20 else '近况第16句'
    assert first_expected in history.splitlines()[0]
    assert '刚补充过' in history and '近况第22句' not in history
    assert user.count('近况第22句') == 1 and '近况第22句' in user.split('<unread>')[1]
    assert (between.strip() == '') == (version == 'adjacent-unread')
    assert ('[待回复内容见 unread]' in history) == (version != 'adjacent-unread')
    assert ('早先的话' in examples) == (version != 'context-window' and kind == 'private')
    assert [m['text'] for m in calls['judge_messages']] == [m['text'] for m in raw['context'][-8:]]
    if version == 'current':
        assert cfg['reply_pipeline']['writer_context_messages'] == 20
    assert all(word in examples for word in ('头句', '连发', '哪天', '周日', '晚上', '好啊', '见面聊'))


@pytest.mark.parametrize('runtime,layout', [
    (reply_policy._VOICE_V7_RUNTIME, 'target-last-v1'),
    (reply_policy._RECOVERY_RUNTIME, 'target-last-v1'),
    (reply_policy._WRITER_RUNTIME, 'target-last-v1'),
    (reply_policy._LAYOUT_RUNTIME, 'unknown')])
def test_invalid_writer_layout(env, monkeypatch, runtime, layout):
    _setup_harness(env, monkeypatch, runtime_target=runtime)
    config = read_json(env.gdir / 'config.json')
    reply_policy.freeze(config)
    config['reply_pipeline']['writer_layout'] = layout
    with pytest.raises(reply_policy.ConfigError, match='写稿排布'):
        reply_policy.freeze(config)


@pytest.mark.parametrize('version,expected_layout,limit', [
    ('writer', 'separated', 8), ('adjacent_unread', 'adjacent', 7), ('account', 'separated', 20),
    ('peer-window', 'separated', 20), ('peer-adjacent', 'adjacent', 7),
    ('repeat', 'target-last', 20)])
@pytest.mark.parametrize('kind', ['private', 'group'])
def test_history_unread_layout_by_runtime(env, monkeypatch, version, expected_layout, limit, kind):
    from src.generator.context import persona
    from src.generator.fewshot.session import RecallSession

    runtime = {'writer': reply_policy._WRITER_RUNTIME, 'adjacent_unread': reply_policy._HISTORY_UNREAD_RUNTIME,
               'peer-window': reply_policy._PEER_WINDOW_RUNTIME, 'peer-adjacent': reply_policy._PEER_RUNTIME,
               'account': reply_policy._implementation(), 'repeat': reply_policy._implementation()}[version]
    _, _, calls, raw = _setup_harness(
        env, monkeypatch, kind=kind, runtime_target=runtime,
        writer_layout='target-last-v1' if version == 'repeat' else None,
        context_text=[(f'近况第{i}句', False) for i in range(23)] + [('刚补充过', True)])
    example = dict(id='sample', context_messages=[
        dict(sender='乙', is_self=False, text='早先示例话'), dict(sender='我', is_self=True, text='示例回复')],
        reply=['好啊'])
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    live.generator._builder._persona = '\n'.join(a for a, _ in persona._CLEAN_PERSONA_REPLACEMENTS)
    monkeypatch.setattr(live.generator.pipeline.logic, 'rank', lambda *args: ([example], []))
    monkeypatch.setattr(material_agent.ReviewableMaterialAgent, 'choose_examples',
                        lambda self, context, ranked, rows, count, deadline: rows)
    monkeypatch.setattr(type(live.generator._retriever), 'render_selected',
                        lambda self, rows, max_chars: RecallSession.render(rows, max_chars))
    try:
        result = live.draft(dict(request_id='unread-layout', input=raw))
    finally:
        live.close()

    user = calls['writer_users'][0]
    history = user.split('<history>\n')[1].split('\n</history>')[0]
    between = user.split('</history>')[1].split('<unread>')[0]
    unread = user.split('<unread>\n')[1].split('\n</unread>')[0]

    assert len(calls['review_messages']) == len(calls['pointwise_drafts']) == 1
    assert len(history.splitlines()) == limit
    assert '近况第22句' in unread
    if expected_layout == 'target-last':
        assert '[待回复内容见 unread]' not in user
        assert history.count(unread) == 1 and user.count(unread) == 2
        assert history.index(unread) < history.index('刚补充过')
        assert '早先示例话' in between
        assert user.index('</materials>') < user.index('<unread>') < user.index('只输出 JSON 对象')
        assert user.count('<unread>') == 1
    elif expected_layout == 'separated':
        assert '[待回复内容见 unread]' in history
        assert '早先示例话' in between
    else:
        assert between.strip() == ''
        assert '[待回复内容见 unread]' not in user
        assert '近况第22句' not in history
        assert '刚补充过' in history and '近况第22句' in unread
        assert user.count('近况第22句') == 1
        assert '早先示例话' in user.split('<unread>')[1]


@pytest.mark.parametrize('kind', ['group', 'private'])
@pytest.mark.parametrize('outcome', ['hit', 'unresolved', 'error', 'disabled'])
def test_bound_peer_independent_of_fact_filter(env, monkeypatch, kind, outcome):
    from src.generator.context import persona

    _, _, calls, raw = _setup_harness(
        env, monkeypatch, kind, runtime_target=reply_policy._WRITER_RUNTIME,
        context_text=[('上一个话题', False), ('我也去', False), ('我上一条', True)])
    raw['kind'] = 'observed'
    raw['context'][1]['sender'] = '小南'
    monkeypatch.setattr('src.data.online.time.time', lambda: 1700000500)
    for i, row in enumerate(raw['context']):
        row.update(timestamp=1700000000 + i * 60, time_basis='first_observed')
    seen = []
    cards = [dict(text='老同学', source='sample'), dict(text='我以前回过的话', source='pair')]

    def lookup(case, sender):
        seen.append((case['chat_type'], sender))
        if outcome == 'error':
            raise RuntimeError('broken provider')
        if outcome == 'unresolved':
            return dict(status='unknown_speaker')
        return dict(status='hit', account='sample-account', cards=cards)

    live = DraftRuntime('draft-test', generator_ref='g-0001')
    live.generator._builder._persona = '\n'.join(k for k, _ in persona._CLEAN_PERSONA_REPLACEMENTS)
    try:
        if outcome != 'disabled':
            live.generator.pipeline.bind_sources(peer_lookup=lookup)
        result = live.draft(dict(request_id='peer', input=raw))
    finally:
        live.close()
    assert seen == ([] if outcome == 'disabled' else [(kind, '小南')])
    assert result['pipeline']['decision'] == 'allow'
    writer = calls['writer_users'][0]
    review = json.loads(calls['review_messages'][0][-1]['content'])
    assert review['conversation']['target'] == 'context:1'
    assert not json.loads(writer.split('<materials>')[1].split('</materials>')[0])['records']
    assert ('<people_context>' in writer) == ('people_background' in review) == (outcome == 'hit')
    if outcome == 'hit':
        peer = json.loads(writer.split('<people_context>')[1].split('</people_context>')[0])['peers'][0]
        assert peer == dict(name='小南', wiki_cards=cards)
        assert 'sample-account' not in writer and review['people_background'][0]['wiki_cards'] == cards
    if outcome != 'disabled':
        expected = 'unknown_speaker' if outcome == 'unresolved' else outcome
        assert result['pipeline']['retrieval']['peer_context'] == expected
    if outcome == 'error':
        assert result['pipeline']['failed_stage'] == 'lookup'


@pytest.mark.parametrize('kind', ['group', 'private'])
@pytest.mark.parametrize('version', ['original', 'scene-v1', 'topic-v2'])
def test_peer_scene_selects_one_in_scope_exchange(env, monkeypatch, kind, version):
    from src.generator.context import persona
    new = version != 'original'
    _, _, calls, raw = _setup_harness(
        env, monkeypatch, kind, runtime_target=reply_policy._implementation() if new else reply_policy._LAYOUT_RUNTIME,
        writer_layout='target-last-v1', peer_view=version if new else None,
        context_text=[('桔子说到家了', False), ('我的保温杯忘带了', False), ('昨天青梨也忘了', True)])
    raw['kind'] = 'observed'
    raw['context'][1]['sender'] = '小南'
    monkeypatch.setattr('src.data.online.time.time', lambda: 1700000500)
    for i, row in enumerate(raw['context']):
        row.update(timestamp=1700000000 + i * 60, time_basis='first_observed')
    calls['topic'] = '忘记带保温杯'
    meeting = dict(peer='几点开会', me='马上', source='other')
    bottle = dict(peer='保温杯在哪', me='落车上啦', source='sample')
    address = dict(term='桔子', name='小北', source='group')

    def lookup(case, speaker, *, scene=False):
        assert speaker == '小南'
        if not scene:
            return dict(status='hit', cards=[meeting])
        profile = dict(addresses=[address, dict(term='青梨', name='小东', source='group')] if kind == 'group' else [],
                       relations=[], pairs=[dict(ts=1800000000, card=dict(bottle, me='未来')),
                                            dict(ts=1600000001, card=meeting), dict(ts=1600000000, card=bottle)])
        return dict(status='hit', account='only-in-trace', profile=profile)

    live = DraftRuntime('draft-test', generator_ref='g-0001')
    live.generator._builder._persona = '\n'.join(k for k, _ in persona._CLEAN_PERSONA_REPLACEMENTS)
    try:
        live.generator.pipeline.bind_sources(peer_lookup=lookup)
        live.draft(dict(request_id='peer', input=raw))
    finally:
        live.close()
    writer = calls['writer_users'][0]
    review = json.loads(calls['review_messages'][0][-1]['content'])
    expected = [bottle] if new else [meeting]
    context = json.loads(writer.split('<people_context>')[1].split('</people_context>')[0])
    peer = context['peers'][0]
    assert peer == dict(name='小南', wiki_cards=expected)
    assert review['people_background'][0]['wiki_cards'] == expected
    addresses = [address] if new and kind == 'group' else []
    assert context.get('group_addresses', []) == addresses
    assert review['people_background'][1:] == [dict(a, kind='group_address', source_id='background:1')
                                               for a in addresses]
    assert 'only-in-trace' not in writer and '未来' not in str(peer)


def test_peer_scene_keeps_distinct_facts_and_no_unrelated_pair():
    from src.generator.context.peer import select_peer
    shared = dict(source='page', text='以前一起上学')
    extra = dict(source='page', text='现在同事')
    profile = dict(relations=[shared, extra], addresses=[],
                   pairs=[dict(ts=1, card=dict(peer='中午吃啥', me='面', source='food'))])
    case = dict(context=[dict(text='帮带一下雨伞')], input_cutoff=dict(timestamp=2))
    parts = dict(target_line=1, focus=dict(related=[]), materials=dict(records=[dict(source='wiki', data=shared)]))
    result = select_peer(dict(status='hit', account='a', profile=profile), case, parts)
    assert result['cards'] == [extra]
    assert result['selection']['selected'] is None


@pytest.mark.parametrize('view', ['scene-v1', 'topic-v2'])
def test_peer_scene_uses_selected_subject_instead_of_incidental_overlap(view):
    from src.generator.context.peer import select_peer
    unrelated = dict(peer='春日展销会早就结束了', me='下次去', source='old')
    profile = dict(relations=[], addresses=[], pairs=[dict(ts=1, card=unrelated)])
    case = dict(context=[dict(text='春日展销会'), dict(text='陶艺课报名了吗')], input_cutoff=dict(timestamp=2))
    focus = dict(related=[1], anchors=['陶艺课'], topic='陶艺课报名')
    parts = dict(target_line=2, focus=focus, materials=dict(records=[]))
    expected = [unrelated] if view == 'scene-v1' else []
    hit = dict(status='hit', account='a', profile=profile)
    assert select_peer(hit, case, parts, view=view)['cards'] == expected
    focus['anchors'] = []
    assert select_peer(hit, case, parts, view=view)['cards'] == expected
    correct = dict(peer='陶艺课还有名额', me='帮我留个位置', source='same')
    profile['pairs'].append(dict(ts=1, card=correct))
    assert select_peer(hit, case, parts, view='topic-v2')['cards'] == [correct]

@pytest.mark.parametrize('kind,view,expected', [
    ('group', 'topic-v2', []),
    ('group', 'address-v3', ['小帆', '阿藤', '石头', '阿乐']),
    ('private', 'address-v3', []),
    ('group', 'address-v4', ['小帆']),
    ('private', 'address-v4', []),
    ('group', 'address-v5', ['小帆', '阿藤']),
    ('private', 'address-v5', []),
])
def test_address_binding_follows_selected_example_and_actual_draft(env, monkeypatch, kind, view, expected):
    from src.generator.context import persona
    _, _, calls, raw = _setup_harness(
        env, monkeypatch, kind, runtime_target=reply_policy._implementation(), peer_view=view,
        context_text=[('赶上末班车啦', False)], first_replies=('橘子跑得挺快',))
    raw['kind'] = 'observed'
    monkeypatch.setattr('src.data.online.time.time', lambda: 1700000500)
    raw['context'][0].update(sender='小帆', timestamp=1700000000, time_basis='first_observed')
    terms = [dict(term=t, name=n, source='本会话') for t, n in
             [('小帆', '帆船'), ('阿藤', '紫藤'), ('橘子', '青橘'), ('石头', '石英'), ('阿乐', '音乐')]]
    def lookup(case, speaker, *, scene):
        assert speaker == '小帆' and scene
        return dict(status='hit', account='hidden', profile=dict(addresses=terms if kind=='group' else [],
                                                                relations=[], pairs=[]))
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    builder = live.generator._builder
    builder._persona = '\n'.join(k for k, _ in persona._CLEAN_PERSONA_REPLACEMENTS)
    original = builder.build_messages
    def with_example(case, style, *args, **kwargs):
        xml = ('<style_examples><example><context><message sender="石头">散会了</message></context>'
               '<response><message>阿藤快来\n引用：阿乐：谁到了</message></response></example></style_examples>')
        return original(case, xml, *args, **kwargs)
    monkeypatch.setattr(builder, 'build_messages', with_example)
    try:
        live.generator.pipeline.bind_sources(peer_lookup=lookup)
        live.draft(dict(request_id='address', input=raw))
    finally:
        live.close()
    writer = calls['writer_users'][0]
    review = json.loads(calls['review_messages'][0][-1]['content'])
    assert '阿藤快来\n引用：阿乐：谁到了' in writer and 'hidden' not in writer
    assert ('示例里的称呼' in writer) == (view in ('address-v3', 'address-v4', 'address-v5'))
    compact = view in ('address-v4', 'address-v5')
    if compact:
        assert '"wiki_cards": []' not in writer
        assert not any(p['kind'] == 'peer_context' for p in review.get('people_background', []))
        if kind == 'private':
            assert '<people_context>' not in writer and 'people_background' not in review
    if expected:
        ctx = json.loads(writer.split('<people_context>')[1].split('</people_context>')[0])
        assert ctx.get('peers', []) == ([] if compact else [dict(name='小帆', wiki_cards=[])])
        assert [a['term'] for a in ctx['group_addresses']] == expected
        assert '橘子' not in writer
        assert '称呼' in calls['review_messages'][0][0]['content']
    seen = [a['term'] for a in review.get('people_background', []) if a['kind'] == 'group_address']
    assert seen == (['橘子'] if expected else [])
    assert '石头：散会了' in writer and '石头' not in str(review.get('people_background'))
    assert ('speaker_identity' in review) == compact


@pytest.mark.parametrize('kind', ['group', 'private'])
@pytest.mark.parametrize('matched', [False, True])
@pytest.mark.parametrize('view', ['address-v4', 'address-v5'])
def test_reviewer_knows_draft_author_independently_of_peer_material(env, monkeypatch, kind, matched, view):
    from src.generator.context import persona
    _, config, calls, raw = _setup_harness(
        env, monkeypatch, kind, runtime_target=reply_policy._implementation(), peer_view=view,
        context_text=[('小溪也报名了吗', False)], first_replies=('我报了',))
    config['self_name'] = '小溪'
    write_json(env.gdir / 'config.json', config)
    raw['kind'] = 'observed'
    monkeypatch.setattr('src.data.online.time.time', lambda: 1700000500)
    raw['context'][0].update(sender='晚风', timestamp=1700000000, time_basis='first_observed')
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    live.generator._builder._persona = '\n'.join(k for k, _ in persona._CLEAN_PERSONA_REPLACEMENTS)
    relation = dict(text='同一支球队', source='合成资料')
    hit = (dict(status='hit', account='peer', profile=dict(addresses=[], relations=[relation], pairs=[]))
           if matched else dict(status='unknown_speaker'))
    try:
        live.generator.pipeline.bind_sources(peer_lookup=lambda *a, **kw: hit)
        live.draft(dict(request_id='self-name', input=raw))
    finally:
        live.close()
    system, payload = calls['review_messages'][0]
    body = json.loads(payload['content'])
    assert '你是小溪' in calls['writer_systems'][0]
    assert body['speaker_identity'] == dict(self_name='小溪')
    assert 'speaker_identity.self_name' in system['content']
    assert (relation['text'] in calls['writer_users'][0]) == matched
    assert [p['wiki_cards'] for p in body.get('people_background', [])] == ([[relation]] if matched else [])
    assert body['conversation']['context'][-1]['sender'] == '晚风'


def test_address_profile_resolves_even_without_topic_overlap():
    from src.generator.context.peer import select_peer
    case = dict(chat_type='group', context=[dict(sender='小帆', text='明天去看展')])
    parts = dict(target_line=1, focus=dict(topic='看展', related=[]), materials=dict(records=[]))
    address = dict(term='小帆', name='帆船', source='会话')
    hit = dict(status='hit', account='person', profile=dict(addresses=[address], relations=[], pairs=[]))
    assert select_peer(hit, case, parts, view='topic-v2')['status'] == 'empty'
    assert select_peer(hit, case, parts, view='address-v3')['group_addresses'] == [address]
    from src.generator.context.peer import peer_material, review_context, style_context
    parts['address_view'] = True
    parts['people_context'], parts['people_material'] = peer_material('小帆', dict(cards=[]))
    style_context(parts, '小帆回来啦')
    assert 'group_addresses' not in parts['people_context']
    people, rules = review_context(parts, ['周末去呗'], '原核对')
    assert rules == '原核对' and len(people) == 1
    for state in ['unknown_speaker', 'ambiguous', 'outside_scope']:
        assert select_peer(dict(status=state), case, parts, view='address-v3') == dict(status=state)


@pytest.mark.parametrize('kind', ['group', 'private'])
@pytest.mark.parametrize('mode', ['baseline', 'supported', 'no_match', 'empty', 'interaction', 'combined'])
def test_scene_method_uses_ranked_human_examples(env, monkeypatch, kind, mode):
    from src.generator.context import persona
    from src.generator.fewshot.session import RecallSession

    enabled = mode != 'baseline'
    by_interaction = mode in ('interaction', 'combined')
    runtime = {'baseline': reply_policy._REPLY_ADDRESS_RUNTIME, 'interaction': reply_policy._INTERACTION_RUNTIME,
               'supported': reply_policy._SCENE_EXAMPLE_RUNTIME}.get(mode, reply_policy._implementation())
    _, cfg, calls, raw = _setup_harness(
        env, monkeypatch, kind, peer_view='address-v5',
        runtime_target=runtime,
        context_text=[('轮到我上场啦', False)])
    if enabled:
        cfg['reply_pipeline']['scene_examples_before'] = 1650000000
        if by_interaction:
            cfg['reply_pipeline']['example_rank'] = 'interaction-v1'
        write_json(env.gdir / 'config.json', cfg)
        calls['lookup_plan'] = dict(scene='分享', subscene='临场报信', why='即将上场')
    raw['kind'] = 'observed'
    raw['context'][0].update(timestamp=1700000000, time_basis='first_observed')
    monkeypatch.setattr('src.data.online.time.time', lambda: 1700000500)
    history = [dict(sender=str(i), text=f'前文{i}', is_self=False) for i in range(5)]
    rows = [dict(id=str(i), context_messages=history, reply=[f'加油{i}'],
                 source_chat_id=raw['source_chat_id']) for i in range(5)] if mode != 'empty' else []
    calls['method'] = dict(support=[1, 3], move='简短鼓劲', why='两次都在打气') if mode == 'supported' else dict(
        support=[], move='', why='未找到相似互动')
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    gen = live.generator
    gen._builder._persona = '\n'.join(k for k, _ in persona._CLEAN_PERSONA_REPLACEMENTS)
    monkeypatch.setattr(gen._retriever, 'retrieve', lambda **kw: rows)
    monkeypatch.setattr(gen._retriever, 'render_selected', RecallSession.render)
    monkeypatch.setattr(gen.pipeline.logic, 'rank', lambda ctx, examples, count, **kw:
                        (examples[:count], [dict(id=r['id'], logic=1.) for r in examples]))
    try:
        live.draft(dict(request_id='scene-example', input=raw))
    finally:
        live.close()
    writer = calls['writer_users'][0]
    assert ('subscene' in calls['focus_prompt']) == enabled
    assert ('分享 → 临场报信' in writer) == enabled
    assert ('简短鼓劲' in writer) == (mode == 'supported')
    assert ('scene_request' in calls) == (mode in ('supported', 'no_match') or by_interaction)
    if 'scene_request' in calls:
        assert len(calls['scene_request']['examples']) == writer.count('本人当时回复：') == 3
        assert '前文1' not in writer and '前文2' in writer
        if by_interaction:
            assert len(calls['match_request']['exchanges']) == 5
            assert [x['reply'] for x in calls['scene_request']['examples']] == [['加油2'], ['加油4'], ['加油3']]
            assert writer.index('加油2') < writer.index('加油4') < writer.index('加油3')
            assert '加油0' not in writer and '加油1' not in writer
        else:
            assert 'match_request' not in calls
            assert '加油2' in writer and '加油3' not in writer
    if mode == 'empty':
        assert '本人当时回复：' not in writer


@pytest.mark.parametrize('kind', ['group', 'private'])
@pytest.mark.parametrize('mode, fits, expected', [
    ('action-v1', [19, 21], [21]), ('action-v1', [], []), ('action-v1', [0, 1], [1]),
    ('fine-v2', [19, 21], [21]), ('fine-v2', [], []), ('fine-v2', [0, 1], [1]),
    ('direct-v1', [19, 21], [19]), ('fine-v1', [19, 21], [21]),
    ('direct-v1', [], []), ('fine-v1', [], []), ('fine-v1', [0, 1, 2, 3], [0, 1, 2]),
    ('direct-v1', [0], []), ('fine-v1', [0, 1], [1])])
def test_only_fitting_examples_reach_writer(env, monkeypatch, kind, mode, fits, expected):
    from src.generator.context import persona
    from src.generator.fewshot.session import RecallSession

    _, cfg, calls, raw = _setup_harness(env, monkeypatch, kind, peer_view='address-v5',
        runtime_target=reply_policy._implementation(), context_text=[('比赛开始啦', False)])
    cfg['reply_pipeline'].update(scene_examples_before=1650000000, example_rank=mode)
    write_json(env.gdir / 'config.json', cfg)
    support = [2] if expected == [1] else list(range(1, len(expected)+1))
    calls.update(lookup_plan=dict(scene='分享', subscene='临场报信', why='开场'),
                 method=dict(support=support, move='鼓劲' if support else '', why='开场'), fits=[f'候选{i}' for i in fits])
    raw['kind'] = 'observed'
    raw['context'][0].update(timestamp=1700000000, time_basis='first_observed')
    monkeypatch.setattr('src.data.online.time.time', lambda: 1700000500)
    rows = [dict(id=str(i), context_messages=[dict(sender='乙', is_self=False, text=f'上文{i}')],
                 reply=[f'候选{i}'], source_chat_id=raw['source_chat_id']) for i in range(60)]
    if mode == 'action-v1':
        rows[21]['context_messages'].extend([dict(sender='甲', is_self=True, text='我来记分'),
                                             dict(sender='乙', is_self=False, text='那就靠你啦')])
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    gen = live.generator
    gen._builder._persona = '\n'.join(k for k, _ in persona._CLEAN_PERSONA_REPLACEMENTS)
    monkeypatch.setattr(gen._retriever, 'retrieve', lambda **kw: rows[:kw['limit']])
    monkeypatch.setattr(gen._retriever, 'render_selected', RecallSession.render)
    monkeypatch.setattr(gen.pipeline.logic, 'rank', lambda ctx, examples, count, **kw:
                        (examples[:count], [dict(id=r['id'], recall_rank=i, logic=1.)
                                            for i, r in enumerate(examples, 1)]))
    try:
        live.draft(dict(request_id='direct-only', input=raw))
    finally:
        live.close()
    writer = calls['writer_users'][0]
    assert writer.count('本人当时回复：') == len(expected)
    batches = calls['fit_requests']
    if mode in ('fine-v2', 'action-v1'):
        from src.generator import material_agent
        action = mode == 'action-v1'
        assert calls['fit_prompt'] == (material_agent.FIT_ACTION if action else material_agent.FIT_SHORTLIST)
        if fits:
            assert calls['move_prompt'] == (material_agent.ACTION_MOVE if action else material_agent.SCENE_MOVE)
        request, = batches
        if action:
            assert request['eligible'][-1]['before'][1] == dict(sender='本人', text='我来记分')
            assert ('我来记分' in writer) == (21 in expected)
        assert request['topic'] == '合成话题'
        assert [e['reply'][0] for e in request['eligible']] == [f'候选{i}' for i in [*range(19), 21]]
    else:
        assert len(batches) == (2 if mode == 'fine-v1' else 1)
        assert all('topic' not in x and len(x['eligible']) == 20 for x in batches)
    assert ('scene_request' in calls) == bool(fits)
    if expected:
        assert '示例 1' in writer and '示例 2 里' not in writer
        assert all(f'本人：候选{i}' in writer for i in expected)
