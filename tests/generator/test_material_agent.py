import json
from types import SimpleNamespace

import pytest

from src.generator import material_agent as agent
from test_group_strategy import make_cfg, make_row, make_t_body


def memory(entries, calls):
    def score(query, texts, *, complete):
        calls.append((query, texts, complete))
        return [dict(entries)[text] for text in texts], dict(eligible_messages=len(texts))
    owner = SimpleNamespace(backend=SimpleNamespace(score=score), sources=SimpleNamespace(check=lambda: None))
    rows = [SimpleNamespace(text=text, timestamp=i + 1, sender='同伴', is_self=False)
            for i, (text, _) in enumerate(entries)]
    return SimpleNamespace(owner=owner, messages=rows)


def focus(**kw):
    return dict(dict(target=3, related=[1], topic='当前讨论的方案', why='需要资料',
                     anchors=['方案'], wiki='', web='', memory='history'), **kw)


def run(chat, *, kind='group', **kwargs):
    engine = agent.MaterialAgent(make_cfg(), chat_fn=lambda turns, _: json.dumps(
        chat(turns[0]['content'], json.loads(turns[1]['content']))), score_fn=lambda *_: .9, **kwargs)
    row = dict(make_row(), chat_type=kind)
    _, info = engine.run(row, make_t_body(), ['原稿'], None)
    return engine, info


@pytest.mark.parametrize('kind', ['group', 'private'])
def test_target_then_one_complete_query_and_selective_handoff(kind):
    calls = []
    history = memory([('其他项目', .99), ('方案可提前申请', .81), ('方案可提前申请', .81),
                      ('方案已过期', .05)], calls)

    def chat(prompt, body):
        if prompt == agent.FOCUS:
            assert body['targets'] == [1, 3]
            return focus(wiki='测试项目')
        if prompt == agent.FOLLOW:
            assert set(body['local']) == {'H1', 'L1'}
            return dict(web='', why='已有信息足够')
        if prompt == agent.FILTER:
            assert set(body['materials']) == {'H1', 'L1'}
            return dict(keep=['H1'], why='只用直接相关的旧话')
        assert body['topics'] == [dict(target='C3', topic='当前讨论的方案', records=['R1'])]
        assert body['records']['R1']['text'] == '方案可提前申请'
        assert body['record_sources'] == {'R1': 'history'}
        return dict(replies=['可以提前申请'], source='R1', evidence='提前申请', phrase='提前申请')

    engine, info = run(chat, kind=kind, mem_search=lambda: history, wiki_search=lambda *_: [{'facts': []}],
                       search_fn=lambda *_: pytest.fail('unexpected web'))
    assert len(calls) == 1 and calls[0][0] == '我们今晚讨论方案\n你有什么想法' and calls[0][-1]
    assert info['retrieval']['sources']['history']['to_writer'] == 1
    assert info['retrieval']['sources']['wiki']['to_writer'] == 0
    assert len(engine.evidence) == 1


def test_no_relevant_message_is_a_valid_result():
    history = memory([('另一家公司', .97)], [])
    assert agent.focused_memory(history, 'history', '新方案', ['方案'])[0] == []
    assert agent.focused_memory(history, 'self', '新方案', [])[0] == []
    assert not agent._focus(focus(target=2), [1, 3], {1, 2, 3})
    assert not agent._focus(focus(related=[999]), [1, 3], {1, 2, 3})


@pytest.mark.parametrize('mode', ['read', 'reject', 'failed', 'discard', 'invalid'])
def test_web_subject_isolation_empty_and_failure(mode):
    seen = []
    page = '机构甲发布新方案，开放申请。\n另一个机构考虑出售资产。'
    url = 'https://example.org/news?v=1'
    doc = dict(title='方案公告', url=url, snippet='这是一段方案的摘要。')
    def browse(value, _):
        assert value == url
        seen.append(value)
        if mode == 'failed':
            raise OSError('failed to read')
        return page

    def chat(prompt, body):
        if prompt == agent.FOCUS:
            return focus(web='方案公告', memory='')
        if prompt == agent.PAGE:
            assert list(body['pages']) == ['W1']
            return dict(id='' if mode == 'reject' else 'W1', read=mode != 'reject', why='核对主体')
        if prompt == agent.FILTER:
            assert body['materials']['P1'] == page.splitlines()[0]
            if mode == 'invalid':
                return dict(keep=['P1', 'P2'], why='跨段引用')
            return dict(keep=['P1'] if mode == 'read' else [], why='区分主体')
        if mode == 'read':
            assert body['records']['R1']['excerpt'] == page.splitlines()[0]
            assert '出售资产' not in str(body)
        else:
            assert not body['records']
        return dict(keep=True)

    engine, info = run(chat, search_fn=lambda *_: [doc, doc], browse_fn=browse)
    counters = info['retrieval']['sources']
    assert counters['browse']['calls'] == len(seen) == int(mode != 'reject')
    assert counters['browse']['errors'] == int(mode == 'failed')
    assert counters['browse']['to_writer'] == int(mode == 'read')
    assert len(engine.evidence) == int(mode == 'read')
    if mode == 'invalid':
        assert info['failed_stage'] == 'filter' and info['retrieval']['filter_error']


@pytest.mark.parametrize('scores,pick', [
    ([.015], 0), ([.1], 0), ([.01, .015], 1), ([.003, .005, .04], 2),
    ([.013, .012, .002, .013], 0), ([.003, .011, .001, .008], 1),
    ([None], None), ([float('nan')], None),
])
def test_first_draft_threshold_and_revision_context(scores, pick):
    from src.generator.group_strategy import chat_rows
    from test_group_strategy import good_draft
    drafts, scored = [['原稿']], []

    def chat(turns, _):
        payload = json.loads(turns[1]['content'])
        assert payload['previous'] == drafts
        assert len(payload['topics']) == 1
        drafts.append([f'修改方案{len(drafts)}'])
        return good_draft(drafts[-1][0])

    def score(_, text, timeout):
        scored.append(text)
        return scores[len(scored)-1]

    engine = agent.MaterialAgent(make_cfg(single_passage=True), chat_fn=chat, score_fn=score,
                                 search_fn=lambda *_: pytest.fail('unexpected search'))
    row = make_row()
    parts = dict(make_t_body(), focus=focus(memory=''))
    plan, pool = engine.prepare(row, parts, chat_rows(row), None, 0)
    assert list(plan['binding']) == ['D']
    if pick is None:
        with pytest.raises(RuntimeError, match='评分不可用'):
            engine.revise(row, plan, pool, drafts[0], None)
    else:
        answer, info = engine.revise(row, plan, pool, drafts[0], None)
        assert info['selected_n'] == pick and answer == drafts[pick]
        assert info['route'] == ('pass' if max(scores) >= .015 else 'best')
    assert scored == drafts and len(scored) == len(scores)


@pytest.mark.parametrize('kind', ['private', 'group'])
def test_one_target_before_tools_and_single_web_passage(kind):
    from src.generator.group_strategy import chat_rows
    stages = []

    def chat(turns, _):
        body = json.loads(turns[1]['content'])
        if 'targets' in body:
            stages.append('focus')
            return json.dumps(focus(wiki='测试项目', memory='', web='申请方案'))
        if 'pages' in body:
            stages.append('page')
            return json.dumps(dict(id='W1', read=True, why='检查适用条件'))
        assert set(body['materials']) == {'L1', 'P1', 'P2'}
        stages.append('filter')
        return json.dumps(dict(local='L1', page='P1,P2' if stages.count('filter') == 1 else 'P1', why='核对适用主体'))

    def search(*_):
        stages.append('web')
        return [dict(title='申请方案', url='https://example.org/', snippet='请参考正文的方案申请条件。')]

    def wiki(*_):
        stages.append('wiki')
        return [{'facts': []}]

    engine = agent.MaterialAgent(make_cfg(single_passage=True), chat_fn=chat, wiki_search=wiki,
                                 search_fn=search, browse_fn=lambda *_: '方案可在周一申请。\n其他项目仅限周三。')
    row = dict(make_row(), chat_type=kind)
    plan, pool = engine.prepare(row, make_t_body(), chat_rows(row), None, 0)
    assert stages == ['focus', 'wiki', 'web', 'page', 'filter', 'filter']
    assert list(pool) == ['L1', 'P1'] and list(plan['binding']) == ['D']
    assert '周三' not in str(engine.document(row, plan, pool, ['原稿']))


@pytest.mark.parametrize('group', [True, False])
def test_rag_then_logic_only_uses_eligible_history(group):
    import numpy as np
    from src.generator.fewshot.context_logic import ContextLogic, context_text
    from src.generator.fewshot.session import RecallSession
    from src.infrastructure.config import ConfigError
    rows = [dict(id=str(n), reply=[f'示例{n}']) for n in range(26)]
    rows[24]['reply'] = rows[23]['reply']
    pool = SimpleNamespace(path=None, render_path=None, history_policy='complete_before_input_v1',
                           history_sources=SimpleNamespace(validate=lambda case: case['time']),
                           flags={}, _rows_by_group={group: rows[:-1], not group: rows[-1:]})
    session = RecallSession(pool, engine=SimpleNamespace(excluded_ids=lambda p, q: {'22'}))
    logic = object.__new__(ContextLogic)
    logic.rows = {str(i): i for i in range(len(rows))}
    logic.bank = np.arange(26).reshape(26, 1) / 26
    logic.encode = lambda q: np.array([1])
    context = make_row()['context']
    hits = session.retrieve(context_text(context), '讨论', group, limit=20,
                            history_case={'time': 1}, context_logic=logic)
    assert [h['id'] for h in hits] == ['24'] + [str(i) for i in range(21, 2, -1)]

    def request(cmd, states):
        assert states['0']['messages'][-1] == dict(speaker='p1', text=context[-1]['text'])
        assert states['0']['draft'] == ['示例23']
        return [{i: int(i) / 20 for i in states}]

    logic.command = ['test']
    logic.worker = SimpleNamespace(request=request)
    selected, trace = logic.rank(context, hits, 3)
    assert [r['id'] for r in selected] == ['3', '4', '5']
    assert trace[0]['recall_rank'] == 20 and trace[0]['logic'] == .95
    logic.worker = SimpleNamespace(request=lambda *_: [{}])
    with pytest.raises(ConfigError, match='结果缺失'):
        logic.rank(context, hits, 3)


@pytest.mark.parametrize('stop', ['enough', 'gap', 'duplicate', 'invalid', 'budget', 'continue'])
def test_follow_evidence_until_done_or_incomplete(stop):
    from src.generator.group_strategy import chat_rows
    row = make_row()
    calls = []

    def chat(turns, timeout):
        prompt, data = turns[0]['content'], json.loads(turns[1]['content'])
        if prompt == agent.TARGET:
            return json.dumps(dict(target=3, topic='讨论申请', related=[1], why='需要了解可选方案'))
        assert prompt == agent.INVESTIGATE
        assert data['target']['line'] == 3 and data['topic'] == '讨论申请'
        steps = data['steps']
        if stop in ('enough', 'gap'):
            return json.dumps(dict(action=stop, keep=[], why='无需更多材料'))
        if stop == 'invalid':
            return json.dumps(dict(action='enough', keep=['1'], why='错误原话编号'))
        if not steps or stop == 'duplicate':
            return json.dumps(dict(action='wiki', query='测试项目', why='了解项目'))
        if len(steps) == 1:
            assert '项目甲' in str(steps[0]['results']['L1.1'])
            return json.dumps(dict(action='web', query='项目甲', why='查到项目名'))
        if len(steps) == 2:
            assert steps[-1]['status'] == 'empty'
            return json.dumps(dict(action='web', query='项目甲 申请公告', why='换个问法'))
        if len(steps) == 3:
            assert 'W1' in steps[-1]['results']
            return json.dumps(dict(action='browse', query='W1', why='核对原文'))
        assert steps[-1]['results']['P4.1'] == '项目甲周一开放申请。'
        return json.dumps(dict(action='enough', keep=['P4.1'], why='已查到申请时间'))

    def search(q, _):
        calls.append(q)
        if q == '项目甲':
            return []
        return [dict(title='申请公告', url='https://example.org/news?id=42', snippet='详见正文')]

    def wiki(*_):
        calls.append('wiki')
        return [dict(facts=[dict(description='项目甲')])]

    engine = agent.AdaptiveMaterialAgent(make_cfg(single_passage=True), chat_fn=chat, search_fn=search,
        wiki_search=wiki, browse_fn=lambda *_: '项目甲周一开放申请。', clock=lambda: 10)
    lines = chat_rows(row)
    parts = dict(make_t_body(), focus=engine.focus(row, lines, None))
    plan, pool = engine.prepare(row, parts, lines, 11 if stop == 'budget' else None, 0)
    assert list(plan['binding']) == ['D']
    status = 'invalid' if stop == 'duplicate' else stop
    if stop == 'continue':
        assert calls == ['wiki', '项目甲', '项目甲 申请公告']
        assert engine.retrieval['completion'] == 'enough' and engine.retrieval['rounds'] == 4
        assert list(pool) == ['P4.1']
        engine.delivered(pool)
        assert engine.retrieval['sources']['browse']['to_writer'] == 1
    else:
        assert engine.retrieval['completion'] == status
        assert not pool and calls == (['wiki'] if stop == 'duplicate' else [])


@pytest.mark.parametrize('kind', ['private', 'group'])
def test_turn_local_handoff_and_revision_retains_evidence(kind):
    from src.generator.group_strategy import chat_rows
    calls = []
    past = memory([('方案周一开放', .91), ('别的项目', .97), ('方案我参加过', .83)], calls)
    past.messages[-1].is_self = True
    decisions = []

    def chat(turns, timeout):
        data = json.loads(turns[1]['content'])
        if turns[0]['content'] == agent.CURRENT_TURN:
            assert data['latest'] == 3
            return json.dumps(focus(wiki='测试项目'))
        if turns[0]['content'] == agent.INVESTIGATE_TURN:
            assert [s['tool'] for s in data['steps']] == ['history', 'self', 'wiki']
            assert '别的项目' not in str(data)
            assert '周一开放' in str(data) and '我参加过' in str(data)
            return json.dumps(dict(action='enough', keep=['H1.1'], why='已有相关原话', brief='可补充开放时间'))
        assert data['brief'] == '可补充开放时间'
        assert set(data['chat']) == {'C1', 'C3'}
        assert data['records']['R1']['text'] == '方案周一开放'
        decisions.append(data)
        if len(decisions) == 1:
            return json.dumps(dict(keep=False, replies=['周一开放啊'], source='R1', evidence='周一开放', phrase='周一开放'))
        if len(decisions) == 2:
            return json.dumps(dict(keep=False, replies=['方案挺好'], source='C1', evidence='方案', phrase='方案'))
        return json.dumps(dict(keep=True, why='第一改合适'))

    scores = iter([.001, .014])
    engine = agent.TurnMaterialAgent(make_cfg(single_passage=True), chat_fn=chat, score_fn=lambda *_: next(scores),
             mem_search=lambda: past, wiki_search=lambda *_: [dict(facts=[])])
    row = dict(make_row(), chat_type=kind)
    lines = chat_rows(row)
    plan, pool = engine.prepare(row, dict(make_t_body(), focus=engine.focus(row, lines, None)), lines, None, 0)
    assert [q for q, _, _ in calls] == ['我们今晚讨论方案\n你有什么想法'] * 2
    text, info = engine.revise(row, plan, pool, ['先看看'], None)
    assert text == ['周一开放啊'] and info['selected_n'] == 1
    assert decisions[-1]['previous'] == [['先看看'], ['周一开放啊']]


def test_turn_examples_filter_keeps_logic_order_and_can_abstain():
    rows = [dict(reply=[v]) for v in ('无关示例', '第二', '第三')]
    ranked = [{}, {}, {}]
    outputs = iter([[3, 2], []])
    def chat(turns, timeout):
        assert turns[0]['content'] == agent.EXAMPLE_FIT
        assert 'secret' not in turns[1]['content']
        return json.dumps(dict(keep=next(outputs), why='能接当前话题'))
    engine = agent.TurnMaterialAgent(make_cfg(), chat_fn=chat)
    context = [dict(make_row()['context'][-1], hidden='secret')]
    assert engine.choose_examples(context, ranked, rows, 1, None) == [rows[1]]
    assert [v['eligible'] for v in ranked] == [False, True, True]
    assert engine.choose_examples(context, ranked, rows, 3, None) == []


@pytest.mark.parametrize('choose', ['none', 'retry', 'reject'])
def test_distillation_isolated_from_search_and_rejected_material(choose):
    from src.generator.group_strategy import chat_rows
    past = memory([('方案周一开放', .9), ('方案周日取消', .8)], [])
    seen = []

    def chat(turns, timeout):
        prompt = turns[0]['content']
        data = json.loads(turns[1]['content'])
        seen.append(prompt)
        if prompt == agent.SEARCH_TURN:
            return json.dumps(dict(action='enough', why='已查过', keep=['bad/identifier']))
        if prompt == agent.PICK_SUPPORT:
            name = '' if choose == 'none' else 'H1.1'
            if choose == 'reject' or choose == 'retry' and seen.count(prompt) == 1:
                name = 'H1.1#H1.2'
            return json.dumps(dict(primary=name, extra='', why='筛选结果'))
        assert prompt == agent.BRIEF and '周日取消' not in str(data)
        assert bool(data['evidence']) == (choose == 'retry')
        return json.dumps(dict(brief='回应进展', why='只依据入选原话'))

    engine = agent.DistilledMaterialAgent(make_cfg(), chat_fn=chat, mem_search=lambda: past,
                                          wiki_search=lambda *_: [])
    row = make_row()
    _, pool = engine.prepare(row, dict(make_t_body(), focus=focus()), chat_rows(row), None, 0)
    assert seen.count(agent.SEARCH_TURN) == 1
    assert list(pool) == (['H1.1'] if choose == 'retry' else [])
    if choose == 'reject':
        assert engine.retrieval['interrupted_at'] == 'filter'
        assert not engine.brief and engine.retrieval['completion'] == 'invalid'
    else:
        assert engine.retrieval['completion'] == 'enough' and engine.brief == '回应进展'


@pytest.mark.parametrize('engine_type,legacy', [(agent.DistilledMaterialAgent, True),
    (agent.ReviewableMaterialAgent, True), (agent.ReviewableMaterialAgent, False)])
def test_only_frozen_older_edits_call_an_extra_model(engine_type, legacy):
    def chat(turns, timeout):
        if turns[0]['content'] == agent.PRESERVE:
            assert legacy
            data = json.loads(turns[1]['content'])
            assert data['previous'] == [['周一就能申请了']]
            return json.dumps(dict(lost=True, why='删去了开放时间'))
        return json.dumps(dict(keep=False, replies=['方案挺好'], source='C1', evidence='方案', phrase='方案'))

    scores = iter([.001, .9])
    engine = engine_type(make_cfg(legacy_edit_review=legacy), chat_fn=chat, score_fn=lambda *_: next(scores),
                         search_fn=lambda *_: [])
    engine.brief = '开放时间'
    plan = dict(prompt=dict(make_t_body(), focus=focus()), binding=dict(D=dict(
                target=dict(line=3, topic='方案'), keep=['W1'])))
    pool = dict(W1=dict(source='web', data=dict(excerpt='周一开放申请')))
    answer, info = engine.revise(make_row(), plan, pool, ['周一就能申请了'], None)
    if legacy:
        assert answer == ['周一就能申请了'] and info['selected_n'] == 0 and info['attempts_n'] == 4
    else:
        assert answer == ['方案挺好'] and info['selected_n'] == 1 and info['attempts_n'] == 2


def test_reviewable_missing_reason_does_not_restart_search_or_discard_a_valid_selection():
    from src.generator.group_strategy import chat_rows
    outputs = iter([dict(action='enough'), dict(primary='H1.1'), {}, {}])
    engine = agent.ReviewableMaterialAgent(make_cfg(), chat_fn=lambda *_: json.dumps(next(outputs)),
                mem_search=lambda: memory([('方案周五提交', .81)], []), wiki_search=lambda *_: [])
    row = make_row()
    _, pool = engine.prepare(row, dict(make_t_body(), focus=focus()), chat_rows(row), None, 0)
    assert list(pool) == ['H1.1'] and not engine.brief
    assert engine.retrieval['interrupted_at'] == 'brief'
    assert [x['cause'] for x in engine.retrieval['issues']] == ['missing_reason'] * 2 + ['invalid_action'] * 2


@pytest.mark.parametrize('error,cause,origin', [(TimeoutError(), 'timeout', 'external'),
    (ConnectionError(), 'connection', 'external'), (ValueError(), 'invalid_response', 'unknown'),
    (agent.ServiceError(503), 'http', 'external'), (agent.ServiceError(404), 'http', 'unknown')])
def test_failed_web_reads_record_cause_without_leaking_query(error, cause, origin):
    def broken(*args):
        raise error

    engine = agent.ReviewableMaterialAgent(make_cfg(), chat_fn=None, browse_fn=broken)
    result, _ = engine._browse('https://example.org/topic?key=secret', None)
    assert result != 'returned'
    item, = engine.retrieval['issues']
    assert item['stage'] == 'browse_url' and item['cause'] == cause and item['origin'] == origin
    assert 'secret' not in str(item)


def test_reviewable_skip_echo_and_quoted_examples_keep_order():
    examples = [dict(reply=[t], context=['同意']) for t in ('同意', '好[引用 别人：其他项目]', '可以啊')]
    ranked = [{}, {}, {}]
    engine = agent.ReviewableMaterialAgent(make_cfg(), chat_fn=lambda *_: json.dumps(
        dict(keep=[3, 2, 1], why='准备接话')))
    assert engine.choose_examples(make_row()['context'], ranked, examples, 3, None) == [examples[2]]
    assert [r.get('excluded') for r in ranked] == ['repeat', 'quoted_context', None]
    past = memory([('计划很远', .43), ('计划周五执行', .8)], [])
    found, _ = agent.focused_memory(past, 'history', '新计划', ['计划'], strict=True)
    assert [r['text'] for r in found] == ['计划周五执行']


def test_missing_explanation_cannot_cancel_a_valid_query():
    from src.generator.group_strategy import chat_rows
    calls = []
    replies = iter([dict(action='web', query='公开活动 申请'),
                    dict(action='enough', why='已找到活动通知'),
                    dict(primary='W1', extra='', why='仅留通知'),
                    dict(brief='说明具体申请时间', why='公告有日期')])

    def search(query, timeout):
        calls.append(query)
        return [dict(title='活动通知', url='https://example.org/event', snippet='周一开始申请')]

    engine = agent.ReviewableMaterialAgent(make_cfg(), chat_fn=lambda *_: json.dumps(next(replies)),
        mem_search=lambda: memory([], []), wiki_search=lambda *_: [], search_fn=search)
    row = make_row()
    _, pool = engine.prepare(row, dict(make_t_body(), focus=focus()), chat_rows(row), None, 0)
    assert calls == ['公开活动 申请'] and pool['W1']['data']['excerpt'] == '周一开始申请'
    assert engine.retrieval['issues'] == [dict(stage='investigate', cause='missing_reason', origin='unknown')]


@pytest.mark.parametrize('http', [401, 403])
@pytest.mark.parametrize('stage', ['web_search', 'browse_url', 'investigate'])
def test_denial_ends_auxiliary_access_without_retry_or_use_of_partial_results(http, stage):
    from src.generator.group_strategy import chat_rows
    called = []

    def search(*_):
        called.append('web_search')
        if stage == 'web_search':
            raise agent.ServiceError(http)
        return [dict(title='公告', url='https://example.org/news', snippet='未核实的摘要')]

    def browse(*_):
        called.append('browse_url')
        raise agent.ServiceError(http)

    def model(*_):
        if stage == 'investigate':
            called.append(stage)
            raise agent.LLMError(f'调用失败 HTTP {http}', retryable=True)
        assert stage not in called
        return json.dumps(dict(action='browse' if called else 'web', query='W1' if called else '通知', why='查询'))

    engine = agent.ReviewableMaterialAgent(make_cfg(), chat_fn=model, mem_search=lambda: memory([], []),
                                          wiki_search=lambda *_: [], search_fn=search, browse_fn=browse)
    row = make_row()
    args = (row, dict(make_t_body(), focus=focus()), chat_rows(row), None, 0)
    if stage == 'investigate':
        with pytest.raises(agent.MaterialAccessDenied):
            engine.prepare(*args)
    else:
        plan, pool = engine.prepare(*args)
        assert not pool and not plan['binding']['D']['keep']
        assert engine.retrieval['completion'] == 'denied'
        assert engine.retrieval['sources']['web' if stage == 'web_search' else 'browse']['errors'] == 1
    assert called.count(stage) == 1
    assert engine.retrieval['issues'] == [dict(origin='external', cause='access_denied', stage=stage, http=http)]


@pytest.mark.parametrize('kind', ['group', 'private'])
@pytest.mark.parametrize('source_context', [False, True])
@pytest.mark.parametrize('origin', ['snippet', 'body'])
def test_source_attribution_survives_selection_and_revision(kind, source_context, origin):
    from src.generator.group_strategy import chat_rows
    url = 'https://example.org/news/1?source=search'
    title = '项目甲负责人谈开放时间'
    excerpt = '我们计划周一开放申请。'
    item = dict(url=url, title=title, date='2023-11-01', snippet=excerpt)
    expected = dict(excerpt=excerpt, date=item['date'], origin=origin)
    if source_context:
        expected.update(title=title, site='example.org')

    def chat(turns, timeout):
        prompt = turns[0]['content']
        data = json.loads(turns[1]['content'])
        if prompt.startswith(agent.SEARCH_TURN):
            if len(data['steps']) == 3:
                return json.dumps(dict(action='web', query='项目甲', why='查发布日期'))
            if len(data['steps']) == 4 and origin == 'body':
                return json.dumps(dict(action='browse', query='W1', why='查原文'))
            return json.dumps(dict(action='enough', why='已有出处'))
        key = 'W1' if origin == 'snippet' else 'P5.1'
        if prompt == agent.PICK_SUPPORT:
            assert data['candidates'][key] == expected
            return json.dumps(dict(primary=key, why='有依据'))
        assert data['evidence'] == {key: expected}
        return json.dumps(dict(brief='开放时间', why='公告'))

    engine = agent.ReviewableMaterialAgent(make_cfg(source_context=source_context), chat_fn=chat,
             mem_search=lambda: memory([], []), wiki_search=lambda *_: [],
             search_fn=lambda *_: [item], browse_fn=lambda *_: excerpt)
    row = dict(make_row(), chat_type=kind)
    plan, pool = engine.prepare(row, dict(make_t_body(), focus=focus()), chat_rows(row), None, 0)
    assert [m['data'] for m in pool.values()] == [expected]
    doc = engine.document(row, plan, pool, ['收到'])['doc']
    assert doc['records'] == {'R1': expected}
    assert engine.check_edit(doc, [], dict(source='R1', evidence=title), None) == 'unverified'


@pytest.mark.parametrize('later', ['2023/11/16', '2023-11-15T08:00:00', '2023-11-14T23:00:00Z'])
def test_bound_web_scope_and_citation_survive_handoff(later):
    from src.generator.group_strategy import chat_rows

    row = make_row()
    actions = iter([dict(action='web', query='公开方案'), dict(action='browse', query='W1'),
                    dict(action='enough'), dict(primary='P4.1', extra='P4.2')])

    def chat(turns, _):
        body = json.loads(turns[1]['content'])
        if 'candidates' in body:
            assert all(item.get('title') != '未来公告' for item in body['candidates'].values())
        return json.dumps(dict(next(actions), why='合成依据'))

    def search(*_):
        return [dict(title='通知标题', url='https://example.org/current', snippet='本周开放申请。', date='2023-11-15'),
                dict(title='未来公告', url='https://example.org/future', snippet='新版规则改变。', date=later)]

    engine = agent.ReviewableMaterialAgent(make_cfg(direct_v3=True, quality_fixes=True, bound_target=True, source_context=True),
        chat_fn=chat, search_fn=search, mem_search=lambda: memory([], []),
        browse_fn=lambda *_: '本周申请全面开放。\n申请条件见下文。\n试点分部另行安排。')
    plan, pool = engine.prepare(row, dict(make_t_body(), focus=focus()), chat_rows(row), None, 0)
    assert str(pool).count('试点分部另行安排') == 1 and '未来公告' not in str(pool)
    doc = engine.document(row, plan, pool, ['初稿'])['doc']
    assert '试点分部另行安排' in str(engine.evidence)
    assert engine.check_edit(doc, [], dict(source='R1', evidence='通知标题'), None) == 'unverified'
    assert engine.retrieval['issues'][-1]['cause'] == 'quote_outside_excerpt'


@pytest.mark.parametrize('group,weights', [(True, [3, 2, 1]), (False, [3, 3, 1])])
def test_scene_history_boundaries_and_rank_weights(group, weights):
    import numpy as np
    from src.generator.fewshot.context_logic import ContextLogic
    logic = object.__new__(ContextLogic)
    logic.scene_examples_before = 100
    logic.rows = {str(i): i for i in range(6)}
    logic.bank = np.arange(6).reshape(6, 1) / 6
    logic.encode = lambda q: np.array([1])
    context = [dict(sender='小蓝', text='到了', is_self=False)]
    rows = [dict(id=str(i), source_provenance='before_automation_cutoff', source_chat_id='room',
                 context_messages=context, source_span=dict(end_timestamp=90), reply=[f'历史{i}'])
            for i in range(6)]
    rows[5]['source_span']['end_timestamp'] = 100
    rows[4]['source_provenance'] = 'explicit_human_marker'
    rows[3]['context_messages'] = []
    rows[1]['context_messages'] = [dict(context[0], sender='小紫')]
    rows[0]['source_chat_id'] = 'different'
    hits = logic.recall(rows, SimpleNamespace(query='到达', limit=3))
    assert [r['id'] for r in hits] == ['2', '1', '0']
    logic.command = ['test']
    logic.worker = SimpleNamespace(request=lambda *_: [{'0': .35, '1': .44, '2': .8}])
    selected, trace = logic.rank(context, hits, 3, chat_id='room', group=group)
    assert [e['weight'] for e in sorted(trace, key=lambda x: x['recall_rank'])] == weights
    assert [r['id'] for r in selected] == (['2', '1', '0'] if group else ['1', '2', '0'])
