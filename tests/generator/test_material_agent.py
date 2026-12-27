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
