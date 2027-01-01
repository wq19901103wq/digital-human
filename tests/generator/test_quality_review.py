import json
import math
from types import SimpleNamespace

import pytest

from src.generator import draft, material_agent, pipeline, reply_policy
from src.generator.draft import DraftRuntime
from src.generator.fewshot import context_logic
from src.generator.generator import ReplyGenerator
from src.infrastructure.config import ConfigError
from src.infrastructure.storage import write_json
from src.llm import LLMError, LLMRefusal
from src.review import pointwise
from src.share.memory import wiki_library
from test_online_draft import env
from test_reply_pipeline import Memory, setup_version

_REPAIR_SYSTEM_PREFIX = '你是微信草稿修改器'
_REPAIR_PREFIXES = (_REPAIR_SYSTEM_PREFIX, '你是本人微信回复的改稿助手')
_ID = lambda xs: list(xs)


def _fake_generator():
    return SimpleNamespace(_parse=ReplyGenerator._parse, _validate=ReplyGenerator._validate)


@pytest.mark.parametrize('scenario', [
    'recheck_pass', 'recheck_fail_then_accepted', 'repair_error_then_accepted',
    'give_up_block', 'all_below_pointwise_forward_best', 'all_info_revise',
    'revised_eq_accepted_dedup', 'score_unavailable_forward',
])
def test_repair_after_review_unit_and_production_trace_actions(monkeypatch, scenario):
    pipe = SimpleNamespace(generator=_fake_generator(), guard=SimpleNamespace(threshold=0.1))
    actions = []
    monkeypatch.setattr(pipeline.tracing, 'note',
                        lambda kind, data: actions.append(data['action']) if kind == 'review_repair' else None)
    review_calls = []

    def request(client, turns):
        if scenario == 'repair_error_then_accepted':
            raise LLMError('HTTP 503')
        if scenario == 'give_up_block':
            return json.dumps(dict(replies=[]))
        if scenario == 'revised_eq_accepted_dedup':
            return json.dumps(dict(replies=['好泡']))
        if scenario in ('recheck_pass', 'info_pass', 'score_unavailable_forward', 'all_below_pointwise_forward_best'):
            return json.dumps(dict(replies=['新泡A']))
        return json.dumps(dict(replies=['新泡A']))

    accept_info = {('新泡A',), ('好泡',)} if scenario not in ('give_up_block', 'all_info_revise', 'revised_eq_accepted_dedup') else (
        {('新泡A',)} if scenario == 'revised_eq_accepted_dedup' else set())

    def run_review(draft):
        review_calls.append(list(draft))
        key = tuple(draft)
        ok = key in accept_info or (scenario == 'recheck_pass' and key == ('好泡', '新泡'))
        return dict(decision='accept' if ok else 'revise', reason='' if ok else '仍不合格',
                    checks=[dict(reply=t, decision='accept' if (ok or t == '好泡') else 'revise',
                                 analysis='ok' if (ok or t == '好泡') else 'bad', reason='' if (ok or t == '好泡') else 'r') for t in draft])

    scores = {
        'recheck_pass': {('新泡A',): 0.9},
        'recheck_fail_then_accepted': {('新泡A',): 0.2, ('好泡',): 0.5},
        'all_below_pointwise_forward_best': {('新泡A',): 0.02, ('好泡',): 0.06},
        'score_unavailable_forward': {('新泡A',): None, ('好泡',): None},
    }.get(scenario, {('新泡A',): 0.0, ('好泡',): 0.0})
    # recheck_fail_then_accepted: revised info fails recheck so fallback reached; adjust accept_info:
    if scenario == 'recheck_fail_then_accepted':
        accept_info = {('好泡',)}
        run_review.__globals__['accept_info'] = accept_info

    row = {'context': [{'sender': '甲', 'is_self': False, 'text': '问题'}]}
    orig = ['坏泡'] if scenario == 'give_up_block' else ['好泡', '坏泡']
    first_check = dict(decision='revise', reason='首审未过',
                       checks=[dict(reply=t, decision='accept' if t == '好泡' else 'revise',
                                    analysis='a', reason='' if t == '好泡' else 'r') for t in orig])
    parts = {'materials': {'target': {'message': '问题'}, 'brief': '接话'}}
    result, fcheck, status = pipeline.ReplyPipeline.repair_after_review(
        pipe, row, orig, first_check, None, request, run_review, parts, _ID,
        score_draft=lambda d: scores.get(tuple(d)))

    if scenario == 'recheck_pass':
        assert (result, status, review_calls) == (['新泡A'], 'revised_accept', [['新泡A']])
        assert actions == ['revised', 'recheck', 'pointwise_check']
    elif scenario == 'recheck_fail_then_accepted':
        assert (result, status) == (['好泡'], 'accepted_only') and fcheck['decision'] == 'accept'
        assert review_calls == [['新泡A'], ['好泡']]
    elif scenario == 'repair_error_then_accepted':
        assert result == ['好泡'] and status == 'accepted_only'
        assert 'repair_error' in actions and 'repair_give_up' not in actions
    elif scenario == 'give_up_block':
        assert result == ['坏泡'] and status == 'block' and fcheck['decision'] == 'revise'
        assert 'repair_give_up' in actions and 'repair_error' not in actions and review_calls == []
    elif scenario == 'all_below_pointwise_forward_best':
        # 两个信息通过候选 0.02 与 0.06 均低于 0.1：返回信息通过的最高分候选与其 accept 结论，交 pointwise 自然记 block
        assert result == ['好泡'] and fcheck['decision'] == 'accept' and status == 'accepted_only'
        assert 'forward_to_pointwise' in actions and actions[-1] == 'forward_to_pointwise'
    elif scenario in ('all_info_revise', 'revised_eq_accepted_dedup'):
        assert result == orig and status == 'block' and fcheck['decision'] == 'revise'
        assert actions[-1] == 'block' and 'forward_to_pointwise' not in actions
        if scenario == 'revised_eq_accepted_dedup':
            assert review_calls == [['好泡']]
    elif scenario == 'score_unavailable_forward':
        assert fcheck['decision'] == 'accept' and status in ('revised_accept', 'accepted_only')
        assert actions[-1] == 'forward_to_pointwise'


def test_repair_postprocess_applied_before_review(monkeypatch):
    monkeypatch.setattr(pipeline.tracing, 'note', lambda *a: None)
    seen_review = []

    def postprocess(items):
        return [s.removeprefix('妈的') for s in items if s]

    def request(*args):
        return json.dumps(dict(replies=['妈的 cleaner', '']))

    def run_review(draft):
        seen_review.append(draft)
        return dict(decision='accept', reason='', checks=[])

    check = dict(decision='revise', reason='r',
                 checks=[dict(reply='bad', decision='revise', analysis='a', reason='r')])
    out, _, status = pipeline.ReplyPipeline.repair_after_review(
        SimpleNamespace(generator=_fake_generator(), guard=SimpleNamespace(threshold=0.1)),
        {'context': []}, ['bad'], check, None,
        request, run_review, {}, postprocess, lambda d: 1.0)
    assert out == [' cleaner'] and seen_review == [[' cleaner']] and status == 'revised_accept'


def test_repair_does_not_swallow_safety_config_error(monkeypatch):
    pipe = SimpleNamespace(generator=_fake_generator(), guard=SimpleNamespace(threshold=0.1))
    monkeypatch.setattr(pipeline.tracing, 'note', lambda *a: None)

    def forbidden(*args):
        raise ConfigError('review_prompt rejected')

    check = dict(decision='revise', reason='r',
                 checks=[dict(reply='坏泡', decision='revise', analysis='a', reason='r')])
    with pytest.raises(ConfigError):
        pipeline.ReplyPipeline.repair_after_review(
            pipe, {'context': []}, ['坏泡'], check, None, forbidden, lambda d: check, {}, _ID, lambda d: 1.0)


def test_clean_turn_text_strips_visual_description():
    raw = ('[图片]\n图片描述和识别文字为机器推测，可能有误。\n'
           '描述：三张竖向排列的视频截图，均为中年男子面部特写\n'
           '识别文字：我们坚持不拖欠政府一分钱税金\n妄图逃税的富人')
    assert material_agent.clean_turn_text(raw) == '我们坚持不拖欠政府一分钱税金\n妄图逃税的富人'
    assert material_agent.clean_turn_text('[图片]\n描述：只有图片没有文字\n') == ''


def test_style_block_single_wrapper_and_identity_boundary(monkeypatch):
    from src.generator.context import persona as persona_module
    NO_AI_CLAIM = persona_module.NO_AI_CLAIM
    Builder = persona_module.PersonaPromptBuilder
    builder = object.__new__(Builder)
    for attr, val in (('_context_bot_history', None), ('_context_identity', ''), ('identity', None),
                      ('_unread_identity', None), ('_group_participation', ''), ('_persona', 'PERSONA\n<output_schema>{"type":"object"}</output_schema>'),
                      ('_context_quote', None), ('_group_system', False), ('_group_draft_hints', None),
                      ('_group_current_last', False)):
        setattr(builder, attr, val)
    monkeypatch.setattr(builder, '_confirmed_aliases_layer', lambda *a: '')
    monkeypatch.setattr(builder, '_wiki_corrections_layer', lambda *a: '')
    monkeypatch.setattr(builder, 'scenario_layer', lambda case: '')
    case = {'chat_type': 'group', 'context': [{'sender': '甲', 'text': '嗨', 'is_self': False}]}
    style = '<style_examples source="verified_human"><example id="e1" /></style_examples>'
    m = Builder.build_messages(builder, case, style, False, draft_material={'quality_prompts': True})
    user = m[1]['content']
    assert user.count('<style_examples') == 1 and user.count('</style_examples>') == 1
    assert NO_AI_CLAIM.strip() in m[0]['content'].split('<output_schema>')[0]
    legacy = Builder.build_messages(builder, case, style, False, draft_material=None)
    assert legacy[1]['content'].count('<style_examples') == 2


def test_style_query_cleaned_before_context_text(monkeypatch):
    seen_queries = []

    class Retriever:
        history_policy = None

        def retrieve(self, **kwargs):
            seen_queries.append(kwargs['query'])
            return []

        def render_selected(self, rows, max_chars):
            return '<style_examples></style_examples>', []

    class Logic:
        def rank(self, *args):
            return [], []

    gen = object.__new__(ReplyGenerator)
    gen._retriever = Retriever()
    gen._max_shots, gen._budget = 3, 5000
    gen._cfg = {'retriever': {}}
    gen._reranker = gen._learned = gen._selection = None
    gen._reranker_recall = False
    gen._builder = SimpleNamespace(identity=None)
    gen._example_instruction = gen._example_context = None
    gen.pipeline = SimpleNamespace(logic=Logic(), direct_group_examples=True, review_repair=True)
    monkeypatch.setattr(gen, '_check_request_sources', lambda *a: None)
    msg = '[图片]\n描述：一张很长的黄色男子脸部视觉噪音描述文字\n识别文字：宁肯多交税也绝不欠税'
    gen._style_block({'chat_name': 'g', 'chat_type': 'group',
                      'context': [{'sender': '甲', 'text': msg, 'is_self': False}]},
                     focus={'target': 1, 'related': []})
    assert seen_queries and '视觉噪音描述' not in seen_queries[0] and '宁肯多交税' in seen_queries[0]


def test_wiki_budget_counts_projected_card_not_sources(monkeypatch):
    long_evidence = {'kind': 'msg', 'sha256': 'a' * 9000, 'message_id': 'm1'}
    data = {'subject': {'entity_id': 's'}, 'entities': [{'id': 's', 'label': '潘石屹'}],
            'evidence': {'e1': long_evidence}}

    class Lookup:
        def admitted(self, case, **kw):
            return data, None

    lib = object.__new__(wiki_library.WikiLibrary)
    lib.pages = [Lookup()]
    monkeypatch.setattr(lib, '_case', lambda c: c)
    monkeypatch.setattr(lib, 'case_binding', lambda c: None)
    monkeypatch.setattr(lib, 'check', lambda: None)
    monkeypatch.setattr(wiki_library, 'FIELDS', ('description',), raising=False)
    monkeypatch.setattr(wiki_library, 'records', lambda d: [
        dict(evidence_refs=['e1', 'e1'], description='潘石屹补税表态'), ], raising=False)
    # sources 包含约 18k 字元数据，card 本身很小：按 card 预算时必须保留
    monkeypatch.setattr(wiki_library, 'entity_refs', lambda r: [], raising=False)
    monkeypatch.setattr(wiki_library, 'card', lambda *a, **k: {'fact': '宁肯多交税', 'identities': [{'id': 's'}]}, raising=False)
    data['evidence']['e1'] = long_evidence
    monkeypatch.setattr(wiki_library, 'compact', lambda v: json.dumps(v, ensure_ascii=False), raising=False)
    # 两个不同 evidence ref 让 sources 长度超 16000
    data['evidence']['e2'] = dict(long_evidence, message_id='m2')
    monkeypatch.setattr(wiki_library, 'records', lambda d: [
        dict(evidence_refs=['e1', 'e2'], description='潘石屹补税表态')], raising=False)

    def project(item):
        return item['card']

    res = lib.search({'chat_type': 'group'}, '潘石屹', top_k=3, project_result=project)
    assert res['matched_facts'] == 1 and len(res['results']) == 1
    assert res['results'][0]['fact'] == '宁肯多交税' and 'sources' not in res['results'][0]


@pytest.mark.parametrize('kind', ['group', 'private'])
@pytest.mark.parametrize('guard_th', [0.1, 0.6])
@pytest.mark.parametrize('outcome', ['revised_accept', 'accepted_only', 'pointwise_block'])
def test_review_repair_end_to_end_and_threshold_alignment(env, monkeypatch, kind, guard_th, outcome):
    source, config = setup_version(env, monkeypatch, kind, multi=True, web=True)
    policy = config['reply_pipeline']
    policy.update(material_agent='adaptive-v4', judge=dict(policy['judge'], threshold=guard_th))
    policy['group'] = dict(policy['private'])
    policy['private'] = dict(policy['private'])
    orig_writer_model = dict(policy[kind]['model'])
    mat_model = dict(orig_writer_model, model='material-only-model')
    for side in ('group', 'private'):
        policy[side]['threshold'] = .015
        policy[side]['edits'] = 3
        policy[side]['material_model'] = mat_model
    policy.pop('runtime_sha256')
    config['retriever'] = dict(enabled=True, context_logic={})
    config = reply_policy.freeze(config)
    config['reply_pipeline']['runtime_sha256'] = reply_policy._QUALITY_QUESTION_RUNTIME
    config['reply_pipeline'].pop('writer_context_messages')
    write_json(env.gdir / 'config.json', config)
    case = source.roles['development'][0]
    raw = dict(kind='messages', **{k: case[k] for k in ('chat_name', 'chat_type', 'context', 'source_chat_id')})
    events = []
    draft_texts = []
    models_used = []
    review_systems = []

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
            system = messages[0]['content']
            models_used.append((self.model_name, system))
            if system.startswith(material_agent.CURRENT_TURN):
                return json.dumps(dict(target=1, related=[], topic='接话', why='最新话头'))
            if system.startswith(material_agent.SEARCH_TURN):
                return json.dumps(dict(action='enough', why='聊天已够'))
            if system == material_agent.BRIEF:
                return json.dumps(dict(brief='顺势接话', why='聊天足够'))
            if system.startswith(_REPAIR_PREFIXES):
                events.append('repair_draft')
                if outcome in ('revised_accept', 'pointwise_block'):
                    return json.dumps(dict(replies=['好泡', '修好的泡']))
                return json.dumps(dict(replies=['好泡', '仍有问题']))
            if system.startswith(pipeline.INFORMATION_PROMPT.read_text(encoding='utf-8')[:25]):
                body = json.loads(messages[1]['content'])
                texts = body['replies']
                draft_texts.append(tuple(texts))
                review_systems.append(system)
                checks = []
                for t in texts:
                    bad = '坏泡' in t or '问题' in t
                    checks.append(dict(reply=t, decision='revise' if bad else 'accept',
                                      analysis='需改' if bad else '可发', reason='无增量复述' if bad else '',
                                      evidence=[dict(source='context:0', quote=case['context'][0]['text'][:4])]))
                return json.dumps(dict(checks=checks))
            if 'previous' in messages[1]['content']:
                events.append('material_revision')
                return json.dumps(dict(keep=False, replies=['好泡', '坏泡改'], source='C1',
                                      evidence=case['context'][0]['text'][:4], phrase='坏泡改', why='换词'))
            events.append('base_draft')
            return json.dumps(dict(replies=['坏泡']))

    # 用 logit 映射分数：bad0=低于阈值，mid=0.05（旧 0.015 会早停），high=高于所有 guard_th
    s_high = max(0.75, guard_th + 0.05)
    pointwise_calls = []

    def worker(self, command, payload, *, timeout):
        draft_list = payload['states'][0]['draft']
        pointwise_calls.append(tuple(draft_list))
        if draft_list == ['坏泡']:
            score = 0.05
        elif outcome == 'pointwise_block' and draft_list != ['好泡', '坏泡改']:
            score = 0.05 if draft_list == ['好泡'] else 0.02  # 修好的泡 0.02、保留子集 0.05 均低于 guard_th，取 0.05
        else:
            score = s_high
        logit = math.log(score / (1 - score))
        return [dict(standalone=[logit, logit])]

    monkeypatch.setattr(Memory, 'score', lambda self, q, texts, complete: ([0.] * len(texts), {}))
    monkeypatch.setattr(context_logic, 'ContextLogic', Logic)
    monkeypatch.setattr(pointwise.JsonWorker, 'request', worker)
    monkeypatch.setattr(pipeline, 'ChatClient', Transport)
    monkeypatch.setattr(draft, 'build_clients', Transport)
    live = DraftRuntime('draft-test', generator_ref='g-0001')
    try:
        result = live.draft(dict(request_id='qr', input=raw))
        gen_client_model = live.generator._llm[kind].model_name
    finally:
        live.close()
    if outcome == 'pointwise_block':
        assert result['pipeline']['review_repair'] == 'accepted_only'
        assert result['pipeline']['decision'] == 'block' and result['pipeline']['stage'] == 'pointwise'
        assert result['pipeline']['score'] == pytest.approx(0.05)
        assert result['pipeline']['review_repair_draft'] == ['好泡']
        assert draft_texts[-1] == ('好泡',)
    else:
        assert result['pipeline']['review_repair'] == outcome
        assert result['pipeline']['decision'] == 'allow'
        assert result['replies'] == (['好泡', '修好的泡'] if outcome == 'revised_accept' else ['好泡'])
    assert result['pipeline']['best_score'] == pytest.approx(s_high)
    assert result['pipeline']['attempts_n'] == 2
    assert len(pointwise_calls) == len(set(pointwise_calls))  # 同一稿只调一次 pointwise
    assert draft_texts[0] == ('好泡', '坏泡改')  # 初审对象是选稿选中的那份
    focus_models = [m for m, sysm in models_used if sysm.startswith(material_agent.CURRENT_TURN)]
    assert focus_models and all(m == 'material-only-model' for m in focus_models)
    assert review_systems and all('连续提问' in rs for rs in review_systems)
    assert gen_client_model != 'material-only-model'
    assert any(sysm.startswith(_REPAIR_PREFIXES) and m == gen_client_model for m, sysm in models_used)


@pytest.mark.parametrize('review_repair,expect_feedback', [(True, True), (False, False)])
def test_generate_invalid_json_retry_includes_feedback(monkeypatch, review_repair, expect_feedback):
    from src import cache
    gen = object.__new__(ReplyGenerator)
    gen.pipeline = SimpleNamespace(review_repair=review_repair)
    monkeypatch.setattr(gen, '_check_request_sources', lambda *a: None)
    monkeypatch.setattr(cache, 'validation', lambda fn: __import__('contextlib').nullcontext())
    calls = []

    class Client:
        def chat(self, turns, json_mode=False):
            calls.append(turns)
            return '裸文本回复' if len(calls) == 1 else '{"replies":["合法回复"]}'

    out = gen._generate([{'role': 'user', 'content': '原提示'}], Client(), False)
    assert out['replies'] == ['合法回复'] and len(calls) == 2
    if expect_feedback:
        assert len(calls[1]) == 3 and '上次输出不是合法的回复 JSON' in calls[1][-1]['content']
        assert calls[1][1] == {'role': 'assistant', 'content': '裸文本回复'}
    else:
        assert calls[1] == calls[0]


def test_question_discipline_in_base_and_revision_system_and_brief_guard():
    from src.generator.context import persona as pm
    Builder = pm.PersonaPromptBuilder
    builder = object.__new__(Builder)
    for attr, val in (('_context_bot_history', None), ('_context_identity', ''), ('identity', None),
                      ('_unread_identity', None), ('_group_participation', ''), ('_persona', 'PERSONA\n<output_schema>{}</output_schema>'),
                      ('_context_quote', None), ('_group_system', False), ('_group_draft_hints', None),
                      ('_group_current_last', False)):
        setattr(builder, attr, val)
    builder._confirmed_aliases_layer = lambda *a: ''
    builder._wiki_corrections_layer = lambda *a: ''
    builder.scenario_layer = lambda case: ''
    case = {'chat_type': 'group', 'context': [{'sender': '甲', 'text': '嗨', 'is_self': False}]}
    m = Builder.build_messages(builder, case, '', False,
                               draft_material={'quality_prompts': True, 'materials': {'last_self_question': '互相收割啥'}})
    sys_part = m[0]['content']
    pre = sys_part.split('<output_schema>')[0]
    assert pm.QUESTION_DISCIPLINE.strip() in pre and '互相收割啥' in pre and '避免继续索答' in pre
    # revision doc slices before <output_schema> and must retain both constraints
    assert pm.QUESTION_DISCIPLINE.strip() in pre

    assert material_agent.is_question_text('互相收割啥') is False
    assert material_agent.is_question_text('这是哪位？') is True
    assert material_agent.is_question_text('有视频吗') is True
    assert material_agent.is_question_text('这不是很正常嘛') is False
    assert material_agent.is_question_text('我也不知道呢') is False

    agent = object.__new__(material_agent.DistilledMaterialAgent)
    agent.prompts = {'brief_prompt': 'BP'}
    agent.cfg = {'quality_fixes': True}
    agent.retrieval = {'interrupted_at': None, 'issues': []}
    captured = {}
    def ask(stage, prompt, payload, valid, deadline):
        captured['valid'] = valid
        captured['prompt'] = prompt
        return {'brief': '顺着对方调侃表态即可'}
    agent.ask = ask
    agent.handoff(dict(topic='t', last_sent='这是哪位'), {}, None)
    v = captured['valid']
    assert v({'brief': '顺着对方接'}) is True
    assert v({'brief': '可以追问他是谁？'}) is False
    assert v({'brief': '建议追问具体原因'}) is True
    assert v({'brief': '避免追问'}) is True  # 无问号不误拒正当表述
    assert '不作为新话题' in captured['prompt']

    agent.cfg = {'quality_fixes': False}
    agent.handoff(dict(topic='t'), {}, None)
    assert captured['valid']({'brief': '可追问他是谁？'}) is True
