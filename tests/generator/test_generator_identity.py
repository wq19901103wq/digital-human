"""Source-backed speaker roles survive generation without changing old prompts."""
from copy import deepcopy

import pytest

from src.infrastructure import tracing
from src.infrastructure.config import ConfigError
from src.infrastructure.config import load_settings
from src.generator.generator import ReplyGenerator
from src.data.history.sources import prompt_case
from src.generator.context.persona import CONTEXT_IDENTITY_POLICY, UNREAD_IDENTITY_POLICY
from src.generator.context.persona import PersonaPromptBuilder
from src.generator.context.identity import NamedIdentity, POLICY as NAMED_POLICY, QUOTE_POLICY
from src.generator.fewshot.session import RecallSession
from xml.etree import ElementTree as ET
from test_leakage_guards import env as env


@pytest.fixture
def prompts(tmp_path):
    directory = tmp_path / "prompts"
    directory.mkdir()
    (directory / "persona.md").write_text("只输出回复 JSON。", encoding="utf-8")
    return directory


def test_legacy_prompt_bytes_remain_unchanged(prompts):
    case = {"context": [{"sender": "小王", "text": "周末见", "is_self": True},
                        {"sender": "小李", "text": "好", "is_self": False}]}
    expected = [
        {"role": "system", "content": "只输出回复 JSON。"},
        {"role": "user", "content":
         "<history>\n小王: 周末见\n小李: 好\n</history>\n"
         "<unread>\n好\n</unread>\n"
         "<style_examples>\n示例内容\n</style_examples>\n"
         "\n<force_reply>评测模式：本题必须给出回复，不得输出空 replies。</force_reply>\n"
         "按 system 中的 output_schema 只输出一个合法 JSON 对象。"},
    ]
    assert PersonaPromptBuilder({}, prompts).build_messages(case, "示例内容", True) == expected
    assert PersonaPromptBuilder({}, prompts, context_identity=None).build_messages(
        case, "示例内容", True) == expected


def test_explicit_identity_uses_typed_flags_and_retains_names(prompts):
    case = {"context": [
        {"sender": "小王", "text": "我有点担心", "is_self": True},
        {"sender": "小王", "text": "没事的", "is_self": False},
        {"sender": "我", "text": "不能按名字认人"},
        {"sender": "未知甲", "text": "字符串不是布尔值", "is_self": "true"},
        {"sender": "未知乙", "text": "数字不是布尔值", "is_self": 1},
    ], "human_reply": ["评测答案，不得出现在输入里"]}
    original = deepcopy(case)
    builder = PersonaPromptBuilder({}, prompts, context_identity=CONTEXT_IDENTITY_POLICY)
    messages = builder.build_messages(prompt_case(case), "原样保留的示例", True)
    content = messages[1]["content"]
    assert "[本人] 小王: 我有点担心" in content
    assert "[其他人] 小王: 没事的" in content
    for sender in ("我", "未知甲", "未知乙"):
        assert f"[身份未标明] {sender}:" in content
    assert content.count("[本人] 小王:") == 1
    assert "原样保留的示例" in content
    assert "评测答案，不得出现在输入里" not in content
    assert messages == builder.build_messages(case, "原样保留的示例", True)
    assert case == original


@pytest.mark.parametrize("policy", [True, False, "unknown", "explicit-self-v2"])
def test_unknown_identity_policy_fails_closed(prompts, policy):
    with pytest.raises(ConfigError, match="context_identity"):
        PersonaPromptBuilder({}, prompts, context_identity=policy)


def test_historical_prompt_uses_roles_after_source_validation(env):
    case = env.source.roles["development"][0]
    original = deepcopy(case)
    config = {**env.cfg, "context_identity": CONTEXT_IDENTITY_POLICY}
    generator = ReplyGenerator(load_settings(), config, env.client, prompt_root=env.gdir,
                               pool_path=env.source.directory / "fewshot_pool.jsonl")
    messages = generator.build_prompt(case)
    history = messages[1]["content"].split("<history>\n", 1)[1].split("\n</history>", 1)[0]
    for message in case["context"]:
        role = "本人" if message["is_self"] else "其他人"
        assert f"[{role}] {message['sender']}: {message['text']}" in history
    assert messages == generator._builder.build_messages(
        prompt_case(case), generator._style_block(case), True)
    tampered = deepcopy(case)
    tampered["context"][0]["is_self"] = not tampered["context"][0]["is_self"]
    with pytest.raises(ConfigError, match="身份|来源"):
        generator.build_prompt(tampered)
    assert case == original and env.calls == []


@pytest.mark.parametrize('policy', [CONTEXT_IDENTITY_POLICY, NAMED_POLICY])
def test_identity_policy_changes_actual_request_and_cache_key(prompts, tmp_path, policy):
    class Client:
        def __init__(self):
            self.calls = []

        def cache_identity(self):
            return {"model": "identity-test"}

        def chat(self, messages, **kwargs):
            self.calls.append(messages)
            return '{"replies":["好"]}'

    settings = {"evaluation": {"few_shots_per_case": 3, "few_shots_char_budget": 2500}}
    client = Client()
    case = {"case_id": "speaker-role", "context": [
        {"sender": "小王", "text": "担心", "is_self": True},
        {"sender": "小李", "text": "没事", "is_self": False}]}
    for name, identity in (("baseline", None), ("candidate", policy),
                           ("candidate-resume", policy)):
        named = {'self_name': '小王'} if identity == NAMED_POLICY else {}
        generator = ReplyGenerator(settings, {"retriever": {"enabled": False},
            "context_identity": identity, **named}, client, prompt_root=prompts)
        trace = tracing.CaseTrace(tmp_path / "experiments" / name, case, {"dataset": "development"})
        with trace.operation("generation", "candidate", 0, {"forced_reply": True}) as operation:
            operation["result"] = generator.generate(case)
        trace.finish("ok")
    assert len(client.calls) == 2
    assert "[本人] 小王:" not in client.calls[0][1]["content"]
    assert "[本人] 小王:" in client.calls[1][1]["content"]
    if policy == NAMED_POLICY:
        assert '你就是小王' in client.calls[1][0]['content']


def test_named_identity_is_explicit_without_a_self_turn(prompts):
    builder = PersonaPromptBuilder({}, prompts, context_identity=NAMED_POLICY, self_name='小王')
    case = {'context': [{'sender': '小李', 'text': '你到了吗？', 'is_self': False}],
            'human_reply': ['不能进入输入的答案']}
    messages = builder.build_messages(prompt_case(case), '', True)
    assert all('你就是小王，以本人身份回复' in m['content'] for m in messages)
    assert '[其他人] 小李: 你到了吗？' in messages[1]['content']
    assert all('不能进入输入的答案' not in m['content'] for m in messages)


@pytest.mark.parametrize('name', [None, '', '  ', 'a\nb', '<name>'])
def test_named_identity_requires_a_valid_private_name(prompts, name):
    with pytest.raises(ConfigError, match='self_name'):
        PersonaPromptBuilder({}, prompts, context_identity=NAMED_POLICY, self_name=name)


def test_named_identity_quotes_keep_source_speaker_and_ambiguity(prompts):
    context = [
        {'sender': '小王', 'text': '我到啦', 'is_self': True},
        {'sender': '小李', 'text': '[引用 小王：我到啦]在哪？', 'is_self': False},
        {'sender': '小王', 'text': '同名', 'is_self': False},
        {'sender': '小王', 'text': '同名', 'is_self': True},
        {'sender': '小李', 'text': '[引用 小王：同名][引用 小王：未见原文]', 'is_self': False},
        {'sender': '我', 'text': '没有可靠标记', 'is_self': 1},
    ]
    builder = PersonaPromptBuilder({}, prompts, context_identity=NAMED_POLICY, self_name='小王')
    before = deepcopy(context)
    content = builder.build_messages({'context': context}, '', True)[1]['content']
    assert '[其他人] 小李: [引用 [本人] 小王：我到啦]在哪？' in content
    assert '[引用 [身份未标明] 小王：同名]' in content
    assert '[引用 [身份未标明] 小王：未见原文]' in content
    assert '[其他人] 小王: 同名' in content
    assert '[身份未标明] 我:' in content
    assert context == before


def test_named_examples_keep_budget_selection_and_original_roles():
    rows = [{'id': 'one', 'context_messages': [
        {'sender': '小王', 'text': '到啦', 'is_self': True},
        {'sender': '小李', 'text': '[引用 小王：到啦]在哪？', 'is_self': False}],
        'reply_messages': [{'sender': '小王', 'text': '门口', 'is_self': True}]},
        {'id': 'two', 'context': ['不应被加进来' * 100], 'reply': ['好']}]
    original = deepcopy(rows)
    block, ids = RecallSession.render(rows, max_chars=700)
    assert ids == ['one']
    rendered = NamedIdentity('小王').examples(block, rows, ids)
    tree = ET.fromstring(rendered)
    assert [n.get('id') for n in tree.findall('example')] == ids
    context = tree.findall('example/context/message')
    assert [n.get('identity') for n in context] == ['本人', '其他人']
    assert context[1].text == '[引用 [本人] 小王：到啦]在哪？'
    assert tree.find('example/response/message').get('identity') == '本人'
    assert tree.find('example/response/message').text == '门口'
    assert rows == original
    with pytest.raises(ConfigError, match='substituted'):
        NamedIdentity('小王').examples(block.replace('在哪？', '谁？'), rows, ids)
    assert NamedIdentity('小王').examples('', rows, []) == ''


@pytest.mark.parametrize('separator', ['：', ':'])
def test_group_quote_matches_name_and_text_without_changing_source(prompts, separator):
    context = [{'sender': '小王', 'text': '我到啦', 'is_self': True},
               {'sender': '小李', 'text': f'「引用{separator}小王: 我到啦」在哪？', 'is_self': False}]
    baseline = PersonaPromptBuilder({}, prompts, context_identity=NAMED_POLICY, self_name='小王')
    candidate = PersonaPromptBuilder({}, prompts, context_identity=NAMED_POLICY,
        self_name='小王', context_quote=QUOTE_POLICY)
    original = deepcopy(context)
    case = {'chat_type': 'group', 'context': context}
    assert '「引用' in baseline.build_messages(case, '', True)[1]['content']
    content = candidate.build_messages(case, '', True)[1]['content']
    assert '[引用 [本人] 小王： 我到啦]在哪？' in content
    assert '引用核对' not in content
    assert context == original


def test_group_quote_same_text_does_not_bind_an_alias_or_lose_bot_source(prompts):
    context = [{'sender': '自己', 'text': '出门叫我', 'is_self': True,
                'reply_source': 'confirmed_bot'},
               {'sender': '小李', 'text': '「引用：小G: 出门叫我」现在走？', 'is_self': False}]
    builder = PersonaPromptBuilder({}, prompts, context_identity=NAMED_POLICY,
        self_name='小王', context_quote=QUOTE_POLICY, unread_identity=UNREAD_IDENTITY_POLICY)
    content = builder.build_messages({'chat_type': 'group', 'context': context}, '', True)[1]['content']
    assert '[引用 [身份未标明] 小G： 出门叫我]' in content
    assert '[引用 [本人] 小G' not in content
    assert '不能据此确认昵称归属' in content
    assert '[机器人代发] [本人] 自己的发言相同' in content


@pytest.mark.parametrize('sources', [[],
    [{'sender': '自己', 'text': '出门叫我', 'is_self': 1}],
    [{'sender': '自己', 'text': '出门叫我', 'is_self': True},
     {'sender': '小赵', 'text': '出门叫我', 'is_self': False}],
    [{'sender': '小G', 'text': '出门叫我', 'is_self': True},
     {'sender': '小G', 'text': '出门叫我', 'is_self': False}]])
def test_group_quote_ambiguous_or_unseen_source_stays_unknown(sources):
    identity = NamedIdentity('小王')
    rendered = identity.text('「引用：小G: 出门叫我」现在走？', sources, quote_policy=QUOTE_POLICY)
    assert rendered == '[引用 [身份未标明] 小G： 出门叫我]现在走？'


@pytest.mark.parametrize('chat_type,text', [('private', '「引用：小王: 到啦」在哪？'),
                                          ('group', '到哪了？')])
def test_group_quote_preserves_private_and_no_hit_requests(prompts, chat_type, text):
    baseline = PersonaPromptBuilder({}, prompts, context_identity=NAMED_POLICY, self_name='小王')
    candidate = PersonaPromptBuilder({}, prompts, context_identity=NAMED_POLICY,
        self_name='小王', context_quote=QUOTE_POLICY)
    case = {'chat_type': chat_type, 'context': [{'sender': '小王', 'text': '到啦', 'is_self': True},
            {'sender': '小李', 'text': text, 'is_self': False}]}
    assert candidate.build_messages(case, '', True) == baseline.build_messages(case, '', True)


@pytest.mark.parametrize('identity,policy', [(NAMED_POLICY, 'unknown'), (None, QUOTE_POLICY)])
def test_group_quote_rejects_unbound_policy(prompts, identity, policy):
    options = {'self_name': '小王'} if identity == NAMED_POLICY else {}
    with pytest.raises(ConfigError, match='context_quote'):
        PersonaPromptBuilder({}, prompts, context_identity=identity, context_quote=policy, **options)


@pytest.mark.parametrize('tail,has_feedback', [('在哪？', False), ('你别怼人了', True)])
def test_group_quote_feedback_only_uses_current_speech(prompts, tail, has_feedback):
    scenarios = prompts / 'scenarios'
    scenarios.mkdir()
    (scenarios / 'group_feedback.md').write_text('当前反馈约束', encoding='utf-8')
    builder = PersonaPromptBuilder({}, prompts, context_identity=NAMED_POLICY,
        self_name='小王', context_quote=QUOTE_POLICY)
    case = {'chat_type': 'group', 'context': [
        {'sender': '小王', 'text': '别怼人', 'is_self': True},
        {'sender': '小李', 'text': '「引用：小王: 别怼人」' + tail, 'is_self': False}]}
    assert bool(builder._feedback_layer(case)) == has_feedback


def test_group_quote_reaches_actual_request_and_keeps_cache_separate(prompts, tmp_path):
    class Client:
        def __init__(self):
            self.calls = []

        def cache_identity(self):
            return {'model': 'quote-identity-test'}

        def chat(self, messages, **kwargs):
            self.calls.append(messages)
            return '{"replies":["在哪"]}'

    settings = {'evaluation': {'few_shots_per_case': 3, 'few_shots_char_budget': 2500}}
    client = Client()
    case = {'case_id': 'group-quote-role', 'chat_type': 'group', 'context': [
        {'sender': '小王', 'text': '我到啦', 'is_self': True},
        {'sender': '小李', 'text': '「引用：小王: 我到啦」在哪？', 'is_self': False}]}
    for name, policy in [('baseline', None), ('candidate', QUOTE_POLICY),
                         ('candidate-resume', QUOTE_POLICY)]:
        config = {'retriever': {'enabled': False}, 'context_identity': NAMED_POLICY,
                  'self_name': '小王', 'context_quote': policy}
        generator = ReplyGenerator(settings, config, client, prompt_root=prompts)
        trace = tracing.CaseTrace(tmp_path / 'experiments' / name, case, {'dataset': 'development'})
        with trace.operation('generation', 'candidate', 0, {'forced_reply': True}) as operation:
            operation['result'] = generator.generate(case)
        trace.finish('ok')
    assert len(client.calls) == 2
    assert '「引用：小王: 我到啦」' in client.calls[0][1]['content']
    assert '[引用 [本人] 小王： 我到啦]' in client.calls[1][1]['content']
    assert client.calls[0][0] == client.calls[1][0]


@pytest.mark.parametrize('newline', ['\r\n', '\r', '\n'])
def test_named_examples_accept_xml_line_endings_without_accepting_substitution(newline):
    rows = [{'id': 'one', 'context_messages': [
        {'sender': '小\t李' + newline + '甲', 'text': '第一行' + newline + '第二行', 'is_self': False}],
        'reply_messages': [{'sender': '小' + newline + '王',
                            'text': '收到' + newline + '好的', 'is_self': True}]}]
    original = deepcopy(rows)
    block, ids = RecallSession.render(rows, max_chars=2000)
    identity = NamedIdentity('小王')
    tree = ET.fromstring(identity.examples(block, rows, ids))
    context = tree.find('example/context/message')
    response = tree.find('example/response/message')
    assert (context.text, context.get('sender'), context.get('identity')) == (
        '第一行\n第二行', '小 李 甲', '其他人')
    assert (response.text, response.get('sender'), response.get('identity')) == (
        '收到\n好的', '小 王', '本人')
    assert rows == original and ids == ['one']
    for old, new in [('第二行', '别人的话'), ('小\t李', '小赵')]:
        with pytest.raises(ConfigError, match='substituted'):
            identity.examples(block.replace(old, new), rows, ids)
    with pytest.raises(ConfigError, match='verified self response'):
        identity.examples(block.replace('好的', '不行'), rows, ids)


def test_archived_identity_xml_repair_records_scope_and_restores(tmp_path, monkeypatch):
    import hashlib
    import json
    import sys
    from types import ModuleType
    from src.iteration import pack_transport

    path = tmp_path / 'archive/src/generator/context/identity.py'
    path.parent.mkdir(parents=True)
    path.write_text('# affected archive fixture\n')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(pack_transport, '_IDENTITY_XML_LEGACY_SHA256', digest)
    module = ModuleType('src.generator.context.identity')
    module.__file__ = str(path)

    class ArchivedIdentity(NamedIdentity):
        def examples(self, *args):
            raise ConfigError('old parser rejects CRLF')

    module.NamedIdentity = ArchivedIdentity
    monkeypatch.setitem(sys.modules, module.__name__, module)
    original = ArchivedIdentity.examples
    rows = [{'id': 'one', 'context': ['原文\r\n下一行'], 'reply': ['好']}]
    block, ids = RecallSession.render(rows, max_chars=2000)
    with pytest.raises(RuntimeError, match='worker stopped'):
        with pack_transport.identity_xml_transport(tmp_path / 'archive', tmp_path / 'run'):
            assert ArchivedIdentity('小王').examples(block, rows, ids) == NamedIdentity('小王').examples(block, rows, ids)
            raise RuntimeError('worker stopped')
    assert ArchivedIdentity.examples is original
    receipt, = (tmp_path / 'run/identity_xml_transports').glob('*.json')
    assert json.loads(receipt.read_text())['archived_identity_sha256'] == digest
    path.write_text('# different archive\n')
    with pack_transport.identity_xml_transport(tmp_path / 'archive', tmp_path / 'other'):
        assert ArchivedIdentity.examples is original
    assert not (tmp_path / 'other').exists()


@pytest.mark.parametrize('flag,role', [(True, '本人'), (False, '其他人'),
                                      ('true', '身份未标明'), (1, '身份未标明'),
                                      (None, '身份未标明')])
def test_group_unread_keeps_typed_source_identity(prompts, flag, role):
    case = {'chat_type': 'group', 'context': [
        {'sender': '小王', 'text': '我来开车', 'is_self': flag}]}
    before = deepcopy(case)
    baseline = PersonaPromptBuilder({}, prompts, context_identity=NAMED_POLICY, self_name='小王')
    candidate = PersonaPromptBuilder({}, prompts, context_identity=NAMED_POLICY,
                                     self_name='小王', unread_identity=UNREAD_IDENTITY_POLICY)
    expected = baseline.build_messages(case, '固定参考示例', True)
    expected[1]['content'] = expected[1]['content'].replace(
        '<unread>\n我来开车\n</unread>', f'<unread>\n[{role}] 小王: 我来开车\n</unread>')
    assert candidate.build_messages(case, '固定参考示例', True) == expected
    assert case == before


def test_group_unread_preserves_outer_speaker_and_quoted_self(prompts):
    case = {'chat_type': 'group', 'context': [
        {'sender': '小王', 'text': '我到啦', 'is_self': True},
        {'sender': '小李', 'text': '[引用 小王：我到啦]在哪？', 'is_self': False}],
        'unread': '[引用 小王：我到啦]在哪？'}
    builder = PersonaPromptBuilder({}, prompts, context_identity=NAMED_POLICY,
                                   self_name='小王', unread_identity=UNREAD_IDENTITY_POLICY)
    content = builder.build_messages(case, '', True)[1]['content']
    assert '<unread>\n[其他人] 小李: [引用 [本人] 小王：我到啦]在哪？\n</unread>' in content


@pytest.mark.parametrize('case', [
    {'chat_type': 'private', 'context': [{'sender': '小李', 'text': '好', 'is_self': False}]},
    {'chat_type': 'group', 'context': [], 'unread': '没有发言者'},
    {'chat_type': 'group', 'context': [{'sender': '小李', 'text': '好', 'is_self': False}],
     'unread': '独立消息，不猜是谁'},
])
def test_group_unread_does_not_change_private_or_unmatched_messages(prompts, case):
    baseline = PersonaPromptBuilder({}, prompts, context_identity=NAMED_POLICY, self_name='小王')
    candidate = PersonaPromptBuilder({}, prompts, context_identity=NAMED_POLICY,
                                     self_name='小王', unread_identity=UNREAD_IDENTITY_POLICY)
    assert candidate.build_messages(case, '', True) == baseline.build_messages(case, '', True)


@pytest.mark.parametrize('policy,identity', [('unknown', NAMED_POLICY),
                                          (True, NAMED_POLICY),
                                          (UNREAD_IDENTITY_POLICY, None),
                                          (UNREAD_IDENTITY_POLICY, CONTEXT_IDENTITY_POLICY)])
def test_group_unread_rejects_invalid_configuration(prompts, policy, identity):
    with pytest.raises(ConfigError, match='unread_identity'):
        PersonaPromptBuilder({}, prompts, context_identity=identity, unread_identity=policy)


def test_group_unread_changes_actual_request_and_reuses_only_matching_cache(prompts, tmp_path):
    class Client:
        def __init__(self):
            self.calls = []

        def cache_identity(self):
            return {'model': 'unread-identity-test'}

        def chat(self, messages, **kwargs):
            self.calls.append(messages)
            return '{"replies":["好"]}'

    settings = {'evaluation': {'few_shots_per_case': 3, 'few_shots_char_budget': 2500}}
    client = Client()
    case = {'case_id': 'group-unread-role', 'chat_type': 'group', 'context': [
        {'sender': '小李', 'text': '我来开车', 'is_self': False}]}
    for name, policy in [('baseline', None), ('candidate', UNREAD_IDENTITY_POLICY),
                         ('candidate-resume', UNREAD_IDENTITY_POLICY)]:
        config = {'retriever': {'enabled': False}, 'context_identity': NAMED_POLICY,
                  'self_name': '小王', 'unread_identity': policy}
        generator = ReplyGenerator(settings, config, client, prompt_root=prompts)
        trace = tracing.CaseTrace(tmp_path / 'experiments' / name, case, {'dataset': 'development'})
        with trace.operation('generation', 'candidate', 0, {'forced_reply': True}) as operation:
            operation['result'] = generator.generate(case)
        trace.finish('ok')
    assert len(client.calls) == 2
    assert '<unread>\n我来开车\n</unread>' in client.calls[0][1]['content']
    assert '<unread>\n[其他人] 小李: 我来开车\n</unread>' in client.calls[1][1]['content']
    assert client.calls[0][0] == client.calls[1][0]
