"""Project certified group examples after selection and identity annotation."""
from copy import deepcopy
from xml.etree import ElementTree as ET

import pytest

from src.generator.fewshot.rendering import mark_latest_example_turn, recent_example_turns
from src.generator.fewshot.session import RecallSession
from src.generator.generator import ReplyGenerator
from src.infrastructure.config import ConfigError

POLICY = 'group_recent_turns_v1'
LATEST_POLICY = 'group_latest_turn_v1'


@pytest.fixture
def setup(tmp_path):
    (tmp_path / 'persona.md').write_text('只输出回复 JSON。')
    pool = tmp_path / 'pool.jsonl'
    pool.write_text('')
    context = [
        {'sender': '甲', 'is_self': False, 'text': '旧话题'},
        {'sender': '小王', 'is_self': True, 'text': '旧点评'},
        {'sender': '乙', 'is_self': False, 'text': '来吃饭吗'},
        {'sender': '乙', 'is_self': False, 'text': '明天'},
        {'sender': '小王', 'is_self': True, 'text': '几点'},
        {'sender': '乙', 'is_self': False, 'text': '六点'},
        {'sender': '乙', 'is_self': False, 'text': '老地方 <门口>'},
    ]
    rows = [{'id': 'kept', 'context_messages': context, 'reply': ['好', '到时喊我']},
            {'id': 'over-budget', 'context': ['很长' * 2000], 'reply': ['好']}]
    original = deepcopy(rows)

    class Retriever:
        def is_approved(self):
            return True

        def retrieve(self, **kwargs):
            return deepcopy(rows)

        def render_selected(self, selected, max_chars):
            return RecallSession.render(selected, max_chars=max_chars)

    class Client:
        def __init__(self):
            self.calls = []

        def chat(self, messages, **kwargs):
            self.calls.append(deepcopy(messages))
            return '{"replies":["好"]}'

    client = Client()

    def generator(policy=None):
        return ReplyGenerator(
            {'evaluation': {'few_shots_per_case': 3, 'few_shots_char_budget': 2000}},
            {'context_identity': 'named-self-v1', 'self_name': '小王',
             'retriever': {'example_context': policy}},
            client, prompt_root=tmp_path, pool_path=pool,
            retriever_factory=lambda **kwargs: Retriever())

    return generator, client, rows, original


@pytest.mark.parametrize('chat_type', ['private', 'group'])
@pytest.mark.parametrize('policy', [POLICY, LATEST_POLICY])
def test_actual_request_projects_only_group_example_context(setup, chat_type, policy):
    generator, client, rows, original = setup
    case = {'case_id': 'current', 'chat_type': chat_type, 'context': [
        {'sender': '丙', 'text': '现在下班了吗', 'is_self': False}]}
    original_case = deepcopy(case)
    for selected_policy in (None, policy):
        generator(selected_policy).generate(case, forced_reply=False)
    baseline, candidate = client.calls
    expected = deepcopy(baseline)
    if chat_type == 'group':
        content = baseline[1]['content']
        start = content.index('<style_examples source=')
        end = content.index('</style_examples>', start) + len('</style_examples>')
        block = content[start:end]
        root = ET.fromstring(block)
        assert [node.get('id') for node in root.findall('example')] == ['kept']
        context = root.find('example/context')
        if policy == POLICY:
            for node in list(context)[:2]:
                context.remove(node)
            context.set('view', 'recent_speaker_turns')
        else:
            for node in list(context)[-2:]:
                node.set('position', 'latest_speaker_turn')
        projected = ET.tostring(root, encoding='unicode', short_empty_elements=False)
        expected[1]['content'] = content[:start] + projected + content[end:]
    assert candidate == expected
    assert rows == original
    assert case == original_case


def test_unknown_speakers_do_not_merge_into_one_turn():
    block, _ = RecallSession.render([{'id': 'x', 'context': ['1', '2', '3', '4'], 'reply': ['原句']}])
    root = ET.fromstring(recent_example_turns(block))
    assert [node.text for node in root.findall('example/context/message')] == ['2', '3', '4']
    assert root.find('example/response/message').text == '原句'


def test_latest_turn_does_not_merge_unknown_speakers():
    block, _ = RecallSession.render([{'id': 'x', 'context': ['1', '2', '3', '4'], 'reply': ['原句']}])
    root = ET.fromstring(mark_latest_example_turn(block))
    messages = root.findall('example/context/message')
    assert [node.text for node in messages] == ['1', '2', '3', '4']
    assert [node.text for node in messages if node.get('position')] == ['4']
    assert root.find('example/response/message').text == '原句'


def test_latest_turn_keeps_identity_boundary_and_all_examples():
    block = ('<style_examples><example id="one"><context>'
             '<message sender="同名" identity="self">本人</message>'
             '<message sender="同名" identity="other">别人</message>'
             '</context><response><message>原句</message></response></example>'
             '<example id="two"><context></context><response></response></example>'
             '</style_examples>')
    root = ET.fromstring(mark_latest_example_turn(block))
    assert [node.get('id') for node in root.findall('example')] == ['one', 'two']
    messages = root.findall('example/context/message')
    assert [node.text for node in messages if node.get('position')] == ['别人']
    assert root.find('example/response/message').text == '原句'
    assert mark_latest_example_turn('') == ''


@pytest.mark.parametrize('policy', [True, False, 'unknown'])
def test_unknown_context_policy_rejected(setup, policy):
    generator, _, _, _ = setup
    with pytest.raises(ConfigError, match='example_context'):
        generator(policy)
