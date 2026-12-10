"""Quoted bot wording must not become a reason to invent a personal stance."""
from copy import deepcopy
from pathlib import Path

import pytest

from src.generator.context.persona import PersonaPromptBuilder

PROMPTS = Path(__file__).resolve().parents[2] / 'prompts'
BASE = PROMPTS / 'conversation_rhythm_group_feedback_scoped'
CANDIDATE = PROMPTS / 'conversation_rhythm_group_bot_followup'
GUIDANCE = (CANDIDATE / 'scenarios/group_bot_followup.md').read_text()


def messages(root, case):
    return PersonaPromptBuilder(
        {}, root, context_identity='named-self-v1', self_name='小王',
        unread_identity='group-speaker-v1',
        group_participation='group-natural-current-last-v1',
    ).build_messages(case, '<example>历史原话</example>', forced_reply=False)


def case(text='「引用：旧昵称: 到时候叫我」\n明天也叫你？', **source):
    return {'chat_type': 'group', 'context': [
        {'sender': '自己', 'is_self': True, 'reply_source': 'confirmed_bot',
         'text': '到时候叫我', **source},
        {'sender': '小李', 'is_self': False, 'text': text}]}


@pytest.mark.parametrize('text', [
    '「引用：旧昵称: 到时候叫我」\n明天也叫你？',
    '[引用 小王：到时候叫我] 几点叫你',
    '「引用：旧昵称: 到时候叫我」\n那下次再叫你',
])
def test_confirmed_bot_followup_adds_only_local_guidance(text):
    request = case(text)
    original = deepcopy(request)
    expected = messages(BASE, request)
    expected[1]['content'] = expected[1]['content'].replace(
        '\n</scenario_rules>', '\n' + GUIDANCE + '\n</scenario_rules>', 1)
    assert messages(CANDIDATE, request) == expected
    assert request == original


@pytest.mark.parametrize('case_input', [
    case('明天也叫你？'),
    case('「引用：小王: 以后叫我」\n明天也叫你？'),
    case('「引用：小王: 」\n明天也叫你？'),
    case(reply_source=None),
    case(is_self=False),
    case(is_self='true'),
    {**case(), 'chat_type': 'private'},
    {**case(), 'scenario': 'friend.md'},
    {**case(), 'unread': '晚上几点见'},
    {**case(), 'context': case()['context'] + [
        {'sender': '小张', 'is_self': False, 'text': '晚上几点见'}]},
    {**case(), 'context': [
        {'sender': '小张', 'is_self': False, 'text': '到时候叫我'},
        *case()['context']]},
    {'chat_type': 'group', 'context': []},
])
def test_unmatched_inputs_keep_baseline_prompt(case_input):
    original = deepcopy(case_input)
    assert messages(CANDIDATE, case_input) == messages(BASE, case_input)
    assert case_input == original


def test_existing_prompt_assets_are_unchanged():
    for name in ('persona.md', 'scenarios/group_chat.md',
                 'scenarios/friend.md', 'scenarios/group_feedback.md'):
        assert (BASE / name).read_bytes() == (CANDIDATE / name).read_bytes()
