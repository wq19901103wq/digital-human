"""Feedback guidance is opt-in and leaves unrelated model requests unchanged."""
from copy import deepcopy
from pathlib import Path

import pytest

from src.generator.context.persona import PersonaPromptBuilder

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = ROOT / 'prompts'
BASE = PROMPTS / 'conversation_rhythm_group_stance_scope'
CANDIDATE = PROMPTS / 'conversation_rhythm_group_feedback_scoped'
GUIDANCE = (CANDIDATE / 'scenarios/group_feedback.md').read_text()


def messages(root, case):
    return PersonaPromptBuilder(
        {}, root, context_identity='named-self-v1', self_name='小王',
        unread_identity='group-speaker-v1',
        group_participation='group-natural-current-last-v1',
    ).build_messages(case, '<example>历史原话</example>', forced_reply=False)


def case(text, *, chat_type='group', previous_self=True, current_self=False):
    return {'chat_type': chat_type, 'context': [
        {'sender': '小王', 'is_self': previous_self, 'text': '这是紧前的话'},
        {'sender': '小李', 'is_self': current_self, 'text': text}]}


@pytest.mark.parametrize('text', [
    '你今天怎么开怼人模式了', '别再怼我了', '你说话太冲了',
    '你这语气怎么这么凶', '不要说教了', '少教育我',
    '[引用 小王：刚才那句] 你口气也太呛了',
])
def test_only_adds_guidance_for_current_feedback_cue(text):
    request = case(text)
    original = deepcopy(request)
    before, after = messages(BASE, request), messages(CANDIDATE, request)
    expected = deepcopy(before)
    expected[1]['content'] = expected[1]['content'].replace(
        '\n</scenario_rules>', '\n' + GUIDANCE + '\n</scenario_rules>', 1)
    assert after == expected
    assert request == original
    assert '涉及别人、引用或普通事实争议' in GUIDANCE


@pytest.mark.parametrize('case_input', [
    case('一年下来要多少本金'), case('这话我就复读了'), case('分享一个段子'),
    case('下午在哪里见'), case('图片内容还没看明白'),
    case('这件事不是这么算的'), case('我算的和你不一样'),
    case('[引用 小张：不要说教了] 后来呢'),
    case('你今天怎么开怼人模式了', chat_type='private'),
    case('别再怼我了', previous_self=False),
    case('别再怼我了', previous_self=None),
    case('别再怼我了', previous_self='true'),
    case('别再怼我了', current_self=True),
    case('别再怼我了', current_self=None),
    {**case('别再怼我了'), 'unread': '下午几点见'},
    {**case('别再怼我了'), 'scenario': 'friend.md'},
    {'chat_type': 'group', 'context': []},
    {'chat_type': 'group', 'context': [{'text': '不要说教了', 'is_self': False}]},
    {'chat_type': 'group', 'context': [
        {'sender': '小王', 'is_self': True, 'text': '不要说教了'},
        {'sender': '小李', 'is_self': False, 'text': '你算过本金吗'}]},
])
def test_unmatched_group_and_private_requests_are_byte_identical(case_input):
    original = deepcopy(case_input)
    assert messages(CANDIDATE, case_input) == messages(BASE, case_input)
    assert case_input == original


def test_baseline_has_no_feedback_asset_and_other_assets_are_identical():
    assert not (BASE / 'scenarios/group_feedback.md').exists()
    for name in ('persona.md', 'scenarios/group_chat.md', 'scenarios/friend.md'):
        assert (BASE / name).read_bytes() == (CANDIDATE / name).read_bytes()
