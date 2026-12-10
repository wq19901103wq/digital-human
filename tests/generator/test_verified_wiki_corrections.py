from copy import deepcopy
from pathlib import Path

import pytest

from src.generator.context.persona import PersonaPromptBuilder
from src.infrastructure.config import ConfigError


PROMPTS = Path(__file__).resolve().parents[2] / 'prompts/conversation_rhythm_group_feedback_scoped'
CORRECTIONS = [dict(source_chat_id='group-a', topic='稿费', known_at=100,
                    correction='稿费计划来自群友甲的消息，不能归到本人。',
                    source='history:message-1', verified_at='2026-11-08')]


def messages(case, corrections=None):
    return PersonaPromptBuilder(
        {}, PROMPTS, context_identity='named-self-v1', self_name='本人',
        verified_wiki_corrections=corrections,
    ).build_messages(case, '<example>已有示例</example>', forced_reply=False)


def case(text='稿费到了发红包', *, stamp=100, chat_type='group', source_chat_id='group-a'):
    return dict(chat_type=chat_type, source_chat_id=source_chat_id,
                context=[dict(sender='群友甲', is_self=False, text=text, timestamp=stamp)])


def test_sourced_correction_changes_only_system_and_preserves_original_input():
    request = case()
    original = deepcopy(request)
    before, after = messages(request), messages(request, CORRECTIONS)
    assert before[1] == after[1]
    prefix, rest = after[0]['content'].split('\n<verified_wiki_corrections>', 1)
    added, suffix = rest.split('</verified_wiki_corrections>', 1)
    assert prefix + suffix == before[0]['content']
    assert CORRECTIONS[0]['correction'] in added
    assert 'history:message-1' in added
    assert '回源核实日期：2026-11-08' in added
    assert request == original


@pytest.mark.parametrize('case_input', [
    case('下午几点'), case(stamp=99), case(stamp=None), case(stamp=float('nan')),
    case(source_chat_id='group-b'), case(source_chat_id=None), case(chat_type='private'),
    {**case(), 'context': []}, {**case(), 'unread': '明天的稿费呢'},
    {**case(), 'context': case()['context'] + case('下午几点')['context']},
])
def test_outside_scope_or_without_known_time_is_byte_identical(case_input):
    assert messages(case_input, CORRECTIONS) == messages(case_input)


@pytest.mark.parametrize('change', [
    {'known_at': True}, {'known_at': float('inf')}, {'source': ''},
    {'known_at': '100'}, {'topic': []}, {'extra': 'unsupported'},
])
def test_malformed_frozen_correction_is_rejected_at_initialization(change):
    with pytest.raises(ConfigError, match='evidence time and source'):
        messages(case(), [{**CORRECTIONS[0], **change}])
