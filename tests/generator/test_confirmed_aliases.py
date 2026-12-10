from copy import deepcopy
from pathlib import Path

import pytest

from src.generator.context.persona import PersonaPromptBuilder
from src.infrastructure.config import ConfigError

PROMPTS = Path(__file__).resolve().parents[2] / 'prompts/conversation_rhythm_group_feedback_scoped'
ALIASES = [dict(source_chat_id='group-a', alias='小G', name='本人',
                confirmed_at='2026-11-08', source='operator-confirmation'),
           dict(source_chat_id='group-a', alias='蔡姐', name='群友甲',
                confirmed_at='2026-11-08', source='operator-confirmation')]


def messages(case, aliases=None):
    return PersonaPromptBuilder(
        {}, PROMPTS, context_identity='named-self-v1', self_name='本人',
        unread_identity='group-speaker-v1',
        group_participation='group-natural-current-last-v1',
        user_confirmed_aliases=aliases,
    ).build_messages(case, '<example>已有示例</example>', forced_reply=False)


def case(text, *, chat_type='group', source_chat_id='group-a'):
    return dict(chat_type=chat_type, source_chat_id=source_chat_id,
                context=[dict(sender='群友乙', is_self=False, text=text)])


@pytest.mark.parametrize('text,expected', [
    ('[引用 小G：叫上我] 吃沙县时叫上你？', '小G＝本人'),
    ('@小g 来吗', '小G＝本人'),
    ('蔡姐上周五割了', '蔡姐＝群友甲'),
])
def test_only_matching_confirmations_are_added_without_rewriting_context(text, expected):
    request = case(text)
    original = deepcopy(request)
    before, after = messages(request), messages(request, ALIASES)
    assert before[1] == after[1]
    prefix, rest = after[0]['content'].split('\n<user_confirmed_aliases>', 1)
    added, suffix = rest.split('</user_confirmed_aliases>', 1)
    assert after[0]['role'] == before[0]['role']
    assert prefix + suffix == before[0]['content']
    assert expected in added
    assert '确认日期：2026-11-08；来源：operator-confirmation' in added
    assert added.count('确认日期：') == 1
    assert request == original


@pytest.mark.parametrize('case_input', [
    case('下午几点'), case('复读一下'), case('小GPT在吗'),
    case('蔡姐在吗', chat_type='private'),
    case('小G在吗', source_chat_id='group-b'),
    case('小G在吗', source_chat_id=None),
    {**case('下午几点'), 'context': [dict(sender='群友', text='小G呢', is_self=False),
                                  dict(sender='群友', text='下午几点', is_self=False)]},
    dict(chat_type='group', source_chat_id='group-a', context=[]),
])
def test_unmatched_requests_are_byte_identical(case_input):
    assert messages(case_input, ALIASES) == messages(case_input)


def test_confirmation_in_sender_and_unread_is_available():
    request = case('来吗')
    request['context'][0]['sender'] = '小g'
    request['unread'] = '蔡姐呢'
    system = messages(request, ALIASES)[0]['content']
    assert '小G＝本人' in system and '蔡姐＝群友甲' in system


def test_confirmation_requires_scope_date_and_source():
    invalid = deepcopy(ALIASES)
    del invalid[0]['source']
    with pytest.raises(ConfigError, match='confirmation source'):
        messages(case('小G'), invalid)
