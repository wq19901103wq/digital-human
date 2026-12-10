from copy import deepcopy

import pytest

from src.data.sent_replies import BOT_SOURCE
from src.generator.context.bot_history import HIDDEN, POLICY, project
from src.generator.context.persona import PersonaPromptBuilder
from src.generator.generator import ReplyGenerator
from src.infrastructure.config import ConfigError


def context():
    return [dict(sender='自己', is_self=True, text='很早的机器人造句',
                 timestamp=100, reply_source=BOT_SOURCE),
            dict(sender='自己', is_self=True, text='手动发言', timestamp=101),
            dict(sender='自己', is_self=True, text='来源未确认', timestamp=102),
            *[dict(sender='朋友', is_self=False, text=f'话题{i}', timestamp=103 + i)
              for i in range(21)]]


@pytest.mark.parametrize('chat_type,policy', [('group', None), ('private', POLICY)])
def test_unaffected_context_is_unchanged(chat_type, policy):
    messages = context()
    assert project(messages, '', chat_type, policy) is messages


def test_only_old_confirmed_bot_wording_is_hidden_without_mutating_source():
    messages = context()
    messages[-2].update(text='最近机器人原话', reply_source=BOT_SOURCE, is_self=True)
    original = deepcopy(messages)
    result = project(messages, '', 'group', POLICY)
    assert result[0] == dict(messages[0], text=HIDDEN)
    assert result[1:] == messages[1:]
    assert messages == original


@pytest.mark.parametrize('quote', ['[引用 自己：很早的机器人造句] 你说呢',
                                 '「引用：自己: 很早的机器人造句」\n你说呢'])
@pytest.mark.parametrize('separate_unread', [True, False])
def test_exact_references_preserve_older_wording(quote, separate_unread):
    messages = context()
    if not separate_unread:
        messages[-1]['text'] = quote
    assert project(messages, quote if separate_unread else '', 'group', POLICY) == messages


def test_prompt_projects_history_but_preserves_references_unread_and_private(tmp_path):
    (tmp_path / 'persona.md').write_text('persona')
    builder = PersonaPromptBuilder({}, tmp_path, context_identity='named-self-v1',
        self_name='小王', unread_identity='group-speaker-v1', context_bot_history=POLICY)
    baseline = PersonaPromptBuilder({}, tmp_path, context_identity='named-self-v1',
        self_name='小王', unread_identity='group-speaker-v1')
    case = dict(chat_type='group', context=context())
    messages = builder.build_messages(case, '固定示例', False, online_time=True)
    content = messages[-1]['content']
    assert '很早的机器人造句' not in content
    assert HIDDEN in content and '[机器人代发] [本人] 自己:' in content
    assert '<style_examples>\n固定示例\n</style_examples>' in content
    assert content.split('<unread>')[1] == baseline.build_messages(
        case, '固定示例', False, online_time=True)[-1]['content'].split('<unread>')[1]
    private = dict(case, chat_type='private')
    assert builder.build_messages(private, '固定示例', False) == baseline.build_messages(
        private, '固定示例', False)
    with pytest.raises(ConfigError, match='source_context'):
        builder.build_messages(case, '', False, source_context=object())


def test_unknown_policy_and_missing_source_binding_fail_closed(tmp_path):
    (tmp_path / 'persona.md').write_text('persona')
    with pytest.raises(ConfigError, match='context_bot_history'):
        PersonaPromptBuilder({}, tmp_path, context_bot_history='unknown')
    with pytest.raises(ConfigError, match='confirmed reply sources'):
        ReplyGenerator({}, {'context_bot_history': POLICY}, None, prompt_root=tmp_path)
