from types import SimpleNamespace

import pytest

from src.data.group_usage import GroupUsage
from src.data.history.sources import Message
from src.data.online import OnlineInputs
from src.generator.history import HistoryError


def message(identity, timestamp, text, *, is_self=False):
    return Message('同名', text, is_self, timestamp, identity, 'group', '群', 'room',
                   dict(sender_id=identity))


@pytest.fixture
def usage(monkeypatch):
    chat = 'group:self:room'
    rows = [message('old', 10, '芊小微又上线了'), message('bot', 20, '芊小微的机器人旧话'),
            message('self', 30, '芊小微本人说过的话', is_self=True),
            message('visible', 90, '芊小微的当前上文'), message('current', 100, '芊小微今天呢'),
            message('answer', 101, '芊小微同题本人答案', is_self=True),
            message('future', 102, '芊小微未来的话')]
    sources = SimpleNamespace(chats={chat: rows, 'group:other:room': [message('other', 5, '芊小微其他账号')]},
        hashes={'source': 'fixed'}, heldout=set(), _online_source_chats={'room': {chat}}, check=lambda: None)
    owner = OnlineInputs(sources, SimpleNamespace(history_sources=sources, rows=[]))
    owner.bind_self_account('self')
    owner._bot_messages.add('bot')
    value = dict(kind='observed', chat_type='group', chat_name='群', source_chat_id='room',
        context=[dict(sender=row.sender, text=row.text, is_self=row.is_self,
                      timestamp=row.timestamp, time_basis='recorded') for row in rows[3:5]])
    monkeypatch.setattr('src.data.online.time.time', lambda: 200)
    return owner, value


def test_observed_usage_needs_group_but_does_not_infer_sender_identity(usage):
    owner, value = usage
    case = owner.create(value)
    with owner.generation(case):
        result = owner.group_usage(case)
    assert result['records'] == [dict(name_at_time='同名', timestamp=10, text='芊小微又上线了')]
    assert result['sources'] == [dict(chat_id='group:self:room', message_id='old')]
    assert owner._latest_sender is None


@pytest.mark.parametrize('blocked', ['heldout', 'unknown_group', 'private', 'other_account'])
def test_usage_keeps_account_chat_and_heldout_boundaries(usage, blocked):
    owner, value = usage
    if blocked == 'heldout':
        owner.sources.heldout.add('group:self:room')
    elif blocked == 'other_account':
        owner._source_chats['room'] = {'group:other:room'}
    else:
        value['source_chat_id'] = 'unknown'
        if blocked == 'private':
            value['chat_type'] = 'private'
    case = owner.create(value)
    with owner.generation(case):
        assert owner.group_usage(case)['records'] == []


def test_usage_revalidates_scope_and_filters_new_bot_evidence(usage):
    owner, value = usage
    case = owner.create(value)
    with pytest.raises(HistoryError, match='专用生成作用域'):
        owner.group_usage(case)
    with owner.generation(case):
        assert owner.group_usage(case)['records']
        index = owner._group_usage['group:self:room']
        owner._bot_messages.add('old')
        assert owner.group_usage(case)['records'] == []
        assert owner._group_usage['group:self:room'] is index
        case['context'][-1]['text'] = '篡改'
        with pytest.raises(HistoryError, match='发生变化'):
            owner.group_usage(case)


def test_future_frequency_does_not_change_ranking_and_results_are_bounded():
    past = [message(str(i), i, f'芊小微旧话{i}') for i in range(1, 30)]
    future = [message(f'future{i}', 101 + i, '芊小微旧话') for i in range(200)]
    baseline = GroupUsage(past).search('芊小微旧话', 100, set())
    candidate = GroupUsage(past + future).search('芊小微旧话', 100, set())
    assert candidate == baseline and len(candidate) == 3
    assert all(row.timestamp < 100 for row in candidate)


def test_mixed_alias_and_at_mention_are_retrievable_without_alias_table():
    rows = [message('mixed', 1, '@小G 你懂不懂炒股啊'), message('at', 2, '老王上次说的')]
    index = GroupUsage(rows)
    assert index.search('小G今天呢', 100, set()) == rows[:1]
    assert index.search('@老王', 100, set()) == rows[1:]
