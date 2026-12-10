from types import SimpleNamespace

import pytest

from src.data.history.sources import Message
from src.data.online import OnlineInputs
from src.generator.history import HistoryError


@pytest.fixture
def history(monkeypatch):
    chat = 'group:self:room'

    def message(identity, timestamp, text, *, sender='peer', name='同名', is_self=False):
        return Message(name, text, is_self, timestamp, identity, 'group', '群', 'room',
                       dict(sender_id=sender))

    rows = [message('old', 10, '以前的话', name='旧昵称'),
            message('impostor', 20, '同名不同人', sender='another'),
            message('bot', 30, '机器人旧回复'),
            message('self', 40, '本人原回复', sender='self', is_self=True),
            message('visible', 90, '可见上文'), message('current', 100, '现在的话'),
            message('answer', 101, '同题本人答案', sender='self', is_self=True),
            message('future', 102, '未来的话')]
    sources = SimpleNamespace(chats={chat: rows, 'group:other:room': rows}, hashes={'source': 'fixed'},
                              heldout=set(), _online_source_chats={'room': {chat}}, check=lambda: None)
    owner = OnlineInputs(sources, SimpleNamespace(history_sources=sources, rows=[]))
    owner.bind_self_account('self', sender_history=True)
    value = dict(kind='messages', chat_type='group', chat_name='群', source_chat_id='room',
                 context=[dict(sender=row.sender, text=row.text, timestamp=row.timestamp,
                               is_self=row.is_self, message_id=row.message_id) for row in rows[4:6]])
    monkeypatch.setattr('src.data.online.time.time', lambda: 200)
    return owner, value


def test_sender_history_uses_source_id_and_prior_messages_only(history):
    owner, value = history
    owner._bot_messages.add('bot')
    case = owner.create(value)
    with owner.generation(case):
        result = owner.sender_history(case)
    assert [row['text'] for row in result['records']] == ['以前的话']
    assert result['records'][0]['name_in_chat'] == '同名'
    assert result['records'][0]['name_at_time'] == '旧昵称'
    assert result['sources'] == [dict(chat_id='group:self:room', sender_id='peer', message_id='old')]


def test_sender_history_requires_exact_input_identity_and_isolation(history):
    owner, value = history
    value['context'][-1].pop('message_id')
    case = owner.create(value)
    with owner.generation(case):
        assert owner.sender_history(case)['records'] == []
    value['context'][-1]['message_id'] = 'current'
    owner.sources.heldout.add('group:self:room')
    case = owner.create(value)
    with owner.generation(case):
        assert owner.sender_history(case)['records'] == []
    with pytest.raises(HistoryError, match='专用生成作用域'):
        owner.sender_history(case)


def test_sender_history_reuses_index_and_has_bounded_query_work(history):
    owner, value = history
    case = owner.create(value)

    class NoScan(dict):
        def items(self):
            raise AssertionError('history must not be reindexed per request')

    class Counted(list):
        reads = 0

        def __getitem__(self, key):
            self.reads += 1
            return super().__getitem__(key)

    original = owner._sender_messages[('group:self:room', 'peer')]
    messages = Counted([original[0]] * 10000 + original[1:])
    owner._sender_messages[('group:self:room', 'peer')] = messages
    owner.sources.chats = NoScan(owner.sources.chats)
    with owner.generation(case):
        assert len(owner.sender_history(case)['records']) == 3
    assert messages.reads < 20
