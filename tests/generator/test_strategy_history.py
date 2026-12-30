"""Synthetic parity and privacy regression coverage for StrategyHistory."""
import sqlite3
from types import SimpleNamespace

import pytest

from src.data.history.sources import Message
from src.data.online import OnlineCase
from src.data.sent_replies import SentReplyIndex
from src.generator.strategy_history import StrategyHistory


class Backend:
    def identity(self):
        return {'kind': 'synthetic'}

    def check(self):
        return None

    def score(self, query, texts):
        return [1.0 if any(term in text.casefold() for term in query.casefold().split()) else 0.0
                for text in texts], 1.0


def _message(chat, ident, timestamp, text, *, is_self=False, sender='同伴'):
    return Message(sender, text, is_self, timestamp, ident, 'group', '合成群',
                   chat.rsplit(':', 1)[-1], None if is_self else {'sender_id': 'peer'})


def _case(chat='group:acct:room'):
    return {
        'case_id': 'synthetic-case', 'source_chat_id': 'raw-room',
        'chat_type': 'group', 'chat_name': '合成群',
        'source_span': {'chat_id': chat, 'start': 4, 'reply_start': 5, 'end': 6},
        'input_cutoff': {'timestamp': 1_700_001_000},
        'context': [{'sender': '同伴', 'text': '关于蓝色项目？', 'is_self': False,
                     'timestamp': 1_700_001_000}],
        'context_message_ids': ['context-id'], 'reply_message_ids': ['answer-id'],
        'history_excluded_chat_ids': [],
    }


def _source(chat):
    rows = [
        _message(chat, 'old-other', 1_699_990_000, '蓝色项目进展'),
        _message(chat, 'old-self', 1_699_991_000, '蓝色项目我来跟进', is_self=True, sender='本人'),
        _message(chat, 'bot-send', 1_699_992_000, '机器人代发内容', is_self=True, sender='本人'),
        _message(chat, 'future', 1_700_000_800, '蓝色项目未来内容'),
        _message(chat, 'context-id', 1_700_001_000, '当前上下文'),
        _message(chat, 'answer-id', 1_700_001_001, '真人答案禁止读取', is_self=True, sender='本人'),
    ]
    chats = {chat: rows, 'group:other:room': [
        _message('group:other:room', 'other-acct', 1_699_980_000, '蓝色项目跨账号')],
        'group:acct:elsewhere': [
        _message('group:acct:elsewhere', 'other-chat', 1_699_980_000, '蓝色项目跨聊天')]}

    class Sources:
        def __init__(self):
            self.chats = chats
            self.hashes = {}

        def check(self):
            return None

        def validate(self, case):
            assert isinstance(case, OnlineCase) or case['source_span']['chat_id'] in self.chats
            return case

    return Sources()


def _database(path):
    db = sqlite3.connect(path)
    db.executescript('''
        create table chatrooms(id integer primary key, chatroom_id text);
        create table messages(id integer primary key, chatroom_id integer, wxid text,
            sender_display_name text, content text, create_time real, is_self integer,
            is_revoked integer, message_type text, observed_at real, created_at real);
        insert into chatrooms values (1, 'raw-room'), (2, 'alias-room'),
            (3, 'other-room'), (4, 'other-account-room');
    ''')
    rows = [
        (1, 'peer', '同伴', '蓝色项目进展', 1_699_990_000, 0, 0, 'text', None, None),
        (1, 'self', '本人', '蓝色项目我来跟进', 1_699_991_000, 1, 0, 'text', None, None),
        (1, 'self', '本人', '机器人代发内容', 1_699_992_000, 1, 0, 'text', None, None),
        (1, 'peer', '同伴', '撤回内容', 1_699_993_000, 0, 1, 'text', None, None),
        (1, 'peer', '同伴', '蓝色项目未来内容', 1_700_000_800, 0, 0, 'text', None, None),
        (1, 'peer', '同伴', '观察时间在未来', 1_699_994_000, 0, 0, 'text', 1_700_002_000, None),
        (2, 'peer', '同伴', '别名聊天污染', 1_699_980_000, 0, 0, 'text', None, None),
        (3, 'peer', '同伴', '蓝色项目跨聊天', 1_699_980_000, 0, 0, 'text', None, None),
        (4, 'peer', '同伴', '蓝色项目跨账号', 1_699_980_000, 0, 0, 'text', None, None),
        (1, 'peer', '同伴', '蓝色项目已排除', 1_699_992_001, 0, 0, 'text', None, None),
        (1, 'peer', '同伴', '关于蓝色项目？', 1_699_992_002, 0, 0, 'text', None, None),
    ]
    db.executemany('''insert into messages(chatroom_id,wxid,sender_display_name,content,
        create_time,is_self,is_revoked,message_type,observed_at,created_at)
        values (?,?,?,?,?,?,?,?,?,?)''', rows)
    db.commit()
    db.close()


@pytest.mark.parametrize('basis', ['recorded', 'first_observed'])
def test_offline_and_online_have_identical_scoped_history(tmp_path, basis, monkeypatch):
    from src import tracing
    events = []
    monkeypatch.setattr(tracing, 'note', lambda kind, data: events.append((kind, data)))
    chat = 'group:acct:room'
    case = _case(chat)
    sent = SentReplyIndex([{'source_chat_id': 'raw-room', 'timestamp': 1_699_992_000,
                            'text': '机器人代发内容'}])
    backend = Backend()
    offline = StrategyHistory(_source(chat), 'acct', sent_index=sent,
                              backend=backend).for_case(case)
    database = tmp_path / 'synthetic.sqlite'
    _database(database)
    source = _source(chat)
    fields = {k: v for k, v in case.items() if k not in ('source_span', 'reply_message_ids')}
    fields['context_message_ids'] = ['m10']
    fields['context'] = [dict(case['context'][0], time_basis=basis)]
    live = OnlineCase(fields, SimpleNamespace(sources=source), chat, ['m10'], False)
    online = StrategyHistory(source, 'acct', database=database,
                             aliases={'raw-room': ['alias-room']}, sent_index=sent,
                             backend=backend).for_case(live)

    assert offline.cutoff == online.cutoff == 1_700_000_700
    assert offline.lookup('self', '蓝色项目') == online.lookup('self', '蓝色项目')
    assert offline.lookup('history', '蓝色项目') == online.lookup('history', '蓝色项目')
    rows = [row for kind, row in events if kind == 'history_routes']
    assert rows[0] == rows[1] and rows[0]['hits'][0]['routes']
    assert 'messages' not in rows[0]['hits'][0]
    assert offline.private_context() == online.private_context()
    rendered = str(online.lookup('history', '蓝色项目'))
    assert '未来内容' not in rendered
    assert '已排除' not in rendered
    assert '关于蓝色项目？' not in rendered
    assert '撤回内容' not in rendered
    assert '观察时间在未来' not in rendered
    assert '跨聊天' not in rendered and '跨账号' not in rendered and '别名聊天污染' not in rendered
    assert '机器人代发内容' not in str(online.private_context())
    assert '真人答案禁止读取' not in str(online.private_context())


def test_bound_history_filters_late_confirmed_send_only_in_its_chat(tmp_path):
    from src.data.online import OnlineInputs, REPLY_SOURCE_POLICY

    chat = 'group:acct:room'
    source = _source(chat)
    inputs = OnlineInputs(source, SimpleNamespace(history_sources=source, rows=[]))
    inputs.bind_sent_replies([], context_policy=REPLY_SOURCE_POLICY)
    database = tmp_path / 'snapshot.sqlite'
    _database(database)
    history = StrategyHistory(source, 'acct', database=database, sent_index=inputs._sent_reply_index,
                              backend=Backend())
    case = OnlineCase(_case(), inputs, chat, [], False)

    def own_messages():
        return [m.text for m in history.for_case(case).messages if m.is_self]

    evidence = dict(source_chat_id='other-room', timestamp=1_699_992_000, text='机器人代发内容')
    inputs.update_sent_replies([evidence])
    assert own_messages() == ['蓝色项目我来跟进', '机器人代发内容']
    inputs.update_sent_replies([dict(evidence, source_chat_id='raw-room')])
    assert own_messages() == ['蓝色项目我来跟进']


def test_excluded_source_chat_returns_no_history(tmp_path):
    chat = 'group:acct:room'
    case = _case(chat)
    case['history_excluded_chat_ids'] = [chat]
    database = tmp_path / 'synthetic.sqlite'
    _database(database)
    history = StrategyHistory(_source(chat), 'acct', database=database,
                              aliases={'raw-room': ['alias-room']}, backend=Backend()).for_case(case)
    assert history.lookup('self', '') == []
    assert history.lookup('history', '蓝色项目') == []


def test_observed_sender_resolution_uses_only_unique_prior_identity(tmp_path):
    chat = 'group:acct:room'
    fields = dict(_case(chat), input_kind='observed', context_message_ids=[])
    source = _source(chat)
    db = tmp_path / 'messages.db'
    _database(db)
    case = OnlineCase(fields, SimpleNamespace(sources=source), chat, [], False)
    history = StrategyHistory(source, 'acct', database=db, backend=Backend())
    texts = [r['text'] for r in history.for_case(case).sender_history()['records']]
    assert texts == ['蓝色项目进展', '蓝色项目已排除']
    with sqlite3.connect(db) as conn:
        conn.execute("insert into messages(chatroom_id,wxid,sender_display_name,content,create_time,"
                     "is_self,is_revoked,message_type) values (1,'other','同伴','其他人',1699988000,0,0,'text')")
    assert history.for_case(case).sender_history()['records'] == []
    assert history.for_case(dict(fields, history_excluded_chat_ids=[chat])).sender_history()['records'] == []


@pytest.mark.parametrize('dedup, offsets', [(True, [75]), (False, [75, 60])])
def test_recaptured_batch_cannot_turn_a_bot_send_into_self_history(tmp_path, dedup, offsets):
    path = tmp_path / 'capture.sqlite'
    _database(path)
    chat = 'group:acct:room'
    source = _source(chat)
    original = 1699992000
    with sqlite3.connect(path) as db:
        db.execute('update messages set observed_at=create_time')
        db.execute('insert into messages(chatroom_id,wxid,sender_display_name,content,create_time,is_self,'
                   "is_revoked,message_type,observed_at,created_at) values(1,'other','甲','缺时间',null,1,0,'text',?,?)",
                   (original, original))
        db.execute('update messages set create_time=?,observed_at=? where id=2', (original-1, original-1))
        for i, delay in [(2, 60), (3, 60), (1, 60), (3, 75)]:
            db.execute('''insert into messages(chatroom_id,wxid,sender_display_name,content,create_time,
                        is_self,is_revoked,message_type,observed_at,created_at)
                        select chatroom_id,wxid,sender_display_name,content,?,is_self,0,'text',?,?
                        from messages where id=?''', (original+delay, original+delay, original+delay, i))
    live = OnlineCase(_case(), SimpleNamespace(sources=source), chat, [], False)
    sent = SentReplyIndex([dict(source_chat_id='raw-room', timestamp=original, text='机器人代发内容')])
    history = StrategyHistory(source, 'acct', database=path, sent_index=sent, dedup_observations=dedup).for_case(live)
    assert [m['time'] for m in history.lookup('self', '机器人代发内容')] == [original+d for d in offsets]
    assert len(history.lookup('self', '跟进')) == 2  # No send evidence for the adjacent human repeat.
