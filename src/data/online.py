"""Data-owned, generation-scoped live text inputs; never historical examples."""
from __future__ import annotations

from bisect import bisect_left
from contextlib import contextmanager
from contextvars import ContextVar
import json
import math
from pathlib import Path
import time

from src.data.history.sources import digest, require
from src.data.sent_replies import POLICY as REPLY_SOURCE_POLICY, SentReplyIndex, text as _text, timestamp as _timestamp
from src.infrastructure.config import sha256_file

_active = ContextVar('online_generation_input', default=None)


def _source_chat_pairs(sources):
    sources.check()
    pairs = set()
    with sources.files[0].open() as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                pairs.add((row.get('source_chat_id'), row['chat_id']))
    sources.check()
    return pairs


def source_chat_mapping(sources, database=None):
    sources.check()
    if database is None:
        pairs = {(row.source_chat_id, canonical) for canonical, rows in sources.chats.items()
                 for row in rows}
    else:
        def build(connection):
            connection.execute('CREATE TABLE source_chats(source TEXT, canonical TEXT, '
                               'PRIMARY KEY(source,canonical)) WITHOUT ROWID')
            connection.executemany('INSERT INTO source_chats VALUES(?,?)',
                ((json.dumps(source), json.dumps(canonical))
                 for source, canonical in _source_chat_pairs(sources)))

        connection = database(sources.files[0], dict(kind='online_source_chats_v1',
                              hashes=sources.hashes, source_code=sha256_file(Path(__file__))), build)
        try:
            pairs = [(json.loads(source), json.loads(canonical)) for source, canonical in
                     connection.execute('SELECT source,canonical FROM source_chats')]
        finally:
            connection.close()
    result = {}
    for source, canonical in pairs:
        result.setdefault(source, set()).add(canonical)
    sources.check()
    return result


class OnlineCase(dict):
    def __init__(self, fields, owner, canonical_chat, context_ids, verified_self, observed_self=None):
        super().__init__(fields)
        self._owner = owner
        self._canonical_chat = canonical_chat
        self._context_ids = frozenset(context_ids)
        self._verified_self = verified_self
        self._observed_self = observed_self
        self._fingerprint = self.fingerprint()

    def fingerprint(self):
        return digest({'fields': self, 'canonical_chat': self._canonical_chat,
                       'context_ids': sorted(self._context_ids), 'verified_self': self._verified_self,
                       'observed_self': sorted(self._observed_self) if self._observed_self is not None else None,
                       'sources': self._owner.sources.hashes})


def validate_online(sources, case, *, example=False):
    require(not example and _active.get() is case, '线上输入仅允许在专用生成作用域使用')
    require(case._owner.sources is sources and case._owner.issued(case),
            '线上输入来源绑定或签发身份不符')
    return case


def _overlap_text(value):
    return ''.join(value.split())


class OnlineInputs:
    def __init__(self, sources, pool):
        require(sources is not None and pool.history_sources is sources,
                '线上输入必须绑定生成器和 PreparedPool 的同一历史来源')
        self.sources, self.pool = sources, pool
        self._issued = None
        self._issued_fingerprint = None
        self._rows = {str(row['id']): row for row in pool.rows}
        self._reply_texts = {key: frozenset(_overlap_text(text) for text in row['reply'])
                             for key, row in self._rows.items()}
        self._exclusion_rows = tuple((str(row['id']), row['source_span']['end_timestamp'],
            row['source_span']['chat_id'], self._reply_texts[str(row['id'])],
            (*row['context_message_ids'], *row['reply_message_ids'])) for row in pool.rows)
        self._excluded = None
        self._source_chats = getattr(sources, '_online_source_chats', None)
        if self._source_chats is None:
            self._source_chats = source_chat_mapping(sources)
        self._bot_rows = set()
        self._bot_messages = set()
        self._message_rows, self._reply_bursts = {}, {}
        for identity, row in self._rows.items():
            for message in (*row['context_message_ids'], *row['reply_message_ids']):
                self._message_rows.setdefault(message, set()).add(identity)
            for message in row['reply_message_ids']:
                self._reply_bursts.setdefault(message, set()).update(row['reply_message_ids'])
        self._account_rows = frozenset()
        self._sender_messages = {}
        self._group_usage = {}
        self._latest_sender = None
        self.self_account_binding = None
        self.sent_replies_binding = None
        self._sent_reply_index = None
        self.check()

    def bind_self_account(self, account, *, sender_history=False):
        require(self._issued is None and self.self_account_binding is None,
                '本人账号仅允许在首次生成前绑定一次')
        require(isinstance(account, str) and account.strip() == account and account and ':' not in account,
                '本人账号必须是明确的原始账号')
        prefixes = (f'group:{account}:', f'private:{account}:')
        self._account_rows = frozenset(identity for identity, _, chat, _, _ in self._exclusion_rows
                                       if not chat.startswith(prefixes))
        self.self_account_binding = {'account': account, 'excluded_examples': len(self._account_rows)}
        if sender_history:
            for chat, messages in self.sources.chats.items():
                if chat.startswith(f'group:{account}:') and chat not in self.sources.heldout:
                    for row in messages:
                        sender = (row.event or {}).get('sender_id')
                        if not row.is_self and isinstance(sender, str) and sender:
                            self._sender_messages.setdefault((chat, sender), []).append(row)

    def sender_history(self, case):
        validate_online(self.sources, case)
        self.validate_case(case)
        result = dict(records=[], sources=[])
        if self._latest_sender is None or case._canonical_chat in self.sources.heldout:
            return dict(result, reason='exact_sender_identity_unavailable')
        key = (case._canonical_chat, self._latest_sender)
        messages = self._sender_messages.get(key, ())
        before = min(case['context'][0]['timestamp'], case['input_cutoff']['timestamp'])
        position = bisect_left(messages, before, key=lambda row: row.timestamp)
        for row in reversed(messages[max(0, position - 20):position]):
            if (row.message_id in self._bot_messages or row.message_id in case._context_ids
                    or len(row.text) > 400):
                continue
            result['records'].append(dict(name_in_chat=case['context'][-1]['sender'],
                name_at_time=row.sender, timestamp=row.timestamp, text=row.text))
            result['sources'].append(dict(chat_id=key[0], sender_id=key[1], message_id=row.message_id))
            if len(result['records']) == 3:
                break
        result['records'].reverse()
        result['sources'].reverse()
        return result

    def group_usage(self, case):
        from src.data.group_usage import GroupUsage
        validate_online(self.sources, case)
        self.validate_case(case)
        result = dict(records=[], sources=[])
        chat = case._canonical_chat
        if (self.self_account_binding is None or not isinstance(chat, str)
                or not chat.startswith(f'group:{self.self_account_binding["account"]}:')
                or chat in self.sources.heldout):
            return result
        if chat not in self._group_usage:
            self._group_usage[chat] = GroupUsage(self.sources.chats[chat])
        before = min(case['context'][0]['timestamp'], case['input_cutoff']['timestamp'])
        rows = self._group_usage[chat].search(case['context'][-1]['text'], before,
                                            self._bot_messages | case._context_ids)
        result['records'] = [dict(name_at_time=row.sender, timestamp=row.timestamp, text=row.text)
                             for row in rows]
        result['sources'] = [dict(chat_id=chat, message_id=row.message_id) for row in rows]
        return result

    def bind_sent_replies(self, evidence, *, context_policy=None):
        require(self._issued is None and self.sent_replies_binding is None,
                '发送记录仅允许在首次生成前绑定一次')
        require(context_policy in (None, REPLY_SOURCE_POLICY), '未知的机器人回复来源策略')
        index = SentReplyIndex(evidence)
        messages = index.match_history(self.sources.chats, self._source_chats)
        if context_policy is not None:
            self._sent_reply_index = index
        self._bot_messages.update(messages)
        self._bot_rows.update(self._bot_examples(messages))
        self.sent_replies_binding = {'sha256': digest(evidence), 'sent_count': len(evidence),
                                    'matched_messages': len(messages), 'excluded_examples': len(self._bot_rows)}

    def _bot_examples(self, messages):
        bots = set(messages)
        for message in messages:
            bots.update(self._reply_bursts.get(message, ()))
        rows = set()
        for message in bots:
            rows.update(self._message_rows.get(message, ()))
        return rows

    def update_sent_replies(self, evidence):
        require(self.sent_replies_binding is not None, '更新发送记录前必须绑定初始记录')
        index = SentReplyIndex(evidence)
        if not index.sends:
            return
        messages = index.match_history(self.sources.chats, self._source_chats, self._bot_messages)
        rows = self._bot_examples(messages)
        binding = {'sha256': digest({'previous_sha256': self.sent_replies_binding['sha256'],
                                    'batch': evidence}),
                   'sent_count': self.sent_replies_binding['sent_count'] + len(evidence),
                   'matched_messages': len(self._bot_messages) + len(messages),
                   'excluded_examples': len(self._bot_rows | rows)}
        if self._sent_reply_index is not None:
            self._sent_reply_index.extend(index)
        self._bot_messages.update(messages)
        self._bot_rows.update(rows)
        self.sent_replies_binding = binding

    def check(self):
        self.sources.check()

    def issued(self, case):
        return case is self._issued and case._owner is self

    def validate_case(self, case):
        require(isinstance(case, OnlineCase) and self.issued(case)
                and case._fingerprint == self._issued_fingerprint == case.fingerprint(),
                '线上输入不是本工厂签发或已发生变化')
        self.check()

    def feature_view(self, case):
        validate_online(self.sources, case)
        self.validate_case(case)
        return {**case, 'input_cutoff': {**case['input_cutoff'],
                'timestamp': case['context'][-1]['timestamp']}}

    def create(self, payload):
        require(isinstance(payload, dict), '线上输入必须是对象')
        kind = payload.get('kind')
        observed = kind == 'observed'
        common = {'kind', 'chat_type', 'chat_name', 'source_chat_id'}
        allowed = common | ({'text', 'sender'} if kind == 'composed' else {'context'})
        require(kind in ('composed', 'messages', 'observed') and not set(payload) - allowed,
                '线上输入类型或字段未受支持；禁止传入历史证明和提示词覆盖字段')
        chat_type = payload.get('chat_type')
        require(chat_type in ('private', 'group'), '线上聊天类型必须明确')
        chat_name = _text(payload.get('chat_name'))
        source_id = ('observed-' + digest({'chat_type': chat_type, 'chat_name': chat_name})
                     if observed and 'source_chat_id' not in payload
                     else _text(payload.get('source_chat_id')))
        received = _timestamp(time.time())
        if kind == 'composed':
            context = [{'sender': _text(payload.get('sender')), 'text': _text(payload.get('text')),
                        'is_self': False, 'timestamp': received}]
        else:
            context = payload.get('context')
            require(isinstance(context, list) and 0 < len(context) <= 200, '需要 1 至 200 条结构化文本上下文')
        canonicals = self._source_chats.get(source_id, ())
        require(len(canonicals) <= 1, '原始聊天 ID 映射不唯一')
        canonical = next(iter(canonicals), None)
        original = self.sources.chats.get(canonical, ())
        if original:
            require(original[0].chat_type == chat_type, '线上聊天类型与原始聊天身份不符')
        normalized, ids, verified_self = [], set(), True
        latest_sender = None
        previous = 0
        for message in context:
            message_fields = {'text', 'sender', 'is_self', 'timestamp'} | (
                {'time_basis'} if observed else {'message_id'})
            require(isinstance(message, dict) and not set(message) -
                    message_fields, '线上消息包含未受支持字段')
            sender, text = _text(message.get('sender')), _text(message.get('text'))
            require(type(message.get('is_self')) is bool, '线上消息的本人角色必须是严格布尔值')
            timestamp = _timestamp(message.get('timestamp'))
            require(previous <= timestamp <= received, '线上消息时间倒序或晚于 DH 接收时间')
            previous = timestamp
            matched = None
            latest_sender = None
            if kind == 'messages' and original:
                position = bisect_left(original, timestamp, key=lambda row: row.timestamp)
                while position < len(original) and original[position].timestamp == timestamp:
                    row = original[position]
                    if (row.sender == sender and row.text == text and row.is_self is message['is_self']
                            and ('message_id' not in message or message['message_id'] == row.message_id)):
                        matched = row.message_id
                        if 'message_id' in message and not row.is_self:
                            latest_sender = (row.event or {}).get('sender_id')
                        break
                    position += 1
            if 'message_id' in message:
                require(matched is not None, '线上声明的消息 ID 未匹配原始记录')
            if matched is not None:
                ids.add(matched)
            elif message['is_self']:
                verified_self = False
            normalized.append({'sender': sender, 'text': text, 'is_self': message['is_self'],
                               'timestamp': timestamp})
            if observed:
                require(message.get('time_basis') in ('first_observed', 'recorded'),
                        '截图消息必须明确首次观察时间或既有记录时间')
                normalized[-1]['time_basis'] = message['time_basis']
        if self._sent_reply_index is not None:
            self._sent_reply_index.annotate(source_id, normalized)
        fields = {'case_id': 'online-' + digest({'payload': payload, 'received': received}),
                  'chat_type': chat_type, 'chat_name': chat_name, 'source_chat_id': source_id,
                  'context': [row for row in normalized if row['timestamp'] >= previous - 24 * 60 * 60],
                  'context_message_ids': sorted(ids),
                  'input_cutoff': {'timestamp': math.floor(previous), 'order_verified': False},
                  'history_excluded_chat_ids': sorted(self.sources.heldout) if canonical in self.sources.heldout else []}
        if observed:
            fields['input_kind'] = kind
        observed_self = (frozenset(_overlap_text(row['text']) for row in normalized if row['is_self'])
                         if observed else None)
        case = OnlineCase(fields, self, canonical, ids, verified_self, observed_self)
        self._issued, self._issued_fingerprint = case, case._fingerprint
        self._latest_sender = latest_sender
        self._eligibility = (fields['input_cutoff']['timestamp'],
                             frozenset(fields['history_excluded_chat_ids']), observed_self, frozenset(ids))
        self._excluded = None
        return case

    @contextmanager
    def generation(self, case, *, source_overlap=False):
        self.validate_case(case)
        require(not source_overlap or case._verified_self or case._observed_self is not None,
                '来源重叠保护要求本人上下文匹配原始消息')
        token = _active.set(case)
        try:
            yield
        finally:
            _active.reset(token)

    def eligible(self, case, row):
        validate_online(self.sources, case)
        prepared = self._rows.get(str(row.get('id', '')))
        require(prepared is not None and row == prepared, '线上召回示例不属于已核验 PreparedPool')
        return self._eligible(case, row)

    def _eligible(self, case, row):
        span = row['source_span']
        cutoff, chats, visible, context_ids = self._eligibility
        return (str(row['id']) not in self._bot_rows
                and str(row['id']) not in self._account_rows
                and span['end_timestamp'] < cutoff
                and span['chat_id'] not in chats
                and (visible is None or not visible.intersection(
                    self._reply_texts[str(row['id'])]))
                and not context_ids.intersection((*row['context_message_ids'], *row['reply_message_ids'])))

    def excluded_ids(self, case, explicit=()):
        validate_online(self.sources, case)
        self.validate_case(case)
        if self._excluded is None:
            cutoff, chats, visible, context_ids = self._eligibility
            self._excluded = frozenset(identity for identity, end, chat, replies, messages
                in self._exclusion_rows if end >= cutoff or chat in chats
                or (visible is not None and not visible.isdisjoint(replies))
                or (context_ids and not context_ids.isdisjoint(messages)))
        excluded = set(self._excluded) | self._bot_rows | self._account_rows
        excluded.update(explicit or ())
        return excluded
