"""Scoped, pre-input history shared by generator strategies."""
from __future__ import annotations

import math
import re
import sqlite3
from pathlib import Path
from types import SimpleNamespace

from src import tracing
from src.data.online import OnlineCase
from src.infrastructure import cache
from src.share.memory.memory_search import SearchMemory


def _connect_ro(path):
    return sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)


def _recaptured_sends(messages, annotated, captures):
    """Use adjacent bubbles as evidence, never as additional exclusion targets."""
    def key(i):
        m = messages[i]
        return captures[m.message_id][0], m.is_self, m.sender, m.text, (m.event or {}).get('sender_id')

    confirmed, repeated = {}, set()
    for i, (m, row) in enumerate(zip(messages, annotated)):
        if not m.is_self:
            continue
        if row.get('reply_source') == 'confirmed_bot':
            confirmed[key(i)] = i
            continue
        j = confirmed.get(key(i))
        observed = captures[m.message_id][1]
        if j is None or not observed or not 0 < m.timestamp - messages[j].timestamp <= 600:
            continue
        for step in (-1, 1):
            if j + step < 0 or i + step >= len(messages):
                continue
            adjacent = messages[i + step]
            if (captures[adjacent.message_id] == captures[m.message_id]
                    and adjacent.text != m.text and key(i + step) == key(j + step)):
                repeated.add(m.message_id)
                break
    if repeated:
        tracing.note('history_recapture', dict(count=len(repeated)))
    return repeated


class _ScopedMemory(SearchMemory):
    """SearchMemory adapter over the already filtered messages for one case."""

    def __init__(self, backend, chat, account, messages, cutoff, check):
        self.backend = backend
        self.sources = SimpleNamespace(chats={chat: messages}, check=check)
        self.content = cache.digest(messages)
        self.case = None
        self.background = {'identities': [], 'facts': []}
        self.blocked_ids = set()
        self.cutoff = cutoff
        self.chat = chat
        self.excluded = set()
        self.account = account

    def identity(self):
        return {'scope': 'strategy_history_v1', 'chat': self.chat, 'cutoff': self.cutoff,
                'content': self.content,
                'backend': self.backend.identity() if self.backend else None}


class StrategyHistory:
    def __init__(self, sources, account, *, database=None, aliases=None, sent_index=None,
                 backend=None, dedup_observations=False):
        self.dedup_observations = dedup_observations
        self.sources = sources
        self.account = str(account)
        self.database = database
        self.aliases = {str(k): tuple(map(str, v)) for k, v in (aliases or {}).items()}
        self.sent_index = sent_index
        self.backend = backend

    def for_case(self, case):
        self.sources.check()
        self.sources.validate(case)
        return _StrategyHistoryCase(self, case)


class _StrategyHistoryCase:
    def __init__(self, owner, case):
        self.owner, self.case = owner, case
        context = case.get('context') or []
        if not context or not isinstance(context[0].get('timestamp'), (int, float)):
            raise ValueError('history requires a timestamped context')
        self.cutoff = min(float(case['input_cutoff']['timestamp']),
                          float(context[0]['timestamp']) - 300.0)
        online = isinstance(case, OnlineCase)
        self.chat_id = case._canonical_chat if online else case['source_span']['chat_id']
        self.excluded = set(case.get('history_excluded_chat_ids', ()))
        self.blocked = set(case.get('context_message_ids', ())) | set(case.get('reply_message_ids', ()))
        # An archive fingerprint cannot identify a local SQLite row. Even
        # recorded input times may come from another clock. Don't return
        # visible bubbles as independent evidence in either provider.
        visible = {(m['is_self'], m['text'].strip()) for m in context}
        self.captures = {}
        if online and owner.database is not None:
            self.messages = self._online()
        else:
            self.messages = self._archive()
        self.messages = [m for m in self.messages if (m.is_self, m.text.strip()) not in visible]
        if owner.sent_index is not None:
            rows = [dict(is_self=m.is_self, text=m.text, timestamp=m.timestamp) for m in self.messages]
            owner.sent_index.annotate(case['source_chat_id'], rows)
            repeated = _recaptured_sends(self.messages, rows, self.captures) if self.captures else ()
            self.messages = [m for m, row in zip(self.messages, rows)
                             if row.get('reply_source') != 'confirmed_bot' and m.message_id not in repeated]
        self._memory = None

    def _archive(self):
        chat = self.chat_id
        if chat in self.excluded or not self._same_account(chat):
            return []
        rows = self.owner.sources.chats.get(chat, ())
        return [m for m in rows if m.timestamp < self.cutoff and m.message_id not in self.blocked]

    def _same_account(self, chat):
        bits = str(chat).split(':')
        return len(bits) >= 3 and bits[1] == self.owner.account

    def _online(self):
        source = str(self.case['source_chat_id'])
        keys = list(dict.fromkeys((source, *self.owner.aliases.get(source, ()))))
        # Keep online retrieval anchored to this account's declared chat identity.
        if self.chat_id in self.excluded or not self._same_account(self.chat_id):
            return []
        marks = ','.join('?' for _ in keys)
        db = _connect_ro(self.owner.database)
        try:
            rows = db.execute(
                f"select m.id,m.wxid,m.sender_display_name,m.content,m.create_time,m.is_self,m.observed_at,c.id "
                f"from messages m join chatrooms c on m.chatroom_id=c.id "
                f"where c.chatroom_id in ({marks}) and coalesce(m.is_revoked,0)=0 "
                f"and m.message_type='text' and m.create_time>=1600000000 "
                f"and max(m.create_time,coalesce(m.observed_at,m.create_time),coalesce(m.created_at,m.create_time))<? "
                f"order by m.create_time,m.id", (*keys, self.cutoff)).fetchall()
        finally:
            db.close()
        from src.data.history.sources import Message
        if self.owner.dedup_observations and self.owner.sent_index:
            self.captures = {'m' + str(r[0]): (r[7], r[6]) for r in rows}
        return [Message(sender or '对方', content or '', bool(is_self), create_time,
                        'm' + str(mid), self.case.get('chat_type'), self.case.get('chat_name'),
                        source, None if is_self else {'sender_id': wxid})
                for mid, wxid, sender, content, create_time, is_self, _, _ in rows
                if isinstance(create_time, (int, float)) and math.isfinite(create_time)
                and 'm' + str(mid) not in self.blocked]

    def _mem(self):
        if self._memory is None:
            backend = self.owner.backend
            if backend is None:
                from src.share.memory.memory_dense import configured
                backend = configured()
            self._memory = _ScopedMemory(backend, self.chat_id, self.owner.account,
                                         self.messages, self.cutoff, self.owner.sources.check)
        return self._memory

    def lookup(self, tool, query):
        self.owner.sources.check()
        if tool not in ('self', 'history'):
            raise ValueError('unexpected local history tool ' + str(tool))
        if not self.messages:
            return []
        q = str(query or '')
        if tool == 'self':
            words = q.casefold().split()
            selected = [m for m in self.messages if m.is_self and m.text.strip()
                        and (not words or any(w in m.text.casefold() for w in words))][-20:]
            return [dict(role='self', time=m.timestamp, text=m.text[:220]) for m in reversed(selected)]
        if not re.search(r'\w', q):
            return []
        result = self._mem().search(q, top_k=5)['history']
        tracing.note('history_routes', dict(query=q, hits=[
            {key: window.get(key) for key in ('score', 'dense_score', 'keyword_score', 'routes')}
            for window in result if any(m['timestamp'] < self.cutoff for m in window['messages'])]))
        return [[dict(speaker=m['sender'], role=m['role'], time=m['timestamp'], text=m['text'])
                 for m in window['messages'] if m['timestamp'] < self.cutoff]
                for window in result if any(m['timestamp'] < self.cutoff for m in window['messages'])]

    def sender_history(self):
        case = self.case
        last = case['context'][-1]
        result = dict(records=[], sources=[])
        if last['is_self'] or not self.messages:
            return result
        if isinstance(case, OnlineCase):
            if case.get('input_kind') == 'observed':
                ids = {(m.event or {}).get('sender_id') for m in self.messages
                       if not m.is_self and (case['chat_type'] == 'private' or m.sender == last['sender'])}
                sender = next(iter(ids)) if len(ids) == 1 else None
            else:
                sender = case._owner._latest_sender
        else:
            index = case['source_span']['reply_start'] - 1
            row = self.owner.sources.chats[self.chat_id][index]
            sender = (row.event or {}).get('sender_id') if not row.is_self else None
        if not isinstance(sender, str) or not sender.strip() or sender == 'unknown':
            return result
        for m in reversed(self.messages):
            if m.is_self or (m.event or {}).get('sender_id') != sender or len(m.text) > 400:
                continue
            result['records'].append(dict(name_in_chat=last['sender'], name_at_time=m.sender,
                                          timestamp=m.timestamp, text=m.text))
            result['sources'].append(dict(chat_id=self.chat_id, sender_id=sender, message_id=m.message_id))
            if len(result['records']) == 3:
                break
        result['records'].reverse()
        result['sources'].reverse()
        return result

    def private_context(self):
        other = next((m.get('text', '') for m in reversed(self.case['context'])
                      if not m.get('is_self') and m.get('text')), '')
        query = re.sub(r'\s+', ' ', other).strip()[:40] or '我们'
        windows = self.lookup('history', query) if re.search(r'\w', query) else []
        recent = [dict(role='self', time=m.timestamp, text=m.text[:160])
                  for m in self.messages if m.is_self and m.text.strip()][-12:]
        return dict(related_windows=windows, self_recent_messages=recent, cutoff=self.cutoff)
