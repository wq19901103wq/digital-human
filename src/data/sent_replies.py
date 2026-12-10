"""Match confirmed sends to individual source messages, never all equal texts."""
from bisect import bisect_left, insort
from datetime import datetime, timezone
import math

from src.data.history.sources import require
from src.generator.history import HistoryError


def text(value):
    require(isinstance(value, str) and bool(value.strip()), '线上文本字段必须是非空字符串')
    return value


def timestamp(value):
    require(type(value) in (int, float) and math.isfinite(value) and value > 0,
            '线上时间必须是有限正数秒，不能使用布尔值')
    try:
        datetime.fromtimestamp(value, timezone.utc)
    except (ValueError, OverflowError, OSError) as exc:
        raise HistoryError('线上时间超出可表示范围') from exc
    return value


POLICY = 'confirmed-sends-v1'
BOT_SOURCE = 'confirmed_bot'


class SentReplyIndex:
    def __init__(self, evidence):
        require(isinstance(evidence, list), '发送记录必须是列表')
        sends = []
        for item in evidence:
            require(isinstance(item, dict) and set(item) == {'source_chat_id', 'timestamp', 'text'},
                    '发送记录字段不符')
            sends.append((text(item['source_chat_id']), timestamp(item['timestamp']), text(item['text'])))
        self.sends = sorted(sends, key=lambda item: item[1])
        self.by_text = {}
        for source, sent_at, content in self.sends:
            self.by_text.setdefault((source, content), []).append(sent_at)

    def extend(self, index):
        self.sends.extend(index.sends)
        for source, sent_at, content in index.sends:
            insort(self.by_text.setdefault((source, content), []), sent_at)

    def match_history(self, chats, source_chats, already_matched=()):
        matched = set()
        for source, sent_at, content in self.sends:
            canonicals = source_chats.get(source, ())
            require(len(canonicals) <= 1, '发送记录的原始聊天 ID 映射不唯一')
            rows = chats.get(next(iter(canonicals), None), ())
            position = bisect_left(rows, sent_at - 1, key=lambda row: row.timestamp)
            while position < len(rows) and rows[position].timestamp <= sent_at + 600:
                row = rows[position]
                if (row.is_self and row.text == content and row.message_id not in matched
                        and row.message_id not in already_matched):
                    matched.add(row.message_id)
                    break
                position += 1
        return frozenset(matched)

    def annotate(self, source, messages):
        used = set()
        for message in messages:
            if message['is_self'] is not True:
                continue
            key = (source, message['text'])
            times = self.by_text.get(key, ())
            position = bisect_left(times, message['timestamp'] - 600)
            while position < len(times) and times[position] <= message['timestamp'] + 1:
                identity = (key, position)
                if identity not in used:
                    used.add(identity)
                    message['reply_source'] = BOT_SOURCE
                    break
                position += 1


def match_messages(chats, source_chats, evidence):
    return SentReplyIndex(evidence).match_history(chats, source_chats)


def excluded_examples(rows, matched):
    bots = set(matched)
    for row in rows:
        if not matched.isdisjoint(row['reply_message_ids']):
            bots.update(row['reply_message_ids'])
    return frozenset(str(row['id']) for row in rows
        if not bots.isdisjoint((*row['context_message_ids'], *row['reply_message_ids'])))
