"""Read-only eligibility metadata projected from an already approved history pool."""
from typing import NamedTuple


MODE = 'prepared_history_memory_filter_v1'


class PreparedEligibility(NamedTuple):
    rows: tuple
    identities: frozenset

    @classmethod
    def from_rows(cls, rows):
        # These fields are resident row headers even for a disk-backed pool.
        # Approval/source validation belongs to PreparedPool, not this projection.
        metadata = []
        identities = set()
        for row in rows:
            span = row['source_span']
            identity = str(row['id'])
            identities.add(identity)
            metadata.append((identity, span['chat_id'], span['end_timestamp'],
                             span['end'], span.get('order_verified') is True,
                             tuple(row['context_message_ids']) + tuple(row['reply_message_ids'])))
        return cls(tuple(metadata), frozenset(identities))

    def excluded_ids(self, case, excluded=None):
        from src.generator.history import validate_case

        cutoff = validate_case(case)
        timestamp = cutoff['timestamp']
        ordered = cutoff.get('order_verified') is True
        end_index = cutoff['index'] + 1 if ordered else 0
        chat_id = case['source_span']['chat_id']
        excluded_chats = frozenset(case.get('history_excluded_chat_ids', ()))
        target_ids = frozenset(case['reply_message_ids'])
        # Any eligible occurrence permits a duplicate ID, matching the SQL union.
        allowed = {identity for identity, chat, end, index, verified, messages in self.rows
                   if (end < timestamp or (ordered and end == timestamp and verified
                                          and chat == chat_id and index <= end_index))
                   and chat not in excluded_chats and target_ids.isdisjoint(messages)}
        result = set(self.identities)
        result.difference_update(allowed)
        result.update(excluded or ())
        return result
