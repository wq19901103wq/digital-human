"""Resolve group quote labels from exact prior message IDs, never display names.

This is an opening-time index over trusted HistorySources. It only supplies
address records; WikiLookup remains the owner of per-case source admission.
"""
from src.share.knowledge_view import TABLES


def collect(chat, rows, self_account, source_sha256, wanted, source_records):
    data = dict(schema='wiki_structured_v1', coverage=dict(sha256=source_sha256),
        subject=dict(self_account=self_account, account=self_account, entity_id='self'),
        entities=[], evidence={}, **{table: [] for table in TABLES})
    platform_ids, entities = {}, {}

    def add_person(message):
        # Per-message identity keeps later labels out of earlier observations.
        ref = message.message_id
        source_records[ref] = chat, message
        data['evidence'][ref] = dict(kind='raw_message', sha256=source_sha256,
            message_id=ref, chat_id=chat, timestamp=message.timestamp,
            sender_id=message.event['sender_id'], is_self=message.is_self)
        entities[ref] = dict(id=ref, account=message.event['sender_id'], kind='person',
            identity_status='exact_account', label=message.sender, evidence_refs=[ref])
        return ref

    def authored(message):
        event = message.event or {}
        account = event.get('sender_id')
        return (isinstance(account, str) and bool(account) and event.get('kind') != 'system'
                and message.is_self == (account == self_account))

    for message in rows:
        if message.message_id in wanted:
            source_records[message.message_id] = chat, message
        event = message.event or {}
        quote = event.get('quote') or {}
        if event.get('kind') == 'quote' and isinstance(quote, dict) and authored(message):
            target = platform_ids.get('platform:' + str(quote.get('replyToMessageId', '')))
            term, content = quote.get('quotedSender'), quote.get('quotedContent')
            if (target is not None and authored(target) and target.timestamp <= message.timestamp
                    and isinstance(term, str) and term.strip() and len(term.strip()) <= 40
                    and isinstance(content, str) and content.strip()
                    and content.strip() in {target.text.strip(),
                        str((target.event or {}).get('original_content', '')).strip()}):
                speaker, owner = add_person(message), add_person(target)
                data['addresses'].append(dict(id='quote:' + message.message_id,
                    speaker_id=speaker, target_id=owner, term=term.strip(), usage='quoted_name',
                    mode='observed', polarity='affirmed', time_scope='当时的引用称呼',
                    chat_ids=[chat], evidence_refs=[speaker, owner]))
        platform_id = event.get('id')
        if isinstance(platform_id, str) and platform_id.startswith('platform:'):
            # A repeated ID is ambiguous from this point forward. A later
            # duplicate cannot invalidate an earlier, unambiguous observation.
            platform_ids[platform_id] = None if platform_id in platform_ids else message
    data['entities'] = list(entities.values())
    return data
