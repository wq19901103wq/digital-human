"""Curated self facts backed directly by raw messages, separate from Wiki delivery.

Curators own the meaning of each fact. This module resolves its source metadata;
WikiLookup owns historical admission, including all evidence of a compound fact.
"""
import json
import shutil
import tempfile
from pathlib import Path

from src.infrastructure.config import ConfigError

SCHEMA = 'raw_self_profile_v1'


def read(path, sources, self_account):
    data = json.loads(Path(path).read_text())
    if (data.get('schema') != SCHEMA or data.get('self_account') != self_account
            or data.get('source_sha256') != sources.hashes['messages.jsonl']
            or not isinstance(data.get('facts'), list) or not data['facts']):
        raise ConfigError('本人资料格式、账号或原始消息来源不匹配')
    for fact in data['facts']:
        if (not isinstance(fact, dict)
                or set(fact) != {'field', 'value', 'temporal_kind', 'time_scope', 'message_ids'}
                or any(not isinstance(fact[key], str) or not fact[key].strip()
                       for key in ('field', 'value', 'time_scope'))
                or fact['temporal_kind'] not in {'stable', 'historical'}
                or not isinstance(fact['message_ids'], list) or not fact['message_ids']
                or any(not isinstance(mid, str) or not mid for mid in fact['message_ids'])):
            raise ConfigError('本人资料须明确事实、时间性质及原始消息 ID')
    return data


def message_ids(data):
    return {mid for fact in data['facts'] for mid in fact['message_ids']}


def knowledge(data, source_records):
    """Resolve once at opening; never trust supplied timestamps or sender flags."""
    account = data['self_account']
    evidence = {}
    for mid in sorted(message_ids(data)):
        row = source_records.get(mid)
        if (row is None or row[0].split(':', 2)[1] != account
                or not row[1].is_self or (row[1].event or {}).get('sender_id') != account):
            raise ConfigError('本人资料证据必须是同一账号的本人原始消息: ' + mid)
        chat, message = row
        evidence[mid] = dict(kind='raw_message', message_id=mid, chat_id=chat,
            timestamp=message.timestamp, sha256=data['source_sha256'], sender_id=account, is_self=True)
    person = 'person:' + account
    return dict(schema='wiki_structured_v1', coverage=dict(sha256=data['source_sha256']),
        subject=dict(self_account=account, account=account, entity_id=person),
        entities=[dict(id=person, kind='person', account=account, label=account,
            identity_status='exact_account', evidence_refs=sorted(evidence))], evidence=evidence,
        attributes=[dict(id='self-fact-' + str(index), subject_id=person,
            field=fact['field'], value=fact['value'], temporal_kind=fact['temporal_kind'],
            time_scope=fact['time_scope'], mode='self_report', polarity='affirmed',
            evidence_refs=fact['message_ids']) for index, fact in enumerate(data['facts'])],
        events=[], addresses=[], relations=[])


def freeze(share_ref, data_ref, facts_path):
    """Carry the existing Wiki unchanged and freeze a distinct raw-source profile."""
    from src.data.history.sources import load
    from src.iteration import versions
    from src.share import versions as shares
    base = shares.load(share_ref)
    content = base['dir'] / 'content'
    library = json.loads((content / 'library.json').read_text())
    sources = load(versions.data_version_dir(data_ref))
    data = dict(schema=SCHEMA, self_account=library['self_account'],
                source_sha256=library['source_sha256'], facts=json.loads(Path(facts_path).read_text()))
    with tempfile.TemporaryDirectory(prefix='self-profile-') as temporary:
        target = Path(temporary) / 'content'
        shutil.copytree(content, target)
        target.chmod(target.stat().st_mode | 0o200)
        path = target / 'self_profile.json'
        path.unlink(missing_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True) + '\n')
        data = read(path, sources, library['self_account'])
        wanted = message_ids(data)
        knowledge(data, {message.message_id: (chat, message)
                        for chat, rows in sources.chats.items() for message in rows
                        if message.message_id in wanted})
        ref = shares.create(target)
    return dict(share_ref=ref, base_share_ref=share_ref, facts=len(data['facts']), pointers_changed=False)
