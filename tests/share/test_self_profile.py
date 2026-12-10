"""Curated self facts resolve raw sources once and reuse Wiki admission."""
import json

import pytest

from src.data.history.sources import Message
from src.infrastructure.config import ConfigError
from src.share import self_profile
from src.share.memory.wiki_library import WikiLibrary
from tests.share.test_wiki_runtime_library import library_case, admit_fixture, add_self_address


def write_profile(f, facts=None):
    path = f.path.with_name('self_profile.json')
    path.write_text(json.dumps(dict(schema=self_profile.SCHEMA, self_account='self',
        source_sha256='source', facts=facts or [dict(field='education', value='本科',
            temporal_kind='stable', time_scope='已完成的学历', message_ids=['own'])])))
    return path


def open_profile(f, path):
    f.path.write_text(json.dumps(f.payload))
    return WikiLibrary(admit_fixture(f.path), f.sources, 'self', self_profile_path=path)


@pytest.mark.parametrize('reason', ['peer', 'other_self_account', 'missing'])
def test_profile_requires_raw_self_sender_at_opening(library_case, reason):
    f = library_case
    add_self_address(f)
    rows = f.sources.chats[f.case['source_span']['chat_id']]
    if reason == 'missing':
        rows.pop(0)
    else:
        rows[0] = rows[0]._replace(is_self=reason == 'other_self_account',
            event={'sender_id': 'someone-else'})
    with pytest.raises(ConfigError, match='本人原始消息'):
        open_profile(f, write_profile(f))


@pytest.mark.parametrize('reason', ['allowed', 'future', 'same_second', 'answer', 'heldout'])
def test_compound_profile_uses_all_evidence_and_recovers_prior_identity(library_case, reason):
    f = library_case
    add_self_address(f)
    chat = 'group:self:another'
    timestamp = {'future': 120, 'same_second': 100}.get(reason, 90)
    f.sources.chats[chat] = [Message('小王', '另一条本人资料', True, timestamp, 'support',
        'group', 'another', 'another', {'sender_id': 'self'})]
    facts = [dict(field='education', value='本科', temporal_kind='stable',
                  time_scope='已完成的学历', message_ids=['own']),
             dict(field='occupation', value='曾从事设计工作', temporal_kind='historical',
                  time_scope='过去的工作经历', message_ids=['own', 'support'])]
    if reason == 'answer':
        f.case['reply_message_ids'].append('support')
    elif reason == 'heldout':
        f.case['history_excluded_chat_ids'].append(chat)
    obj = open_profile(f, write_profile(f, facts))
    result = obj.self_profile(f.case, curated=True)
    values = {fact['value'] for fact in result['records']}
    assert values == ({'本科', '曾从事设计工作'} if reason == 'allowed' else {'本科'})
    education = next(fact for fact in result['records'] if fact['field'] == 'education')
    assert education['first_observed_at'] == education['last_observed_at'] == 70
    assert education['temporal_kind'] == 'stable'
    # Curated facts never become search pages or bring in unrelated Wiki facts.
    assert obj.search(f.case, '本科', recover_prior_people=True)['results'] == []
    assert obj.search(f.case, '工程师', recover_prior_people=True)['results']


def test_freeze_carries_existing_library_without_new_delivery(library_case, monkeypatch, tmp_path):
    from src.data.history import sources
    from src.iteration import versions
    from src.share import versions as shares
    f = library_case
    add_self_address(f)
    facts = json.loads(write_profile(f).read_text())['facts']
    facts_path = tmp_path / 'facts.json'
    facts_path.write_text(json.dumps(facts))
    original = f.path.read_bytes()
    monkeypatch.setattr(shares, 'load', lambda _: dict(dir=f.path.parent.parent))
    monkeypatch.setattr(versions, 'data_version_dir', lambda _: tmp_path)
    monkeypatch.setattr(sources, 'load', lambda _: f.sources)

    def create(content):
        assert (content / 'library.json').read_bytes() == original
        data = json.loads((content / 'self_profile.json').read_text())
        assert data['facts'] == facts and data['schema'] == self_profile.SCHEMA
        return 's-new'

    monkeypatch.setattr(shares, 'create', create)
    # Real Share content is frozen read-only, including any earlier profile.
    profile_path = f.path.with_name('self_profile.json')
    f.path.chmod(0o444)
    profile_path.chmod(0o444)
    f.path.parent.chmod(0o555)
    try:
        assert self_profile.freeze('s-old', 'd-source', facts_path) == dict(
            share_ref='s-new', base_share_ref='s-old', facts=1, pointers_changed=False)
        assert f.path.parent.stat().st_mode & 0o222 == 0
        assert f.path.read_bytes() == original
    finally:
        f.path.parent.chmod(0o755)
        f.path.chmod(0o644)
        profile_path.chmod(0o644)
