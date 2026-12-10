"""Online history keeps source identity, complete human bursts and frozen roles."""
import json

import pytest

from leakage_support import historical
from tests.generator.test_online_draft import env
from tests.share.test_wiki_runtime_library import library_case, admit_fixture
from src.data import online_history
from src.data.history import sources
from src.generator.context import identity
from src.generator.draft import DraftRuntime
from src.generator.history import HistoryError
from src.infrastructure.config import sha256_file
from src.infrastructure.storage import write_json
from src.share import versions as shares


@pytest.fixture
def extension(env, tmp_path):
    messages = []
    for session, burst in enumerate([['复读接梗'], ['复读接梗', '机器人续句'],
                                     ['受污染的前文'], ['你的收益真高', '跟我装']]):
        for offset, (self_, content) in enumerate([(False, '群友的话'), *[(True, s) for s in burst]]):
            messages.append(dict(chat_id='group:live', source_chat_id='source-live', chat_type='group',
                chat_name='同名群', sender='本人' if self_ else '群友', is_self=self_, text=content,
                timestamp=180000 + session * 1000 + (9000 if session == 3 else 0) + offset,
                time_basis='recorded',
                event=dict(schema=1, id=f'{session}:{offset}', kind='text',
                           reply_eligible=True, context_boundary=False)))
    export, ledger = tmp_path / 'export.jsonl', tmp_path / 'sends.json'
    export.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in messages))
    sends = [dict(source_chat_id='source-live', timestamp=181001, text='复读接梗'),
             dict(source_chat_id='different-source', timestamp=180001, text='复读接梗')]
    write_json(ledger, sends)
    return export, ledger, env.source.directory.parent / 'd-online', sends


def test_extension_preserves_parent_and_excludes_only_confirmed_bot_bursts(env, extension):
    export, ledger, child, _ = extension
    parent = sources.load(env.source.directory)
    binding = online_history.build(parent.directory, export, ledger, child)
    assert binding['counts'] == dict(imported_messages=10, candidate_examples=4,
        matched_bot_messages=1, excluded_bot_examples=2, added_examples=2)
    for name in ('messages.jsonl', 'fewshot_pool.jsonl'):
        assert (child / name).read_bytes().startswith((parent.directory / name).read_bytes())
    for name in ('purposes.json', *online_history._roles(parent)):
        assert (child / name).read_bytes() == (parent.directory / name).read_bytes()
    effective = online_history.load(child, parent)
    appended = [json.loads(line) for line in (child / 'fewshot_pool.jsonl').read_text().splitlines()
                if json.loads(line)['source_chat_id'] == 'source-live']
    assert [row['reply'] for row in appended] == [['复读接梗'], ['你的收益真高', '跟我装']]
    for row in appended:
        effective.validate(row, example=True)
    original_check = effective._online_original_check
    assert online_history.load(child, parent)._online_original_check == original_check


def test_runtime_uses_child_for_observed_source_without_forging_message_ids(env, extension):
    export, ledger, child, sends = extension
    online_history.build(env.source.directory, export, ledger, child)
    runtime = DraftRuntime('draft-test', data_ref=child.name, sent_replies=sends)
    try:
        assert runtime.binding['data'] == child.name
        assert runtime.binding['parent_data'] == env.source.directory.name
        assert runtime.inputs.sources is runtime.generator._history_sources
        assert runtime.inputs.pool.history_sources is runtime.inputs.sources
        result = runtime.draft(dict(request_id='same-source', input=dict(kind='observed',
            chat_type='group', chat_name='同名群', source_chat_id='source-live',
            context=[dict(text='群友的话', sender='群友', is_self=False,
                          timestamp=195000, time_basis='first_observed')])))
        case = runtime.inputs._issued
        assert case._canonical_chat == 'group:live'
        assert case['context_message_ids'] == [] and not case._context_ids
        assert result['replies'] == ['offline draft'] and result['sent'] is False
        prompt = json.dumps(env.client.calls, ensure_ascii=False)
        assert '复读接梗' in prompt or '跟我装' in prompt
        assert '机器人续句' not in prompt
        case = runtime.inputs.create(dict(kind='observed', chat_type='group', chat_name='同名群',
            source_chat_id='another-same-name-source', context=[dict(text='群友的话', sender='群友',
            is_self=False, timestamp=195000, time_basis='first_observed')]))
        assert case._canonical_chat is None
    finally:
        runtime.close()


def test_parent_source_cannot_be_reimported_under_another_name(env, extension):
    export, ledger, child, _ = extension
    rows = [json.loads(line) for line in export.read_text().splitlines()]
    for row in rows:
        row['source_chat_id'] = 'source-0'
    export.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    with pytest.raises(HistoryError, match='父版本完全没有'):
        online_history.build(env.source.directory, export, ledger, child)


def test_changed_ledger_even_with_updated_hash_cannot_restore_bot_reply(env, extension):
    export, ledger, child, _ = extension
    online_history.build(env.source.directory, export, ledger, child)
    write_json(child / 'sent_replies.json', [])
    manifest = json.loads((child / 'manifest.json').read_text())
    manifest['online_history']['files']['sent_replies.json'] = sha256_file(child / 'sent_replies.json')
    write_json(child / 'manifest.json', manifest)
    with pytest.raises(HistoryError, match='派生材料'):
        online_history.load(child, sources.load(env.source.directory))


def test_runtime_stamps_notice_evidence_changes(env, extension):
    export, ledger, child, _ = extension
    online_history.build(env.source.directory, export, ledger, child)
    effective = online_history.load(child, sources.load(env.source.directory))
    (child / 'sent_replies.json').write_text('[]')
    with pytest.raises(HistoryError, match='证据发生变化'):
        effective.check()


@pytest.fixture
def wiki_history(env, extension, library_case, monkeypatch):
    historical(env.source.directory, self_account='self', chat_type='group')
    parent = sources.load(env.source.directory)
    export, ledger, child, sends = extension
    rows = [json.loads(line) for line in export.read_text().splitlines()]
    for row in rows:
        row['chat_id'] = 'group:self:live'
        row['event']['sender_id'] = 'self' if row['is_self'] else 'person'
    export.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    online_history.build(parent.directory, export, ledger, child)
    f = library_case
    source_hash = parent.hashes['messages.jsonl']
    chat, messages = next(iter(parent.chats.items()))
    message = messages[0]
    f.payload['source_sha256'] = f.data['coverage']['sha256'] = source_hash
    f.data['subject']['account'] = f.data['entities'][0]['account'] = 'person'
    f.data['entities'][0]['label'] = '朋友'
    f.data['evidence']['e'].update(message_id=message.message_id, chat_id=chat,
        timestamp=message.timestamp, sha256=source_hash, sender_id='person')
    f.data['attributes'][0].update(first_observed_at=message.timestamp,
                                 last_observed_at=message.timestamp)
    write_json(f.path, f.payload)
    write_json(f.path.parent / 'self_profile.json', dict(schema='raw_self_profile_v1',
        self_account='self', source_sha256=source_hash, facts=[dict(field='education',
        value='本科', temporal_kind='stable', time_scope='当时',
        message_ids=[next(m.message_id for m in messages if m.is_self)])]))
    write_json(env.gdir / 'config.json', {**env.config, 'context_identity': identity.POLICY,
        'self_name': '本人', 'background': dict(policy='named_self_wiki_tools_v10',
        self_account='self'), **shares.binding(shares.create(f.path.parent))})
    monkeypatch.setattr('src.share.library.require_library', admit_fixture)
    runtime = DraftRuntime('draft-test', data_ref=child.name, sent_replies=sends)
    try:
        yield runtime, f, parent
    finally:
        runtime.close()


def test_child_runtime_keeps_frozen_wiki_and_profile_on_verified_parent(wiki_history):
    runtime, _, parent = wiki_history
    library = runtime.generator._background.library
    effective = runtime.inputs.sources
    assert library.sources is effective is runtime.generator._history_sources
    assert library.evidence_sources is effective._online_parent
    assert library.evidence_sources.hashes == parent.hashes
    assert all(page.sources is library.evidence_sources for page in library.pages)
    assert library.curated_profile.sources is library.evidence_sources
    case = runtime.inputs.create(dict(kind='observed', chat_type='group', chat_name='同名群',
        source_chat_id='source-live', context=[dict(text='群友的话', sender='群友',
        is_self=False, timestamp=195000, time_basis='first_observed')]))
    with runtime.inputs.generation(case):
        assert library.search(case, '工程师')['results']
        assert library.self_profile(case, curated=True)['records'][0]['value'] == '本科'
        assert library.case_binding(case)['source_sha256'] == effective.hashes['messages.jsonl']
    with pytest.raises(HistoryError):
        library.search(case, '工程师')


@pytest.mark.parametrize('reason', ['same_second', 'context', 'child_evidence'])
def test_parent_wiki_cannot_admit_current_or_child_only_evidence(wiki_history, reason):
    runtime, f, parent = wiki_history
    library = runtime.generator._background.library
    messages = next(iter(parent.chats.values()))
    if reason == 'child_evidence':
        child_message = runtime.inputs.sources.chats['group:self:live'][0]
        f.data['evidence']['e'].update(message_id=child_message.message_id,
            chat_id='group:self:live', timestamp=child_message.timestamp)
        write_json(f.path, f.payload)
        from src.share.memory.wiki_library import WikiLibrary
        library = WikiLibrary(admit_fixture(f.path), runtime.inputs.sources, 'self')
        context = [dict(text='后来发言', sender='群友', is_self=False, timestamp=195000)]
        source = 'source-live'
    else:
        selected = messages[:1 if reason == 'same_second' else 2]
        context = [dict(text=m.text, sender=m.sender, is_self=m.is_self,
                        timestamp=m.timestamp) for m in selected]
        source = 'source-0'
    case = runtime.inputs.create(dict(kind='messages', chat_type='group', chat_name='例子',
                                     source_chat_id=source, context=context))
    with runtime.inputs.generation(case):
        assert library.search(case, '工程师')['results'] == []


def test_material_source_requires_exact_effective_or_verified_parent(env, extension):
    export, ledger, child, _ = extension
    parent = sources.load(env.source.directory)
    online_history.build(parent.directory, export, ledger, child)
    effective = online_history.load(child, parent)
    assert online_history.material_sources(effective, parent.hashes['messages.jsonl']) is parent
    assert online_history.material_sources(effective, effective.hashes['messages.jsonl']) is effective
    for actual, claimed in [(effective, 'unrelated'), (parent, effective.hashes['messages.jsonl'])]:
        with pytest.raises(HistoryError, match='材料原始来源不匹配'):
            online_history.material_sources(actual, claimed)
