"""Whole-library queries only rank historically admitted entities and facts."""
from copy import deepcopy
from hashlib import sha256
import json
from types import SimpleNamespace

import pytest

from src.data.history.sources import Message
from src.infrastructure.config import ConfigError
from src.share.memory.wiki_library import SCHEMA, LibraryAdmission, WikiLibrary
from src.share import library as freeze_library


@pytest.fixture
def library_case(tmp_path):
    chat = 'group:self:room'
    sources = SimpleNamespace(hashes={'messages.jsonl': 'source'}, check=lambda: None,
        chats={chat: [Message('小李', '历史来源', False, 80, 'past', 'group', 'room', 'room',
                             {'sender_id': 'peer'})]})
    case = dict(case_id='c', source_span=dict(chat_id=chat, start=0, reply_start=1),
        input_cutoff=dict(timestamp=100), reply_message_ids=['answer'],
        history_excluded_chat_ids=['group:self:heldout'], human_reply=['SECRET_ANSWER'])
    data = dict(schema='wiki_structured_v1', coverage=dict(sha256='source'),
        subject=dict(self_account='self', account='peer', entity_id='peer'),
        entities=[dict(id='peer', account='peer', kind='person', label='小李',
            identity_status='exact_account', evidence_refs=['e'])],
        evidence=dict(e=dict(kind='raw_message', message_id='past', chat_id=chat,
            timestamp=80, sha256='source', sender_id='peer', is_self=False)),
        attributes=[dict(id='job', subject_id='peer', field='job', value='工程师',
            mode='self_report', polarity='negated', time_scope='当时',
            first_observed_at=80, last_observed_at=80, evidence_refs=['e'])],
        events=[], relations=[], addresses=[])
    payload = dict(schema=SCHEMA, self_account='self', source_sha256='source',
                   pages=[dict(id='page', knowledge=data)])
    path = tmp_path / 'content/library.json'
    path.parent.mkdir()
    path.write_text(json.dumps(payload))
    return SimpleNamespace(path=path, sources=sources, case=case, data=data, payload=payload)


def open_library(fixture):
    fixture.path.write_text(json.dumps(fixture.payload))
    return WikiLibrary(admit_fixture(fixture.path), fixture.sources, 'self')


def admit_fixture(path):
    """Unit-level queries isolate evidence rules from delivery admission tests below."""
    return LibraryAdmission(path, sha256(path.read_bytes()).hexdigest())


def mixed_person(f):
    """An early account/fact followed by a later name in a merged entity."""
    chat = f.case['source_span']['chat_id']
    f.sources.chats[chat].append(Message('未来称呼', '后来的发言', False, 120, 'future',
                                        'group', 'room', 'room', {'sender_id': 'peer'}))
    f.data['evidence']['late'] = dict(f.data['evidence']['e'], message_id='future', timestamp=120)
    f.data['entities'][0].update(label='未来称呼', aliases=['未来别名'],
                               evidence_refs=['e', 'late'], late_metadata='不可恢复')


def add_self_address(f):
    chat = f.case['source_span']['chat_id']
    f.sources.chats[chat].insert(0, Message('小王', '本人发言', True, 70, 'own',
        'group', 'room', 'room', {'sender_id': 'self'}))
    f.data['evidence']['own'] = dict(f.data['evidence']['e'], message_id='own',
                                  timestamp=70, sender_id='self', is_self=True)
    f.data['entities'].append(dict(id='self', account='self', kind='person', label='小王',
                                   identity_status='exact_account', evidence_refs=['own']))
    address = dict(id='nickname', speaker_id='peer', target_id='self', term='小王哥',
        usage='direct', mode='observed', polarity='affirmed', time_scope='当时',
        valid_from='1970-01-01', valid_to='1970-01-02', chat_ids=[chat], evidence_refs=['e'])
    f.data['addresses'].append(address)
    return address


def test_self_addresses_are_directed_group_records_not_global_aliases(library_case):
    f = library_case
    address = add_self_address(f)
    # A future page subject must not hide independently admitted person/address records.
    f.data['subject']['entity_id'] = 'unavailable-group'
    f.data['addresses'].extend([
        dict(address, id='reverse', speaker_id='self', target_id='peer', term='小李哥'),
        dict(address, id='pronoun', term='你'),
        dict(address, id='generic', term='大佬'),
        dict(address, id='unknown', target_id='', usage='uncertain'),
        dict(address, id='other-chat', term='其他群称呼', chat_ids=['group:self:elsewhere'])])
    obj = open_library(f)
    result = obj.self_addresses(f.case)
    assert {r['term'] for r in result['records']} == {'小王哥', '你', '大佬'}
    assert next(r for r in result['records'] if r['term'] == '小王哥') == dict(term='小王哥', used_by='小李', usage='direct',
        time_scope='当时', valid_from='1970-01-01', valid_to='1970-01-02',
        first_observed_at=80, last_observed_at=80)
    assert {e['message_id'] for e in result['sources'][0]} == {'past', 'own'}
    assert obj.self_addresses(dict(f.case, source_span=dict(chat_id='private:self:peer')))['records'] == []
    assert obj.self_addresses(dict(f.case, source_span=dict(chat_id='group:self:elsewhere')))['records'] == []


@pytest.mark.parametrize('reason', ['future', 'same_second', 'answer', 'heldout',
    'wrong_hash', 'negated', 'reported', 'rejected', 'ambiguous', 'scope_case'])
def test_self_addresses_preserve_admission_and_exclude_shared_names(library_case, reason):
    f = library_case
    address = add_self_address(f)
    if reason in {'future', 'same_second'}:
        f.case['input_cutoff']['timestamp'] = 79 if reason == 'future' else 80
    elif reason == 'answer':
        f.case['reply_message_ids'].append('past')
    elif reason == 'heldout':
        f.case['history_excluded_chat_ids'].append(f.case['source_span']['chat_id'])
    elif reason == 'wrong_hash':
        f.data['evidence']['e']['sha256'] = 'different'
    elif reason == 'ambiguous':
        f.data['addresses'].append(dict(address, id='other-owner', target_id='peer'))
    elif reason == 'scope_case':
        address['scope_case_id'] = 'c'
    else:
        address[{'negated': 'polarity', 'reported': 'mode', 'rejected': 'usage'}[reason]] = reason
    assert open_library(f).self_addresses(f.case)['records'] == []


def test_self_address_queries_only_admit_current_group_pages(library_case, monkeypatch):
    f = library_case
    add_self_address(f)
    unrelated = deepcopy(f.data)
    unrelated['addresses'][0]['chat_ids'] = ['group:self:elsewhere']
    f.payload['pages'].append(dict(id='unrelated', knowledge=unrelated))
    obj = open_library(f)
    monkeypatch.setattr(obj.pages[1], 'admitted', lambda *a, **kw: pytest.fail('unrelated page scan'))
    assert obj.self_addresses(f.case)['records']


def test_prior_person_recovery_preserves_old_policy_and_fact_boundaries(library_case):
    f = library_case
    mixed_person(f)
    f.data['attributes'].extend([
        dict(f.data['attributes'][0], id='later', value='后来职位', evidence_refs=['late']),
        dict(f.data['attributes'][0], id='mixed', value='混合事实', evidence_refs=['e', 'late'])])
    original = deepcopy(f.payload)
    obj = open_library(f)
    assert obj.search(f.case, '工程师')['results'] == []
    result = obj.search(f.case, '工程师', recover_prior_people=True)
    assert len(result['results']) == 1
    row = result['results'][0]
    assert row['card']['facts'][0]['value'] == '工程师'
    assert row['card']['facts'][0]['polarity'] == 'negated'
    assert row['sources'] == [f.data['evidence']['e']]
    assert '小李' in json.dumps(row, ensure_ascii=False)
    for query in ('未来称呼', '未来别名', '后来职位', '混合事实'):
        assert obj.search(f.case, query, recover_prior_people=True)['results'] == []
    assert f.payload == original
    data, _ = obj.pages[0].admitted(f.case, recover_prior_people=True)
    assert set(data['entities'][0]) == {'id', 'account', 'kind', 'identity_status', 'label', 'evidence_refs'}


@pytest.mark.parametrize('reason', ['future', 'same_second', 'answer', 'heldout', 'source_hash',
    'sender', 'owner', 'false_self', 'wrong_account', 'unresolved', 'group', 'no_direct_source'])
def test_recovered_identity_requires_direct_allowed_raw_account(library_case, reason):
    f = library_case
    mixed_person(f)
    e, entity = f.data['evidence']['e'], f.data['entities'][0]
    if reason in ('future', 'same_second'):
        f.case['input_cutoff']['timestamp'] = 79 if reason == 'future' else 80
    elif reason == 'answer':
        f.case['reply_message_ids'].append('past')
    elif reason == 'heldout':
        f.case['history_excluded_chat_ids'].append('group:self:room')
    elif reason == 'source_hash':
        e['sha256'] = 'other'
    elif reason == 'sender':
        e['sender_id'] = 'self'
    elif reason == 'owner':
        e['chat_id'] = 'group:other:room'
    elif reason == 'false_self':
        message = f.sources.chats[e['chat_id']][0]
        f.sources.chats[e['chat_id']][0] = message._replace(is_self=True)
        e['is_self'] = True
    elif reason == 'wrong_account':
        entity['account'] = 'other'
    elif reason == 'unresolved':
        entity['identity_status'] = 'unresolved_cross_batch'
    elif reason == 'group':
        entity['kind'] = 'group'
    else:
        entity['evidence_refs'] = ['late']
    assert open_library(f).search(f.case, '工程师', recover_prior_people=True)['results'] == []


def test_recovery_uses_latest_raw_name_and_leaves_admitted_entities_unchanged(library_case):
    f = library_case
    expected = open_library(f).search(f.case, '工程师')
    assert open_library(f).search(f.case, '工程师', recover_prior_people=True) == expected
    mixed_person(f)
    chat = f.case['source_span']['chat_id']
    f.sources.chats[chat].append(Message('早期新称呼', '发言', False, 90, 'newer',
                                        'group', 'room', 'room', {'sender_id': 'peer'}))
    f.data['evidence']['newer'] = dict(f.data['evidence']['e'], message_id='newer', timestamp=90)
    f.data['entities'][0]['evidence_refs'].insert(0, 'newer')
    obj = open_library(f)
    data, _ = obj.pages[0].admitted(f.case, recover_prior_people=True)
    assert data['entities'][0]['label'] == '早期新称呼'
    assert obj.search(f.case, '小李', recover_prior_people=True)['results'] == []


def test_query_retains_owner_negation_time_and_source(library_case):
    obj = open_library(library_case)
    result = obj.search(library_case.case, '小李 工程师', 1)
    record = result['results'][0]
    fact = record['card']['facts'][0]
    assert fact['subject_id'] == 'peer' and fact['polarity'] == 'negated'
    assert fact['time_scope'] == '当时' and fact['mode'] == 'self_report'
    assert record['sources'][0]['message_id'] == 'past'
    assert 'SECRET' not in json.dumps(result)
    assert obj.search(library_case.case, '没有记录')['results'] == []


def test_material_ranking_cannot_observe_unadmitted_records(library_case):
    f = library_case
    mixed_person(f)
    f.data['attributes'].append(dict(f.data['attributes'][0], id='future-fact',
                                    evidence_refs=['late']))
    seen = []
    obj = open_library(f)
    result = obj.search(f.case, '工程师', recover_prior_people=True,
        rank_result=lambda result: seen.extend(result['card']['facts']) or 1)
    assert [fact['ref'] for fact in seen] == ['job']
    assert result['matched_facts'] == 1


@pytest.mark.parametrize('reason', ['future', 'same_second', 'answer', 'heldout',
    'source_hash', 'sender', 'owner', 'correction', 'identity_future'])
def test_ineligible_facts_and_names_cannot_rank(library_case, reason):
    f = library_case
    if reason in ('future', 'same_second'):
        f.case['input_cutoff']['timestamp'] = 79 if reason == 'future' else 80
    elif reason == 'answer':
        f.case['reply_message_ids'].append('past')
    elif reason == 'heldout':
        f.case['history_excluded_chat_ids'].append('group:self:room')
    elif reason == 'source_hash':
        f.data['evidence']['e']['sha256'] = 'different'
    elif reason == 'sender':
        f.data['evidence']['e']['sender_id'] = 'self'
    elif reason == 'owner':
        f.data['evidence']['e']['chat_id'] = 'group:someone:room'
    elif reason == 'correction':
        f.data['attributes'][0]['scope_case_id'] = 'c'
    else:
        f.data['entities'][0]['evidence_refs'] = ['missing']
    assert open_library(f).search(f.case, '小李 工程师')['results'] == []


def test_future_pages_cannot_change_search_order_or_budget(library_case):
    f = library_case
    expected = open_library(f).search(f.case, '工程师')
    future = deepcopy(f.data)
    future['entities'][0]['evidence_refs'] = ['future']
    future['attributes'] *= 20
    f.payload['pages'].insert(0, dict(id='future-page', knowledge=future))
    assert open_library(f).search(f.case, '工程师') == expected


def test_observation_metadata_comes_only_from_admitted_evidence(library_case):
    f = library_case
    expected = open_library(f).search(f.case, '工程师')
    f.data['attributes'][0].update(first_observed_at=999, last_observed_at=999)
    assert open_library(f).search(f.case, '工程师') == expected
    assert f.data['attributes'][0]['last_observed_at'] == 999  # Frozen input untouched.


def test_memory_requires_in_process_admission(library_case):
    with pytest.raises(ConfigError, match='交付来源核验'):
        WikiLibrary(library_case.path, library_case.sources, 'self')


def test_group_page_and_cross_owner_guards(library_case):
    f = library_case
    f.data['subject'].update(kind='group', account='', scope_id='group:self:room')
    assert open_library(f).search(f.case, '工程师')['results']
    obj = open_library(f)
    with pytest.raises(ConfigError, match='本人账号'):
        obj.search(dict(f.case, source_span=dict(chat_id='group:other:room')), '工程师')
    f.data['subject']['self_account'] = 'other'
    with pytest.raises(ConfigError, match='归属'):
        open_library(f)


def test_one_history_scan_and_constant_request_file_checks(library_case, monkeypatch):
    from src.share.memory import wiki_library, wiki_lookup
    f = library_case
    scans, checks = [], []

    class Chats(dict):
        def items(self):
            scans.append(1)
            return super().items()

    f.sources.chats = Chats(f.sources.chats)
    f.payload['pages'] *= 10
    obj = open_library(f)
    assert len(scans) == 1
    stamp = wiki_library.stamp
    monkeypatch.setattr(wiki_library, 'stamp', lambda path: (checks.append(path), stamp(path))[1])
    monkeypatch.setattr(wiki_lookup, 'stamp', lambda path: pytest.fail('per-page runtime stat'))
    obj.search(f.case, '工程师')
    assert len(scans) == 1 and len(checks) == 2
    f.path.write_text('{}')
    with pytest.raises(ConfigError, match='发生变化'):
        obj.check()


@pytest.mark.parametrize('mixed_sources', [False, True])
def test_freeze_selects_only_completed_bound_same_owner_materials(library_case, monkeypatch, mixed_sources):
    f = library_case
    source = f.path.parent / 'knowledge.json'
    source.write_text(json.dumps(f.data))
    batch = f.path.parent / 'batch'
    batch.mkdir()
    (batch / 'manifest.json').write_text('{}')
    job = dict(id='job', batch=str(batch), self_account='self', stage='complete', reuse_eligible=True,
        records=1, binding='account_filename', files={'knowledge.json': dict(
            path=str(source), sha256=sha256(source.read_bytes()).hexdigest())})
    jobs = [job, dict(job, id='duplicate'), dict(job, id='other', self_account='other'),
            dict(job, id='pending', stage='incomplete'), dict(job, id='unbound', binding='ambiguous')]
    if mixed_sources:
        other_source = f.path.parent / 'other-source.json'
        other_data = deepcopy(f.data)
        other_data['coverage']['sha256'] = 'different-source'
        other_data['evidence']['e']['sha256'] = 'different-source'
        other_source.write_text(json.dumps(other_data))
        jobs.append(dict(job, id='other-source', files={'knowledge.json': dict(
            path=str(other_source), sha256=sha256(other_source.read_bytes()).hexdigest())}))
    catalog = f.path.parent / 'catalog.json'
    delivery = dict(batches=[dict(path=str(batch),
        manifest_sha256=sha256(b'{}').hexdigest())], jobs=jobs)
    catalog.write_text(json.dumps(delivery))
    verified, frozen = [], []
    monkeypatch.setattr(freeze_library.wiki_delivery, 'require_catalog',
                        lambda *args: pytest.fail('duplicate catalog validation'))
    monkeypatch.setattr(freeze_library.wiki_delivery, 'inspect',
                        lambda paths, **kwargs: (verified.append((paths, kwargs)), delivery)[1])

    def create(directory):
        frozen.append(json.loads((directory / 'library.json').read_text()))
        return 's-0001'

    monkeypatch.setattr(freeze_library.versions, 'create', create)
    if mixed_sources:
        with pytest.raises(ConfigError, match='显式选择'):
            freeze_library.freeze(catalog, 'self')
        assert not verified and not frozen
    selection = {'source_sha256': 'source'} if mixed_sources else {}
    result = freeze_library.freeze(catalog, 'self', **selection)
    assert len(verified) == 1 and result['pages'] == 1 and not result['pointers_changed']
    assert verified[0][1]['selected_jobs'] == {(str(batch), 'job'), (str(batch), 'duplicate')}
    assert result['excluded_source_jobs'] == ({'different-source': 1} if mixed_sources else {})
    assert [j['id'] for j in frozen[0]['pages'][0]['jobs']] == ['job', 'duplicate']
    source.write_text('{}')
    with pytest.raises(ConfigError, match='发生变化'):
        freeze_library.freeze(catalog, 'self', **selection)


def delivered_catalog(tmp_path, data=None):
    """Real delivery artifacts; no mocked delivery/admission checks."""
    from tests.share.test_wiki_delivery import batch_fixture
    from src.infrastructure.storage import read_json, write_json
    batch, source = batch_fixture(tmp_path, data=data)
    manifest = read_json(batch / 'manifest.json')
    subject = read_json(source)['subject']
    manifest['jobs'][0].update(binding='account_filename', account=subject['account'],
                                self_account=subject['self_account'])
    write_json(batch / 'manifest.json', manifest)
    delivery = freeze_library.wiki_delivery.inspect([batch])
    assert delivery['jobs'][0]['reuse_eligible']
    catalog = tmp_path / 'catalog'
    freeze_library.wiki_delivery.write_catalog(delivery, catalog)
    return catalog / 'catalog.json'


def test_delivery_freeze_and_entry_admission_reject_forgery(tmp_path, monkeypatch):
    from pathlib import Path
    from tests.share.test_wiki_delivery import batch_fixture
    catalog = delivered_catalog(tmp_path / 'delivery')
    # An unrelated job in a bound batch need not finish for this snapshot.
    unrelated, _ = batch_fixture(tmp_path / 'unrelated')
    value = json.loads(catalog.read_text())
    value['batches'].append(dict(path=str(unrelated),
        manifest_sha256=sha256((unrelated / 'manifest.json').read_bytes()).hexdigest()))
    (unrelated / 'jobs/page/content/wiki.xml').write_text('unrelated broken projection')
    catalog.write_text(json.dumps(value))
    frozen = tmp_path / 'library.json'

    def create(directory):
        frozen.write_bytes((directory / 'library.json').read_bytes())
        return 's-0001'

    monkeypatch.setattr(freeze_library.versions, 'create', create)
    assert freeze_library.freeze(catalog, 'self')['pages'] == 1
    admission = freeze_library.require_library(frozen)
    assert admission.sha256 == sha256(frozen.read_bytes()).hexdigest()
    payload = json.loads(frozen.read_text())
    # Updating the reading catalog alone must not invalidate a frozen library.
    catalog.write_text('{}')
    assert freeze_library.require_library(frozen) == admission
    forged = deepcopy(payload)
    forged['pages'][0]['knowledge']['events'][0]['description'] = '未审核的新事实'
    frozen.write_text(json.dumps(forged))
    with pytest.raises(ConfigError, match='differs from verified delivery'):
        freeze_library.require_library(frozen)
    frozen.write_text(json.dumps(payload))
    progress_path = Path(payload['delivery_batches'][0]['path']) / 'progress.json'
    progress = json.loads(progress_path.read_text())
    progress['jobs']['page']['stage'] = 'incomplete'
    progress_path.write_text(json.dumps(progress))
    with pytest.raises(ConfigError, match='not an eligible completed delivery'):
        freeze_library.require_library(frozen)


def test_handmade_library_has_no_delivery_admission(library_case):
    with pytest.raises(ConfigError, match='交付来源核验失败'):
        freeze_library.require_library(library_case.path)


def online_library_case(f, monkeypatch, *, kind='observed', timestamp=100, chat=None):
    from src.data.online import OnlineInputs
    monkeypatch.setattr('src.data.online.time.time', lambda: 200)
    f.sources.heldout = {'group:self:heldout'}
    f.sources._online_source_chats = {'room': {chat or 'group:self:room'}}
    pool = SimpleNamespace(history_sources=f.sources, rows=[], check=lambda: None)
    inputs = OnlineInputs(f.sources, pool)
    message = dict(sender='小李', text='当前发言', is_self=False, timestamp=timestamp)
    payload = dict(kind=kind, chat_type='group', chat_name='room', context=[message])
    if kind == 'observed':
        message['time_basis'] = 'recorded'
    else:
        payload['source_chat_id'] = 'room'
    return inputs, inputs.create(payload)


def test_observed_wiki_keeps_prior_facts_without_guessing_participant_accounts(library_case, monkeypatch):
    f = library_case
    add_self_address(f)
    f.data['attributes'].append(dict(f.data['attributes'][0], id='own-job', subject_id='self',
                                    value='本人职业', evidence_refs=['own']))
    obj = open_library(f)
    inputs, case = online_library_case(f, monkeypatch)
    with inputs.generation(case):
        binding = obj.case_binding(case)
        assert binding['canonical_chat'] is None
        assert binding['online_fingerprint'] == case._fingerprint
        assert obj.search(case, '工程师')['results']
        assert obj.self_profile(case)['records'][0]['value'] == '本人职业'
        assert obj.participant_profiles(case)['records'] == []
        names = obj.identity_addresses(case, include_participants=True)
        assert names['self']['records'] == names['participants']['records'] == []
    assert not {'source_span', 'reply_message_ids', 'human_reply'} & case.keys()


def test_mapped_online_wiki_uses_exact_chat_but_not_display_name_for_participants(library_case, monkeypatch):
    f = library_case
    add_self_address(f)
    obj = open_library(f)
    inputs, case = online_library_case(f, monkeypatch, kind='messages')
    with inputs.generation(case):
        assert obj.case_binding(case)['canonical_chat'] == 'group:self:room'
        assert obj.self_addresses(case)['records'][0]['term'] == '小王哥'
        assert obj.participant_profiles(case)['records'] == []
        assert obj.identity_addresses(case, include_participants=True)['participants']['records'] == []


@pytest.mark.parametrize('timestamp,allowed', [(79, False), (80, False), (100, True)])
def test_online_wiki_preserves_strict_prior_cutoff(library_case, monkeypatch, timestamp, allowed):
    obj = open_library(library_case)
    inputs, case = online_library_case(library_case, monkeypatch, timestamp=timestamp)
    with inputs.generation(case):
        assert bool(obj.search(case, '工程师')['results']) is allowed


def test_online_wiki_rejects_unscoped_and_mutated_input(library_case, monkeypatch):
    from src.generator.history import HistoryError
    obj = open_library(library_case)
    inputs, case = online_library_case(library_case, monkeypatch)
    with pytest.raises(HistoryError):
        obj.search(case, '工程师')
    with pytest.raises(HistoryError):
        with inputs.generation(case):
            case['input_cutoff']['timestamp'] = 150
            obj.self_profile(case)


def test_online_wiki_rejects_other_account_chat(library_case, monkeypatch):
    obj = open_library(library_case)
    inputs, case = online_library_case(library_case, monkeypatch, kind='messages',
                                      chat='group:other:room')
    with inputs.generation(case), pytest.raises(ConfigError, match='账号'):
        obj.case_binding(case)


def test_online_wiki_excludes_visible_source_and_heldout_evidence(library_case, monkeypatch):
    f = library_case
    obj = open_library(f)
    inputs, _ = online_library_case(f, monkeypatch, kind='messages')
    visible = dict(sender='小李', text='历史来源', is_self=False, timestamp=80, message_id='past')
    latest = dict(sender='小李', text='当前发言', is_self=False, timestamp=100)
    case = inputs.create(dict(kind='messages', chat_type='group', chat_name='room',
                             source_chat_id='room', context=[visible, latest]))
    with inputs.generation(case):
        assert obj.search(case, '工程师')['results'] == []
    f.sources.heldout.add('group:self:room')
    inputs, case = online_library_case(f, monkeypatch, kind='messages')
    f.sources.heldout.add('group:self:room')
    case = inputs.create(dict(kind='messages', chat_type='group', chat_name='room',
                             source_chat_id='room', context=[latest]))
    with inputs.generation(case):
        assert obj.search(case, '工程师')['results'] == []


def test_online_wiki_checks_input_once_per_operation_not_per_page(library_case, monkeypatch):
    f = library_case
    f.payload['pages'].extend(deepcopy(f.payload['pages']) * 3)
    obj = open_library(f)
    inputs, case = online_library_case(f, monkeypatch)
    calls = []
    original = inputs.check
    monkeypatch.setattr(inputs, 'check', lambda: (calls.append(True), original())[-1])
    with inputs.generation(case):
        calls.clear()
        assert obj.search(case, '工程师')['results']
        assert len(calls) == 1
