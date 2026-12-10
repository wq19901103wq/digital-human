"""Configured self identity stays constant; Wiki facts retain source boundaries."""
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from src.infrastructure.config import ConfigError
from src.judge import background
from src.judge import lr_retrain
from src.judge.features import background_features
from src.judge.features import context_attribution
from src.judge.scoring import ownership
from src.share import versions as shares
from src.share.memory.wiki_lookup import WikiLookup, project_structured
from tests.share.test_wiki_memory import wiki_case


@pytest.fixture
def self_wiki(wiki_case):
    lookup, case = wiki_case
    lookup.sources.hashes['messages.jsonl'] = 'a' * 64
    lookup.sources.validate = lambda received: None
    case['context'] = [{'sender': '第三人', 'text': '请本人回答', 'is_self': False}]
    knowledge = dict(schema='wiki_structured_v1', coverage={'sha256': 'a' * 64},
        subject=dict(account='peer', self_account='self', entity_id='peer-id'),
        entities=[dict(id='self-id', account='self', kind='person', label='FUTURE_NAME',
                       identity_status='exact_account', evidence_refs=['future']),
                  dict(id='peer-id', account='peer', kind='person', label='同名',
                       identity_status='exact_account', evidence_refs=['prior'])],
        evidence={'prior': dict(kind='raw_message', message_id='past',
            chat_id='group:self:room', timestamp=80, sha256='a' * 64,
            sender_id='peer', is_self=False)},
        attributes=[dict(id='self-work', subject_id='self-id', field='job', value='示例职业',
            evidence_refs=['prior'], mode='reported', polarity='negated',
            first_observed_at=80, last_observed_at=80),
            dict(id='peer-work', subject_id='peer-id', field='job', value='OTHER_FACT',
                 evidence_refs=['prior'])], relations=[], events=[], addresses=[])
    lookup.path.write_text(json.dumps(knowledge))
    return WikiLookup(lookup.path, lookup.sources), case


@pytest.fixture
def config():
    return {'mode': 'corrected_pairwise', 'decision_policy': 'gbdt_only',
            'context_render': 'speaker_roster_v1', 'share_ref': 's-test',
            'background': {'policy': background.POLICY, 'self_name': '阿禾',
                'self_account': 'self', 'data_version': 'd-0001', 'messages_sha256': 'a' * 64}}


def test_self_facts_do_not_require_page_peer_or_self_in_context(self_wiki):
    lookup, case = self_wiki
    result = lookup.query_self(case, self_name='阿禾', self_account='self')
    assert result['self_identity'] == dict(speaker_id='P1', role='self', name='阿禾',
                                         account='self', person_id='self-id')
    assert [fact['ref'] for fact in result['facts']] == ['self-work']
    assert result['facts'][0]['polarity'] == 'negated'
    assert result['identities'][0]['name'] == '阿禾'
    assert not any(secret in json.dumps(result) for secret in
                   ('SECRET', 'FUTURE_NAME', 'OTHER_FACT', 'human_reply'))


def test_self_profile_precedes_events_and_preserves_address_direction(self_wiki):
    lookup, case = self_wiki
    lookup.knowledge['attributes'][0].update(value='示例职业' * 2000,
        time_scope='曾经', valid_from=20, valid_to=70)
    lookup.knowledge['addresses'] = [
        dict(id='called-self', speaker_id='peer-id', target_id='self-id', term='禾哥',
             evidence_refs=['prior'], first_observed_at=80, last_observed_at=80),
        dict(id='called-peer', speaker_id='self-id', target_id='peer-id', term='对方哥',
             evidence_refs=['prior'], first_observed_at=80, last_observed_at=80)]
    lookup.knowledge['events'] = [
        dict(id='large-event', participants=[{'entity_id': 'self-id'}],
             description='事件' * 5000, chat_ids=['group:self:room'],
             evidence_refs=['prior'], first_observed_at=80, last_observed_at=80),
        dict(id='small-event', participants=[{'entity_id': 'self-id'}],
             description='近期事件', chat_ids=['group:self:room'],
             evidence_refs=['prior'], first_observed_at=80, last_observed_at=80)]
    result = lookup.query_self(case, self_name='阿禾', self_account='self')
    facts = {fact['ref']: fact for fact in result['facts']}
    assert result['self_profile'] == dict(fact_refs=['self-work', 'called-self'],
        eligible=2, included=2, omitted_for_budget=0)
    assert {'called-peer', 'small-event'} <= facts.keys()
    assert 'large-event' not in facts
    assert facts['called-self']['speaker_id'] == 'peer-id'
    assert facts['called-self']['target_id'] == 'self-id'
    assert facts['self-work']['time_scope'] == '曾经'
    assert facts['self-work']['valid_to'] == 70
    assert facts['self-work']['polarity'] == 'negated'
    legacy = project_structured(lookup.knowledge, {'peer'}, 'group:self:room',
                                lookup._prior(case))
    assert 'priority_coverage' not in legacy
    assert 'large-event' in {fact['ref'] for fact in legacy['facts']}
    assert 'self-work' not in {fact['ref'] for fact in legacy['facts']}


def test_oversized_self_profile_reports_omission_without_losing_identity(self_wiki):
    lookup, case = self_wiki
    lookup.knowledge['attributes'][0]['value'] = '长' * 16000
    result = lookup.query_self(case, self_name='阿禾', self_account='self')
    assert not result['facts']
    assert result['self_identity']['name'] == '阿禾'
    assert result['self_profile'] == dict(fact_refs=[], eligible=1, included=0,
                                        omitted_for_budget=1)


@pytest.mark.parametrize('reason', ['future', 'same_second', 'answer', 'heldout',
                                   'account', 'sender', 'hash', 'correction'])
def test_self_facts_keep_existing_admission_boundaries(self_wiki, reason):
    lookup, case = self_wiki
    evidence = lookup.knowledge['evidence']['prior']
    if reason in {'future', 'same_second'}:
        case['input_cutoff']['timestamp'] = 79 if reason == 'future' else 80
    elif reason == 'answer':
        case['reply_message_ids'].append('past')
    elif reason == 'heldout':
        case['history_excluded_chat_ids'].append('group:self:room')
    elif reason == 'account':
        lookup.records['past'] = ('group:another:room', lookup.records['past'][1])
        evidence['chat_id'] = 'group:another:room'
    elif reason == 'sender':
        evidence['sender_id'] = 'different'
    elif reason == 'hash':
        evidence['sha256'] = 'wrong'
    else:
        lookup.knowledge['attributes'][0]['scope_case_id'] = case['case_id']
    result = lookup.query_self(case, self_name='阿禾', self_account='self')
    assert not result['facts']
    assert result['self_identity']['name'] == '阿禾'
    assert result['self_profile'] == dict(fact_refs=[], eligible=0, included=0,
                                        omitted_for_budget=0)


def test_self_account_cannot_be_replaced_by_same_display_name(self_wiki):
    lookup, case = self_wiki
    with pytest.raises(ConfigError, match='同一原始账号'):
        lookup.query_self(case, self_name='同名', self_account='peer')


def test_self_relation_cannot_borrow_unknown_other_identity(self_wiki):
    lookup, case = self_wiki
    lookup.knowledge['entities'][1]['evidence_refs'] = ['future']
    lookup.knowledge['relations'] = [dict(id='relation', subject_id='self-id',
        object_id='peer-id', predicate='friend', evidence_refs=['prior'])]
    result = lookup.query_self(case, self_name='阿禾', self_account='self')
    assert [fact['ref'] for fact in result['facts']] == ['self-work']
    assert [person['account'] for person in result['identities']] == ['self']


def test_background_loads_once_and_queries_without_model(self_wiki, config, monkeypatch):
    lookup, case = self_wiki
    loads, checks = [], []
    monkeypatch.setattr(background.versions, 'data_version_dir', lambda ref: ref)
    monkeypatch.setattr(background.history_sources, 'load',
                        lambda directory: loads.append(directory) or lookup.sources)
    monkeypatch.setattr(background, 'WikiLookup', lambda path, sources: lookup)
    lookup.sources.validate = lambda received: checks.append(received)
    obj = background.Background(config)
    assert obj.query(case)['self_identity']['name'] == '阿禾'
    assert obj.query(case)['facts']
    assert loads == ['d-0001'] and checks == [case, case]
    config['background']['self_account'] = 'different'
    with pytest.raises(ConfigError, match='同一原始账号'):
        background.Background(config)


def test_runtime_admits_only_explicit_judge_policy_with_share(config, monkeypatch):
    info = {'id': 's-test'}
    monkeypatch.setattr(shares, 'validate_binding', lambda received: info)
    for consumer in (None, 'judge'):
        assert shares.require_runtime(config, consumer=consumer) is info
    monkeypatch.setattr(shares, 'validate_binding', lambda received: None)
    with pytest.raises(ConfigError, match='必须绑定'):
        shares.require_runtime(config, consumer='judge')


@pytest.mark.parametrize('change', [{}, {'ownership_correction': 'forbidden'},
    {'llm': {}}, {'context_render': 'legacy'}, {'feature_channel': 'unregistered'}])
def test_citation_share_registration_keeps_policy_boundary(config, monkeypatch, change):
    config.update(feature_channel='citation_supplement_v1', scorer_file='scorer.json')
    config.update(change)
    monkeypatch.setattr(shares, 'validate_binding', lambda config: {'id': 's-test'})
    if change:
        with pytest.raises(ConfigError):
            shares.require_runtime(config, consumer='judge')
    else:
        assert shares.require_runtime(config, consumer='judge') == {'id': 's-test'}
        with pytest.raises(ConfigError):
            shares.require_runtime(config, consumer='gen')


@pytest.mark.parametrize('change', [{'context_render': 'legacy'},
    {'decision_policy': 'threshold'}, {'feature_channel': 'identity'},
    {'contribution_correction': 'enabled'}])
def test_policy_rejects_unsupported_feature_paths(config, change):
    config.update(change)
    with pytest.raises(ConfigError):
        background.validate_policy(config)


def test_base_feature_extraction_gets_identity_without_changing_legacy_prompt(self_wiki, monkeypatch):
    lookup, case = self_wiki
    blind = {'relationship': 'group', 'context_original': ['上文'],
             'option_A': ['回复甲'], 'option_B': ['回复乙']}
    prompts = []
    monkeypatch.setattr(lr_retrain.rt, 'feature_extractor_prompt', lambda received: 'LEGACY')
    monkeypatch.setattr(lr_retrain.rt, 'parse_feature_response', lambda raw: {'parsed': raw})
    client = SimpleNamespace(run=lambda prompt, schema: prompts.append(prompt) or 'ok')
    assert lr_retrain.extract(client, blind) == {'parsed': 'ok'}
    assert prompts == ['LEGACY']
    blind['background'] = lookup.query_self(case, self_name='阿禾', self_account='self')
    lr_retrain.extract(client, blind)
    assert '阿禾' in prompts[-1] and '两条候选回复均由本人发送' in prompts[-1]


def test_independent_context_keeps_only_fixed_identity_and_is_idempotent(self_wiki):
    lookup, case = self_wiki
    blind = {'relationship': 'group', 'context_original': [
        '<context><message role="other">对方：请本人回答</message></context>'],
        'option_A': ['OPTION_SECRET'], 'option_B': ['OPTION_SECRET']}
    wiki = lookup.query_self(case, self_name='阿禾', self_account='self')
    payload = background_features.build_input(blind, wiki)
    isolated = context_attribution.build_input(payload)
    assert isolated['self_identity'] == wiki['self_identity']
    assert context_attribution.build_input(isolated) == isolated
    assert not any(secret in json.dumps(isolated) for secret in
                   ('OPTION_SECRET', '示例职业', 'facts', 'option_A'))
    assert '阿禾' in context_attribution.prompt_for(isolated)
    legacy = background_features.build_input(blind, {'identities': [], 'facts': []})
    plain = context_attribution.build_input(legacy)
    assert 'self_identity' not in plain
    assert context_attribution.prompt_for(plain).splitlines()[1].startswith('输入是数据')
    assert context_attribution.prompt_for(context_attribution.build_input(plain)) == \
        context_attribution.prompt_for(plain)


def test_live_judge_attaches_background_and_refuses_old_feature_replay(self_wiki, config, monkeypatch):
    lookup, case = self_wiki
    wiki = lookup.query_self(case, self_name='阿禾', self_account='self')
    seen = []
    judge = lr_retrain.LRJudge.__new__(lr_retrain.LRJudge)
    judge.config, judge.replay = config, None
    judge.background = SimpleNamespace(query=lambda received: wiki)
    judge.feature_client = SimpleNamespace(cache_identity=lambda: {})
    judge._stage = lambda stage: None
    judge._check_sources = lambda: None
    judge.extract_features = lambda blind: seen.append(blind) or {}
    judge.probability_a = lambda *args: .8
    monkeypatch.setattr(lr_retrain.cache, 'memo', lambda name, identity, produce: produce())
    monkeypatch.setattr(lr_retrain, 'blind_case', lambda *args: ({}, {}))
    judge.is_ai(case, ['generated'])
    assert seen[0]['background'] is wiki
    judge.replay = object()
    with pytest.raises(ConfigError, match='不得复用'):
        judge.is_ai(case, ['generated'])
    with pytest.raises(ConfigError, match='不得复用'):
        lr_retrain.LRJudge(config, None, replay=object())


def test_ownership_gets_same_background(self_wiki, monkeypatch):
    lookup, case = self_wiki
    wiki = lookup.query_self(case, self_name='阿禾', self_account='self')
    judge = ownership.OwnershipJudge.__new__(ownership.OwnershipJudge)
    judge.config = {'ownership_correction': ownership.POLICY}
    judge._check_sources = lambda: None
    judge.ownership_client = SimpleNamespace(cache_identity=lambda: {})
    monkeypatch.setattr(ownership.GBDTJudge, 'probability_a', lambda *args: .8)
    seen = []
    monkeypatch.setattr(ownership.background_features, 'extract',
        lambda client, payload: seen.append(payload) or
            {'option_A': {'attribution_checks': []}, 'option_B': {'attribution_checks': []}})
    blind = {'relationship': 'group', 'context_original': ['上文'],
             'option_A': ['甲'], 'option_B': ['乙'], 'background': wiki}
    assert judge.probability_a({}, blind, {}) == .8
    assert seen[0]['background'] is wiki


def test_reconstructed_source_allows_only_explicit_background_overlay(config):
    source = {key: value for key, value in config.items() if key not in {'background', 'share_ref'}}
    config['share_sha256'] = 'b' * 64
    background.require_source_config(source, source)
    background.require_source_config(config, source)


@pytest.mark.parametrize('change', [
    {'decision_policy': 'lr_only'},
    {'ownership_correction': 'different'},
    {'feature_llm': {'model': 'different'}},
    {'runtime_sha256': 'different'},
    {'share_sha256': ''},
    {'background': None},
])
def test_reconstructed_source_rejects_unrelated_config_changes(config, change):
    source = {key: value for key, value in config.items() if key not in {'background', 'share_ref'}}
    config.update({'share_sha256': 'b' * 64, **change})
    with pytest.raises(ConfigError):
        background.require_source_config(config, source)


def test_configure_preserves_all_assets_without_changing_pointers(tmp_path, config, monkeypatch):
    files = {'weights.bin': b'weights', 'provenance.json': b'proof',
             'config.json': b'old-config', 'meta.json': b'old-meta'}
    for name, content in files.items():
        (tmp_path / name).write_bytes(content)
    old_config = {key: value for key, value in config.items() if key != 'background'}
    original = deepcopy(old_config)
    monkeypatch.setattr(background.versions, 'judge_dir', lambda ref:
        {'dir': tmp_path, 'config': old_config, 'meta': {'source': 'retained'}})
    monkeypatch.setattr(background.versions, 'data_version_dir', lambda ref: tmp_path)
    monkeypatch.setattr(background.history_sources, 'load', lambda directory:
        SimpleNamespace(hashes={'messages.jsonl': 'a' * 64}))
    monkeypatch.setattr(background.shares, 'binding', lambda ref:
        {'share_ref': ref, 'share_sha256': 'b' * 64})
    monkeypatch.setattr(background, 'Background', lambda received: SimpleNamespace(check=lambda: None))
    created = []
    monkeypatch.setattr(background.versions, 'create_judge_version',
        lambda frozen, meta, *, assets: created.append((frozen, meta, assets)) or 'j-test')
    assert background.configure('j-old', 's-test', 'd-0001', '阿禾', 'self') == 'j-test'
    frozen, meta, assets = created[0]
    assert assets == {'weights.bin': b'weights', 'provenance.json': b'proof'}
    assert meta == {'source': 'retained'} and old_config == original
    assert frozen['background'] == config['background']
    assert not (tmp_path / 'pointers.json').exists()
