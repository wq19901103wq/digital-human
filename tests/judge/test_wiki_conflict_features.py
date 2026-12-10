import copy
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from src.infrastructure.config import ConfigError
from src.iteration import versions
from src.judge import codex_transport
from src.judge.features import response_role_features as role, wiki_conflict_features as wiki
from src.judge.judge import build_judge
from src.judge.scoring import wiki_conflict_runtime as runtime
from src.share import versions as shares
from tests.judge.test_identity_features import bundle, case, layout, make_layout, pair
from tests.judge.test_identity_background_features import background_pair
from tests.judge.test_gbdt_judge import document
from tests.judge.test_response_role_features import (
    feature_observation as role_observation, offline_clients, role_config,
)


def observations(blind):
    return {**role_observation(blind), 'wiki_conflict': {
        'option_A': {'claims': []}, 'option_B': {'claims': []}}}


def config():
    return {**{key: value for key, value in role_config().items() if key not in role.OWNERSHIP},
            'feature_channel': wiki.CHANNEL}


def controlled_blind(background_pair):
    blind = copy.deepcopy(background_pair[0])
    blind['background']['facts'] = [dict(ref='fact-1', kind='attribute',
        subject_id='self-id', field='出生地', value='苏州', temporal_kind='stable')]
    blind['option_A'] = ['我出生在杭州']
    blind['option_B'] = ['我出生在苏州']
    return blind


def claim(blind):
    return dict(reply_span=blind['option_A'][0], wiki_ref='fact-1', wiki_field='value',
        wiki_span='苏州', subject_id='self-id', assertion_kind='direct',
        time_alignment='same_scope', state='contradicted',
        reason='同一个人的出生地点是固定属性，苏州与杭州互斥', alternative_reading='')


def test_original_requests_and_vector_prefix_are_unchanged(background_pair):
    blind, metadata = background_pair
    features = observations(blind)
    model = wiki.load_layout(make_layout(background_pair))
    parts = wiki.request_parts(blind, features)
    for name, old in role.request_parts(blind, features).items():
        assert {key: value for key, value in parts[name].items() if key != 'parser'} == {
            key: value for key, value in old.items() if key != 'parser'}
        assert parts[name]['parser'](json.dumps(old['expected'])) == old['expected']
    before = role.option_vectors(model, {key: features[key] for key in ('base', 'response_role')}, blind, metadata)
    after = wiki.option_vectors(model, features, blind, metadata)
    for original, added in zip(before, after):
        np.testing.assert_array_equal(original, added[:-4])
        np.testing.assert_array_equal(added[-4:], [1, 0, 0, 0])


def test_explicit_conflict_and_supported_fact_are_separate_observations(background_pair):
    blind = controlled_blind(background_pair)
    value = {'option_A': {'claims': [claim(blind)]}, 'option_B': {'claims': [
        {**claim(blind), 'reply_span': blind['option_B'][0], 'state': 'compatible',
         'reason': '同一主体的固定出生地一致'}]}}
    parsed = wiki.parse_wiki_response(json.dumps(value), blind)
    np.testing.assert_array_equal(wiki.observation_vector(parsed['option_A']), [0, 0, 0, 1])
    np.testing.assert_array_equal(wiki.observation_vector(parsed['option_B']), [0, 0, 1, 0])


def test_unrecorded_fact_stays_unknown_without_fabricated_evidence(background_pair):
    blind = controlled_blind(background_pair)
    item = {**claim(blind), 'wiki_ref': '', 'wiki_field': '', 'wiki_span': '',
            'subject_id': '', 'state': 'unknown', 'time_alignment': 'unknown'}
    value = {'option_A': {'claims': [item]}, 'option_B': {'claims': []}}
    parsed = wiki.parse_wiki_response(json.dumps(value), blind)
    np.testing.assert_array_equal(wiki.observation_vector(parsed['option_A']), [0, 1, 0, 0])
    item['state'] = 'contradicted'
    with pytest.raises(ValueError):
        wiki.parse_wiki_response(json.dumps(value), blind)


def event_claim_pair(background_pair):
    blind = controlled_blind(background_pair)
    blind['option_A'] = ['你不是国庆去新疆的么']
    blind['background']['facts'] = [dict(ref='event-1', kind='event',
        description='计划国庆旅行', participants=[dict(entity_id='other-id', role='出行者')],
        details=[dict(field='计划行程', value='十一期间新疆；另计划去昆明')])]
    item = {**claim(blind), 'wiki_ref': 'event-1', 'wiki_field': '计划行程',
            'wiki_span': '十一期间新疆', 'subject_id': 'other-id', 'state': 'compatible',
            'reason': '相同主体的相同行程计划一致'}
    return blind, {'option_A': {'claims': [item]}, 'option_B': {'claims': []}}


def test_event_detail_literal_field_preserves_input_and_observation(background_pair):
    blind, value = event_claim_pair(background_pair)
    before = copy.deepcopy(blind)
    assert wiki.parse_wiki_response(json.dumps(value), blind) == value
    assert blind == before
    np.testing.assert_array_equal(wiki.observation_vector(value['option_A']), [0, 0, 1, 0])


@pytest.mark.parametrize('damage', ['missing', 'duplicate', 'non_string', 'joined',
    'foreign_subject', 'different_time', 'ambiguous_assertion', 'top_level_shadow', 'not_event'])
def test_event_details_do_not_relax_evidence_boundaries(background_pair, damage):
    blind, value = event_claim_pair(background_pair)
    fact = blind['background']['facts'][0]
    item = value['option_A']['claims'][0]
    if damage == 'missing':
        item['wiki_field'] = '未记载'
    elif damage == 'duplicate':
        fact['details'].append(copy.deepcopy(fact['details'][0]))
    elif damage == 'non_string':
        fact['details'][0]['value'] = ['十一期间新疆']
    elif damage == 'joined':
        fact['details'][0]['value'] = '十一期间'
        fact['details'].append(dict(field='地点', value='新疆'))
    elif damage == 'foreign_subject':
        item['subject_id'] = 'self-id'
    elif damage == 'different_time':
        item['time_alignment'] = 'different_scope'
    elif damage == 'ambiguous_assertion':
        item['assertion_kind'] = 'ambiguous'
    elif damage == 'top_level_shadow':
        fact['计划行程'] = '另一个值'
    elif damage == 'not_event':
        fact['kind'] = 'attribute'
    with pytest.raises(ValueError):
        wiki.parse_wiki_response(json.dumps(value), blind)


def identity_claim(blind, **overrides):
    return {**claim(blind), 'wiki_ref': wiki.SELF_IDENTITY_REF,
            'wiki_field': 'name', 'wiki_span': '阿禾',
            'reason': '本轮回复者就是阿禾，回复却明确将阿禾与自己区分为两个人',
            **overrides}


def test_frozen_identity_is_grounded_even_without_wiki_facts(background_pair):
    blind = copy.deepcopy(background_pair[0])
    blind['option_A'] = ['我不是阿禾，你去问阿禾本人']
    blind['option_B'] = ['我就是阿禾']
    value = {'option_A': {'claims': [identity_claim(blind)]}, 'option_B': {'claims': [
        identity_claim(blind, reply_span=blind['option_B'][0], state='compatible',
                       reason='回复者与所承认的姓名为同一人')]}}
    assert not blind['background']['facts']
    assert wiki.SELF_IDENTITY_REF in wiki.response_schema(blind)['properties'][
        'option_A']['properties']['claims']['items']['properties']['wiki_ref']['enum']
    assert wiki.parse_wiki_response(json.dumps(value), blind) == value
    np.testing.assert_array_equal(wiki.observation_vector(value['option_A']), [0, 0, 0, 1])
    np.testing.assert_array_equal(wiki.observation_vector(value['option_B']), [0, 0, 1, 0])


@pytest.mark.parametrize('text,kind', [
    ('[引用 小林：@阿禾 快来]好', 'quoted_or_reported'),
    ('阿禾今天又装死啦[偷笑]', 'joke'),
    ('问阿禾吧', 'ambiguous'),
])
def test_identity_reference_does_not_force_conflict(background_pair, text, kind):
    blind = copy.deepcopy(background_pair[0])
    blind['option_A'] = [text]
    item = identity_claim(blind, assertion_kind=kind, state='unknown',
                          alternative_reading='引用或自称的读法需要结合题内语境')
    result = {'option_A': {'claims': [item]}, 'option_B': {'claims': []}}
    assert wiki.parse_wiki_response(json.dumps(result), blind) == result
    item['state'] = 'contradicted'
    with pytest.raises(ValueError):
        wiki.parse_wiki_response(json.dumps(result), blind)


@pytest.mark.parametrize('overrides', [
    {'wiki_ref': 'self_identity:P2'}, {'subject_id': 'other-id'},
    {'wiki_field': 'subject_id', 'wiki_span': 'self-id'},
    {'wiki_field': 'occupation', 'wiki_span': '顾问'},
    {'wiki_field': 'name', 'wiki_span': '阿林'},
])
def test_identity_cannot_ground_foreign_subjects_or_unrecorded_properties(background_pair, overrides):
    blind = copy.deepcopy(background_pair[0])
    value = {'option_A': {'claims': [identity_claim(blind, **overrides)]},
             'option_B': {'claims': []}}
    with pytest.raises(ValueError):
        wiki.parse_wiki_response(json.dumps(value), blind)


def test_missing_identity_entity_cannot_be_fabricated(background_pair):
    blind = copy.deepcopy(background_pair[0])
    del blind['background']['self_identity']['person_id']
    assert wiki.self_identity_evidence(blind) is None
    value = {'option_A': {'claims': [identity_claim(blind)]}, 'option_B': {'claims': []}}
    with pytest.raises(ValueError):
        wiki.parse_wiki_response(json.dumps(value), blind)


def test_fact_cannot_shadow_frozen_identity(background_pair):
    blind = controlled_blind(background_pair)
    blind['background']['facts'][0]['ref'] = wiki.SELF_IDENTITY_REF
    with pytest.raises(ConfigError):
        wiki.response_schema(blind)


def test_identity_mapping_is_part_of_wiki_request_binding(background_pair):
    blind = copy.deepcopy(background_pair[0])
    before = wiki.prompt_for(blind)
    blind['background']['self_identity']['person_id'] = 'another-entity'
    after = wiki.prompt_for(blind)
    assert before != after
    payload = json.loads(after.split('输入：', 1)[1])
    assert payload['self_identity_evidence'] == dict(ref=wiki.SELF_IDENTITY_REF,
        kind='self_identity', subject_id='another-entity', name='阿禾', account='self')
    assert 'self_identity' not in payload['background']


@pytest.mark.parametrize('field,value', [
    ('assertion_kind', 'quoted_or_reported'), ('assertion_kind', 'hypothetical'),
    ('assertion_kind', 'joke'), ('assertion_kind', 'ambiguous'),
    ('time_alignment', 'different_scope'), ('time_alignment', 'unknown')])
def test_nonliteral_or_noncomparable_claims_cannot_be_conflicts(background_pair, field, value):
    blind = controlled_blind(background_pair)
    item = {**claim(blind), field: value}
    result = {'option_A': {'claims': [item]}, 'option_B': {'claims': []}}
    with pytest.raises(ValueError):
        wiki.parse_wiki_response(json.dumps(result), blind)
    item['state'] = 'unknown'
    assert wiki.parse_wiki_response(json.dumps(result), blind) == result


@pytest.mark.parametrize('field,value', [
    ('wiki_ref', 'foreign'), ('wiki_field', 'missing'), ('wiki_span', '杭州'),
    ('reply_span', '不存在的原文'), ('subject_id', 'other-id'), ('subject_id', ''),
    ('reason', ''), ('winner', 'A')])
def test_parser_rejects_fabricated_evidence_or_decisions(background_pair, field, value):
    blind = controlled_blind(background_pair)
    result = {'option_A': {'claims': [{**claim(blind), field: value}]}, 'option_B': {'claims': []}}
    with pytest.raises(ValueError):
        wiki.parse_wiki_response(json.dumps(result), blind)


def test_extract_only_requests_three_observations(background_pair):
    blind = controlled_blind(background_pair)
    features = observations(blind)
    parts = wiki.request_parts(blind, features)
    calls = []
    class Client:
        def run(self, prompt, schema):
            name = tuple(parts)[len(calls)]
            assert (prompt, schema) == (parts[name]['prompt'], parts[name]['schema'])
            calls.append(name)
            return json.dumps(features[name])
    assert wiki.extract(Client(), blind) == features
    assert calls == ['base', 'response_role', 'wiki_conflict']


@pytest.mark.parametrize('field', ['ownership_semantics', 'ownership_correction', 'llm',
                                   'fusion_file', 'embedding_file', 'contribution_correction'])
def test_channel_rejects_post_scoring_paths(field):
    value = config()
    wiki.require_policy(value)
    value[field] = 'forbidden'
    with pytest.raises(ConfigError):
        wiki.require_policy(value)


def test_factory_live_prediction_has_only_one_gbdt_decision(bundle, layout, background_pair, case, monkeypatch):
    original, directory = bundle
    assets = {'prompt.md': wiki.prompt_template().encode(),
        'base_layout.json': json.dumps(layout).encode(),
        'feature_channel.json': json.dumps(wiki.channel_document(layout)).encode(),
        'scorer.json': json.dumps(document(len(layout['feature_names']) + 8)).encode()}
    cfg = {**config(), 'runtime_sha256': original['runtime_sha256'],
        'feature_llm': {'provider': 'codex_cli', 'model': 'test'},
        'prompt_sha256': hashlib.sha256(assets['prompt.md']).hexdigest(),
        'assets': {name: hashlib.sha256(payload).hexdigest() for name, payload in assets.items() if name != 'prompt.md'}}
    ref = versions.create_judge_version(cfg, {}, root=directory.parent, assets=assets)
    monkeypatch.setattr(shares, 'require_runtime', lambda *args, **kwargs: None)
    monkeypatch.setattr(codex_transport, 'install', lambda: None)
    monkeypatch.setattr(runtime, 'Background', lambda cfg: SimpleNamespace(
        check=lambda: None, query=lambda case: background_pair[0]['background']))
    monkeypatch.setattr(runtime, 'CodexJudgeClient', lambda cfg: SimpleNamespace(cache_identity=lambda: cfg))
    extracted = []
    monkeypatch.setattr(wiki, 'extract', lambda client, blind, guard:
        extracted.append(blind) or observations(blind))
    judge = build_judge({}, {'config': cfg, 'dir': directory.parent / ref})
    assert isinstance(judge, runtime.WikiConflictGBDTJudge)
    predictions = []
    monkeypatch.setattr(judge.scorer, 'probability_a', lambda left, right:
        predictions.append((left, right)) or np.asarray([.73]))
    judge.is_ai(case, ['九点'])
    assert len(predictions) == len(extracted) == 1
    assert predictions[0][0].shape[1] == len(layout['feature_names']) + 8
    assert judge.last_verdict['small_model_probability_a'] == .73
    assert not hasattr(judge, 'judge_client')


def test_request_does_not_expose_answer_or_source_identifiers(background_pair):
    blind = controlled_blind(background_pair)
    blind.update(human_option='HIDDEN_ANSWER', case_id='HIDDEN_ID', generator_ref='HIDDEN_GENERATOR')
    prompt = wiki.prompt_for(blind)
    assert all(secret not in prompt for secret in ('HIDDEN_ANSWER', 'HIDDEN_ID', 'HIDDEN_GENERATOR'))
