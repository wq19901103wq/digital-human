"""Offline equivalence and explicit dispatch for shared evidence schemas."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from src.infrastructure import cache
from src.infrastructure.config import ConfigError
from src.iteration import runtime
from src.judge import background, codex_transport
from src.judge import judge as factory
from src.judge.features import background_features, context_attribution
from src.judge.scoring import ownership, ownership_output, ownership_schema
from tests.judge.test_judge_background_features import response
from tests.judge.test_judge_ownership import BLIND
from tests.judge.test_judge_ownership_output import clients, config as compact_config


@pytest.fixture
def config(compact_config):
    return {**compact_config, 'ownership_schema': ownership_schema.VARIANT}


def expand_schema(schema):
    definitions = schema.get('$defs', {})
    def expand(value):
        if isinstance(value, list):
            return [expand(item) for item in value]
        if not isinstance(value, dict):
            return value
        if '$ref' in value:
            assert set(value) == {'$ref'}
            assert value['$ref'].startswith('#/$defs/')
            return expand(definitions[value['$ref'].removeprefix('#/$defs/')])
        return {key: expand(item) for key, item in value.items() if key != '$defs'}
    return expand(schema)


def payload_for(fact_count, with_context=True):
    blind = deepcopy(BLIND)
    if not with_context:
        blind['context_original'] = []
    wiki = {'self_identity': {'speaker_id': 'P1', 'name': '阿禾', 'account': 'self'},
            'identities': [{'id': 'self', 'name': '阿禾'}],
            'facts': [{'ref': f'fact:{index}', 'value': '完整资料' * 100}
                      for index in range(fact_count)]}
    return background_features.build_input(blind, wiki)


def schema_for(payload, stage):
    schema = background_features.response_schema(payload)
    if stage == 'reply_verification':
        schema = background_features._object({key: value for key, value in
            schema['properties'].items() if key != 'context_attribution'})
    return schema


@pytest.mark.parametrize('stage', ['proposal', 'reply_verification'])
@pytest.mark.parametrize('fact_count', [0, 32])
@pytest.mark.parametrize('with_context', [False, True])
def test_expansion_is_exact_without_mutating_input(stage, fact_count, with_context):
    payload = payload_for(fact_count, with_context)
    payload['search_memory'] = [{'result': {'history': [{'ref': 'memory:1'}]}}]
    schema = schema_for(payload, stage)
    original = deepcopy(schema)
    shared = ownership_schema.response_schema(schema)
    assert schema == original
    assert expand_schema(shared) == original
    assert ownership_schema.response_schema(original) == shared
    assert ownership_schema.response_schema(shared) == shared
    assert len(json.dumps(shared, ensure_ascii=False)) <= len(json.dumps(original, ensure_ascii=False))
    if fact_count:
        assert '$defs' in shared
    if '$defs' not in shared:
        assert shared == original
        return
    assert len(shared['$defs']) == 2
    for option in ('option_A', 'option_B'):
        name = f'{option}_feature_evidence_ref_0'
        expected = sorted(background_features._evidence_refs(payload) | {option})
        assert shared['$defs'][name] == {'type': 'string', 'enum': expected}
        for feature in shared['properties'][option]['properties']['features']['properties'].values():
            for branch in feature['anyOf']:
                assert branch['properties']['evidence_refs']['items'] == {'$ref': f'#/$defs/{name}'}


def test_short_or_unbound_schema_is_not_inflated():
    assert ownership_schema.response_schema(None) is None
    for schema in ({'type': 'object'}, schema_for(payload_for(0, False), 'proposal'),
                   background_features.response_schema()):
        assert ownership_schema.response_schema(schema) == schema


def test_existing_definitions_and_distinct_constraints_are_preserved():
    schema = schema_for(payload_for(32), 'proposal')
    schema['$defs'] = {'option_A_feature_evidence_ref_0': {'type': 'boolean'}}
    features = schema['properties']['option_B']['properties']['features']['properties']
    features['entity_reference']['anyOf'][0]['properties']['evidence_refs']['items'] = {
        'type': 'string', 'enum': ['option_B']}
    shared = ownership_schema.response_schema(schema)
    assert shared['$defs']['option_A_feature_evidence_ref_0'] == {'type': 'boolean'}
    assert shared['properties']['option_A'] == schema['properties']['option_A']
    assert expand_schema(shared) == expand_schema(schema)


@pytest.mark.parametrize('stage', ['proposal', 'reply_verification'])
def test_same_prompt_and_parser_with_isolated_reusable_cache(clients, monkeypatch, stage):
    payload = payload_for(32)
    schema = schema_for(payload, stage)
    parsed = response()
    if stage == 'proposal':
        prompt = background_features.prompt_for(payload)
        raw = json.dumps(parsed)
    else:
        staged = {**payload, 'extraction_protocol': context_attribution.VERSION,
                  'context_attribution': []}
        prompt = background_features.prompt_for(staged, precomputed_context=True)
        raw = json.dumps({key: parsed[key] for key in ('option_A', 'option_B')})
    requests, identities, stored = [], [], {}
    def run(client, actual_prompt, actual_schema):
        requests.append((actual_prompt, actual_schema))
        return raw
    def memo(layer, identity, compute, **kwargs):
        identities.append(deepcopy(identity))
        key = cache.digest(identity)
        if key not in stored:
            stored[key] = compute()
        return stored[key]
    monkeypatch.setattr(ownership.CodexJudgeClient, '_run', run)
    monkeypatch.setattr(cache, 'memo', memo)
    old = ownership_output._CompactPolicyClient(clients, stage)
    shared = ownership_schema._SharedEvidencePolicyClient(clients, stage)
    def extract(client):
        if stage == 'proposal':
            return background_features.extract(client, payload)
        return context_attribution.extract_replies(client, payload, {'context_attribution': []})
    assert extract(old) == extract(shared) == extract(shared) == parsed
    assert len(requests) == 2
    assert requests[0] == (ownership_output.INSTRUCTIONS + '\n\n' + prompt, schema)
    assert requests[1][0] == requests[0][0]
    assert json.loads(requests[1][0].split('输入：')[-1])['background'] == payload['background']
    assert expand_schema(requests[1][1]) == schema
    assert 'ownership_schema' not in identities[0]['client']
    assert identities[1] == identities[2] and identities[0] != identities[1]
    identity = dict(identities[1]['client'])
    assert identity.pop('ownership_schema') == ownership_schema.VARIANT
    assert identity.pop('ownership_schema_adapter') == cache.code_digest(ownership_schema.__file__)
    assert identity == identities[0]['client']
    for invalid_refs in (['missing'], ['option_B']):
        invalid = deepcopy(parsed)
        invalid['option_A']['features']['background_ownership']['evidence_refs'] = invalid_refs
        with pytest.raises(ValueError):
            background_features.parse_response(json.dumps(invalid), payload)


def test_only_reason_bearing_clients_change(config, clients, monkeypatch, tmp_path):
    def initialize(judge, frozen, directory, *args, **kwargs):
        judge.config = frozen
        judge.feature_client = object()
    monkeypatch.setattr(ownership.GBDTJudge, '__init__', initialize)
    judge = ownership_schema.SharedEvidenceOwnershipJudge(config, tmp_path)
    assert type(judge.ownership_client) is ownership_schema._SharedEvidencePolicyClient
    assert type(judge.verification_client) is ownership_schema._SharedEvidencePolicyClient
    assert type(judge.context_client) is ownership._PolicyClient
    assert judge.context_client.cache_identity() == ownership._PolicyClient(clients, 'context').cache_identity()
    assert judge.ownership_client.config == judge.context_client.config == judge.verification_client.config
    assert judge.context_client.config['reasoning_effort'] == 'medium'
    assert judge.probability_a.__func__ is ownership.OwnershipJudge.probability_a
    assert judge._extract_stage.__func__ is ownership.OwnershipJudge._extract_stage
    with pytest.raises(ConfigError):
        ownership_schema._SharedEvidencePolicyClient(clients, 'context')


@pytest.mark.parametrize('change', [
    {'ownership_schema': None}, {'ownership_schema': ''}, {'ownership_schema': 'unknown'},
    {'ownership_output': None}, {'mode': 'pairwise_llm'}, {'decision_policy': 'lr_only'},
    {'ownership_correction': ownership.POLICY}, {'feature_channel': 'identity'},
    {'contribution_correction': None},
])
def test_invalid_config_is_rejected_before_initialization(config, change, tmp_path):
    config.update(change)
    with pytest.raises(ConfigError):
        ownership_schema.SharedEvidenceOwnershipJudge(config, tmp_path)


@pytest.mark.parametrize('with_output', [False, True])
@pytest.mark.parametrize('with_background', [False, True])
def test_source_overlay_is_explicit_and_does_not_mutate(config, with_output, with_background):
    omitted = {'ownership_schema'}
    if not with_output:
        omitted.add('ownership_output')
    if not with_background:
        omitted.update(('background', 'share_ref', 'share_sha256'))
    source = {key: value for key, value in config.items() if key not in omitted}
    original = deepcopy(source)
    background.require_source_config(config, source)
    background.require_source_config(config, config)
    assert source == original


@pytest.mark.parametrize('change', [
    {'llm': {'model': 'different'}}, {'runtime_sha256': 'different'},
    {'feature_llm': {'reasoning_effort': 'low'}}, {'ownership_schema': ''},
])
def test_source_overlay_does_not_allow_other_changes(config, change):
    source = {key: value for key, value in config.items() if key != 'ownership_schema'}
    config.update(change)
    with pytest.raises(ConfigError):
        background.require_source_config(config, source)


def test_factory_selects_only_the_explicit_variant(config, monkeypatch, tmp_path):
    from src.iteration import shares
    monkeypatch.setattr(shares, 'require_runtime', lambda config: None)
    monkeypatch.setattr(codex_transport, 'install', lambda: None)
    monkeypatch.setattr(ownership_schema, 'SharedEvidenceOwnershipJudge', lambda *args: 'shared')
    monkeypatch.setattr(ownership_output, 'CompactOwnershipJudge', lambda *args: 'compact')
    assert factory._build_judge({}, {'config': config, 'dir': tmp_path}) == 'shared'
    config.pop('ownership_schema')
    assert factory._build_judge({}, {'config': config, 'dir': tmp_path}) == 'compact'
    config['ownership_schema'] = ''
    with pytest.raises(ConfigError):
        factory._build_judge({}, {'config': config, 'dir': tmp_path})
    config.pop('ownership_output')
    config['ownership_schema'] = ownership_schema.VARIANT
    with pytest.raises(ConfigError):
        factory._build_judge({}, {'config': config, 'dir': tmp_path})


def test_adapter_is_included_in_runtime_snapshots():
    path = Path(ownership_schema.__file__).resolve()
    assert path in runtime.files(path.parents[3])
