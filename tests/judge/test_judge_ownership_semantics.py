"""Offline contracts for the opt-in personal-claim prompt, not model quality."""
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
from src.judge.scoring import ownership, ownership_output, ownership_schema, ownership_semantics
from tests.judge.test_judge_background_features import response
from tests.judge.test_judge_ownership_output import clients, config as compact_config


@pytest.fixture
def config(compact_config):
    return {**compact_config, 'ownership_schema': ownership_schema.VARIANT,
            'ownership_semantics': ownership_semantics.VARIANT}


@pytest.mark.parametrize('stage', ['proposal', 'reply_verification'])
def test_only_semantic_prompt_and_request_identity_change(clients, monkeypatch, stage):
    blind = {'relationship': 'group', 'option_A': ['这雨下得真久'], 'option_B': ['确实'],
        'human_option': 'A', 'label': 'SECRET', 'context_original': [
            '<context><message role="other">雨还没停</message></context>']}
    wiki = {'lookup_mode': background.POLICY, 'self_identity': {
        'speaker_id': 'P1', 'role': 'self', 'name': '阿禾', 'account': 'self', 'person_id': 'self-id'},
        'identities': [], 'facts': [{'ref': 'fact:1', 'value': '完整资料' * 100}]}
    payload = background_features.build_input(blind, wiki)
    parsed = response()
    if stage == 'proposal':
        prompt = background_features.prompt_for(payload)
        schema = background_features.response_schema(payload)
        raw = json.dumps(parsed)
    else:
        staged = {**payload, 'extraction_protocol': context_attribution.VERSION,
                  'context_attribution': []}
        prompt = background_features.prompt_for(staged, precomputed_context=True)
        schema = background_features._object({key: value for key, value in
            background_features.response_schema(payload)['properties'].items()
            if key != 'context_attribution'})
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
    old = ownership_schema._SharedEvidencePolicyClient(clients, stage)
    candidate = ownership_semantics._PersonalClaimPolicyClient(clients, stage)
    def extract(client):
        if stage == 'proposal':
            return background_features.extract(client, payload)
        return context_attribution.extract_replies(client, payload, {'context_attribution': []})
    assert extract(old) == extract(candidate) == extract(candidate) == parsed
    assert len(requests) == 2
    assert requests[0] == (ownership_output.INSTRUCTIONS + '\n\n' + prompt,
                           ownership_schema.response_schema(schema))
    assert requests[1] == (ownership_output.INSTRUCTIONS + '\n\n' +
                           ownership_semantics.INSTRUCTIONS + '\n\n' + prompt, requests[0][1])
    assert json.loads(requests[1][0].split('输入：')[-1]) == payload | (
        {} if stage == 'proposal' else {'extraction_protocol': context_attribution.VERSION,
                                       'context_attribution': []})
    assert 'SECRET' not in requests[1][0]
    assert identities[1] == identities[2] and identities[0] != identities[1]
    identity = dict(identities[1]['client'])
    assert identity.pop('ownership_semantics') == ownership_semantics.VARIANT
    assert identity.pop('ownership_semantics_adapter') == cache.code_digest(ownership_semantics.__file__)
    assert identity == identities[0]['client']
    invalid = deepcopy(parsed)
    invalid['option_A']['features']['background_ownership']['evidence_refs'] = ['missing']
    with pytest.raises(ValueError):
        background_features.parse_response(json.dumps(invalid), payload)


@pytest.mark.parametrize('boundary', [
    '原消息由谁发送', '个人经历、既有行为、承诺或身份关系',
    '原句先由他人发送、措辞相同、省略主语或没有引号都不能单独构成依据',
    '公共状态、共同可观察事实、一般评价', '共同群体身份可以同时包含本人和他人',
    '不把未知当错误，也不自动判 supported',
    '不要求证明现实中两人绝无相似经历', '也不得因出现“我们”或附和语气就豁免',
])
def test_prompt_declares_general_boundary_without_saved_cases(boundary):
    assert boundary in ownership_semantics.INSTRUCTIONS


@pytest.mark.parametrize('claim_mode,owner,alignment', [
    ('new_claim', 'unknown', 'new_or_unverifiable'),
    ('other_reference', 'other', 'consistent'),
    ('quotation', 'other', 'consistent'),
    ('self_continuation', 'mixed', 'new_or_unverifiable'),
    ('self_continuation', 'other', 'owner_shift'),
])
def test_stubbed_semantics_preserve_stage_flow_and_personal_transfer(
        config, clients, monkeypatch, tmp_path, claim_mode, owner, alignment):
    def initialize(judge, frozen, directory, *args, **kwargs):
        judge.config = frozen
        judge.feature_client = object()
        judge._check_sources = lambda: None
    monkeypatch.setattr(ownership.GBDTJudge, '__init__', initialize)
    monkeypatch.setattr(ownership.GBDTJudge, 'probability_a', lambda *args: .8)
    judge = ownership_semantics.PersonalClaimOwnershipJudge(config, tmp_path)
    assert type(judge.context_client) is ownership._PolicyClient
    assert judge.context_client.cache_identity() == ownership._PolicyClient(clients, 'context').cache_identity()
    assert judge.ownership_client.config == judge.verification_client.config == judge.context_client.config
    assert judge.context_client.config['reasoning_effort'] == 'medium'
    assert judge.probability_a.__func__ is ownership.OwnershipJudge.probability_a
    assert judge._extract_stage.__func__ is ownership.OwnershipJudge._extract_stage
    blind = {'relationship': 'group', 'option_A': ['那是我负责的'], 'option_B': ['是你负责的吗'],
        'context_original': ['<context><message role="other">那次由我负责</message></context>'],
        'background': {'identities': [], 'facts': [], 'self_identity': {'name': '阿禾'}}}
    proposed = response()
    proposed['option_A']['attribution_checks'] = [dict(claim='那是我负责的',
        claim_mode=claim_mode, context_owner=owner, alignment=alignment,
        context_refs=['context:0:0'], reason='合成的已解析语义，仅测试流程')]
    stages = []
    def proposal(client, payload):
        stages.append('proposal')
        assert type(client) is ownership_semantics._PersonalClaimPolicyClient
        assert payload['background'] == blind['background']
        return proposed
    def context(client, payload):
        stages.append('context')
        assert client is judge.context_client
        assert 'option_A' not in payload and 'option_B' not in payload
        return {'context_attribution': []}
    def verification(client, payload, attribution):
        stages.append('reply_verification')
        assert type(client) is ownership_semantics._PersonalClaimPolicyClient
        return deepcopy(proposed)
    monkeypatch.setattr(background_features, 'extract', proposal)
    monkeypatch.setattr(context_attribution, 'extract', context)
    monkeypatch.setattr(context_attribution, 'extract_replies', verification)
    triggered = alignment == 'owner_shift'
    assert judge.probability_a({}, blind, {}) == (0 if triggered else .8)
    assert stages == (['proposal', 'context', 'reply_verification'] if triggered else ['proposal'])


@pytest.mark.parametrize('change', [
    {'ownership_semantics': None}, {'ownership_semantics': ''}, {'ownership_semantics': 'unknown'},
    {'background': None}, {'context_render': 'legacy'}, {'ownership_schema': None},
    {'ownership_output': None}, {'ownership_correction': ownership.POLICY},
    {'feature_channel': 'identity'}, {'contribution_correction': None},
])
def test_invalid_config_is_rejected_before_initialization(config, change, tmp_path):
    config.update(change)
    with pytest.raises(ConfigError):
        ownership_semantics.PersonalClaimOwnershipJudge(config, tmp_path)


def test_context_cannot_use_personal_claim_prompt(clients):
    with pytest.raises(ConfigError):
        ownership_semantics._PersonalClaimPolicyClient(clients, 'context')


def test_source_overlay_is_explicit_without_changing_other_inputs(config):
    source = {key: value for key, value in config.items() if key != 'ownership_semantics'}
    original = deepcopy(source)
    background.require_source_config(config, source)
    background.require_source_config(config, config)
    assert source == original


@pytest.mark.parametrize('change', [
    {'background': None},
    {'llm': {'model': 'different'}}, {'feature_llm': {'reasoning_effort': 'low'}},
    {'runtime_sha256': 'different'}, {'ownership_semantics': 'unknown'},
])
def test_semantic_overlay_does_not_allow_unrelated_source_changes(config, change):
    source = {key: value for key, value in config.items() if key != 'ownership_semantics'}
    config.update(change)
    with pytest.raises(ConfigError):
        background.require_source_config(config, source)


def test_factory_dispatch_requires_explicit_valid_selector(config, monkeypatch, tmp_path):
    from src.iteration import shares
    monkeypatch.setattr(shares, 'require_runtime', lambda config: None)
    monkeypatch.setattr(codex_transport, 'install', lambda: None)
    monkeypatch.setattr(ownership_semantics, 'PersonalClaimOwnershipJudge', lambda *args: 'personal')
    monkeypatch.setattr(ownership_schema, 'SharedEvidenceOwnershipJudge', lambda *args: 'shared')
    assert factory._build_judge({}, {'config': config, 'dir': tmp_path}) == 'personal'
    config.pop('ownership_semantics')
    assert factory._build_judge({}, {'config': config, 'dir': tmp_path}) == 'shared'
    config['ownership_semantics'] = ''
    with pytest.raises(ConfigError):
        factory._build_judge({}, {'config': config, 'dir': tmp_path})


def test_variant_source_is_frozen_in_runtime_snapshots():
    path = Path(ownership_semantics.__file__).resolve()
    assert path in runtime.files(path.parents[3])
