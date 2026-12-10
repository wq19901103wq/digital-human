"""Dialogue grounding changes only the two reply-aware ownership prompts."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from src.infrastructure import cache
from src.infrastructure.config import ConfigError, ROOT
from src.iteration import runtime, shares
from src.judge import background, codex_transport
from src.judge import judge as factory
from src.judge.features import background_features, context_attribution
from src.judge.scoring import ownership, ownership_dialogue, ownership_schema, ownership_semantics
from tests.judge.test_judge_background_features import response
from tests.judge.test_judge_ownership_output import clients, config as compact_config
from tests.judge.test_judge_ownership_semantics import config as personal_config


@pytest.fixture
def config(personal_config):
    return {**personal_config, 'ownership_semantics': ownership_dialogue.VARIANT}


def blind_case():
    return {'relationship': 'group', 'option_A': ['候车区，等检票'],
            'option_B': ['我还没出门'], 'context_original': [
                '<context>\n<message role="other">P2：候车区，等检票</message>\n'
                '<message role="other">P2：P1，你到哪了？</message>\n</context>'],
            'background': {'self_identity': {'speaker_id': 'P1', 'role': 'self',
                'name': '阿禾', 'account': 'self', 'person_id': 'self-id'},
                'identities': [{'id': 'self-id', 'name': '阿禾'}],
                'facts': [{'ref': 'self-work', 'subject_id': 'self-id', 'value': '示例职业'}]}}


@pytest.mark.parametrize('stage', ['proposal', 'reply_verification'])
def test_request_prompt_schema_and_cache_boundaries(clients, monkeypatch, stage):
    requests, identities, stored = [], [], {}
    def run(client, prompt, schema):
        requests.append((prompt, schema))
        return 'parsed'
    def memo(layer, identity, compute, **kwargs):
        identities.append(deepcopy(identity))
        key = cache.digest(identity)
        if key not in stored:
            stored[key] = compute()
        return stored[key]
    monkeypatch.setattr(ownership.CodexJudgeClient, '_run', run)
    monkeypatch.setattr(cache, 'memo', memo)
    payload = background_features.build_input(blind_case(), blind_case()['background'])
    prompt = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    schema = {'type': 'object', 'properties': {'result': {'type': 'string'}}}
    original_schema = deepcopy(schema)
    previous = ownership_semantics._PersonalClaimPolicyClient(clients, stage)
    candidate = ownership_dialogue._DialogueClaimPolicyClient(clients, stage)
    assert previous.run(prompt, schema) == candidate.run(prompt, schema) == 'parsed'
    assert candidate.run(prompt, schema) == 'parsed'
    assert len(requests) == 2 and identities[1] == identities[2]
    assert identities[0] != identities[1]
    assert requests[1] == (requests[0][0].replace(
        ownership_semantics.INSTRUCTIONS + '\n\n', ownership_semantics.INSTRUCTIONS
        + '\n\n' + ownership_dialogue.INSTRUCTIONS + '\n\n', 1), requests[0][1])
    assert schema == original_schema and prompt in requests[1][0]
    identity = dict(identities[1]['client'])
    assert identity.pop('ownership_semantics') == ownership_dialogue.VARIANT
    assert identity.pop('ownership_semantics_adapter') == cache.code_digest(ownership_dialogue.__file__)
    assert identity.pop('ownership_semantics_base_adapter') == cache.code_digest(ownership_semantics.__file__)
    previous_identity = dict(identities[0]['client'])
    assert previous_identity.pop('ownership_semantics') == ownership_semantics.VARIANT
    assert previous_identity.pop('ownership_semantics_adapter') == cache.code_digest(ownership_semantics.__file__)
    assert identity == previous_identity


@pytest.mark.parametrize('boundary', [
    '根据提问对象、指代、时间和具体事件', '本人当前的新陈述', '地点、行进和普通状态可以多人共有',
    'new_claim / new_or_unverifiable', 'unknown 或 mixed', '时间推进、位置粒度和正常状态更新',
    '上文那一具体事件或角色并换了主体', '不要求证明现实里两人绝无相似经历',
    '不能用提案标签或同句来源循环证明冒用', '不改变其他特征、纠正条件或核验次数',
])
def test_general_prompt_boundaries(boundary):
    assert boundary in ownership_dialogue.INSTRUCTIONS


@pytest.mark.parametrize('scenario', [
    'new_shared_state', 'uncertain_shared_state', 'rejected_transfer', 'confirmed_personal_event',
])
def test_stubbed_decisions_preserve_new_claims_and_real_transfer(
        config, clients, monkeypatch, tmp_path, scenario):
    feature_client = object()
    def initialize(judge, frozen, directory, *args, **kwargs):
        judge.config = frozen
        judge.feature_client = feature_client
        judge._check_sources = lambda: None
    monkeypatch.setattr(ownership.GBDTJudge, '__init__', initialize)
    monkeypatch.setattr(ownership.GBDTJudge, 'probability_a', lambda *args: .8)
    judge = ownership_dialogue.DialogueClaimOwnershipJudge(config, tmp_path)
    assert judge.feature_client is feature_client
    assert type(judge.context_client) is ownership._PolicyClient
    assert judge.context_client.cache_identity() == ownership._PolicyClient(clients, 'context').cache_identity()
    assert judge.probability_a.__func__ is ownership.OwnershipJudge.probability_a
    assert judge._extract_stage.__func__ is ownership.OwnershipJudge._extract_stage
    blind = blind_case()
    triggered = scenario in ('rejected_transfer', 'confirmed_personal_event')
    if scenario == 'confirmed_personal_event':
        blind['context_original'] = [
            '<context>\n<message role="other">P2：我去年签了那份海外调任合同</message>\n'
            '<message role="other">P2：你也调过去了吗？</message>\n</context>']
        blind['option_A'] = ['我去年签的那份海外调任合同还在呢']
        blind['option_B'] = ['我没调过去']
    proposed = response()
    proposed['option_A']['attribution_checks'] = [dict(claim=blind['option_A'][0],
        claim_mode='self_continuation' if triggered else 'new_claim',
        context_owner='other' if triggered else ('unknown' if scenario == 'uncertain_shared_state' else 'self'),
        context_refs=['context:0:0'],
        alignment='owner_shift' if triggered else 'new_or_unverifiable', reason='合成归属证据')]
    verified = deepcopy(proposed)
    if scenario == 'rejected_transfer':
        verified['option_A']['attribution_checks'][0].update(
            claim_mode='new_claim', context_owner='unknown', alignment='new_or_unverifiable')
    stages = []
    def proposal(client, payload):
        stages.append('proposal')
        assert type(client) is ownership_dialogue._DialogueClaimPolicyClient
        assert payload['background'] == blind['background']
        return proposed
    def context(client, payload):
        stages.append('context')
        assert type(client) is ownership._PolicyClient
        assert 'option_A' not in payload and 'option_B' not in payload
        return {'context_attribution': []}
    def verification(client, payload, attribution):
        stages.append('reply_verification')
        assert type(client) is ownership_dialogue._DialogueClaimPolicyClient
        assert payload['background'] == blind['background']
        return verified
    monkeypatch.setattr(background_features, 'extract', proposal)
    monkeypatch.setattr(context_attribution, 'extract', context)
    monkeypatch.setattr(context_attribution, 'extract_replies', verification)
    result = judge.probability_a({}, blind, {})
    assert result == (0. if scenario == 'confirmed_personal_event' else .8)
    assert stages == (['proposal', 'context', 'reply_verification'] if triggered else ['proposal'])


@pytest.mark.parametrize('change', [
    {'ownership_semantics': None}, {'ownership_semantics': ''}, {'ownership_semantics': 'unknown'},
    {'ownership_schema': 'unknown'}, {'ownership_output': 'unknown'}, {'background': None},
    {'context_render': 'legacy'}, {'decision_policy': 'lr_only'},
    {'ownership_correction': ownership.POLICY}, {'feature_channel': 'other'},
])
def test_invalid_conditions_are_rejected_before_loading(config, monkeypatch, tmp_path, change):
    monkeypatch.setattr(ownership.GBDTJudge, '__init__', lambda *args, **kwargs: pytest.fail('loaded'))
    with pytest.raises(ConfigError):
        ownership_dialogue.DialogueClaimOwnershipJudge({**config, **change}, tmp_path)


def test_context_stage_cannot_receive_dialogue_prompt(clients):
    with pytest.raises(ConfigError):
        ownership_dialogue._DialogueClaimPolicyClient(clients, 'context')


def test_factory_dispatch_is_explicit(config, personal_config, monkeypatch, tmp_path):
    monkeypatch.setattr(shares, 'require_runtime', lambda config: None)
    monkeypatch.setattr(codex_transport, 'install', lambda: None)
    monkeypatch.setattr(ownership_dialogue, 'DialogueClaimOwnershipJudge', lambda *args: 'dialogue')
    monkeypatch.setattr(ownership_semantics, 'PersonalClaimOwnershipJudge', lambda *args: 'personal')
    monkeypatch.setattr(ownership_schema, 'SharedEvidenceOwnershipJudge', lambda *args: 'shared')
    assert factory._build_judge({}, {'config': config, 'dir': tmp_path}) == 'dialogue'
    assert factory._build_judge({}, {'config': personal_config, 'dir': tmp_path}) == 'personal'
    without = {key: value for key, value in config.items() if key != 'ownership_semantics'}
    assert factory._build_judge({}, {'config': without, 'dir': tmp_path}) == 'shared'
    with pytest.raises(ConfigError):
        factory._build_judge({}, {'config': {**config, 'ownership_semantics': 'unknown'}, 'dir': tmp_path})


def test_source_overlay_does_not_mutate_inputs(config):
    source = {key: value for key, value in config.items() if key != 'ownership_semantics'}
    saved = deepcopy((config, source))
    background.require_source_config(config, source)
    assert (config, source) == saved


@pytest.mark.parametrize('change', [
    {'llm': {'model': 'different'}}, {'scorer_file': 'different.json'},
    {'runtime_sha256': 'different'}, {'ownership_semantics': 'unknown'},
])
def test_source_overlay_does_not_hide_unrelated_changes(config, change):
    source = {key: value for key, value in config.items() if key != 'ownership_semantics'}
    with pytest.raises(ConfigError):
        background.require_source_config({**config, **change}, source)


def test_dialogue_module_is_in_runtime_snapshot():
    assert Path(ownership_dialogue.__file__).resolve() in runtime.files(ROOT)
