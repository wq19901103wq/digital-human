"""Context-only claim boundaries preserve the production scoring and cache paths."""
from copy import deepcopy
import json

import pytest

from src.infrastructure import cache
from src.infrastructure.config import ConfigError
from src.judge import background, codex_transport
from src.judge import judge as factory
from src.iteration import shares
from src.judge.features import background_features, context_attribution
from src.judge.scoring import ownership, ownership_context, ownership_dialogue, ownership_semantics
from tests.judge.test_judge_background_features import response
from tests.judge.test_judge_ownership_output import clients


@pytest.fixture
def config():
    return {'mode': 'rpa_corrected_pairwise', 'decision_policy': 'gbdt_only',
            'ownership_correction': ownership.VERIFIED_POLICY,
            'context_render': 'speaker_roster_v1',
            'ownership_semantics': ownership_context.VARIANT,
            'llm': {'model': 'test', 'reasoning_effort': 'low', 'codex_cli_version': 'test'}}


@pytest.mark.parametrize('stage', ['proposal', 'reply_verification'])
def test_changed_requests_are_isolated_and_same_requests_are_reused(clients, monkeypatch, stage):
    calls, identities, saved = [], [], {}
    def run(client, prompt, schema):
        calls.append((prompt, schema))
        return 'parsed'
    def memo(layer, identity, compute, **kwargs):
        identities.append(deepcopy(identity))
        key = cache.digest(identity)
        if key not in saved:
            saved[key] = compute()
        return saved[key]
    monkeypatch.setattr(ownership.CodexJudgeClient, '_run', run)
    monkeypatch.setattr(cache, 'memo', memo)
    old = ownership._PolicyClient(clients, stage)
    new = ownership_context._ContextClaimPolicyClient(clients, stage)
    blind = {'relationship': 'group', 'option_A': ['我们都堵在路上'],
             'option_B': ['等会到'], 'human_option': 'A', 'label': 'SECRET',
             'context_original': ['<context><message role="other">路上好堵</message></context>']}
    payload = background_features.build_input(blind, {'identities': [], 'facts': []})
    prompt = background_features.prompt_for(payload)
    schema = background_features.response_schema(payload)
    before = deepcopy(schema)
    assert old.run(prompt, schema) == new.run(prompt, schema) == new.run(prompt, schema) == 'parsed'
    assert calls == [(prompt, schema), (ownership_semantics.INSTRUCTIONS + '\n\n'
                     + ownership_dialogue.INSTRUCTIONS + '\n\n' + prompt, schema)]
    assert schema == before and 'SECRET' not in calls[1][0]
    assert json.loads(calls[1][0].split('输入：')[-1]) == payload
    assert identities[0] != identities[1] == identities[2]
    identity = dict(identities[1]['client'])
    assert identity.pop('ownership_semantics') == ownership_context.VARIANT
    assert identity.pop('ownership_semantics_adapter') == cache.code_digest(ownership_context.__file__)
    assert identity.pop('ownership_semantics_prompt_adapters') == {
        'personal': cache.code_digest(ownership_semantics.__file__),
        'dialogue': cache.code_digest(ownership_dialogue.__file__)}
    assert identity == identities[0]['client']


@pytest.mark.parametrize('scenario', ['shared', 'unknown', 'rejected', 'real_transfer'])
def test_base_scoring_and_verified_transfer_contract(config, clients, monkeypatch, tmp_path, scenario):
    feature_client = object()
    def initialize(judge, frozen, directory, *args, **kwargs):
        judge.config = frozen
        judge.feature_client = feature_client
        judge._check_sources = lambda: None
    monkeypatch.setattr(ownership.GBDTJudge, '__init__', initialize)
    monkeypatch.setattr(ownership.GBDTJudge, 'probability_a', lambda *args: .8)
    judge = ownership_context.ContextClaimOwnershipJudge(config, tmp_path)
    assert judge.feature_client is feature_client
    assert type(judge.context_client) is ownership._PolicyClient
    assert judge.context_client.cache_identity() == ownership._PolicyClient(clients, 'context').cache_identity()
    assert judge.ownership_client.config == judge.context_client.config == judge.verification_client.config
    assert judge.probability_a.__func__ is ownership.OwnershipJudge.probability_a
    blind = {'relationship': 'group', 'option_A': ['我也在路上'], 'option_B': ['还没出门'],
             'context_original': ['<context><message role="other">我还在路上，你呢</message></context>']}
    triggered = scenario in ('rejected', 'real_transfer')
    proposed = response()
    proposed['option_A']['attribution_checks'] = [dict(claim='合成主张',
        claim_mode='self_continuation' if triggered else 'new_claim',
        context_owner='other' if triggered else ('mixed' if scenario == 'shared' else 'unknown'),
        context_refs=['context:0:0'], alignment='owner_shift' if triggered else 'new_or_unverifiable',
        reason='合成已解析特征，仅核验执行契约，不证明模型质量')]
    verified = deepcopy(proposed)
    if scenario == 'rejected':
        verified['option_A']['attribution_checks'][0].update(
            claim_mode='new_claim', context_owner='unknown', alignment='new_or_unverifiable')
    stages = []
    def proposal(client, payload):
        stages.append('proposal')
        assert type(client) is ownership_context._ContextClaimPolicyClient
        assert payload['background'] == {'identities': [], 'facts': []}
        return proposed
    def context(client, payload):
        stages.append('context')
        assert client is judge.context_client
        assert 'option_A' not in payload and 'option_B' not in payload
        return {'context_attribution': []}
    def verification(client, payload, attribution):
        stages.append('reply_verification')
        assert type(client) is ownership_context._ContextClaimPolicyClient
        return verified
    monkeypatch.setattr(background_features, 'extract', proposal)
    monkeypatch.setattr(context_attribution, 'extract', context)
    monkeypatch.setattr(context_attribution, 'extract_replies', verification)
    assert judge.probability_a({}, blind, {}) == (0. if scenario == 'real_transfer' else .8)
    assert stages == (['proposal', 'context', 'reply_verification'] if triggered else ['proposal'])


@pytest.mark.parametrize('change', [
    {'ownership_semantics': None}, {'ownership_semantics': 'unknown'},
    {'ownership_output': 'compact_reasons_v1'}, {'ownership_schema': 'shared_evidence_refs_v1'},
    {'background': None}, {'share_ref': 's-0001'}, {'share_sha256': 'a' * 64},
    {'context_render': 'legacy'}, {'decision_policy': 'lr_only'},
    {'ownership_correction': ownership.POLICY}, {'feature_channel': None},
    {'contribution_correction': None},
])
def test_incompatible_variants_fail_before_loading(config, monkeypatch, tmp_path, change):
    monkeypatch.setattr(ownership.GBDTJudge, '__init__', lambda *args, **kwargs: pytest.fail('loaded'))
    with pytest.raises(ConfigError):
        ownership_context.ContextClaimOwnershipJudge({**config, **change}, tmp_path)


def test_context_stage_cannot_receive_reply_prompt(clients):
    with pytest.raises(ConfigError):
        ownership_context._ContextClaimPolicyClient(clients, 'context')


def test_explicit_dispatch_and_source_binding(config, monkeypatch, tmp_path):
    monkeypatch.setattr(shares, 'require_runtime', lambda config: None)
    monkeypatch.setattr(codex_transport, 'install', lambda: None)
    monkeypatch.setattr(ownership_context, 'ContextClaimOwnershipJudge', lambda *args: 'candidate')
    monkeypatch.setattr(ownership, 'OwnershipJudge', lambda *args: 'baseline')
    original = {key: value for key, value in config.items() if key != 'ownership_semantics'}
    before = deepcopy((config, original))
    background.require_source_config(config, original)
    assert (config, original) == before
    assert factory._build_judge({}, {'config': config, 'dir': tmp_path}) == 'candidate'
    assert factory._build_judge({}, {'config': original, 'dir': tmp_path}) == 'baseline'


@pytest.mark.parametrize('change', [
    {'llm': {'model': 'other'}}, {'feature_llm': {'reasoning_effort': 'high'}},
    {'runtime_sha256': 'other'}, {'scorer_file': 'other'}, {'ownership_semantics': 'unknown'},
])
def test_overlay_cannot_hide_other_changes(config, change):
    original = {key: value for key, value in config.items() if key != 'ownership_semantics'}
    with pytest.raises(ConfigError):
        background.require_source_config({**config, **change}, original)
