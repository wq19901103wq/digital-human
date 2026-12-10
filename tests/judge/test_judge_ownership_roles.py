"""Decision-only role corrections preserve old requests and uncertain claims."""
from copy import deepcopy
from pathlib import Path

import pytest

from src.infrastructure import cache
from src.infrastructure.config import ConfigError, ROOT
from src.iteration import runtime, shares
from src.judge import background, codex_transport
from src.judge import judge as factory
from src.judge.diagnostics import ownership_report
from src.judge.features import background_features, context_attribution
from src.judge.scoring import ownership, ownership_dialogue, ownership_roles, ownership_schema
from tests.judge.test_judge_background_features import response
from tests.judge.test_judge_ownership_output import clients, config as compact_config
from tests.judge.test_ownership_report import verified_observation


@pytest.fixture
def config(compact_config):
    return {**compact_config, 'ownership_schema': ownership_schema.VARIANT,
            'ownership_semantics': ownership_dialogue.VARIANT,
            'ownership_role_correction': ownership_roles.VARIANT}


@pytest.fixture
def blind():
    return {'relationship': 'group', 'option_A': ['还在，听说很忙'],
            'option_B': ['不知道，得问阿禾'], 'context_original': [
                'P1=本人，阿禾',
                '<context><message role="other">P2：那位朋友还在原部门吗？</message></context>'],
            'background': dict(lookup_mode='judge_self_wiki_v1',
                self_identity=dict(speaker_id='P1', role='self', name='阿禾',
                                   account='self', person_id='self-id'),
                identities=[], facts=[]),
            'human_option': 'A', 'case_id': 'SECRET', 'human_reply': ['SECRET']}


@pytest.fixture
def payload(blind):
    return background_features.build_input(blind, blind['background'])


def role_evidence(payload, option='option_B', ref=None):
    parsed = response()
    ref = ref or payload['context'][0]['ref']
    for feature in ownership_roles.ROLE_FEATURES:
        parsed[option]['features'][feature] = dict(
            state='contradicted' if feature == 'entity_reference' else 'unsupported',
            evidence_refs=[ref], reason='明确实体与回复角色错位')
    return parsed


def owner_evidence(payload, option='option_B'):
    parsed = response()
    ref = next(row['ref'] for row in payload['context'] if row['role'] == 'other')
    parsed[option]['attribution_checks'] = [dict(claim='我去过',
        claim_mode='self_continuation', context_owner='other', context_refs=[ref],
        alignment='owner_shift', reason='冒接其他人的个人经历')]
    return parsed


@pytest.mark.parametrize('option, expected', [('option_A', 0.), ('option_B', 1.)])
def test_confirmed_role_conflict_is_symmetric_and_old_rule_stays_unchanged(payload, option, expected):
    parsed = role_evidence(payload, option)
    saved = deepcopy((parsed, payload))
    assert ownership.decide_verified(.48, parsed, None, payload)[0] == .48
    result, decision = ownership_roles.decide_verified(.48, parsed, deepcopy(parsed), payload)
    assert result == expected
    assert decision['triggered'] and decision['verification_status'] == 'confirmed'
    assert decision['flags'][option][0]['feature'] == ownership_roles.ROLE_FEATURE
    assert (parsed, payload) == saved


@pytest.mark.parametrize('feature, state', [
    ('entity_reference', 'unknown'), ('entity_reference', 'unsupported'),
    ('entity_reference', 'supported'), ('entity_reference', 'not_applicable'),
    ('delegation_topic_fit', 'unknown'), ('delegation_topic_fit', 'supported'),
    ('delegation_topic_fit', 'not_applicable'), ('discourse_role_consistency', 'unknown'),
    ('discourse_role_consistency', 'supported'), ('discourse_role_consistency', 'not_applicable'),
])
def test_weak_or_unrelated_conflicts_do_not_trigger(payload, feature, state):
    parsed = role_evidence(payload)
    parsed['option_B']['features'][feature]['state'] = state
    result, decision = ownership_roles.decide_verified(.8, parsed, None, payload)
    assert result == .8 and decision['verification_status'] == 'not_required'


@pytest.mark.parametrize('scenario', ['option_only', 'disjoint_refs', 'missing_identity', 'both_sides'])
def test_missing_grounding_and_two_sided_conflicts_preserve_base(payload, scenario):
    parsed = role_evidence(payload)
    if scenario == 'option_only':
        parsed = role_evidence(payload, ref='option_B')
    elif scenario == 'disjoint_refs':
        parsed['option_B']['features']['discourse_role_consistency']['evidence_refs'] = [
            payload['context'][1]['ref']]
    elif scenario == 'missing_identity':
        payload['background'].pop('self_identity')
    else:
        parsed['option_A'] = deepcopy(parsed['option_B'])
    result, decision = ownership_roles.decide_verified(.8, parsed, None, payload)
    assert result == .8 and not decision['triggered']


@pytest.mark.parametrize('option_a, option_b', [
    (['比如？'], ['哪几家啊']), (['你多少分'], ['差多少分啊']),
    (['候车区，等检票'], ['还没出门']), (['他说“得问阿禾”'], ['阿禾本人在此']),
    (['我也可以帮忙'], ['以后我帮你问']), (['问朋友吧'], ['阿禾是我，开个玩笑']),
])
def test_normal_expression_without_explicit_structured_conflict_is_not_overridden(
        payload, option_a, option_b):
    payload.update(option_A=option_a, option_B=option_b)
    result, decision = ownership_roles.decide_verified(.63, response(), None, payload)
    assert result == .63 and not decision['triggered']


@pytest.mark.parametrize('scenario', ['withdrawn', 'opposite', 'both', 'different_anchor', 'different_kind'])
def test_verification_must_confirm_same_kind_side_and_context_anchor(payload, scenario):
    proposed = role_evidence(payload)
    verified = deepcopy(proposed)
    if scenario == 'withdrawn':
        verified = response()
    elif scenario == 'opposite':
        verified = role_evidence(payload, 'option_A')
    elif scenario == 'both':
        verified['option_A'] = deepcopy(verified['option_B'])
    elif scenario == 'different_anchor':
        verified = role_evidence(payload, ref=payload['context'][1]['ref'])
    else:
        verified = owner_evidence(payload)
    result, decision = ownership_roles.decide_verified(.8, proposed, verified, payload)
    assert result == .8 and decision['verification_status'] == 'rejected'
    assert not any(decision['flags'].values())


def test_old_ownership_correction_is_preserved_without_cross_kind_confirmation(payload):
    proposed = owner_evidence(payload)
    assert ownership_roles.decide_verified(.8, proposed, proposed, payload)[0] == 1.
    assert ownership_roles.decide_verified(.8, proposed, role_evidence(payload), payload)[0] == .8
    with pytest.raises(ValueError, match='独立核验'):
        ownership_roles.decide_verified(.8, role_evidence(payload), None, payload)


@pytest.fixture
def initialized(config, clients, monkeypatch, tmp_path):
    def initialize(judge, frozen, directory, *args, **kwargs):
        judge.config = frozen
        judge.feature_client = object()
        judge._check_sources = lambda: None
    monkeypatch.setattr(ownership.GBDTJudge, '__init__', initialize)
    monkeypatch.setattr(ownership.GBDTJudge, 'probability_a', lambda *args: .48)
    return ownership_roles.RoleVerifiedOwnershipJudge(config, tmp_path)


def test_all_request_clients_and_exact_cache_keys_are_unchanged(
        initialized, config, clients, monkeypatch, tmp_path):
    previous_config = {key: value for key, value in config.items() if key != 'ownership_role_correction'}
    previous = ownership_dialogue.DialogueClaimOwnershipJudge(previous_config, tmp_path)
    requests, identities, stored = [], [], {}
    def run(client, prompt, schema):
        requests.append((prompt, schema))
        return 'cached extraction'
    def memo(layer, identity, compute, **kwargs):
        identities.append(deepcopy(identity))
        key = cache.digest(identity)
        if key not in stored:
            stored[key] = compute()
        return stored[key]
    monkeypatch.setattr(ownership.CodexJudgeClient, '_run', run)
    monkeypatch.setattr(cache, 'memo', memo)
    for name in ('ownership_client', 'context_client', 'verification_client'):
        original, candidate = getattr(previous, name), getattr(initialized, name)
        assert type(candidate) is type(original)
        assert candidate.cache_identity() == original.cache_identity()
        assert original.run('same input', {'type': 'object'}) == 'cached extraction'
        assert candidate.run('same input', {'type': 'object'}) == 'cached extraction'
        assert identities[-1] == identities[-2]
    assert len(requests) == 3


@pytest.mark.parametrize('scenario', ['role', 'ownership', 'withdrawn', 'none', 'both'])
def test_runtime_uses_only_existing_stages_and_keeps_background_and_blinding(
        initialized, blind, payload, monkeypatch, scenario):
    proposed = (owner_evidence(payload) if scenario == 'ownership' else
                response() if scenario == 'none' else role_evidence(payload))
    if scenario == 'both':
        proposed['option_A'] = deepcopy(proposed['option_B'])
    verified = response() if scenario == 'withdrawn' else deepcopy(proposed)
    stages, notes = [], []
    def proposal(client, submitted):
        stages.append('proposal')
        assert submitted == payload and 'SECRET' not in str(submitted)
        return proposed
    def context(client, submitted):
        stages.append('context')
        assert submitted == context_attribution.build_input(payload)
        assert submitted['self_identity'] == blind['background']['self_identity']
        assert 'option_A' not in submitted and 'option_B' not in submitted
        return {'context_attribution': []}
    def verification(client, submitted, attribution):
        stages.append('reply_verification')
        assert submitted == payload and attribution == {'context_attribution': []}
        return verified
    monkeypatch.setattr(background_features, 'extract', proposal)
    monkeypatch.setattr(context_attribution, 'extract', context)
    monkeypatch.setattr(context_attribution, 'extract_replies', verification)
    monkeypatch.setattr(ownership_roles.tracing, 'note', lambda kind, data: notes.append((kind, data)))
    result = initialized.probability_a({}, blind, {})
    assert result == (1. if scenario in {'role', 'ownership'} else .48)
    assert stages == (['proposal'] if scenario in {'none', 'both'} else
                      ['proposal', 'context', 'reply_verification'])
    assert notes[0][1]['decision']['policy'] == ownership_roles.VARIANT


@pytest.mark.parametrize('failed_stage', ['proposal', 'context', 'reply_verification'])
def test_stage_failures_propagate_instead_of_becoming_a_base_score(
        initialized, blind, payload, monkeypatch, failed_stage):
    stages = []
    def extract(stage, result):
        stages.append(stage)
        if stage == failed_stage:
            raise RuntimeError('failed extraction')
        return result
    monkeypatch.setattr(background_features, 'extract',
        lambda *args: extract('proposal', role_evidence(payload)))
    monkeypatch.setattr(context_attribution, 'extract',
        lambda *args: extract('context', {'context_attribution': []}))
    monkeypatch.setattr(context_attribution, 'extract_replies',
        lambda *args: extract('reply_verification', role_evidence(payload)))
    with pytest.raises(RuntimeError, match='failed extraction'):
        initialized.probability_a({}, blind, {})
    assert stages[-1] == failed_stage


@pytest.mark.parametrize('change', [
    {'ownership_role_correction': None}, {'ownership_role_correction': 'unknown'},
    {'ownership_semantics': 'personal_claim_boundary_v1'}, {'background': None},
    {'ownership_correction': ownership.POLICY}, {'decision_policy': 'lr_only'},
])
def test_invalid_policy_is_rejected_before_loading(config, change, monkeypatch, tmp_path):
    monkeypatch.setattr(ownership.GBDTJudge, '__init__', lambda *args: pytest.fail('loaded'))
    with pytest.raises(ConfigError):
        ownership_roles.RoleVerifiedOwnershipJudge({**config, **change}, tmp_path)


def test_factory_and_source_overlay_are_explicit_and_do_not_mutate(config, monkeypatch, tmp_path):
    source = {key: value for key, value in config.items() if key != 'ownership_role_correction'}
    saved = deepcopy((config, source))
    background.require_source_config(config, source)
    assert (config, source) == saved
    monkeypatch.setattr(shares, 'require_runtime', lambda config: None)
    monkeypatch.setattr(codex_transport, 'install', lambda: None)
    monkeypatch.setattr(ownership_roles, 'RoleVerifiedOwnershipJudge', lambda *args: 'roles')
    monkeypatch.setattr(ownership_dialogue, 'DialogueClaimOwnershipJudge', lambda *args: 'dialogue')
    assert factory._build_judge({}, {'config': config, 'dir': tmp_path}) == 'roles'
    assert factory._build_judge({}, {'config': source, 'dir': tmp_path}) == 'dialogue'
    with pytest.raises(ConfigError):
        factory._build_judge({}, {'config': {**config, 'ownership_role_correction': 'unknown'},
                                  'dir': tmp_path})


@pytest.mark.parametrize('change', [
    {'scorer_file': 'different'}, {'runtime_sha256': 'different'},
    {'llm': {'model': 'different'}}, {'ownership_role_correction': 'unknown'},
])
def test_source_overlay_cannot_hide_other_changes(config, change):
    source = {key: value for key, value in config.items() if key != 'ownership_role_correction'}
    with pytest.raises(ConfigError):
        background.require_source_config({**config, **change}, source)


def test_saved_role_decision_is_recomputed_by_existing_report():
    operation = verified_observation('confirmed', with_background=True,
        output_variant='shared_evidence_refs_v1', semantic_variant='dialogue_claim_boundary_v1')
    data = operation['events'][1]['data']
    for parsed in (data['parsed'], data['verified']):
        parsed['option_A'] = role_evidence(data['input'], 'option_A')['option_A']
    _, data['decision'] = ownership_roles.decide_verified(.8, data['parsed'], data['verified'], data['input'])
    result = ownership_report._observation(operation)
    assert result['verification_status'] == 'confirmed'
    data['decision']['probability_a'] = .8
    with pytest.raises(ValueError, match='recomputation'):
        ownership_report._observation(operation)


def test_role_module_is_frozen_with_runtime():
    assert Path(ownership_roles.__file__).resolve() in runtime.files(ROOT)
