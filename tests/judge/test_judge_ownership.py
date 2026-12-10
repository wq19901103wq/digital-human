"""General attribution correction; no diagnostic case IDs or names."""
from copy import deepcopy
import json

import pytest

from src.infrastructure.config import ConfigError
from src.infrastructure import cache
from src.infrastructure import tracing
from src.judge.features import background_features
from src.judge.features import context_attribution
from src.judge.scoring import ownership
from src.judge.scoring.ownership import POLICY
from src.judge.scoring.ownership import VERIFIED_POLICY
from src.judge.scoring.ownership import decide
from src.judge.scoring.ownership import decide_verified
from src.judge.scoring.ownership import validate_policy
from src.judge.features.background_features import build_input


def evidence():
    return {'option_A': {'attribution_checks': [{
        'claim_mode': 'self_continuation', 'context_owner': 'other',
        'alignment': 'owner_shift', 'context_refs': ['context:0:0']}]},
        'option_B': {'attribution_checks': []}}


PAYLOAD = {'context': [{'ref': 'context:0:0', 'role': 'other'},
                       {'ref': 'context:0:1', 'role': 'self'}]}


def test_correction_is_symmetric_and_keeps_base_evidence():
    parsed = evidence()
    score, audit = decide(.8, parsed, PAYLOAD)
    assert score == 0 and audit['triggered'] and audit['base_probability_a'] == .8
    flipped = {'option_A': parsed['option_B'], 'option_B': parsed['option_A']}
    assert decide(.2, flipped, PAYLOAD)[0] == 1


@pytest.mark.parametrize('change', [
    {'claim_mode': 'quotation'}, {'claim_mode': 'new_claim'},
    {'claim_mode': 'new_commitment'}, {'context_owner': 'mixed'},
    {'context_owner': 'unknown'}, {'alignment': 'stance_reversal'},
    {'context_refs': []}, {'context_refs': ['missing']},
    {'context_refs': ['context:0:0', 'context:0:1']},
])
def test_ambiguous_or_different_error_preserves_base(change):
    parsed = evidence()
    parsed['option_A']['attribution_checks'][0].update(change)
    assert decide(.8, parsed, PAYLOAD)[0] == .8


def test_both_flags_preserve_base():
    parsed = evidence()
    parsed['option_B'] = deepcopy(parsed['option_A'])
    assert decide(.8, parsed, PAYLOAD)[0] == .8


def test_input_excludes_answers_metadata_and_distinguishes_roles():
    payload = build_input({'relationship': 'group', 'option_A': ['A'], 'option_B': ['B'],
        'human_option': 'B', 'case_id': 'diagnostic', 'correct_answer': 'secret',
        'context_original': ['<context><message role="other">Someone</message>'
                             '<message role="self">Me</message></context>']},
        {'identities': [], 'facts': []})
    assert not {'human_option', 'case_id', 'correct_answer'} & payload.keys()
    assert [r['role'] for r in payload['context']] == ['other', 'self']
    validate_policy(POLICY)
    with pytest.raises(ConfigError):
        validate_policy('case_specific')


@pytest.mark.parametrize('side', ['option_A', 'option_B'])
def test_verified_correction_requires_the_same_unambiguous_side(side):
    proposed = evidence()
    if side == 'option_B':
        proposed = {'option_A': proposed['option_B'], 'option_B': proposed['option_A']}
    result, audit = decide_verified(.8, proposed, deepcopy(proposed), PAYLOAD)
    assert result == (0 if side == 'option_A' else 1)
    assert audit['policy'] == VERIFIED_POLICY and audit['triggered']
    assert audit['verification_status'] == 'confirmed'
    assert audit['proposal']['triggered'] and audit['verification']['triggered']


@pytest.mark.parametrize('change', [
    {'claim_mode': 'quotation'}, {'claim_mode': 'new_claim'},
    {'claim_mode': 'new_commitment'}, {'claim_mode': 'other_reference'},
    {'context_owner': 'unknown'}, {'alignment': 'consistent'},
    {'context_refs': []}, {'context_refs': ['context:0:1']},
])
def test_verification_retracts_proposal_and_restores_original_base(change):
    verified = evidence()
    verified['option_A']['attribution_checks'][0].update(change)
    result, audit = decide_verified(.8, evidence(), verified, PAYLOAD)
    assert result == .8 and not audit['triggered']
    assert audit['verification_status'] == 'rejected'
    assert audit['flags'] == {'option_A': [], 'option_B': []}


@pytest.mark.parametrize('reverse', [False, True])
def test_dual_or_opposite_verification_never_overrides(reverse):
    verified = evidence()
    verified['option_B'] = deepcopy(verified['option_A'])
    if reverse:
        verified['option_A']['attribution_checks'] = []
    assert decide_verified(.8, evidence(), verified, PAYLOAD)[0] == .8


def test_missing_required_verification_is_not_a_fallback():
    with pytest.raises(ValueError, match='缺少独立核验'):
        decide_verified(.8, evidence(), None, PAYLOAD)
    proposed = evidence()
    proposed['option_B'] = deepcopy(proposed['option_A'])
    result, audit = decide_verified(.8, proposed, None, PAYLOAD)
    assert result == .8 and audit['verification_status'] == 'not_required'


def test_policy_and_stage_are_in_the_actual_request_cache_key(monkeypatch):
    identities = []
    config = dict(model='test', reasoning_effort='medium', codex_cli_version='test')
    monkeypatch.setattr(ownership.CodexJudgeClient, '__init__',
                        lambda self, config: setattr(self, 'config', config))
    monkeypatch.setattr(ownership.CodexJudgeClient, '_run', lambda *args: 'parsed')
    def capture(layer, identity, compute, **kwargs):
        identities.append(identity)
        return compute()
    monkeypatch.setattr(cache, 'memo', capture)
    ownership.CodexJudgeClient(config).run('identical', {})
    for stage in ('proposal', 'context', 'reply_verification'):
        ownership._PolicyClient(config, stage).run('identical', {})
    assert 'ownership_policy' not in identities[0]['client']
    assert {item['client']['ownership_stage'] for item in identities[1:]} == {
        'proposal', 'context', 'reply_verification'}
    assert all(item['client']['ownership_policy'] == VERIFIED_POLICY for item in identities[1:])
    assert len({cache.digest(item) for item in identities}) == 4


@pytest.fixture
def staged_judge(monkeypatch):
    judge = ownership.OwnershipJudge.__new__(ownership.OwnershipJudge)
    judge.config = {'ownership_correction': VERIFIED_POLICY}
    judge._check_sources = lambda: None
    for name, stage in (('ownership_client', 'proposal'), ('context_client', 'context'),
                        ('verification_client', 'reply_verification')):
        client = ownership._PolicyClient.__new__(ownership._PolicyClient)
        client.config = dict(model='test', reasoning_effort='medium', codex_cli_version='test')
        client.stage = stage
        setattr(judge, name, client)
    monkeypatch.setattr(ownership.GBDTJudge, 'probability_a', lambda *args: .8)
    return judge


BLIND = {'relationship': 'group', 'option_A': ['我去过'], 'option_B': ['你去过吗'],
         'context_original': ['<context><message role="other">我去过</message>'
                              '<message role="self">知道了</message></context>'],
         'human_option': 'B', 'correct_answer': 'SECRET', 'wiki': 'SECRET'}


def test_nontriggered_proposal_skips_extra_requests(staged_judge, monkeypatch):
    parsed = evidence()
    parsed['option_A']['attribution_checks'] = []
    monkeypatch.setattr(background_features, 'extract', lambda *args: parsed)
    def forbidden(*args):
        pytest.fail('nontriggered proposals must not request verification')
    monkeypatch.setattr(context_attribution, 'extract', forbidden)
    monkeypatch.setattr(context_attribution, 'extract_replies', forbidden)
    assert staged_judge.probability_a({}, BLIND, {}) == .8


@pytest.mark.parametrize('failed_stage', [None, 'context', 'reply_verification'])
def test_stages_keep_successful_evidence_when_later_extraction_fails(
        staged_judge, monkeypatch, tmp_path, failed_stage):
    monkeypatch.setattr(background_features, 'extract', lambda *args: evidence())
    def context(client, payload):
        assert set(payload) == {'schema', 'relationship', 'context'}
        assert 'SECRET' not in json.dumps(payload)
        if failed_stage == 'context':
            raise RuntimeError('context failed')
        return {'context_attribution': []}
    def replies(client, payload, attribution):
        if failed_stage == 'reply_verification':
            raise RuntimeError('verification failed')
        return evidence()
    monkeypatch.setattr(context_attribution, 'extract', context)
    monkeypatch.setattr(context_attribution, 'extract_replies', replies)
    trace = tracing.CaseTrace(tmp_path, {'case_id': 'synthetic'}, {})
    if failed_stage:
        with pytest.raises(RuntimeError):
            with trace.operation('judge', 'candidate', 0, {}):
                staged_judge.probability_a({}, BLIND, {})
    else:
        with trace.operation('judge', 'candidate', 0, {}):
            assert staged_judge.probability_a({}, BLIND, {}) == 0
    saved = tracing.read(tmp_path, trace.ref)
    events = saved['operations'][0]['events']
    stages = [event for event in events if event['kind'] == 'ownership_stage']
    assert stages[0]['status'] == 'ok' and stages[0]['response']['parsed'] == evidence()
    for event in stages:
        assert event['request']['client']['ownership_policy'] == VERIFIED_POLICY
        assert event['request']['client']['ownership_stage'] == event['request']['stage']
    if failed_stage:
        assert stages[-1]['status'] == 'failed'
        assert stages[-1]['request']['stage'] == failed_stage
        assert not any(event['kind'] == 'ownership_features' for event in events)
    else:
        assert [event['request']['stage'] for event in stages] == [
            'proposal', 'context', 'reply_verification']


def test_v1_still_uses_joint_extraction_only(staged_judge, monkeypatch):
    staged_judge.config['ownership_correction'] = POLICY
    monkeypatch.setattr(background_features, 'extract', lambda *args: evidence())
    monkeypatch.setattr(staged_judge, '_extract_stage', lambda *args: pytest.fail('v1 changed'))
    assert staged_judge.probability_a({}, BLIND, {}) == 0
