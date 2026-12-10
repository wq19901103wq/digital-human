"""Opt-in verified role correction with unchanged ownership extraction caches.

Only a contradicted entity reference combined with delegation and discourse
role mismatches can propose a correction. The existing independent context
and reply verification must confirm the same side and shared context anchor.
This is a candidate rule, not evidence of improved development accuracy.
"""
from __future__ import annotations

from src.infrastructure import tracing
from src.infrastructure.config import ConfigError
from src.judge.features import background_features, context_attribution
from src.judge.scoring import ownership, ownership_dialogue


VARIANT = 'entity_role_verified_v1'
ROLE_FEATURE = 'entity_delegation_role_conflict'
ROLE_FEATURES = ('entity_reference', 'delegation_topic_fit', 'discourse_role_consistency')
OPTIONS = ('option_A', 'option_B')


def validate_config(config):
    ownership_dialogue.validate_config(config)
    if config.get('ownership_role_correction') != VARIANT:
        raise ConfigError('未知的角色矛盾纠正规则')


def _role_flags(parsed, payload):
    flags = {option: [] for option in OPTIONS}
    background = payload.get('background', {})
    identity = background.get('self_identity', {})
    if (background.get('lookup_mode') != 'judge_self_wiki_v1'
            or identity.get('speaker_id') != 'P1' or identity.get('role') != 'self'
            or not identity.get('name') or not identity.get('account')):
        return flags
    context_refs = {row['ref'] for row in payload['context']}
    for option in OPTIONS:
        features = parsed[option]['features']
        if (features['entity_reference']['state'] != 'contradicted'
                or any(features[name]['state'] not in {'unsupported', 'contradicted'}
                       for name in ROLE_FEATURES[1:])):
            continue
        anchors = context_refs.intersection(
            *(features[name]['evidence_refs'] for name in ROLE_FEATURES))
        if anchors:
            flags[option] = [dict(feature=ROLE_FEATURE, evidence_refs=sorted(anchors),
                features={name: features[name] for name in ROLE_FEATURES})]
    return flags


def decide(probability_a, parsed, payload):
    _, existing = ownership.decide(probability_a, parsed, payload)
    roles = _role_flags(parsed, payload)
    flags = {option: existing['flags'][option] + roles[option] for option in OPTIONS}
    single = bool(flags['option_A']) != bool(flags['option_B'])
    result = (0. if flags['option_A'] else 1.) if single else probability_a
    return result, dict(policy=VARIANT, base_probability_a=probability_a,
        probability_a=result, triggered=single, flags=flags,
        ownership=existing, role_flags=roles)


def decide_verified(probability_a, proposed, verified, payload):
    _, proposal = decide(probability_a, proposed, payload)
    verification = None
    flags = {option: [] for option in OPTIONS}
    status = 'not_required'
    if proposal['triggered']:
        if verified is None:
            raise ValueError('单侧角色或归属提议缺少独立核验证据')
        _, verification = decide(probability_a, verified, payload)
        same_side = verification['triggered'] and all(
            bool(proposal['flags'][option]) == bool(verification['flags'][option])
            for option in OPTIONS)
        if same_side:
            for option in OPTIONS:
                if proposal['ownership']['flags'][option]:
                    flags[option].extend(verification['ownership']['flags'][option])
                previous = proposal['role_flags'][option]
                for flag in verification['role_flags'][option]:
                    if previous and set(previous[0]['evidence_refs']).intersection(flag['evidence_refs']):
                        flags[option].append(flag)
        status = 'confirmed' if any(flags.values()) else 'rejected'
    confirmed = status == 'confirmed'
    result = (0. if flags['option_A'] else 1.) if confirmed else probability_a
    return result, dict(policy=VARIANT, base_probability_a=probability_a,
        probability_a=result, triggered=confirmed, flags=flags,
        proposal=proposal, verification=verification, verification_status=status)


class RoleVerifiedOwnershipJudge(ownership_dialogue.DialogueClaimOwnershipJudge):
    """Reuse all three clients verbatim; version only the decision rule."""

    def __init__(self, config, version_dir, *args, **kwargs):
        validate_config(config)
        super().__init__(config, version_dir, *args, **kwargs)

    def probability_a(self, features, blind, metadata):
        base = ownership.GBDTJudge.probability_a(self, features, blind, metadata)
        payload = background_features.build_input(blind, blind.get('background',
                                                   {'identities': [], 'facts': []}))
        proposed = self._extract_stage('proposal', self.ownership_client, payload,
            background_features.VERSION,
            lambda: background_features.extract(self.ownership_client, payload))
        verified = attribution = None
        if decide(base, proposed, payload)[1]['triggered']:
            isolated = context_attribution.build_input(payload)
            attribution = self._extract_stage('context', self.context_client, isolated,
                context_attribution.VERSION,
                lambda: context_attribution.extract(self.context_client, isolated))
            staged = {**payload, 'extraction_protocol': context_attribution.VERSION,
                      'context_attribution': attribution['context_attribution']}
            verified = self._extract_stage('reply_verification', self.verification_client,
                staged, context_attribution.VERSION,
                lambda: context_attribution.extract_replies(
                    self.verification_client, payload, attribution))
        result, evidence = decide_verified(base, proposed, verified, payload)
        tracing.note('ownership_features', {'input': payload, 'parsed': proposed,
            'context_attribution': attribution, 'verified': verified,
            'client': self.ownership_client.cache_identity(), 'decision': evidence})
        return result
