"""Versioned context-only ownership correction on the frozen GBDT scorer."""
from __future__ import annotations

from src.infrastructure import cache
from src.infrastructure import tracing
from src.infrastructure.config import ConfigError
from src.judge.features import background_features
from src.judge.features import context_attribution
from src.judge.corrected import CodexJudgeClient
from src.judge.gbdt import GBDTJudge


POLICY = 'context_owner_shift_v1'
VERIFIED_POLICY = 'context_owner_shift_verified_v2'


def validate_policy(value):
    if value not in (POLICY, VERIFIED_POLICY):
        raise ConfigError('未知的发言归属纠正规则')


def decide(probability_a, parsed, payload):
    """Only unambiguous theft of another sender's prior statement can override.

    This is a hypothesis to evaluate, not proof of an error. Quotation, new
    commitments, mixed/unknown ownership and dual flags preserve the base score.
    Neither case IDs nor speaker names nor answer origins participate.
    """
    roles = {row['ref']: row['role'] for row in payload['context']}
    flags = {}
    for option in ('option_A', 'option_B'):
        flags[option] = [item for item in parsed[option]['attribution_checks']
            if item['claim_mode'] == 'self_continuation'
            and item['context_owner'] == 'other' and item['alignment'] == 'owner_shift'
            and item['context_refs']
            and all(roles.get(ref) == 'other' for ref in item['context_refs'])]
    a, b = bool(flags['option_A']), bool(flags['option_B'])
    result = (0. if a else 1.) if a != b else probability_a
    return result, {'policy': POLICY, 'base_probability_a': probability_a,
                    'probability_a': result, 'triggered': a != b, 'flags': flags}


def decide_verified(probability_a, proposed, verified, payload):
    _, proposal = decide(probability_a, proposed, payload)
    verification = None
    confirmed = False
    status = 'not_required'
    if proposal['triggered']:
        if verified is None:
            raise ValueError('单侧归属提议缺少独立核验证据')
        _, verification = decide(probability_a, verified, payload)
        confirmed = verification['triggered'] and all(
            bool(proposal['flags'][option]) == bool(verification['flags'][option])
            for option in ('option_A', 'option_B'))
        status = 'confirmed' if confirmed else 'rejected'
    result = verification['probability_a'] if confirmed else probability_a
    return result, dict(policy=VERIFIED_POLICY, base_probability_a=probability_a,
        probability_a=result, triggered=confirmed,
        flags=verification['flags'] if confirmed else {'option_A': [], 'option_B': []},
        proposal=proposal, verification=verification, verification_status=status)


class _PolicyClient(CodexJudgeClient):
    def __init__(self, config, stage):
        super().__init__(config)
        self.stage = stage

    def cache_identity(self):
        return {**super().cache_identity(), 'ownership_policy': VERIFIED_POLICY,
                'ownership_stage': self.stage, 'ownership_adapter': cache.code_digest(__file__)}


class OwnershipJudge(GBDTJudge):
    def __init__(self, config, version_dir, *args, **kwargs):
        validate_policy(config.get('ownership_correction'))
        super().__init__(config, version_dir, *args, **kwargs)
        client_config = {**config['llm'], **config.get('feature_llm', {}),
                         'reasoning_effort': 'medium'}
        if config['ownership_correction'] == POLICY:
            self.ownership_client = CodexJudgeClient(client_config)
        else:
            self.ownership_client = _PolicyClient(client_config, 'proposal')
            self.context_client = _PolicyClient(client_config, 'context')
            self.verification_client = _PolicyClient(client_config, 'reply_verification')

    def _extract_stage(self, stage, client, payload, protocol, extract):
        with tracing.step('ownership_stage', dict(policy=VERIFIED_POLICY, stage=stage,
                protocol=protocol, input=payload, client=client.cache_identity())) as event:
            self._check_sources()
            parsed = extract()
            event['response'] = {'parsed': parsed}
            self._check_sources()
        return parsed

    def probability_a(self, features, blind, metadata):
        base = super().probability_a(features, blind, metadata)
        payload = background_features.build_input(blind, blind.get('background',
                                                   {'identities': [], 'facts': []}))
        if self.config['ownership_correction'] == VERIFIED_POLICY:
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
        self._check_sources()
        # Extraction failures remain failed observations for retry, never silent
        # fallbacks that could change the evaluated population or hide outages.
        parsed = background_features.extract(self.ownership_client, payload)
        self._check_sources()
        result, evidence = decide(base, parsed, payload)
        tracing.note('ownership_features', {'input': payload, 'parsed': parsed,
            'client': self.ownership_client.cache_identity(), 'decision': evidence})
        return result
