"""Opt-in claim boundaries on the context-only verified ownership judge."""
from __future__ import annotations

from src.infrastructure import cache
from src.infrastructure.config import ConfigError
from src.judge import normalize_mode
from src.judge.scoring import ownership, ownership_dialogue, ownership_semantics


VARIANT = 'context_claim_boundary_v1'


def validate_config(config):
    if (config.get('ownership_semantics') != VARIANT
            or normalize_mode(config.get('mode')) != 'corrected_pairwise'
            or config.get('decision_policy') != 'gbdt_only'
            or config.get('ownership_correction') != ownership.VERIFIED_POLICY
            or config.get('context_render') != 'speaker_roster_v1'
            or any(key in config for key in ('ownership_output', 'ownership_schema',
                'background', 'share_ref', 'share_sha256', 'feature_channel',
                'contribution_correction'))):
        raise ConfigError('上文主张边界仅支持原始输出、无背景的名册 GBDT 独立归属核验通道')


def runtime_class(config):
    if config.get('ownership_semantics') == VARIANT:
        validate_config(config)
        return ContextClaimOwnershipJudge
    return ownership_dialogue.runtime_class(config)


class _ContextClaimPolicyClient(ownership._PolicyClient):
    def __init__(self, config, stage):
        if stage not in ('proposal', 'reply_verification'):
            raise ConfigError('主张边界不得改变独立上文抽取提示')
        super().__init__(config, stage)

    def cache_identity(self):
        return {**super().cache_identity(), 'ownership_semantics': VARIANT,
                'ownership_semantics_adapter': cache.code_digest(__file__),
                'ownership_semantics_prompt_adapters': {
                    'personal': cache.code_digest(ownership_semantics.__file__),
                    'dialogue': cache.code_digest(ownership_dialogue.__file__)}}

    def run(self, prompt, schema=None):
        return super().run(ownership_semantics.INSTRUCTIONS + '\n\n'
                           + ownership_dialogue.INSTRUCTIONS + '\n\n' + prompt, schema)


class ContextClaimOwnershipJudge(ownership.OwnershipJudge):
    def __init__(self, config, version_dir, *args, **kwargs):
        validate_config(config)
        super().__init__(config, version_dir, *args, **kwargs)
        self.ownership_client = _ContextClaimPolicyClient(self.ownership_client.config, 'proposal')
        self.verification_client = _ContextClaimPolicyClient(
            self.verification_client.config, 'reply_verification')
