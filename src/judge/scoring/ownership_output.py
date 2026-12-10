"""Opt-in explanation-only prompt variant for verified ownership correction."""
from __future__ import annotations

from src.infrastructure import cache
from src.infrastructure.config import ConfigError
from src.judge import normalize_mode
from src.judge.scoring.ownership import OwnershipJudge, VERIFIED_POLICY, _PolicyClient

VARIANT = 'compact_reasons_v1'
INSTRUCTIONS = '''解释性输出协议 compact_reasons_v1：只精简 reason 的文字，不改变判断依据。
每个 reason 用简短短语保留必要依据，不重述输入、Wiki、claim 或其他已输出字段；不另加总评。
不设字符截断，不为缩短文字改变 state、alignment、证据引用或归属判断。
保留原有全部字段、特征、枚举、主张和归属覆盖上限，不要求填满。
statement、claim、proposition、speaker、subject、target、routing 仍须完整表达必要语义，
不能清空、删减主体或否定范围；其余身份、证据、判分和输出格式要求全部保持不变。'''


def validate_config(config):
    if config.get('ownership_output') != VARIANT:
        raise ConfigError('未知的归属解释输出变体')
    if (normalize_mode(config.get('mode')) != 'corrected_pairwise'
            or config.get('decision_policy') != 'gbdt_only'
            or config.get('ownership_correction') != VERIFIED_POLICY
            or 'feature_channel' in config or 'contribution_correction' in config):
        raise ConfigError('精简归属解释仅支持独立核验的纯 GBDT 归属纠正通道')


class _CompactPolicyClient(_PolicyClient):
    def __init__(self, config, stage):
        if stage not in ('proposal', 'reply_verification'):
            raise ConfigError('精简解释不得改变独立上文抽取提示')
        super().__init__(config, stage)

    def cache_identity(self):
        return {**super().cache_identity(), 'ownership_output': VARIANT,
                'ownership_output_adapter': cache.code_digest(__file__)}

    def run(self, prompt, schema=None):
        return super().run(INSTRUCTIONS + '\n\n' + prompt, schema)


class CompactOwnershipJudge(OwnershipJudge):
    def __init__(self, config, version_dir, *args, **kwargs):
        validate_config(config)
        super().__init__(config, version_dir, *args, **kwargs)
        self.ownership_client = _CompactPolicyClient(self.ownership_client.config, 'proposal')
        self.verification_client = _CompactPolicyClient(
            self.verification_client.config, 'reply_verification')
