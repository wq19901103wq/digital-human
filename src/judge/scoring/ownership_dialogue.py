"""Opt-in dialogue grounding for personal-claim ownership judgments."""
from __future__ import annotations

from src.infrastructure import cache
from src.infrastructure.config import ConfigError
from src.judge import background
from src.judge.scoring import ownership_schema, ownership_semantics


VARIANT = 'dialogue_claim_boundary_v1'
INSTRUCTIONS = '''归属语义变体 dialogue_claim_boundary_v1，在个人主张边界上补充问答归属规则。
先区分“上文原句由谁作出什么主张”与“候选此刻在回答谁、作出什么主张”。
根据提问对象、指代、时间和具体事件判断候选的语义主体，不按原句最早出现的发言人分配归属。
明确问本人当前地点、进度或普通状态时，省略主语的回答可以是本人当前的新陈述；
他人先说过同样的话、处于同样状态，不等于候选接续了他人的同一次经历。
地点、行进和普通状态可以多人共有；没有证据核实本人此刻状态，不等于冒认他人。
此类新陈述使用 new_claim / new_or_unverifiable；归属无法确定时保留 unknown 或 mixed，
不得仅靠同句、普通状态相同或主语省略标成 self_continuation + other + owner_shift。
本人早先的位置或状态与当前回答不同，须区分时间推进、位置粒度和正常状态更新，
不能只凭差异把当前回答归给他人；明确矛盾仍按原有相关特征处理，不改其他判分规则。
独立上文归属记录只证明上文主张的主体，不自动证明候选指向该人的同一次经历。
回复核验须独立检查提案是否混淆了这两种归属，不能用提案标签或同句来源循环证明冒用。
可共享状态不是一概豁免：仍须识别把有具体指向的他人历史事件、所有物、承诺或身份关系
改成自己所有的冒接；被问本人情况也不豁免此类有证据的主体转移。
不要求证明现实里两人绝无相似经历；关键是回复是否指向上文那一具体事件或角色并换了主体。
本规则不证明候选事实为真、不保证真人，也不改变其他特征、纠正条件或核验次数。'''


def validate_config(config):
    ownership_schema.validate_config(config)
    background.validate_policy(config)
    if config.get('ownership_semantics') != VARIANT:
        raise ConfigError('未知的对话归属语义变体')


def runtime_class(config):
    if config.get('ownership_semantics') == VARIANT:
        validate_config(config)
        return DialogueClaimOwnershipJudge
    ownership_semantics.validate_config(config)
    return ownership_semantics.PersonalClaimOwnershipJudge


class _DialogueClaimPolicyClient(ownership_schema._SharedEvidencePolicyClient):
    def cache_identity(self):
        return {**super().cache_identity(), 'ownership_semantics': VARIANT,
                'ownership_semantics_adapter': cache.code_digest(__file__),
                'ownership_semantics_base_adapter': cache.code_digest(ownership_semantics.__file__)}

    def run(self, prompt, schema=None):
        return super().run(ownership_semantics.INSTRUCTIONS + '\n\n' + INSTRUCTIONS
                           + '\n\n' + prompt, schema)


class DialogueClaimOwnershipJudge(ownership_schema.SharedEvidenceOwnershipJudge):
    def __init__(self, config, version_dir, *args, **kwargs):
        validate_config(config)
        super().__init__(config, version_dir, *args, **kwargs)
        self.ownership_client = _DialogueClaimPolicyClient(self.ownership_client.config, 'proposal')
        self.verification_client = _DialogueClaimPolicyClient(
            self.verification_client.config, 'reply_verification')
