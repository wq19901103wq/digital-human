"""Opt-in personal-claim boundary for verified ownership extraction."""
from src.infrastructure import cache
from src.infrastructure.config import ConfigError
from src.judge import background
from src.judge.scoring import ownership_schema


VARIANT = 'personal_claim_boundary_v1'
INSTRUCTIONS = '''归属语义变体 personal_claim_boundary_v1，仅限定身份冒用的证据边界。
以下限定优先于后文对 self_continuation、context_owner 和 owner_shift 的宽泛描述，
同时适用于 attribution_checks 及相应特征理由，不改变其他特征、schema 或独立核验流程。
先区分“原消息由谁发送”和“回复是否冒认了属于该人的个人主张”，二者不能等同。
context_owner=other 用于 owner_shift 时，必须指被冒认的个人经历、既有行为、承诺或身份关系
属于他人；不能仅因 context_refs 指向 other 的消息就得出该结论。
只有回复把可定位的他人个人主张接为本人已有的经历、行为、承诺或身份关系，才判
self_continuation + owner_shift。reason 必须说明主张原属谁、回复让谁具有它，以及具体回指
或角色转移依据；原句先由他人发送、措辞相同、省略主语或没有引号都不能单独构成依据。
公共状态、共同可观察事实、一般评价的复述、赞同或附和，不等于冒认原作者的个人经历。
“我们”等共同群体身份可以同时包含本人和他人；他人先使用这个词不证明本人不在其中。
没有额外的个人主张转移证据时，不得仅凭上述现象判 owner_shift 或归属不一致；
按实际语义使用 new_claim、other_reference 或 quotation，不因同句出现过而强作 self_continuation。
只因缺少本人资料或群体成员信息而无法确认时，保留 context_owner=unknown 或 mixed、
alignment=new_or_unverifiable 及相应 unknown；不把未知当错误，也不自动判 supported。
仍须识别真正的个人经历或专属角色冒接：回复无需含“我刚才说”才可能接续他人的具体经历，
应结合事件回指、叙述位置、行为主体及称呼关系判断，不要求证明现实中两人绝无相似经历。
反过来，仅仅经历相似或公开事实相同不能证明冒接；共同事实中若另有明确个人主张转移，
也不得因出现“我们”或附和语气就豁免。不得改写独立 context_attribution 或补造证据。'''


def validate_config(config):
    ownership_schema.validate_config(config)
    background.validate_policy(config)
    if config.get('ownership_semantics') != VARIANT:
        raise ConfigError('未知的归属语义变体')


class _PersonalClaimPolicyClient(ownership_schema._SharedEvidencePolicyClient):
    def cache_identity(self):
        return {**super().cache_identity(), 'ownership_semantics': VARIANT,
                'ownership_semantics_adapter': cache.code_digest(__file__)}

    def run(self, prompt, schema=None):
        return super().run(INSTRUCTIONS + '\n\n' + prompt, schema)


class PersonalClaimOwnershipJudge(ownership_schema.SharedEvidenceOwnershipJudge):
    def __init__(self, config, version_dir, *args, **kwargs):
        validate_config(config)
        super().__init__(config, version_dir, *args, **kwargs)
        self.ownership_client = _PersonalClaimPolicyClient(self.ownership_client.config, 'proposal')
        self.verification_client = _PersonalClaimPolicyClient(
            self.verification_client.config, 'reply_verification')
