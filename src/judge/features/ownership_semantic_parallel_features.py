"""Parallel self-report clarification for ownership diagnostics only."""
import json
from pathlib import Path

from src.infrastructure import cache, tracing
from src.infrastructure.config import sha256_file
from . import ownership_semantic_features as base

CHANNEL = 'ownership_semantics_v2'
DEVELOPER = base.DEVELOPER
FEATURE_NAMES = base.FEATURE_NAMES
response_schema = base.response_schema
parse_response = base.parse_response
option_additions = base.option_additions


def build_input(blind):
    return dict(base.build_input(blind), channel=CHANNEL)


def prompt_template():
    clarification = (
        '\n同一事件的判别顺序：先确定候选正在谈谁的哪件事，再比较归属。'
        '同一话题、相似状态、相同词语或紧接对方发言，本身不能证明同一事件。'
        '多人可以分别有自己的资金、交易、工作、亲属、感受和计划；'
        '若候选是在补充本人独立的情况，用new_related_event和compatible_new_content，'
        '不要把“各说各的情况”当成changed_subject。'
        '“我也/我也是”可只认同感受或一般状态，需结合前文和后续补充确定范围，'
        '不能据此把对方整段经历、金额或计划一并复制给P1。'
        '若范围仍不明，用unclear和insufficient_evidence，不能猜成归属错误。'
        '候选新增本人的细节没有来源，只表示无法核实，不构成挪用对方事实的证据。'
        '但“我/也/自己”不是免责词：若问答关系、指代承接、同一具体经历的独特细节'
        '或引用原话明确锁定同一事件，而候选换掉经历者、亲属归属、说话人'
        '或请求/提供方向，仍按same_event下的changed_subject或reversed_direction记录。'
        '不能仅因候选是问句或带有愿望、请求语气，就忽略其中明确承接的归属转移。'
        'reason写清为何是独立自述，或是哪一个题内锚点锁定同一事件。\n')
    return base.prompt_template().replace('输出只包含option_A、option_B两个数组。',
        clarification + '输出只包含option_A、option_B两个数组。')


def prompt_for(blind):
    return prompt_template().replace('{{case}}', json.dumps(build_input(blind),
        ensure_ascii=False, sort_keys=True))


def channel_document(layout=None):
    return dict(schema=1, channel=CHANNEL, prompt_template=prompt_template(),
        developer=DEVELOPER, feature_names=list(FEATURE_NAMES),
        code_sha256=sha256_file(Path(__file__)), base_channel=base.channel_document(layout),
        decision_policy='observations_only')


def extract(client, blind, source_check=None):
    from src.judge import codex_transport
    parser = lambda raw: parse_response(raw, blind)
    if source_check:
        source_check()
    with codex_transport.instructions(DEVELOPER), cache.validation(parser):
        raw = client.run(prompt_for(blind), response_schema(blind))
    if source_check:
        source_check()
    result = parser(raw)
    tracing.note('features', dict(valid=True, parsed=result, channel=CHANNEL))
    return result
