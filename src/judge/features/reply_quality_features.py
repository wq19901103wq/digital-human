"""Source-bound quality observations appended to the certified citation features."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.infrastructure import cache, tracing
from src.infrastructure.config import ConfigError, sha256_file
from . import citation_features as citation, identity_features as base
from .identity_background_features import build_input as background_input, developer_for

CHANNEL = 'reply_quality_observations_v1'
STATES = ('supported', 'problem', 'unknown', 'not_applicable')
DIMENSIONS = {
    'target_alignment': '接话对象、引用和指代是否对应当前命题，分清发言人与事件主体',
    'social_intent': '是否读懂请教、自谦、客气、玩笑或认真讨论，不能只认同字面',
    'question_necessity': '追问是否解决关键缺口，避免上文已知或可查客观知识仍反问',
    'pending_questions': '是否回应仍待回答的具体问题，不能只接末句；已答或取消的不算漏答',
    'contribution': '具体回答、补充、确认或情绪回应了什么，避免换说法附和和无作用点评',
    'self_repetition': '对照本人近期已发和本次全部气泡，是否无新作用地重复自己的意思',
    'group_echo': '是否有复读队形、合适段子或首次接梗语境，避免对普通消息机械复述',
    'identity_addressing': '完整昵称、人物对应和本人惯用称呼是否有依据，身份正确不证明叫法贴合',
    'factual_attribution': '经历、细节、行动和承诺的主体及时间是否有依据，分清合理推断和编造',
    'expression': '是否硬造笑点、说教、针对人的点评或对普通反馈辩解，风格判断须有可靠参考',
    'participation': '当前参与是否有作用，是否替被问者回答私人情况或作决定',
}
FEATURE_NAMES = tuple(f'reply_quality:{name}={state}' for name in DIMENSIONS for state in STATES)
load_layout = citation.load_layout
compatible_config = citation.compatible_config


def require_policy(config, *, replay=None):
    if config.get('feature_channel') != CHANNEL:
        raise ConfigError('回复质量观察特征通道不符')
    citation.require_policy(dict(config, feature_channel=citation.CHANNEL), replay=replay)


def build_input(blind):
    payload = background_input(blind)
    sources = []

    def collect(value, path):
        if isinstance(value, dict):
            for key in sorted(value):
                collect(value[key], path + '/' + key.replace('~', '~0').replace('/', '~1'))
        elif isinstance(value, list):
            for index, item in enumerate(value):
                collect(item, path + '/' + str(index))
        elif value is not None:
            sources.append(dict(ref='background:' + path,
                text=value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)))

    collect(payload.pop('background'), '')
    return dict(payload, channel=CHANNEL, background=sources)


def prompt_template():
    dimensions = '\n'.join(f'{key}：{description}' for key, description in DIMENSIONS.items())
    return '''你是回复语义观察器，不是分类器，不扮演本人。A/B均视为本人将发送的回复，独立按同一口径观察。
不判断真人/AI、winner、推荐或概率；质量问题只能作观察，不能推出来源标签。
每个维度四态：supported=有证据表明本维度处理合适；problem=有证据表明存在明确问题；
unknown=缺材料、指代有多种合理读法或无法判断；not_applicable=该维度在此回复不涉及。
资料不足不是problem，也不是supported；未知事实不等于虚假。各维度独立，不用问题数量代替判断。
具体确认、安慰、关心、有效追问都有交流作用，不要求每句新增事实；有把握的常识无需搜索。
只看问号、词面重复、粗口、长短或气泡数不能判差。没有查询记录不能证明没查，更不能单凭未搜索判错。
保留合理推断、明确推测、语境清楚的玩笑、群友复读队形和有趣段子；同时区分首次接梗和自我重复。
公开话题可以自然加入，沉默不自动更好；不把自谦一律当观点，也不要求自谦必须夸回去。
背景background的ref路径保留人物与事实关系，只是给定资料，不是题内发言。身份正确不等于惯用叫法正确。
context中role=self仅证明消息归属，不证明本人手发；机器人历史不能当本人风格样本。
本人风格、经历和称呼仅采用资料中明确核实且当时可用的证据；未提供则保留unknown，不补造习惯。
只用本题提供的context和background，不补查、不引用未来消息、同题真人答案或其他外部材料。
每维输出state、reply_span、evidence、reason。reply_span须为对应候选某一气泡的连续原文，可覆盖整句。
evidence至多3项，每项ref、span；ref只能取输入context或background的ref，span须在该条text中连续出现。
supported/problem必须有非空reply_span和至少一项证据；unknown/not_applicable可留空，不能编证据凑数。
reason简述依据或缺失材料，保留可成立的正常解释，尽量30字内；理由不进入分类器。
输出仅option_A和option_B，每项包含以下全部11维，不增加判定或来源字段：
''' + dimensions + '\n输入：{{case}}'


def prompt_for(blind):
    return prompt_template().replace('{{case}}', json.dumps(build_input(blind), ensure_ascii=False, sort_keys=True))


def response_schema(blind):
    payload = build_input(blind)
    refs = [row['ref'] for row in (*payload['context'], *payload['background'])]
    evidence = dict(type='array', maxItems=3, items=base._object({
        'ref': {'type': 'string', **({'enum': refs} if refs else {})},
        'span': {'type': 'string'}}))
    if not refs:
        evidence['maxItems'] = 0
    observation = base._object({'state': {'type': 'string', 'enum': list(STATES)},
        'reply_span': {'type': 'string'}, 'evidence': evidence, 'reason': {'type': 'string'}})
    return base._object({option: base._object({name: observation for name in DIMENSIONS})
                         for option in ('option_A', 'option_B')})


def parse_observations(raw, blind):
    value = json.loads(raw)
    payload = build_input(blind)
    sources = {row['ref']: row['text'] for row in (*payload['context'], *payload['background'])}
    if not isinstance(value, dict) or set(value) != {'option_A', 'option_B'}:
        raise ValueError('回复质量观察必须仅包含两个盲选项')
    for option, dimensions in value.items():
        if not isinstance(dimensions, dict) or set(dimensions) != set(DIMENSIONS):
            raise ValueError('回复质量观察必须包含完整维度')
        for item in dimensions.values():
            if (not isinstance(item, dict) or set(item) != {'state', 'reply_span', 'evidence', 'reason'}
                    or item['state'] not in STATES
                    or not isinstance(item['reply_span'], str) or not isinstance(item['reason'], str)
                    or not isinstance(item['evidence'], list) or len(item['evidence']) > 3):
                raise ValueError('回复质量观察字段或状态非法')
            if item['reply_span'] and (not item['reply_span'].strip()
                    or not any(item['reply_span'] in text for text in blind[option])):
                raise ValueError('回复质量候选证据必须是对应选项的连续原文')
            for evidence in item['evidence']:
                if (not isinstance(evidence, dict) or set(evidence) != {'ref', 'span'}
                        or not isinstance(evidence['ref'], str) or evidence['ref'] not in sources
                        or not isinstance(evidence['span'], str) or not evidence['span'].strip()
                        or evidence['span'] not in sources[evidence['ref']]):
                    raise ValueError('回复质量来源证据必须引用实际给定资料的连续原文')
            if item['state'] in ('supported', 'problem') and (not item['reply_span'] or not item['evidence']):
                raise ValueError('明确回复质量状态必须有候选和来源证据')
    return value


def parse_response(raw, blind):
    value = json.loads(raw)
    if not isinstance(value, dict) or set(value) != {'base', 'response_role', 'utterance_attribution', 'reply_quality'}:
        raise ValueError('回复质量观察必须保留完整原有特征')
    original = citation.parse_response(json.dumps({key: value[key] for key in value if key != 'reply_quality'}), blind)
    return dict(original, reply_quality=parse_observations(json.dumps(value['reply_quality']), blind))


def request_parts(blind, features):
    return {**citation.request_parts(blind, features), 'reply_quality': dict(
        prompt=prompt_for(blind), schema=response_schema(blind),
        parser=lambda raw: parse_observations(raw, blind), expected=features['reply_quality'],
        developer={'role': 'developer', 'content': developer_for(blind)})}


def extract_observations(client, blind, source_check=None):
    from src.judge import codex_transport
    parser = lambda raw: parse_observations(raw, blind)
    with tracing.step('feature_part', {'part': 'reply_quality'}) as event:
        if source_check:
            source_check()
        with codex_transport.instructions(developer_for(blind)), cache.validation(parser):
            raw = client.run(prompt_for(blind), response_schema(blind))
        if source_check:
            source_check()
        added = parser(raw)
        event['response'] = {'parsed': added}
    return added


def extract(client, blind, source_check=None):
    original = citation.extract(client, blind, source_check)
    features = dict(original, reply_quality=extract_observations(client, blind, source_check))
    tracing.note('features', {'valid': True, 'parsed': features, 'channel': CHANNEL})
    return features


def option_vectors(layout, features, blind, metadata):
    parsed = parse_response(json.dumps(features), blind)
    original = citation.option_vectors(layout, {key: parsed[key] for key in parsed if key != 'reply_quality'}, blind, metadata)
    return tuple(np.concatenate((vector, [float(parsed['reply_quality'][option][name]['state'] == state)
        for name in DIMENSIONS for state in STATES])) for option, vector in zip(('option_A', 'option_B'), original))


def channel_document(layout):
    inherited = citation.channel_document(layout)
    root = Path(__file__).parents[2]
    paths = ('judge/features/reply_quality_features.py', 'judge/scoring/reply_quality_runtime.py')
    return dict(schema=1, channel=CHANNEL, base_layout_sha256=cache.digest(layout),
        feature_names=[*inherited['feature_names'], *FEATURE_NAMES], inherited_channel=inherited,
        dimensions=DIMENSIONS, states=list(STATES), encoding='one_hot_per_dimension_per_option',
        prompt_template=prompt_template(), instruction_role='developer',
        independent_requests=[*inherited['independent_requests'], 'reply_quality'],
        code={**inherited['code'], **{name: sha256_file(root / name) for name in paths}})
