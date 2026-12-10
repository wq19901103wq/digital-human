"""Joint observable and identity features, without verdicts or correction rules."""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.infrastructure import cache
from src.infrastructure import tracing
from src.infrastructure.config import ConfigError
from src.infrastructure.config import sha256_file
from src.judge import corrected_v1 as rt
from .background_features import ATTITUDES, validate_context_attribution
from src.judge.gbdt import option_vectors as base_vectors

CHANNEL = 'identity_joint_v1'
STATES = ('not_applicable', 'unknown', 'supported', 'unsupported', 'contradicted')
FEATURES = {
    'discourse_ownership': '回复是否以本人身份接续，是否把别人的经历、承诺或被回应者位置当成自己的',
    'self_stance_consistency': '回复与上文本人已经表达的立场是否一致，区分本人、他人和引用内容',
    'self_fact_consistency': '回复中的本人事实与题内本人原消息是否一致，不把他人的事实归给本人',
}
IDENTITY_NAMES = tuple(f'identity:{name}={state}' for name in FEATURES for state in STATES)


@dataclass(frozen=True)
class BaseLayout:
    context_schema: dict
    feature_names: tuple


def load_layout(document):
    if (not isinstance(document, dict) or set(document) != {'context_schema', 'feature_names'}
            or not isinstance(document['context_schema'], dict)
            or set(document['context_schema']) != {'known_group_names', 'known_group_members'}
            or not isinstance(document['feature_names'], list)
            or not document['feature_names']
            or not all(isinstance(name, str) and name for name in document['feature_names'])
            or len(set(document['feature_names'])) != len(document['feature_names'])):
        raise ConfigError('联合特征基础布局必须是来源冻结的上下文布局，不含评分权重')
    schema = document['context_schema']
    if (not isinstance(schema['known_group_names'], list)
            or not all(isinstance(name, str) for name in schema['known_group_names'])
            or not isinstance(schema['known_group_members'], list)
            or not all(isinstance(member, list) and len(member) == 2
                       and all(isinstance(name, str) for name in member)
                       for member in schema['known_group_members'])):
        raise ConfigError('联合特征群成员词表必须为训练来源的chat/speaker二元组')
    return BaseLayout(document['context_schema'], tuple(document['feature_names']))


def channel_document(layout):
    load_layout(layout)
    root = Path(__file__).parents[2]
    paths = ('judge/features/identity_features.py', 'judge/scoring/identity_runtime.py',
             'judge/corrected_v1.py', 'judge/features/background_features.py',
             'judge/gbdt.py', 'judge/lr_retrain.py', 'judge/corrected.py')
    return {'schema': 1, 'channel': CHANNEL, 'base_layout_sha256': cache.digest(layout),
            'feature_names': [*layout['feature_names'], *IDENTITY_NAMES],
            'identity_features': FEATURES, 'states': list(STATES),
            'code': {name: sha256_file(root / name) for name in paths}}


def require_policy(config, *, replay=None):
    if (config.get('feature_channel') != CHANNEL or config.get('decision_policy') != 'gbdt_only'
            or replay is not None
            or any(key in config for key in ('llm', 'ownership_correction', 'contribution_correction',
                                              'correction_threshold', 'fusion_file', 'embedding_file'))):
        raise ConfigError('身份联合特征只能由单一GBDT预测，禁止初判、规则改判或旧特征重放')


def build_input(blind):
    context = []
    for fragment_index, fragment in enumerate(blind['context_original']):
        try:
            root = ET.fromstring(fragment)
        except ET.ParseError:
            continue
        if root.tag not in ('conversation_history', 'messages_to_reply'):
            continue
        for message_index, message in enumerate(root.findall('message')):
            role = message.get('role')
            if role not in ('self', 'other'):
                continue
            context.append({'ref': f'context:{fragment_index}:{message_index}',
                            'role': role, 'section': root.tag,
                            'text': ''.join(message.itertext())})
    return {'channel': CHANNEL, 'relationship': blind['relationship'],
            'context_original': blind['context_original'], 'context': context,
            'option_A': blind['option_A'], 'option_B': blind['option_B']}


def _object(properties):
    return {'type': 'object', 'properties': properties, 'required': list(properties),
            'additionalProperties': False}


def response_schema(blind):
    refs = [row['ref'] for row in build_input(blind)['context']]
    ref_list = {'type': 'array', 'items': {'type': 'string', **({'enum': refs} if refs else {})}}
    if not refs:
        ref_list['maxItems'] = 0
    attribution = _object({
        'speaker_role': {'type': 'string', 'enum': ['self', 'other']},
        **{name: {'type': 'string'} for name in ('speaker', 'subject', 'target', 'proposition', 'statement')},
        'attitude': {'type': 'string', 'enum': list(ATTITUDES)},
        'evidence_refs': {**ref_list, 'minItems': 1, 'maxItems': 1},
    })
    feature = _object({'state': {'type': 'string', 'enum': list(STATES)},
                       'reason': {'type': 'string'}, 'evidence_refs': ref_list})
    return _object({'base': rt.feature_response_json_schema(),
                    'context_attribution': {'type': 'array', 'items': attribution,
                                            'maxItems': 12 if refs else 0},
                    'identity': _object({option: _object({name: feature for name in FEATURES})
                                         for option in ('option_A', 'option_B')})})


def prompt_template():
    definitions = {'integer_fields': {name: 'integer 0..3' for name in rt.INTEGER_FIELDS},
                   'boolean_fields': {name: 'boolean' for name in rt.BOOLEAN_FIELDS},
                   'enum_fields': rt.ENUM_FIELDS, 'identity_fields': FEATURES,
                   'identity_states': STATES}
    return ('你是特征提取器，不是分类器。一次联合抽取基础与身份特征。'
            '禁止输出或暗示winner、概率、真人/AI标签、推荐选项或初判。'
            '分别独立、使用相同定义提取A/B。顶层只能是base、context_attribution、identity。'
            'base内仅option_A/option_B，沿用基础字段，整数只用0..3，私聊group_pattern_alignment固定0。'
            'context_attribution先按原消息说话人摘录至多12项立场、承诺、经历或问题；每项只引用一条同角色原消息。'
            '身份每项仅state、reason、evidence_refs。没有相关主张为not_applicable；材料不足为unknown；'
            '有原消息支持为supported，有归属不支持为unsupported，有直接矛盾为contradicted。'
            '不得把材料缺失当作矛盾。后三状态必须引用题内context refs。'
            '禁止引用候选自身、fact、memory、名册或外部知识。名册仅解释身份，不是消息证据。'
            '原消息的引用内容不改变说话人；他人说的不能变成本人事实。理由和归属表仅审阅，不作模型特征。'
            '\n定义：' + json.dumps(definitions, ensure_ascii=False, sort_keys=True)
            + '\n输入：{{case}}')


def prompt_for(blind):
    return prompt_template().replace('{{case}}', json.dumps(
        build_input(blind), ensure_ascii=False, sort_keys=True))


def parse_response(raw, blind):
    value = json.loads(raw)
    if not isinstance(value, dict) or set(value) != {'base', 'context_attribution', 'identity'}:
        raise ValueError('联合特征根字段不符，禁止夹带判定')
    payload = build_input(blind)
    refs = {row['ref']: row for row in payload['context']}
    attributions = value['context_attribution']
    if not isinstance(attributions, list):
        raise ValueError('上文归属必须为列表')
    for item in attributions:
        if (not isinstance(item, dict) or item.get('speaker_role') not in ('self', 'other')
                or not isinstance(item.get('evidence_refs'), list)
                or len(item['evidence_refs']) != 1
                or not isinstance(item['evidence_refs'][0], str)
                or item['evidence_refs'][0] not in refs
                or refs[item['evidence_refs'][0]]['role'] != item['speaker_role']):
            raise ValueError('上文归属只允许准确角色的单条题内原消息证据')
    validate_context_attribution(attributions, payload)
    value['base'] = rt.parse_feature_response(json.dumps(value['base']))
    identity = value['identity']
    if not isinstance(identity, dict) or set(identity) != {'option_A', 'option_B'}:
        raise ValueError('身份特征必须含两个盲选项')
    for option in identity.values():
        if not isinstance(option, dict) or set(option) != set(FEATURES):
            raise ValueError('身份特征字段不符')
        for feature in option.values():
            if (not isinstance(feature, dict) or set(feature) != {'state', 'reason', 'evidence_refs'}
                    or feature['state'] not in STATES or not isinstance(feature['reason'], str)
                    or not isinstance(feature['evidence_refs'], list)
                    or any(not isinstance(ref, str) or ref not in refs for ref in feature['evidence_refs'])
                    or (feature['state'] in STATES[2:] and not feature['evidence_refs'])):
                raise ValueError('身份特征状态或题内证据非法')
    return value


def option_vectors(layout, features, blind, metadata):
    features = parse_response(json.dumps(features), blind)
    vectors = base_vectors(layout, features['base'], blind, metadata)
    return tuple(np.concatenate((vector, np.asarray([
        float(features['identity'][option][name]['state'] == state)
        for name in FEATURES for state in STATES])))
        for option, vector in zip(('option_A', 'option_B'), vectors))


def extract(client, blind, source_check=None):
    parser = lambda raw: parse_response(raw, blind)
    if source_check:
        source_check()
    with cache.validation(parser):
        raw = client.run(prompt_for(blind), response_schema(blind))
    if source_check:
        source_check()
    features = parser(raw)
    tracing.note('features', {'valid': True, 'parsed': features, 'channel': CHANNEL})
    return features
