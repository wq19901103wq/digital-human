"""Ownership boundaries as GBDT inputs, never as a verdict or override."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.infrastructure import cache, tracing
from src.infrastructure.config import ConfigError, sha256_file
from src.judge import corrected_v1 as rt
from src.judge.features import identity_features as original
from src.judge.gbdt import option_vectors as base_vectors

CHANNEL = 'identity_ownership_v1'
FEATURES = {
    'experience_domain': '回复焦点主张的内容域：具体个人经历或状态、共同活动或共同意愿、公共事实；不判断主张真假',
    'self_membership': '上文焦点事件或群体是否明确包含本人；仅共同话题或我们一词不足以确定成员',
    'event_relation': '上文事件与回复焦点主张是否指向同一具体事件；相同话题或词语不等于同一事件',
}
STATES = {
    'experience_domain': ('not_applicable', 'unknown', 'personal', 'shared', 'public_fact'),
    'self_membership': ('not_applicable', 'unknown', 'included', 'excluded'),
    'event_relation': ('not_applicable', 'unknown', 'same_event', 'distinct_event'),
}
IDENTITY_NAMES = tuple(f'identity:{name}={state}' for name in FEATURES for state in STATES[name])
load_layout = original.load_layout


def channel_document(layout):
    value = original.channel_document(layout)
    root = Path(__file__).parents[2]
    paths = ('judge/features/identity_ownership_features.py', 'judge/scoring/identity_ownership_runtime.py')
    return {**value, 'channel': CHANNEL, 'feature_names': [*layout['feature_names'], *IDENTITY_NAMES],
            'identity_features': FEATURES, 'states': {name: list(states) for name, states in STATES.items()},
            'code': {**value['code'], **{name: sha256_file(root / name) for name in paths}}}


def require_policy(config, *, replay=None):
    original.require_policy({**config, 'feature_channel': original.CHANNEL}, replay=replay)
    if config.get('feature_channel') != CHANNEL or any(key in config for key in (
            'ownership_role_correction', 'ownership_semantics', 'ownership_schema', 'ownership_output')):
        raise ConfigError('归属边界特征只能由单一GBDT预测，禁止归属后处理')


def build_input(blind):
    return {**original.build_input(blind), 'channel': CHANNEL}


def response_schema(blind):
    refs = [row['ref'] for row in build_input(blind)['context']]
    ref_list = {'type': 'array', 'items': {'type': 'string', **({'enum': refs} if refs else {})}}
    if not refs:
        ref_list['maxItems'] = 0
    fields = {name: original._object({
        'state': {'type': 'string', 'enum': list(STATES[name])},
        'reason': {'type': 'string'}, 'evidence_refs': ref_list}) for name in FEATURES}
    return original._object({'base': rt.feature_response_json_schema(),
        'identity': original._object({option: original._object(fields)
                                     for option in ('option_A', 'option_B')})})


def prompt_template():
    return ('你是特征提取器，不是分类器。一次联合抽取基础特征与归属边界特征。'
            '禁止winner、概率、真人/AI标签、推荐、初判或改判；A/B独立按同一定义抽取。'
            '只输出base和identity。base仅option_A/option_B，沿用基础字段，整数0..3，私聊group_pattern_alignment固定0。'
            'identity每个字段只输出state、reason、evidence_refs。每个选项的三个字段必须围绕同一个焦点主张，'
            '不能从不同句子各取一个状态拼接；选择该回复最直接接续上文的经历、状态或意愿，无法确定则unknown。'
            '没有相关主张或比较对象为not_applicable；存在相关对象但信息不足为unknown，unknown不是错误。'
            'experience_domain仅描述内容：个人经历、当下状态或新意愿为personal；'
            '明确多人共同活动或共同意愿为shared；不属于特定个人的外部事实为public_fact。'
            '多人谈论同一话题不自动是shared；他人先说过的公共事实不因此成为他人专属经历。'
            '内容域可从回复文字辨认，但不证明其历史真实性；新个人信息不需要在此前说过。'
            'self_membership判断上文焦点事件的参与者或群体成员：'
            '只有原消息明确把本人纳入才是included，明确排除本人才是excluded。'
            '我们指谁必须依据题内消息；群聊成员、在场、话题相同、未被提及均不证明参加或被排除。'
            'event_relation先比较具体事件、主体、时点、状态和断言范围：'
            '题内消息明确支持同一事件为same_event，明确是不同事件或新的状态/意愿为distinct_event；'
            '词语相似、同领域、同类愿望均不足以判定same_event，无法确定则unknown。'
            '当下位置或状态回答不自动接用他人过往经历；正常类比、借用表达不自动指向同一历史事件。'
            '引用、假设、提问或玩笑不自动作为本人经历断言；不能将相似措辞直接标为归属错误。'
            'included、excluded、same_event、distinct_event必须引用用于比较的题内原消息context refs。'
            '引用只限输入原消息；候选自身、fact、memory、名册、外部知识和真人答案均不能作为来源引用。'
            'reason仅留审阅，不进入评分；这些状态没有内置奖惩或强制胜负，不调用额外初判或核验。'
            '\n定义：' + json.dumps({'fields': FEATURES, 'states': STATES,
                'integer_fields': rt.INTEGER_FIELDS, 'boolean_fields': rt.BOOLEAN_FIELDS,
                'enum_fields': rt.ENUM_FIELDS}, ensure_ascii=False, sort_keys=True)
            + '\n输入：{{case}}')


def prompt_for(blind):
    return prompt_template().replace('{{case}}', json.dumps(build_input(blind), ensure_ascii=False, sort_keys=True))


def parse_response(raw, blind):
    value = json.loads(raw)
    if not isinstance(value, dict) or set(value) != {'base', 'identity'}:
        raise ValueError('归属边界特征根字段不符，禁止夹带判定')
    value['base'] = rt.parse_feature_response(json.dumps(value['base']))
    refs = {row['ref'] for row in build_input(blind)['context']}
    if not isinstance(value['identity'], dict) or set(value['identity']) != {'option_A', 'option_B'}:
        raise ValueError('归属边界特征必须含两个盲选项')
    for option in value['identity'].values():
        if not isinstance(option, dict) or set(option) != set(FEATURES):
            raise ValueError('归属边界特征字段不符')
        for name, feature in option.items():
            if (not isinstance(feature, dict) or set(feature) != {'state', 'reason', 'evidence_refs'}
                    or feature['state'] not in STATES[name] or not isinstance(feature['reason'], str)
                    or not isinstance(feature['evidence_refs'], list)
                    or any(not isinstance(ref, str) or ref not in refs for ref in feature['evidence_refs'])):
                raise ValueError('归属边界特征状态或题内引用非法')
            if feature['state'] in ('included', 'excluded', 'same_event', 'distinct_event') and not feature['evidence_refs']:
                raise ValueError('明确成员或事件关系须有题内引用')
    return value


def option_vectors(layout, features, blind, metadata):
    features = parse_response(json.dumps(features), blind)
    vectors = base_vectors(layout, features['base'], blind, metadata)
    return tuple(np.concatenate((vector, np.asarray([
        float(features['identity'][option][name]['state'] == state)
        for name in FEATURES for state in STATES[name]])))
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
