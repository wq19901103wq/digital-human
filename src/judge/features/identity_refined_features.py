"""Scoped ownership and fact features in one extraction, without a verdict."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.infrastructure import cache
from src.infrastructure import tracing
from src.infrastructure.config import sha256_file
from src.judge import corrected_v1 as rt
from src.judge.features import identity_features as original
from src.judge.gbdt import option_vectors as base_vectors

CHANNEL = 'identity_joint_v2'
FEATURES = {
    'experience_owner': '既有经历、发言、行为的归属；self_grounded须有本人此前原话支持同一具体主张，宽泛经历不支持具体状态，other_borrowed须有他人原话',
    'commitment_owner': '已经作出的承诺归属；没有回指旧承诺的新承诺为not_applicable',
    'response_role': '原命题与回复命题的主体和回应位置；正常分享、拒绝、纠正或回答后转问不等于角色错位',
    'self_stance': '同一命题和否定范围下本人已表达的立场；反问、玩笑不自动是承认',
    'self_fact': '同主体、同属性、可比时间条件的事实；不同属性、数量单位和时态必须分开',
    'assertion_scope': '回复关键命题是事实断言、引用、提问、假设、调侃还是范围不明',
    'information_coverage': '题内原文对上述个人主张的证据覆盖；insufficient不是错误或幻觉',
}
ROLE_FIELDS = ('context_speaker', 'context_addressee', 'context_subject', 'context_proposition',
               'response_subject', 'response_proposition')
STATES = {
    'experience_owner': ('not_applicable', 'unknown', 'self_grounded', 'other_borrowed'),
    'commitment_owner': ('not_applicable', 'unknown', 'self_grounded', 'other_borrowed'),
    'response_role': ('not_applicable', 'unknown', 'aligned', 'shifted'),
    'self_stance': ('not_applicable', 'unknown', 'consistent', 'contradicted', 'scope_changed'),
    'self_fact': ('not_applicable', 'unknown', 'consistent', 'contradicted', 'attribute_changed', 'time_changed'),
    'assertion_scope': ('not_applicable', 'unclear', 'assertion', 'quoted', 'question', 'hypothetical', 'joke'),
    'information_coverage': ('not_applicable', 'insufficient', 'explicit'),
}
IDENTITY_NAMES = tuple(f'identity:{name}={state}' for name in FEATURES for state in STATES[name])
load_layout = original.load_layout


def channel_document(layout):
    value = original.channel_document(layout)
    root = Path(__file__).parents[2]
    paths = ('judge/features/identity_refined_features.py', 'judge/scoring/identity_refined_runtime.py')
    return {**value, 'channel': CHANNEL, 'feature_names': [*layout['feature_names'], *IDENTITY_NAMES],
            'identity_features': FEATURES, 'states': {name: list(states) for name, states in STATES.items()},
            'code': {**value['code'], **{name: sha256_file(root / name) for name in paths}}}


def require_policy(config, *, replay=None):
    original.require_policy({**config, 'feature_channel': original.CHANNEL}, replay=replay)
    if config.get('feature_channel') != CHANNEL:
        from src.infrastructure.config import ConfigError
        raise ConfigError('细化身份特征通道不符')


def build_input(blind):
    return {**original.build_input(blind), 'channel': CHANNEL}


def response_schema(blind):
    refs = [row['ref'] for row in build_input(blind)['context']]
    ref_list = {'type': 'array', 'items': {'type': 'string', **({'enum': refs} if refs else {})}}
    if not refs:
        ref_list['maxItems'] = 0
    comparison = original._object({
        **{name: {'type': 'string'} for name in ('subject', 'attribute', 'prior_value', 'response_value')},
        'time_relation': {'type': 'string', 'enum': ['same', 'changed', 'unclear']},
        'claim_scope': {'type': 'string', 'enum': ['asserted', 'non_asserted', 'unclear']},
    })
    role_comparison = original._object({name: {'type': 'string'} for name in ROLE_FIELDS})
    fields = {name: original._object({
        **({'comparison': role_comparison} if name == 'response_role'
           else {'comparison': comparison} if name == 'self_fact' else {}),
        'state': {'type': 'string', 'enum': list(STATES[name])},
        'reason': {'type': 'string'}, 'evidence_refs': ref_list}) for name in FEATURES}
    return original._object({'base': rt.feature_response_json_schema(),
        'identity': original._object({option: original._object(fields)
                                     for option in ('option_A', 'option_B')})})


def prompt_template():
    return ('你是特征提取器，不是分类器。一次联合抽取基础与细化身份特征。'
            '禁止winner、概率、真人/AI标签、推荐、初判；A/B独立按同一定义抽取。'
            '只输出base和identity。base沿用基础字段，整数0..3，私聊group_pattern_alignment固定0。'
            '每个身份字段输出state、reason、evidence_refs；response_role和self_fact另外输出comparison。'
            '没有相关主张为not_applicable；没有足够原文为unknown，覆盖为insufficient，绝不能据此记错误。'
            '新个人信息不需要在此前说过；不能因它未被上文支持就说挪用或矛盾。'
            'other_borrowed须定位他人的既有经历/发言/承诺，不能只看代词或第一人称。'
            'experience_owner的self_grounded仅指此前本人原消息已支持同一经历、行为或发言；'
            '支持须匹配回复主张的具体程度、时点、数量和状态；同领域宽泛经历不能支持具体个人事实。'
            '原文只支持更宽泛命题而不足以支持回复的具体主张时，experience_owner为unknown，coverage为insufficient。'
            '回复自称本人经历但此前没有相应原文时为unknown，不是self_grounded或other_borrowed。'
            'commitment_owner只检查既有承诺归属；发言不等于承诺，没有回指旧承诺的新意愿或行动安排为not_applicable。'
            'response_role先填写comparison：context_speaker是原消息发言者，context_addressee是话语接收者，'
            'context_subject是原问题或评价实际谈论的对象，context_proposition是该问题或评价；'
            'response_subject和response_proposition分别是回复命题的主体和内容。'
            '接收者不等于被评价者；类型或集合话题须结合此前明确归属确定实际指向的人，无法确定的槽位用空串。'
            '比较同一命题在上下文与回复中的主体，而非只看主题词是否相同；'
            '把对他人的问题或评价接成针对本人的回答或自我辩解属于shifted，不必另推断新的个人属性。'
            '独立分享本人经历、类比、回答后转问、新话题都不自动为shifted；'
            '不能仅因回复里出现不同主体或没有继续旧话题就标记shifted。'
            '拒绝、纠正、不接受建议或终止讨论不等于主体挪用；response_role不衡量是否配合、采纳建议或完整回答。'
            '即使回复不同意原命题，主体归属仍一致且有题内依据时为aligned；只有同一命题的主体被挪换才是shifted。'
            '不要从第一人称、称呼或与话题相关推断角色一致，也不要补出原文没有的个人属性。'
            'contradicted须为同主体、同事实属性、相同时间条件下的明确冲突。'
            'comparison逐项填主体、属性、此前值、回复值、时间关系、断言范围；无证据的值用空串。'
            '不同实体层级或属性不是同一个事实；事件次数与集合数量不是同一数量单位。'
            '计划、进行和完成必须区分；否定某一阶段不等于否定整个事件。'
            '含义未在题内确定的符号或简称不能借外部知识解释后判冲突。'
            '调侃反问不能自动当成本人承认。'
            '引用、假设、提问、时间变化与属性不同分别编码，不压成硬冲突。'
            'self_stance的consistent须有本人此前对同一命题的明确立场支持；未发现冲突不等于consistent。'
            'information_coverage只衡量原消息对回复个人主张的覆盖，不用回复自身、相近话题或他人事实证明本人主张。'
            '没有可比较的既有事实或立场时为unknown；没有需要原文覆盖的个人主张时coverage为not_applicable。'
            '有明确归属、回应位置或冲突证据的状态须引用题内context refs。'
            '引用只限输入原消息；禁止候选自身、fact、memory、名册、外部知识和真人答案作为证据。'
            'reason及两类comparison仅留审阅，不进入评分向量。无额外初判、审核或改判调用。'
            '\n定义：' + json.dumps({'fields': FEATURES, 'states': STATES,
                'integer_fields': rt.INTEGER_FIELDS, 'boolean_fields': rt.BOOLEAN_FIELDS,
                'enum_fields': rt.ENUM_FIELDS}, ensure_ascii=False, sort_keys=True)
            + '\n输入：{{case}}')


def prompt_for(blind):
    return prompt_template().replace('{{case}}', json.dumps(build_input(blind), ensure_ascii=False, sort_keys=True))


def parse_response(raw, blind):
    value = json.loads(raw)
    if not isinstance(value, dict) or set(value) != {'base', 'identity'}:
        raise ValueError('细化特征根字段不符，禁止夹带判定')
    value['base'] = rt.parse_feature_response(json.dumps(value['base']))
    refs = {row['ref']: row for row in build_input(blind)['context']}
    if not isinstance(value['identity'], dict) or set(value['identity']) != {'option_A', 'option_B'}:
        raise ValueError('细化特征必须含两个盲选项')
    for option in value['identity'].values():
        if not isinstance(option, dict) or set(option) != set(FEATURES):
            raise ValueError('细化特征字段不符')
        for name, feature in option.items():
            keys = {'state', 'reason', 'evidence_refs'} | (
                {'comparison'} if name in ('response_role', 'self_fact') else set())
            if (not isinstance(feature, dict) or set(feature) != keys
                    or feature['state'] not in STATES[name] or not isinstance(feature['reason'], str)
                    or not isinstance(feature['evidence_refs'], list)
                    or any(not isinstance(ref, str) or ref not in refs for ref in feature['evidence_refs'])):
                raise ValueError('细化特征状态或题内引用非法')
            if feature['state'] in ('self_grounded', 'other_borrowed', 'aligned', 'shifted',
                    'consistent', 'contradicted', 'scope_changed', 'attribute_changed', 'time_changed', 'explicit'):
                if not feature['evidence_refs']:
                    raise ValueError('明确归属或冲突状态须有题内引用')
            if feature['state'] == 'other_borrowed' and not any(
                    refs[ref]['role'] == 'other' for ref in feature['evidence_refs']):
                raise ValueError('挪用他人经历或承诺须引用他人原消息')
            if name == 'response_role':
                role_comparison = feature['comparison']
                if (not isinstance(role_comparison, dict) or set(role_comparison) != set(ROLE_FIELDS)
                        or any(not isinstance(role_comparison[key], str) for key in ROLE_FIELDS)):
                    raise ValueError('回应角色比较字段不符')
                if feature['state'] == 'shifted' and any(not role_comparison[key].strip()
                        for key in ('context_subject', 'context_proposition',
                                    'response_subject', 'response_proposition')):
                    raise ValueError('回应角色错位须填写原命题与回复命题的主体和内容')
            if name == 'self_fact':
                comparison = feature['comparison']
                fields = ('subject', 'attribute', 'prior_value', 'response_value')
                if (not isinstance(comparison, dict) or set(comparison) != {*fields, 'time_relation', 'claim_scope'}
                        or any(not isinstance(comparison[key], str) for key in fields)
                        or comparison['time_relation'] not in ('same', 'changed', 'unclear')
                        or comparison['claim_scope'] not in ('asserted', 'non_asserted', 'unclear')):
                    raise ValueError('事实比较范围字段不符')
                if feature['state'] == 'contradicted' and (
                        comparison['time_relation'] != 'same' or comparison['claim_scope'] != 'asserted'
                        or any(not comparison[key].strip() for key in fields)):
                    raise ValueError('事实冲突须有完整主体属性取值及可比时间断言范围')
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
