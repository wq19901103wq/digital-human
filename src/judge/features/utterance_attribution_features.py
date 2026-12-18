"""Prior utterance attribution observations appended to the frozen role inputs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.infrastructure import cache, tracing
from src.infrastructure.config import ConfigError, sha256_file
from src.judge.background import validate_policy
from . import identity_features as base, response_role_features as role
from .identity_background_features import build_input, developer_for

CHANNEL = 'utterance_attribution_v1'
KIND = 'utterance_attribution_gbdt_v1'
OBSERVATIONS = ('not_applicable', 'unknown', 'quoted_or_reported', 'mixed_source_roles',
                'source_self_attributed_self', 'source_self_attributed_other',
                'source_other_attributed_self', 'source_other_attributed_other')
FEATURE_NAMES = tuple('utterance_attribution=' + name for name in OBSERVATIONS)
load_layout = base.load_layout
compatible_config = role.compatible_config


def require_policy(config, *, replay=None):
    from src.judge import normalize_mode
    if (config.get('feature_channel') != CHANNEL or replay is not None
            or normalize_mode(config.get('mode')) != 'corrected_pairwise'
            or config.get('decision_policy') != 'gbdt_only'
            or config.get('scorer_file') != 'scorer.json'
            or any(key.startswith('ownership_') for key in config)
            or any(key in config for key in ('llm', 'fusion_file', 'embedding_file',
                                             'contribution_correction', 'correction_threshold'))):
        raise ConfigError('言论归属特征只能由单一GBDT预测，禁止独立判定或规则改判')
    validate_policy(compatible_config(config))


def prompt_template():
    return '''你是前文言论归属观察器，不是分类器。A/B均是本人将发送的回复，分别按相同规则抽取。
只观察回复有没有明确或可定位地声称“某人之前说/问/提到某话”，包括“你不是说…”“我刚问你…”等省略形式。
不要评价真人/AI、合理性、输赢或概率，不给推荐。普通回答、共同经历、附和、复读、转话题、本人的新事实不是言论归属。
每个选项输出mentions数组，至多8项；无前文言论归属就为空。有指代但不可定位也保留一项，不能编造来源。
每项reply_span是候选回复中表达归属的连续原文；attributed_role为回复声称的原发言人：self/other/unknown。
“我”指本人，“你”一般是他人；姓名自称、第三人称玩笑须按名册和上下文理解，不按词形强判。
source_span是被指前文的连续原文，context_message_refs列出含该原文的题内消息；无法定位则空字符串和空数组。
原发言人由程序从消息role读取，你不要输出source_role。分清“谁说这句话”和“这句话说的是谁”。
source_kind为direct/quoted_or_reported/ambiguous：direct只用于指向原消息发言者本人直接说的话；
原消息包含引用、转述、截图转录、代说而所指是内层说话人时用quoted_or_reported，不把外层发送者当内层发言人；
多种合理读法、指代不明、只能概括但无法原文定位用ambiguous。多人说过相同话必须保留歧义，不按最早一条断言。
群聊“other”仅表示非本人，不能据此断言两个他人是同一个人。名册、背景或Wiki不是前文发言证据。
reason与alternative_reading只供审阅，写出归属依据及可成立的替代读法；资料缺失不等于矛盾。
每项只能包含reply_span、source_span、attributed_role、source_kind、context_message_refs、reason、alternative_reading。
输入：{{case}}'''


def prompt_for(blind):
    payload = {**build_input(blind), 'channel': CHANNEL}
    return prompt_template().replace('{{case}}', json.dumps(payload, ensure_ascii=False, sort_keys=True))


def response_schema(blind):
    refs = [row['ref'] for row in base.build_input(blind)['context']]
    references = dict(type='array', items={'type': 'string', **({'enum': refs} if refs else {})})
    if not refs:
        references['maxItems'] = 0
    mention = base._object({
        **{name: {'type': 'string'} for name in ('reply_span', 'source_span', 'reason', 'alternative_reading')},
        'attributed_role': {'type': 'string', 'enum': ['self', 'other', 'unknown']},
        'source_kind': {'type': 'string', 'enum': ['direct', 'quoted_or_reported', 'ambiguous']},
        'context_message_refs': references})
    return base._object({option: base._object({'mentions': dict(type='array', items=mention, maxItems=8)})
                         for option in ('option_A', 'option_B')})


def parse_attribution_response(raw, blind):
    value = json.loads(raw)
    refs = {row['ref']: row for row in base.build_input(blind)['context']}
    if not isinstance(value, dict) or set(value) != {'option_A', 'option_B'}:
        raise ValueError('言论归属必须仅包含两个盲选项')
    fields = {'reply_span', 'source_span', 'reason', 'alternative_reading',
              'attributed_role', 'source_kind', 'context_message_refs'}
    for option, observation in value.items():
        if (not isinstance(observation, dict) or set(observation) != {'mentions'}
                or not isinstance(observation['mentions'], list) or len(observation['mentions']) > 8):
            raise ValueError('言论归属观察字段非法')
        for item in observation['mentions']:
            if (not isinstance(item, dict) or set(item) != fields
                    or any(not isinstance(item[key], str) for key in fields - {'context_message_refs'})
                    or item['attributed_role'] not in ('self', 'other', 'unknown')
                    or item['source_kind'] not in ('direct', 'quoted_or_reported', 'ambiguous')
                    or not item['reply_span'].strip()
                    or not any(item['reply_span'] in text for text in blind[option])
                    or not isinstance(item['context_message_refs'], list)
                    or any(not isinstance(ref, str) or ref not in refs for ref in item['context_message_refs'])):
                raise ValueError('言论归属状态、候选原文或题内引用非法')
            selected = item['context_message_refs']
            if (len(selected) != len(set(selected))
                    or bool(selected) != bool(item['source_span'].strip())
                    or any(item['source_span'] not in refs[ref]['text'] for ref in selected)
                    or (item['source_kind'] == 'direct' and not selected)):
                raise ValueError('言论归属来源必须是所引消息中的连续原文')
    return value


def parse_response(raw, blind):
    value = json.loads(raw)
    if not isinstance(value, dict) or set(value) != {'base', 'response_role', 'utterance_attribution'}:
        raise ValueError('言论归属增量必须保留基础和回复角色特征')
    original = role.parse_response(json.dumps({name: value[name] for name in ('base', 'response_role')}), blind)
    return {**original, 'utterance_attribution': parse_attribution_response(
        json.dumps(value['utterance_attribution']), blind)}


def request_parts(blind, features):
    return {**role.request_parts(blind, features), 'utterance_attribution': dict(
        prompt=prompt_for(blind), schema=response_schema(blind),
        parser=lambda raw: parse_attribution_response(raw, blind),
        expected=features['utterance_attribution'],
        developer={'role': 'developer', 'content': developer_for(blind)})}


def extract(client, blind, source_check=None):
    from src.judge import codex_transport
    original = role.extract(client, blind, source_check)
    parser = lambda raw: parse_attribution_response(raw, blind)
    with tracing.step('feature_part', {'part': 'utterance_attribution'}) as event:
        if source_check:
            source_check()
        with codex_transport.instructions(developer_for(blind)), cache.validation(parser):
            raw = client.run(prompt_for(blind), response_schema(blind))
        if source_check:
            source_check()
        added = parser(raw)
        event['response'] = {'parsed': added}
    features = {**original, 'utterance_attribution': added}
    tracing.note('features', {'valid': True, 'parsed': features, 'channel': CHANNEL})
    return features


def observation_vector(observation, context):
    active = set()
    if not observation['mentions']:
        active.add('not_applicable')
    for item in observation['mentions']:
        if item['source_kind'] == 'quoted_or_reported':
            active.update(('quoted_or_reported', 'unknown'))
            continue
        if item['source_kind'] == 'ambiguous' or item['attributed_role'] == 'unknown':
            active.add('unknown')
            continue
        # All matching messages matter: selecting only one of repeated speakers
        # must not turn an ambiguous quotation into an apparent ownership shift.
        roles = {row['role'] for row in context if item['source_span'] in row['text']}
        if len(roles) != 1:
            active.update(('mixed_source_roles', 'unknown'))
        else:
            active.add(f'source_{next(iter(roles))}_attributed_{item["attributed_role"]}')
    return np.asarray([float(name in active) for name in OBSERVATIONS])


def option_vectors(layout, features, blind, metadata):
    parsed = parse_response(json.dumps(features), blind)
    prefix = {name: parsed[name] for name in ('base', 'response_role')}
    vectors = role.option_vectors(layout, prefix, blind, metadata)
    context = base.build_input(blind)['context']
    return tuple(np.concatenate((vector, observation_vector(parsed['utterance_attribution'][option], context)))
                 for option, vector in zip(('option_A', 'option_B'), vectors))


def channel_document(layout, *, provenance=True):
    inherited = role.channel_document(layout, provenance=provenance)
    root = Path(__file__).parents[2]
    paths = ('judge/features/utterance_attribution_features.py',
             'judge/scoring/utterance_attribution_runtime.py')
    return dict(schema=1, channel=CHANNEL, base_layout_sha256=cache.digest(layout),
        feature_names=[*inherited['feature_names'], *FEATURE_NAMES],
        inherited_channel=inherited, observations=list(OBSERVATIONS),
        encoding='presence_per_option', prompt_template=prompt_template(),
        instruction_role='developer', independent_requests=list(('base', 'response_role', 'utterance_attribution')),
        code={**inherited['code'], **{name: sha256_file(root / name) for name in paths}} if provenance else {})
