"""Grounded Wiki observations appended to the unchanged response-role inputs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.infrastructure import cache, tracing
from src.infrastructure.config import ConfigError, sha256_file
from src.judge.background import validate_policy
from src.share.knowledge_view import entity_refs, evidence_field
from . import identity_features as base, response_role_features as role
from .identity_background_features import build_input, developer_for

CHANNEL = 'wiki_conflict_v1'
KIND = 'wiki_conflict_gbdt_v1'
OBSERVATIONS = ('not_applicable', 'unknown', 'compatible', 'contradicted')
FEATURE_NAMES = tuple('wiki_conflict=' + name for name in OBSERVATIONS)
load_layout = base.load_layout
compatible_config = role.compatible_config
FIELDS = {'reply_span', 'wiki_ref', 'wiki_field', 'wiki_span', 'subject_id',
          'assertion_kind', 'time_alignment', 'state', 'reason', 'alternative_reading'}
ASSERTIONS = ('direct', 'quoted_or_reported', 'hypothetical', 'joke', 'ambiguous')
SELF_IDENTITY_REF = 'self_identity:P1'
SELF_IDENTITY_FIELDS = ('name', 'account')


def require_policy(config, *, replay=None):
    from src.judge import normalize_mode
    if (config.get('feature_channel') != CHANNEL or replay is not None
            or normalize_mode(config.get('mode')) != 'corrected_pairwise'
            or config.get('decision_policy') != 'gbdt_only'
            or config.get('scorer_file') != 'scorer.json'
            or any(key.startswith('ownership_') for key in config)
            or any(key in config for key in ('llm', 'fusion_file', 'embedding_file',
                                             'contribution_correction', 'correction_threshold'))):
        raise ConfigError('Wiki冲突只能作为单一GBDT输入，禁止独立判定或规则改判')
    validate_policy(compatible_config(config))


def prompt_template():
    return '''你是Wiki事实对照观察器，不是分类器。A/B均是本人将发送的回复，分别抽取，不评价真人/AI、输赢或概率。
只检查回复中可以与给定background.facts或self_identity_evidence核对的事实及身份关系；不要把风格、复读、信息量或前文言论归属当本通道特征。
每个选项输出claims数组，至多8项。没有可核对事实断言则为空；有事实断言但Wiki未记载或证据不足，保留unknown。
每项reply_span必须是某一条回复中的连续原文，不得拼接多条消息。wiki_ref必须来自本题给定facts或self_identity_evidence的ref。
wiki_field填字段名（如value或name），不是字段内容；wiki_span填该字段的连续原文。无对应证据时wiki_ref、wiki_field、wiki_span、subject_id四项全部为空。
subject_id是断言涉及的实体ID，须来自所引证据，无法确认则空。分清事实主体与说话人；不能用别人的经历否定本人的经历。
若提供self_identity_evidence，它只证明本轮回复者P1的姓名/账号与subject_id属于同一个人，可引用name或account字段；它不证明职业、经历、关系或别名。其same_scope仅限本轮身份对应，不推断历史姓名。
身份关系也包括回复把谁当作被询问、被委托或等待回应的人。结合当前对话判断该人是否就是回复者本人；若明确将已知本人当作另一个人，说明说话者与所指对象本应同一却被当作不同人的互斥点。
state仅用unknown/compatible/contradicted。compatible表示同一主体、同一属性或事件在相容时间的内容一致，不表示回复就是真人。
contradicted只用于同一主体、同一属性或事件、时间可比且互斥的明确事实。reason必须说明主体、属性、时间和互斥点。
Wiki未提到、证据不充分、缺少细节或新信息均不是矛盾。无法对齐主体/属性/时间或Wiki自身有歧义时用unknown，不凭常识补齐。
查看Wiki的status、mode、polarity、attribution、time_scope、valid_from/valid_to、temporal_kind等，提及/观察时间不自动等于事实有效时间。
任职、住址、关系、偏好等可随时间改变；不同阶段不矛盾。一次未发生不等于从未发生，熟悉某地不等于做过某事，否定范围必须相同。
assertion_kind为direct/quoted_or_reported/hypothetical/joke/ambiguous。引用他人、假设、明确玩笑或多种合理读法不能直接作为本人事实冲突，state用unknown。
不要仅因姓名自称、@姓名或第三人称就断言错误，也不要仅因存在姓名就自动豁免。正常第三人称自称、引用内部提到本人和有语境支持的自嘲不构成冲突。
不能为了消除身份冲突凭空假设是在开玩笑、替别人转述或指同名者；替代读法须有题内依据，确实不能消歧则用unknown。alternative_reading写有依据的替代解释及依据；无则空。
time_alignment为same_scope/different_scope/unknown，same_scope要求明确同一有效时期或确实不随时间变化的同一属性；different_scope或unknown时state只能unknown。
只能输出reply_span、wiki_ref、wiki_field、wiki_span、subject_id、assertion_kind、time_alignment、state、reason、alternative_reading，不输出判决或建议。
输入：{{case}}'''


def prompt_for(blind):
    return prompt_template().replace('{{case}}', json.dumps(
        {**build_input(blind), 'channel': CHANNEL,
         'self_identity_evidence': self_identity_evidence(blind)},
        ensure_ascii=False, sort_keys=True))


def self_identity_evidence(blind):
    build_input(blind)
    identity = blind['background']['self_identity']
    subject = identity.get('person_id')
    if not isinstance(subject, str) or not subject.strip():
        return None
    return dict(ref=SELF_IDENTITY_REF, kind='self_identity', subject_id=subject,
                **{key: identity[key] for key in SELF_IDENTITY_FIELDS})


def facts_for(blind):
    build_input(blind)
    facts = blind['background'].get('facts', [])
    if (not isinstance(facts, list) or any(not isinstance(fact, dict)
            or not isinstance(fact.get('ref'), str) or not fact['ref'] for fact in facts)):
        raise ConfigError('Wiki事实缺少有效引用')
    indexed = {fact['ref']: fact for fact in facts}
    if len(indexed) != len(facts):
        raise ConfigError('Wiki事实引用重复')
    identity = self_identity_evidence(blind)
    if SELF_IDENTITY_REF in indexed:
        raise ConfigError('Wiki事实与本人身份引用冲突')
    if identity is not None:
        indexed[SELF_IDENTITY_REF] = identity
    return indexed


def response_schema(blind):
    fields = {name: {'type': 'string'} for name in sorted(FIELDS)}
    fields.update(wiki_ref={'type': 'string', 'enum': ['', *facts_for(blind)]},
        assertion_kind={'type': 'string', 'enum': list(ASSERTIONS)},
        time_alignment={'type': 'string', 'enum': ['same_scope', 'different_scope', 'unknown']},
        state={'type': 'string', 'enum': list(OBSERVATIONS[1:])})
    return base._object({option: base._object({'claims': dict(type='array',
        items=base._object(fields), maxItems=8)}) for option in ('option_A', 'option_B')})


def parse_wiki_response(raw, blind):
    value = json.loads(raw)
    facts = facts_for(blind)
    if not isinstance(value, dict) or set(value) != {'option_A', 'option_B'}:
        raise ValueError('Wiki观察必须仅包含两个盲选项')
    for option, observation in value.items():
        if (not isinstance(observation, dict) or set(observation) != {'claims'}
                or not isinstance(observation['claims'], list) or len(observation['claims']) > 8):
            raise ValueError('Wiki观察字段非法')
        for claim in observation['claims']:
            if (not isinstance(claim, dict) or set(claim) != FIELDS
                    or any(not isinstance(item, str) for item in claim.values())
                    or not claim['reply_span'].strip()
                    or not any(claim['reply_span'] in text for text in blind[option])
                    or claim['assertion_kind'] not in ASSERTIONS
                    or claim['time_alignment'] not in ('same_scope', 'different_scope', 'unknown')
                    or claim['state'] not in OBSERVATIONS[1:]):
                raise ValueError('Wiki观察状态或回复原文非法')
            fact = facts.get(claim['wiki_ref'])
            if claim['wiki_ref']:
                field = evidence_field(fact, claim['wiki_field'])
                if (not isinstance(field, str) or not claim['wiki_span'].strip()
                        or claim['wiki_span'] not in field
                        or claim['wiki_field'] in ('ref', 'kind')
                        or (claim['wiki_ref'] == SELF_IDENTITY_REF
                            and claim['wiki_field'] not in SELF_IDENTITY_FIELDS)
                        or (claim['subject_id'] and claim['subject_id'] not in entity_refs(fact))):
                    raise ValueError('Wiki引用、事实原文或主体非法')
            elif claim['wiki_field'] or claim['wiki_span'] or claim['subject_id']:
                raise ValueError('无Wiki事实时不得伪造证据')
            if claim['state'] != 'unknown' and (fact is None or not claim['subject_id']
                    or claim['assertion_kind'] != 'direct' or claim['time_alignment'] != 'same_scope'
                    or not claim['reason'].strip()):
                raise ValueError('明确Wiki关系必须有直接断言、主体、事实及可比时间')
    return value


def parse_response(raw, blind):
    value = json.loads(raw)
    if not isinstance(value, dict) or set(value) != {'base', 'response_role', 'wiki_conflict'}:
        raise ValueError('Wiki增量必须保留原基础和回复角色特征')
    original = role.parse_response(json.dumps({key: value[key] for key in ('base', 'response_role')}), blind)
    return {**original, 'wiki_conflict': parse_wiki_response(json.dumps(value['wiki_conflict']), blind)}


def request_parts(blind, features):
    return {**role.request_parts(blind, features), 'wiki_conflict': dict(
        prompt=prompt_for(blind), schema=response_schema(blind),
        parser=lambda raw: parse_wiki_response(raw, blind), expected=features['wiki_conflict'],
        developer={'role': 'developer', 'content': developer_for(blind)})}


def extract(client, blind, source_check=None):
    from src.judge import codex_transport
    original = role.extract(client, blind, source_check)
    parser = lambda raw: parse_wiki_response(raw, blind)
    with tracing.step('feature_part', {'part': 'wiki_conflict'}) as event:
        if source_check:
            source_check()
        with codex_transport.instructions(developer_for(blind)), cache.validation(parser):
            raw = client.run(prompt_for(blind), response_schema(blind))
        if source_check:
            source_check()
        added = parser(raw)
        event['response'] = {'parsed': added}
    features = {**original, 'wiki_conflict': added}
    tracing.note('features', {'valid': True, 'parsed': features, 'channel': CHANNEL})
    return features


def observation_vector(observation):
    active = {claim['state'] for claim in observation['claims']} or {'not_applicable'}
    return np.asarray([float(name in active) for name in OBSERVATIONS])


def option_vectors(layout, features, blind, metadata):
    parsed = parse_response(json.dumps(features), blind)
    prefix = {key: parsed[key] for key in ('base', 'response_role')}
    vectors = role.option_vectors(layout, prefix, blind, metadata)
    return tuple(np.concatenate((vector, observation_vector(parsed['wiki_conflict'][option])))
                 for option, vector in zip(('option_A', 'option_B'), vectors))


def channel_document(layout):
    inherited = role.channel_document(layout)
    root = Path(__file__).parents[2]
    paths = ('judge/features/wiki_conflict_features.py', 'judge/scoring/wiki_conflict_runtime.py',
             'share/knowledge_view.py')
    return dict(schema=1, channel=CHANNEL, base_layout_sha256=cache.digest(layout),
        feature_names=[*inherited['feature_names'], *FEATURE_NAMES], inherited_channel=inherited,
        observations=list(OBSERVATIONS), encoding='presence_per_option', prompt_template=prompt_template(),
        evidence_sources=['background.facts', 'background.self_identity'],
        self_identity_fields=list(SELF_IDENTITY_FIELDS),
        instruction_role='developer', independent_requests=['base', 'response_role', 'wiki_conflict'],
        code={**inherited['code'], **{name: sha256_file(root / name) for name in paths}})
