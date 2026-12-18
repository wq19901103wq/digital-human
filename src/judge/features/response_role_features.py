"""Independent response-role observations appended to unchanged base features."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.infrastructure import cache, tracing
from src.infrastructure.config import ConfigError, sha256_file
from src.judge import corrected_v1 as rt, lr_retrain
from src.judge.background import feature_prompt, validate_policy
from src.judge.features import identity_features as base
from src.judge.features.identity_background_features import build_input, developer_for
from src.judge.gbdt import option_vectors as base_vectors

CHANNEL = 'response_role_v1'
KIND = 'response_role_gbdt_v1'
STATES = ('not_applicable', 'unknown', 'aligned', 'shifted')
FEATURE_NAMES = tuple(f'response_role={state}' for state in STATES)
OWNERSHIP = dict(ownership_correction='context_owner_shift_verified_v2',
    ownership_output='compact_reasons_v1', ownership_schema='shared_evidence_refs_v1',
    ownership_semantics='dialogue_claim_boundary_v1')
POSITIONS = ('context_speaker', 'context_subject', 'context_addressee', 'context_proposition',
             'response_subject', 'response_addressee', 'response_proposition')
load_layout = base.load_layout


def compatible_config(config):
    return {key: value for key, value in config.items() if key != 'feature_channel'}


def require_policy(config, *, replay=None):
    from src.judge import normalize_mode
    if (config.get('feature_channel') != CHANNEL or replay is not None
            or normalize_mode(config.get('mode')) != 'corrected_pairwise'
            or config.get('decision_policy') != 'gbdt_only'
            or config.get('scorer_file') != 'scorer.json'
            or {key: value for key, value in config.items() if key.startswith('ownership_')} != OWNERSHIP
            or any(key in config for key in ('fusion_file', 'embedding_file', 'contribution_correction'))):
        raise ConfigError('独立回复角色特征必须保留原GBDT和完整的独立归属纠正，不支持融合或重放')
    validate_policy(compatible_config(config))


def prompt_template():
    return ('''你是独立的回复角色特征提取器，不是分类器，不扮演本人。A/B均视为本人发送，分别用同一定义观察。
仅判断回复是否把题内具体命题的主体、称呼指向或回应对象放错位置；不判真人/AI、winner或概率。
四状态：not_applicable=没有需要接续的具体角色关系；unknown=证据或指代不足、有合理的多种解释；
aligned=题内证据能定位同一命题，回复中的主体和对象与该关系相符；
shifted=题内证据能定位同一具体事件或角色关系，而回复明确换了主体或对象。
先分别定位原发言人、命题主体、对象及命题，再定位回复主体、对象及命题；不能只按句子最早由谁说过判断。
明确被问本人状态时可省略主语回答新的地点、进度、状态；多人能共有状态，同句不证明冒认同一事件。
评论他人、引用、群聊接龙复读、调侃、我们、第三人称自嘲、本人的姓名自称均不按词形标shifted。
但玩笑或省略主语也不自动豁免明确的称呼方向、供养关系、承诺或具体经历主体倒置。
区分说话人与引语主体；背景只解释身份和称呼，不能替代题内证据，不知道本人事实不等于shifted。
aligned/shifted必须引用有效context refs，填写完整的原发言人、双方主体、对象、命题定位，并检查合理替代读法。
没有明确对象可写“不涉及对象”，不能虚构对象；无法定位同一命题时用unknown而非硬判。
理由、证据和主体对象定位仅供审阅，评分仅使用四状态。不得输出推荐选项或答案来源。
输出仅option_A/option_B，每项state、reason、context_message_refs、context_speaker、context_subject、
context_addressee、context_proposition、response_subject、response_addressee、response_proposition、alternative_reading。
输入：{{case}}''')


def prompt_for(blind):
    payload = {**build_input(blind), 'channel': CHANNEL}
    return prompt_template().replace('{{case}}', json.dumps(payload, ensure_ascii=False, sort_keys=True))


def response_schema(blind):
    refs = [row['ref'] for row in base.build_input(blind)['context']]
    references = {'type': 'array', 'items': {'type': 'string', **({'enum': refs} if refs else {})}}
    if not refs:
        references['maxItems'] = 0
    option = base._object({'state': {'type': 'string', 'enum': list(STATES)},
        'context_message_refs': references,
        **{name: {'type': 'string'} for name in ('reason', *POSITIONS, 'alternative_reading')}})
    return base._object({name: option for name in ('option_A', 'option_B')})


def parse_role_response(raw, blind):
    value = json.loads(raw)
    refs = {row['ref'] for row in base.build_input(blind)['context']}
    if not isinstance(value, dict) or set(value) != {'option_A', 'option_B'}:
        raise ValueError('回复角色必须包含两个盲选项，禁止夹带判定')
    fields = {'state', 'context_message_refs', 'reason', *POSITIONS, 'alternative_reading'}
    for option in value.values():
        if (not isinstance(option, dict) or set(option) != fields
                or option['state'] not in STATES
                or any(not isinstance(option[name], str) for name in ('reason', *POSITIONS, 'alternative_reading'))
                or not isinstance(option['context_message_refs'], list)
                or any(not isinstance(ref, str) or ref not in refs for ref in option['context_message_refs'])):
            raise ValueError('回复角色字段、状态或题内证据非法')
        if option['state'] in ('aligned', 'shifted') and (
                not option['context_message_refs']
                or not all(option[name].strip() for name in POSITIONS)):
            raise ValueError('明确回复角色状态必须有题内证据和完整主体、对象、命题定位')
    return value


def parse_response(raw, blind):
    value = json.loads(raw)
    if not isinstance(value, dict) or set(value) != {'base', 'response_role'}:
        raise ValueError('独立回复角色特征必须保留基础与角色两部分')
    return dict(base=rt.parse_feature_response(json.dumps(value['base'])),
                response_role=parse_role_response(json.dumps(value['response_role']), blind))


def channel_document(layout, *, provenance=True):
    load_layout(layout)
    root = Path(__file__).parents[2]
    paths = ('judge/features/response_role_features.py', 'judge/scoring/response_role_runtime.py',
        'judge/features/identity_features.py', 'judge/features/identity_background_features.py',
        'judge/background.py', 'judge/codex_transport.py', 'judge/corrected_v1.py',
        'judge/corrected.py', 'judge/lr_retrain.py', 'judge/gbdt.py')
    return dict(schema=1, channel=CHANNEL, base_layout_sha256=cache.digest(layout),
        feature_names=[*layout['feature_names'], *FEATURE_NAMES], states=list(STATES),
        encoding='one_hot_per_option', prompt_template=prompt_template(),
        instruction_role='developer', independent_base_request=True,
        code={name: sha256_file(root / name) for name in paths} if provenance else {})


def request_parts(blind, features):
    return dict(base=dict(prompt=feature_prompt(rt.feature_extractor_prompt(blind), blind),
        schema=rt.feature_response_json_schema(), parser=rt.parse_feature_response,
        expected=features['base'], developer=None),
        response_role=dict(prompt=prompt_for(blind), schema=response_schema(blind),
            parser=lambda raw: parse_role_response(raw, blind), expected=features['response_role'],
            developer={'role': 'developer', 'content': developer_for(blind)}))


def extract(client, blind, source_check=None):
    from src.judge import codex_transport
    with tracing.step('feature_part', {'part': 'base'}) as event:
        original = lr_retrain.extract(client, blind, source_check)
        event['response'] = {'parsed': original}
    parser = lambda raw: parse_role_response(raw, blind)
    with tracing.step('feature_part', {'part': 'response_role'}) as event:
        if source_check:
            source_check()
        with codex_transport.instructions(developer_for(blind)), cache.validation(parser):
            raw = client.run(prompt_for(blind), response_schema(blind))
        if source_check:
            source_check()
        role = parser(raw)
        event['response'] = {'parsed': role}
    features = {'base': original, 'response_role': role}
    tracing.note('features', {'valid': True, 'parsed': features, 'channel': CHANNEL})
    return features


def option_vectors(layout, features, blind, metadata):
    parsed = parse_response(json.dumps(features), blind)
    original, role = parsed['base'], parsed['response_role']
    vectors = base_vectors(layout, original, blind, metadata)
    return tuple(np.concatenate((vector, np.asarray([
        float(role[option]['state'] == state) for state in STATES])))
        for option, vector in zip(('option_A', 'option_B'), vectors))
