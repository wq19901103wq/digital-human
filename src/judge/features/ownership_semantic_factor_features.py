"""Typed event and role observations; final decisions remain with the GBDT."""
import json
from copy import deepcopy
from pathlib import Path

import numpy as np

from src.infrastructure import cache, tracing
from src.infrastructure.config import sha256_file
from . import ownership_semantic_fewshot_features as base

CHANNEL = 'ownership_semantics_factors_v1'
STATUSES = ('occurred', 'committed', 'negotiating', 'unknown')
UNIT_FACTORS = dict(
    predicate_relation=('same_predicate', 'different_predicate', 'unclear'),
    reply_status=STATUSES,
    continuity_basis=('explicit_reference', 'unique_detail', 'response_chain',
                      'shared_topic', 'no_link', 'unclear'),
    reference_mode=('literal', 'family_metonymy', 'unclear'))
FACTORS = dict(source_status=STATUSES, **UNIT_FACTORS)
ROLES = ('subject_equal', 'subject_different', 'target_equal', 'target_different',
         'roles_reversed', 'roles_unresolved')
CROSSES = ('predicate_relation', 'source_status', 'continuity_basis')
FEATURE_NAMES = (*base.FewshotChannel.FEATURE_NAMES,
    *(f'ownership_factors.{field}={state}' for field, states in FACTORS.items() for state in states),
    *(f'ownership_factors.{role}' for role in ROLES),
    *(f'ownership_factors.{role}|{field}={state}'
      for role in ROLES for field in CROSSES for state in FACTORS[field]))


def shared_sources(features):
    """Keep original example annotations and add the independently reviewed factors."""
    if any(not set(FACTORS).issubset(unit) for units in features.values() for unit in units):
        raise ValueError('示例缺少分解特征')
    clean = {option: [{name: value for name, value in unit.items() if name not in FACTORS}
                       for unit in units] for option, units in features.items()}
    result = base.shared_sources(clean)
    for option in ('option_A', 'option_B'):
        for unit, expanded in zip(result[option], features[option]):
            unit.update({name: expanded[name] for name in UNIT_FACTORS})
            if unit['source_index'] >= 0:
                source = result['source_events'][unit['source_index']]
                status = expanded['source_status']
                if source.get('source_status', status) != status:
                    raise ValueError('同一共享来源不能有不同事件状态')
                source['source_status'] = status
            elif expanded['source_status'] != 'unknown':
                raise ValueError('无来源的前文状态必须为unknown')
    return result


def _role_observations(source, unit):
    ss, st = source.get('source_subject', 'unknown'), source.get('source_target', 'unknown')
    rs, rt = unit['reply_subject'], unit['reply_target']
    known = lambda value: bool(value.strip()) and value != 'unknown'
    subject_known, target_known = all(map(known, (ss, rs))), all(map(known, (st, rt)))
    return dict(subject_equal=subject_known and ss == rs,
        subject_different=subject_known and ss != rs,
        target_equal=target_known and st == rt,
        target_different=target_known and st != rt,
        roles_reversed=subject_known and target_known and ss != st and ss == rt and st == rs,
        roles_unresolved=not subject_known or not target_known)


class FactorChannel(base.FewshotChannel):
    CHANNEL = CHANNEL
    FEATURE_NAMES = FEATURE_NAMES

    def __init__(self, examples):
        self.examples = tuple(dict(input=self.build_input(blind),
            output=self.parse_response(json.dumps(shared_sources(features)), blind))
            for blind, features in deepcopy(examples))
        if not self.examples:
            raise ValueError('分解特征需要训练内示例')

    @staticmethod
    def build_input(blind):
        return dict(base.FewshotChannel.build_input(blind), channel=CHANNEL)

    @staticmethod
    def response_schema(blind):
        schema = base.FewshotChannel.response_schema(blind)
        source = schema['properties']['source_events']['items']
        source['properties']['source_status'] = dict(type='string', enum=list(STATUSES))
        source['required'].append('source_status')
        for option in ('option_A', 'option_B'):
            unit = schema['properties'][option]['items']
            unit['properties'].update({name: dict(type='string', enum=list(states))
                                       for name, states in UNIT_FACTORS.items()})
            # The parent may share A/B item objects; assigning avoids duplicate keys.
            unit['required'] = [*base.UNIT_FIELDS, *UNIT_FACTORS]
        return schema

    @staticmethod
    def parse_response(raw, blind):
        value = json.loads(raw)
        if not isinstance(value, dict) or set(value) != {'source_events', 'option_A', 'option_B'}:
            raise ValueError('分解特征需要共享来源和两个盲选项')
        clean = deepcopy(value)
        for key, fields, factors in (
                ('source_events', base.SOURCE_FIELDS, dict(source_status=STATUSES)),
                ('option_A', base.UNIT_FIELDS, UNIT_FACTORS),
                ('option_B', base.UNIT_FIELDS, UNIT_FACTORS)):
            if not isinstance(value[key], list):
                raise ValueError('分解特征必须为数组')
            for original, projected in zip(value[key], clean[key]):
                if (not isinstance(original, dict) or set(original) != set(fields) | set(factors)
                        or any(not isinstance(original[name], str) or original[name] not in states
                               for name, states in factors.items())):
                    raise ValueError('分解特征字段或枚举非法')
                for name in factors:
                    del projected[name]
        # Parent owns source, excerpt, event and shared-index validation, once only.
        base.FewshotChannel.parse_response(json.dumps(clean), blind)
        return value

    @staticmethod
    def option_additions(features):
        original = base.FewshotChannel.option_additions(features)
        vectors = []
        for option, old in zip(('option_A', 'option_B'), original):
            rows = []
            for unit in features[option]:
                source = features['source_events'][unit['source_index']] if unit['source_index'] >= 0 else {}
                factors = dict(source_status=source.get('source_status', 'unknown'),
                               **{name: unit[name] for name in UNIT_FACTORS})
                roles = _role_observations(source, unit)
                rows.append([
                    *(factors[field] == state for field, states in FACTORS.items() for state in states),
                    *(roles[role] for role in ROLES),
                    *(roles[role] and factors[field] == state
                      for role in ROLES for field in CROSSES for state in FACTORS[field])])
            extra = np.any(rows, axis=0).astype(float) if rows else np.zeros(len(FEATURE_NAMES) - len(old))
            vectors.append(np.concatenate((old, extra)))
        return tuple(vectors)

    def prompt_template(self):
        rules = super().prompt_template().removesuffix('\n输入：{{case}}')
        factors = (
            '\nreply_excerpt必须逐字取自候选messages中某一条text的连续片段，'
            '不能跨消息拼接、补空格或改写。需要整合多条消息的命题可写在reply_proposition中，'
            'reply_excerpt仍须保留为单条消息内的连续原文。'
            '\n新增字段是分别抽取的观测，不从comparison倒推，也不输出正确率或最终判断。'
            '每个共享来源补source_status，每个候选单元补predicate_relation、reply_status、'
            'continuity_basis、reference_mode。'
            'source_status/reply_status各自描述被比较动作或状态：occurred=已发生、正在发生或明确存在的状态；'
            'committed=已明确承担的承诺或确定的个人安排；negotiating=请求、建议、愿望、假设或尚待决定的分工；'
            'unknown=无法确认。请求和建议不自动成为承诺，句子形式不代替其预设事实的状态。'
            'predicate_relation比较两侧具体动作：same_predicate、different_predicate、unclear。'
            '例如发红包与报告工资是不同谓词，不能按同一动作比较方向。'
            'continuity_basis描述候选与所引来源的最具体承接依据：explicit_reference=明确指代或引用原事；'
            'unique_detail=同一经历的独特细节；response_chain=同一具体任务或问答的承接；'
            'shared_topic=只有共同话题或一般相似状态；no_link=没有关联；unclear=关联无法确定。'
            '它不是same_event的同义词：同一协商链可提出新方案；同样的资金不足也可属于不同人。'
            'reference_mode描述候选人物表达：literal=按字面人物指代；'
            'family_metonymy=有上下文依据的代家属表达；unclear=所指不确定。'
            '代家属时reply_subject/target仍还原实际参与者，不能只标family_metonymy而保留错误角色。'
            '这些观测可同时成立，不因动作尚待决定就免除明确挪用亲属或具体承诺的情况。'
            'reason同时给出上述观测的题内依据。')
        return rules + factors + '\n输入：{{case}}'

    def channel_document(self, layout=None):
        return dict(schema=1, channel=CHANNEL, prompt_template=self.prompt_template(),
            developer=self.DEVELOPER, feature_names=list(FEATURE_NAMES),
            code_sha256=sha256_file(Path(__file__)),
            parent_code_sha256=sha256_file(Path(base.__file__)),
            base_channel=base.base.channel_document(layout), decision_policy='observations_only')

    def extract(self, client, blind, source_check=None):
        from src.judge import codex_transport
        parser = lambda raw: self.parse_response(raw, blind)
        if source_check:
            source_check()
        with codex_transport.instructions(self.DEVELOPER), cache.validation(parser):
            raw = client.run(self.prompt_for(blind), self.response_schema(blind))
        if source_check:
            source_check()
        result = parser(raw)
        tracing.note('features', dict(valid=True, parsed=result, channel=CHANNEL))
        return result
