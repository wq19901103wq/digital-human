"""Train-only feature ablation against authenticated, saved development draws."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import time

import numpy as np

from src.data.history.sources import stamp
from src.infrastructure import tracing
from src.infrastructure.cache import digest
from src.infrastructure.config import ConfigError, sha256_file, valid_name
from src.infrastructure.storage import atomic_write, read_json, write_json
from src.judge.diagnostics.identity_report import SavedAttribution, _families, _observation, _paired
from src.judge.features import response_role_features as role, utterance_attribution_features as utterance
from src.judge.features import wiki_conflict_features as wiki
from src.judge.gbdt import GBDTScorer
from . import gates, identity_training_evidence as proof, protocol, record_contract, versions
from .gbdt_evidence import _refit
from .materials import validation
from .materials.seals import InputSeal


LIMITATION = ('固定联合抽取结果，仅检验身份／角色特征维度的增量；'
    '不是本人背景提示词的独立因果检验，也不是相对生产判官的正式验收。'
    '重新拟合后树结构会变化，不能将差异解释成某条规则的直接作用。')


def _require(condition, message):
    if not condition:
        raise ConfigError(message)


class Inputs:
    def __init__(self):
        self.stamps = {}
        self.documents = {}

    def capture(self, path):
        path = Path(path)
        self.stamps.setdefault(path, stamp(path))
        return path

    def read(self, path):
        path = self.capture(path)
        if path not in self.documents:
            self.documents[path] = read_json(path)
        return self.documents[path]

    def evidence(self):
        InputSeal(self.stamps).check()
        hashes = {str(path): sha256_file(path) for path in self.stamps}
        InputSeal(self.stamps).check()
        return hashes


def _indices(names, base_names, identity_names):
    _require(len(set(names)) == len(names) and len(set(base_names)) == len(base_names)
        and not set(base_names).intersection(identity_names)
        and names == [*base_names, *identity_names], '消融特征布局或分组不符')
    return [names.index(name) for name in base_names]


def _groups(saved, layout):
    if saved.channel in (utterance, wiki):
        return [*layout['feature_names'], *role.FEATURE_NAMES], list(saved.channel.FEATURE_NAMES)
    if saved.channel is role:
        return layout['feature_names'], list(role.FEATURE_NAMES)
    return layout['feature_names'], list(saved.channel.IDENTITY_NAMES)


def _matched_predecessor(spec, inputs, rows, left, right, labels, document, control):
    """The additive channel must retain the predecessor's actual training values."""
    binding = spec['inherited']
    study = versions.PRIVATE / 'judge_training' / valid_name(binding['source_study'])
    prior = inputs.read(study / 'spec.json')
    prior_rows = inputs.read(study / 'training.json')['rows']
    entries = inputs.read(study / 'features.json')['entries']
    layout = inputs.read(study / 'base_layout.json')
    inputs.capture(study / 'feature_channel.json')
    receipt = inputs.read(study / 'fit_receipt.json')
    scorer = inputs.read(study / 'scorer.json')
    _require(sha256_file(study / 'spec.json') == binding['source_spec_sha256']
        and prior['feature_channel'] == role.CHANNEL and prior['recipe'] == spec['recipe']
        and prior_rows == rows, '言论消融前驱训练样本、通道或配方不同')
    original = proof.matrices(prior_rows, entries, layout, prior['feature_channel'])
    _require(left.shape == original[0].shape and right.shape == original[1].shape
        and np.array_equal(labels, original[2]), '言论消融前驱矩阵布局或标签不同')
    identical = np.array_equal(left, original[0]) and np.array_equal(right, original[1])
    if control == 'predecessor':
        _require(identical, '言论消融原有维度的训练抽取不同，不能单独归因于新增特征')
    reference = document if identical else _refit(prior['recipe'], *original)
    _require(receipt == proof.receipt(study, prior, prior_rows, entries, layout)
        and sha256_file(study / 'scorer.json') == binding['config']['assets']['scorer.json']
        and scorer == reference, '言论消融无法复现前驱GBDT及拟合凭据')
    names = prior['channel']['feature_names']
    changes = []
    for index, row in enumerate(rows):
        values = [dict(option=option, feature=names[column], predecessor=float(before[index, column]),
                       candidate=float(after[index, column]))
            for option, before, after in (('A', original[0], left), ('B', original[1], right))
            for column in np.flatnonzero(before[index] != after[index])]
        if values:
            changes.append(dict(case_id=row['case_id'], values=values))
    return dict(judge_ref=binding['judge_ref'], study=study.name,
                training_matrix_identical=identical, refitted_scorer_identical=scorer == document,
                predecessor_scorer_reproduced=True, changed_training_pairs=len(changes),
                changed_values=sum(len(row['values']) for row in changes), training_changes=changes,
                scorer_sha256=sha256_file(study / 'scorer.json'))


def fit_base(study, inputs, saved, *, control='predecessor'):
    _require(control in ('predecessor', 'candidate-training'), '未知消融控制方式')
    _require(control == 'predecessor' or saved.channel in (utterance, wiki),
             '候选训练控制目前只支持新增言论归属或Wiki通道')
    spec = inputs.read(study / 'spec.json')
    rows = inputs.read(study / 'training.json')['rows']
    entries = inputs.read(study / 'features.json')['entries']
    layout = inputs.read(study / 'base_layout.json')
    channel = inputs.read(study / 'feature_channel.json')
    receipt = inputs.read(study / 'fit_receipt.json')
    _require(spec['recipe'] == proof.RECIPE and spec['evaluation_used_for_fit'] is False,
             '消融必须沿用冻结训练配方且不得使用评测材料拟合')
    _require(spec['feature_channel'] == saved.channel.CHANNEL
        and channel == spec['channel']
        and sha256_file(inputs.capture(study / 'scorer.json')) == saved.evidence['assets']['scorer.json'],
        '消融训练通道或完整模型与冻结候选不同')
    _require(len(rows) == spec['training_total'] and len({row['case_id'] for row in rows}) == len(rows)
        and set(entries) == {row['case_id'] for row in rows}
        and all(entry.get('status') == 'ok' for entry in entries.values()), '消融训练配对不完整')
    base_names, removed_names = _groups(saved, layout)
    indices = _indices(channel['feature_names'], base_names, removed_names)
    _require(channel['feature_names'] == saved.names, '训练与开发特征布局不一致')
    left, right, labels = proof.matrices(rows, entries, layout, spec['feature_channel'])
    _require(receipt == proof.receipt(study, spec, rows, entries, layout), '消融训练矩阵与拟合凭据不符')
    document = _refit(spec['recipe'], left[:, indices], right[:, indices], labels)
    evidence = dict(control=control, training_pairs=len(rows), training_case_ids=[row['case_id'] for row in rows],
        training_sha256=digest(rows), labels_sha256=digest(labels.tolist()),
        recipe=spec['recipe'], full_fit_receipt=receipt, evaluation_used_for_fit=False,
        base_feature_names=base_names, removed_feature_names=removed_names,
        matrix_sha256=digest(dict(case_ids=[row['case_id'] for row in rows],
            left=left[:, indices].tolist(), right=right[:, indices].tolist(), labels=labels.tolist())))
    if saved.channel in (utterance, wiki):
        evidence['matched_predecessor'] = _matched_predecessor(
            spec, inputs, rows, left[:, indices], right[:, indices], labels, document, control)
    return document, indices, evidence


def _summary(rows):
    result = _paired(rows)
    result['ties'] = result['both_correct'] + result['both_wrong']
    result['sign_p'] = protocol.sign_test_two_sided(result['improved'], result['regressed'])
    return result


def compare_saved(directory, packed_rows, inputs, saved, base, indices, *, completed_metrics=None,
                  observe=None):
    inputs.capture(directory / 'cases.jsonl')
    if completed_metrics is not None:
        record_contract.validate_completion(directory, completed_metrics)
    records, retries = protocol.summarize_final_records(directory / 'cases.jsonl')
    ids = [row['case_id'] for row in packed_rows]
    _require(ids and len(set(ids)) == len(ids) and set(records) == set(ids)
        and all(row.get('status') in (('ok', 'failed') if completed_metrics is not None else ('ok',))
                for row in records.values()), '开发记录缺失或失败，不能缩样本消融')
    entries, failures, left, right = [], [], [], []
    for case in packed_rows:
        record = records[case['case_id']]
        inputs.capture(directory / 'traces' / (valid_name(record['trace_ref']) + '.json'))
        trace = tracing.read(directory, record['trace_ref'])
        _require(trace.get('status') == record['status'] and trace.get('case_id') == case['case_id']
            and trace.get('case') == case, '开发实录与冻结回复包不同')
        _require(case['chat_type'] in ('group', 'private'), '未知聊天类型')
        if record['status'] == 'failed':
            failures.append(dict(case_id=case['case_id'], trace_ref=record['trace_ref'],
                chat_type=case['chat_type'], reason=record.get('reason', '')))
            continue
        observation = _observation(trace, record, 'candidate')
        channels = {event['data'].get('channel') for operation in trace.get('operations', [])
            if operation.get('kind') == 'judge' and operation.get('branch') == 'candidate'
            and operation.get('round') == 0 and operation.get('status') == 'ok'
            for event in operation.get('events', []) if event.get('kind') == 'features'} - {None}
        allowed_channels = ({role.CHANNEL, saved.channel.CHANNEL} if saved.channel in (utterance, wiki)
                            else {saved.channel.CHANNEL})
        _require(saved.channel.CHANNEL in channels and channels <= allowed_channels,
                 '开发抽取通道与候选不一致')
        vectors = saved.channel.option_vectors(saved.layout, observation['features'],
                                               observation['blind'], observation['metadata'])
        if observe is not None:
            observe(observation, vectors)
        left.append(vectors[0])
        right.append(vectors[1])
        human = observation['human_option']
        generated = 'B' if human == 'A' else 'A'
        entries.append(dict(case_id=case['case_id'], trace_ref=record['trace_ref'],
            chat_type=case['chat_type'], human_option=human,
            original_baseline_correct=record['baseline_correct'],
            candidate_correct=record['candidate_correct'],
            saved_probability_a=observation['probability_a'],
            replies=dict(human=case['human_reply'], generated=case['ai_replies']),
            identity={origin: _families(observation, 'option_' + option)
                      for origin, option in (('human', human), ('generated', generated))},
            context=case['context']))
    left, right = np.asarray(left), np.asarray(right)
    full_probabilities = saved.scorer.probability_a(left, right) if entries else []
    base_probabilities = base.probability_a(left[:, indices], right[:, indices]) if entries else []
    maximum_error = 0.
    for entry, full_probability, base_probability in zip(entries, full_probabilities, base_probabilities):
        error = abs(float(full_probability) - entry['saved_probability_a'])
        maximum_error = max(maximum_error, error)
        full_correct = ('A' if full_probability >= .5 else 'B') == entry['human_option']
        _require(error <= 1e-5 and full_correct == entry['candidate_correct'],
                 '完整模型无法复现保存概率或判定，停止消融')
        base_correct = ('A' if base_probability >= .5 else 'B') == entry['human_option']
        human_a = entry['human_option'] == 'A'
        entry.update(baseline_correct=base_correct, base_probability_a=float(base_probability),
            full_probability_a=float(full_probability),
            base_probability_human=float(base_probability if human_a else 1 - base_probability),
            full_probability_human=float(full_probability if human_a else 1 - full_probability))
        entry['cohort'] = ('both_correct' if base_correct and full_correct else 'regressed' if base_correct
                           else 'improved' if full_correct else 'both_wrong')
    return entries, dict(saved_probability_max_error=maximum_error, retries=retries,
                         failed_entries=failures)


def _coverage(summary, failures):
    missing = len(failures)
    lower, upper = summary['net'] - missing, summary['net'] + missing
    return dict(population=summary['total'] + missing, successful=summary['total'], failed=missing,
        all_successful=missing == 0, net_lower=lower, net_upper=upper,
        direction_with_missing='positive' if lower > 0 else 'negative' if upper < 0 else 'inconclusive')


def write_report(report, output):
    write_json(output / 'report.json', report)
    lines = ['# 身份／角色特征离线消融（开发诊断）', '', report['limitation'], '',
        '训练只用原训练集；开发保存特征仅用于预测。基础组与完整组使用同一批联合抽取结果。', '',
        '| 分层 | 题数 | 仅基础判对 | 完整判对 | 胜 | 负 | 平 | 净胜 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name, value in report['paired'].items():
        lines.append(f"| {name} | {value['total']} | {value['baseline_correct']} | {value['candidate_correct']}"
            f" | {value['improved']} | {value['regressed']} | {value['ties']} | {value['net']:+d} |")
    lines.extend(['', '## 完整题单与失败缺口', '',
        '上表仅统计可评分成功题；失败题不计为平局、不删除出题单。完整题单净胜界限按每道失败题可能贡献 -1 至 +1 计算，'
        '不是置信区间，也不改变正式实验判决。', '',
        '| 分层 | 题单 | 成功 | 失败 | 完整题单净胜下界 | 上界 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |'])
    for name, value in report['coverage'].items():
        lines.append(f"| {name} | {value['population']} | {value['successful']} | {value['failed']}"
                     f" | {value['net_lower']:+d} | {value['net_upper']:+d} |")
    for entry in report['failed_entries']:
        lines.append(f"- 失败题 `{entry['case_id']}`（{entry['chat_type']}），"
                     f"trace `{entry['trace_ref']}`：{entry['reason']}")
    lines.extend(['', f"训练配对：{report['fit']['training_pairs']}；"
        f"特征：{report['dimensions']['base']} → {report['dimensions']['full']}。",
        f"新增模型请求：0；完整模型概率最大复现误差：{report['reproduction']['saved_probability_max_error']:.8g}。",
        '', '## 三组判对数', '', '| 分层 | 原实验对照 | 同抽取仅基础 | 同抽取完整 |',
        '| --- | ---: | ---: | ---: |'])
    for name, value in report['three_way_correct'].items():
        lines.append(f"| {name} | {value['original_baseline']} | {value['base']} | {value['full']} |")
    predecessor = report['fit'].get('matched_predecessor')
    if predecessor:
        if predecessor['training_matrix_identical'] and predecessor['refitted_scorer_identical']:
            lines.extend(['', f"原有训练矩阵及重拟合模型均与 {predecessor['judge_ref']} 完全一致。"])
        else:
            lines.extend(['', f"候选与 {predecessor['judge_ref']} 的旧维训练值存在差异："
                f"{predecessor['changed_training_pairs']} 个配对、{predecessor['changed_values']} 个向量值。",
                '此对照固定候选保存的训练抽取；不能声称基础组等于前驱，也不能消除旧训练抽取变化的影响。',
                f"原前驱模型已按其自身训练矩阵复现；消融基础模型与前驱相同："
                f"{predecessor['refitted_scorer_identical']}。"])
        lines.extend(['两组预测都仅由GBDT输出，不应用评分后的归属纠偏。',
            '原实验对照仍包含旧纠偏，其胜负不是新增维度的单变量收益。'])
    else:
        lines.extend(['', '原实验对照与同抽取基础组之间仍混有提示词／抽取结果变化，不能归因于本人背景本身。'])
    lines.extend([
                  '', '## 判定改变的案例', '', '按真人概率变化绝对值展示；不是人工确认的身份错误标签。'])
    for cohort in ('regressed', 'improved'):
        for chat_type in ('group', 'private'):
            selected = [entry for entry in report['entries']
                        if entry['cohort'] == cohort and entry['chat_type'] == chat_type]
            selected.sort(key=lambda entry: abs(entry['full_probability_human']
                                                - entry['base_probability_human']), reverse=True)
            for entry in selected[:4]:
                lines.extend(['', f"### {cohort} / {chat_type} / {entry['case_id']}",
                    f"真人：{' / '.join(entry['replies']['human'])}",
                    f"生成：{' / '.join(entry['replies']['generated'])}",
                    f"真人概率：{entry['base_probability_human']:.4f} → {entry['full_probability_human']:.4f}"])
                for origin in ('human', 'generated'):
                    states = ', '.join(f"{family}={value.get('state') or '/'.join(value.get('states', []))}"
                                       for family, value in entry['identity'][origin].items())
                    lines.append(f'{origin}：{states}')
    atomic_write(output / 'report.md', '\n'.join(lines) + '\n')


def analysis_output(output):
    output = Path(output).resolve()
    analysis = (versions.PRIVATE / 'analysis').resolve()
    _require(output != analysis and output.is_relative_to(analysis), '消融产物只能写入当前实例 analysis 子目录')
    return output


def saved_development(directory, inputs):
    """Authenticate frozen inputs once for offline, train-only diagnostics."""
    spec = inputs.read(directory / 'spec.json')
    state = inputs.read(directory / 'state.json')
    _require(spec.get('kind') == 'judge_eval' and spec.get('dataset') == 'development'
        and spec.get('protocol', {}).get('flip_extra_rounds') == 0
        and state.get('status') == 'finished', '消融只接受已完成的单票开发比较')
    judge = versions.PRIVATE / 'judges' / valid_name(spec['candidate_ref'])
    for name in ('config.json', 'base_layout.json', 'feature_channel.json', 'scorer.json', 'source_judge.json'):
        inputs.capture(judge / name)
    study = proof.candidate_study(judge)
    with validation.verified_materials():
        gates.verify_learning(spec, historical_directory=directory)
    saved = SavedAttribution(judge)
    pack_path = versions.PRIVATE / 'judge_eval' / valid_name(spec['pack_ref']) / 'pack.json'
    pack = inputs.read(pack_path)
    _require(sha256_file(pack_path) == spec['pack_sha256'], '冻结开发包发生变化')
    _require(isinstance(state.get('metrics'), dict), '已完成实验缺少正式汇总指标')
    return spec, state, study, saved, pack


def run(directory, output, *, control='predecessor'):
    directory, output = Path(directory), analysis_output(output)
    started = time.monotonic()
    inputs = Inputs()
    spec, state, study, saved, pack = saved_development(directory, inputs)
    document, indices, fit = fit_base(study, inputs, saved, control=control)
    base = GBDTScorer(document)
    entries, reproduction = compare_saved(directory, pack['rows'], inputs, saved, base, indices,
                                          completed_metrics=state['metrics'])
    failures = reproduction.pop('failed_entries')
    _require(not set(fit['training_case_ids']).intersection(row['case_id'] for row in pack['rows']),
             '训练与开发题目重合，停止消融')
    populations = defaultdict(list)
    for entry in entries:
        populations[entry['chat_type']].append(entry)
    populations = dict(all=entries, group=populations['group'], private=populations['private'])
    paired = {name: _summary(rows) for name, rows in populations.items()}
    report = dict(schema=1, kind='saved_identity_ablation_v1', experiment=directory.name,
        candidate_ref=spec['candidate_ref'], original_baseline_ref=spec['baseline_ref'],
        model_requests=0, adoption_changed=False, evaluation_started=False, promotion_eligible=False,
        limitation=((('固定候选自身保存的训练特征；旧维可能不同于前驱，结论仅条件于这份候选训练抽取。'
                      if control == 'candidate-training' else '')
                     + f'固定原有训练特征、配方和同批开发抽取，只比较新增{len(saved.channel.FEATURE_NAMES)}维'
                     + ('Wiki事实对照特征；' if saved.channel is wiki else '言论归属特征；')
                     +
                     '两侧均由GBDT直接判定。这是保留完整开发题单的单变量消融，不是生产固定验收。'
                     '仅成功题有配对判定；失败缺口单列并给出完整题单净胜界限。'
                     '重新拟合会改变树结构，不能把每个翻转直接解释为目标错误已修复。')
                    if saved.channel in (utterance, wiki) else LIMITATION),
        dimensions=dict(base=base.dimensions, full=saved.scorer.dimensions),
        fit=fit, reproduction=reproduction, evidence=inputs.evidence(),
        paired=paired, failed_entries=failures,
        coverage={name: _coverage(summary, [row for row in failures
                  if name == 'all' or row['chat_type'] == name]) for name, summary in paired.items()},
        three_way_correct={name: dict(original_baseline=sum(row['original_baseline_correct'] for row in rows),
            base=sum(row['baseline_correct'] for row in rows), full=sum(row['candidate_correct'] for row in rows))
            for name, rows in populations.items()}, entries=entries, seconds=time.monotonic() - started)
    write_json(output / 'base_scorer.json', document)
    write_report(report, output)
    return report
