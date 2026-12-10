"""Train-only additive citation probe on authenticated saved development draws."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import time

import numpy as np

from src.infrastructure.cache import digest
from src.infrastructure.storage import atomic_write, write_json
from src.judge.features import citation_cues as cues, utterance_attribution_features as utterance
from src.judge.gbdt import GBDTScorer
from . import identity_ablation as ablation
from .gbdt_evidence import _refit


def fit_addition(study, inputs, saved, indices, fit):
    """Use only the certified training rows; development is not an argument."""
    rows = inputs.read(study / 'training.json')['rows']
    entries = inputs.read(study / 'features.json')['entries']
    left, right = [], []
    for row in rows:
        features = entries[row['case_id']]['features']
        vectors = saved.channel.option_vectors(saved.layout, features, row['blind'], row['metadata'])
        added = cues.option_additions(features, row['blind'])
        for target, vector, extra in zip((left, right), vectors, added):
            target.append(np.concatenate((vector[indices], extra)))
    left, right = np.asarray(left), np.asarray(right)
    labels = np.asarray([row['human_option'] == 'A' for row in rows], dtype=float)
    ids = [row['case_id'] for row in rows]
    width = len(indices)
    ablation._require(digest(dict(case_ids=ids, left=left[:, :width].tolist(),
        right=right[:, :width].tolist(), labels=labels.tolist())) == fit['matrix_sha256'],
        '引用增量改变了已认证的基础训练矩阵或标签')
    document = _refit(fit['recipe'], left, right, labels)
    support = {}
    human = np.where(labels[:, None] == 1, left[:, width:], right[:, width:])
    generated = np.where(labels[:, None] == 1, right[:, width:], left[:, width:])
    for index, name in enumerate(cues.FEATURE_NAMES):
        support[name] = dict(human=int(human[:, index].sum()), generated=int(generated[:, index].sum()))
    return document, dict(training_pairs=len(rows), evaluation_used_for_fit=False,
        added_feature_names=list(cues.FEATURE_NAMES), training_support=support,
        matrix_sha256=digest(dict(case_ids=ids, left=left.tolist(), right=right.tolist(), labels=labels.tolist())))


def split_counts(document, names):
    booster = json.loads(document['parameters']['booster_json'])
    counts = Counter(index for tree in booster['learner']['gradient_booster']['model']['trees']
                     for index, child in zip(tree['split_indices'], tree['left_children']) if child >= 0)
    return {name: counts[index] for index, name in enumerate(names)}


def summarize(entries, failures):
    populations = dict(all=entries, group=[r for r in entries if r['chat_type'] == 'group'],
        private=[r for r in entries if r['chat_type'] == 'private'],
        cue_active=[r for r in entries if any(r['citation_cues'].values())],
        cue_absent=[r for r in entries if not any(r['citation_cues'].values())])
    paired = {name: ablation._summary(rows) for name, rows in populations.items()}
    coverage = {name: ablation._coverage(paired[name], [r for r in failures
        if name == 'all' or r['chat_type'] == name]) for name in ('all', 'group', 'private')}
    return paired, coverage


def write_report(report, output):
    write_json(output / 'report.json', report)
    title = '补充训练案例开发诊断' if report.get('supplement_fit') else '新增特征开发诊断'
    lines = [f'# 引用形式与言论归属：{title}', '', report['limitation'], '',
        '| 分层 | 成功题 | 对照判对 | 候选判对 | 胜 | 负 | 平 | 净胜 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name, row in report['paired'].items():
        lines.append(f"| {name} | {row['total']} | {row['baseline_correct']} | {row['candidate_correct']}"
                     f" | {row['improved']} | {row['regressed']} | {row['ties']} | {row['net']:+d} |")
    coverage = report['coverage']['all']
    lines.extend(['', f"完整题单 {coverage['population']}；成功 {coverage['successful']}；"
        f"失败 {coverage['failed']}（不计平局）；净胜界限 [{coverage['net_lower']}, {coverage['net_upper']}]。",
        f"训练配对 {report['fit']['training_pairs']}；维度 {report['dimensions']['base']} → "
        f"{report['dimensions']['full']}；新增模型请求 0；耗时 {report['seconds']:.1f} 秒。",
        f"旧完整模型保存概率最大复现误差 {report['reproduction']['saved_probability_max_error']:.8g}。",
        f"配对符号检验 p={report['paired']['all']['sign_p']:.8g}。",
        f"诊断结果：{report['diagnostic_outcome']}；不创建候选、不晋级、不改变生产指针。",
        '', '## 新维度训练支持与使用', '',
        '| 特征 | 真人侧出现 | 生成侧出现 | 树分裂次数 |', '| --- | ---: | ---: | ---: |'])
    for name, support in report['addition_fit']['training_support'].items():
        lines.append(f"| {name} | {support['human']} | {support['generated']} | {report['added_split_counts'][name]} |")
    if report.get('supplement_fit'):
        fit = report['supplement_fit']
        lines.extend(['', f"真实新增训练对 {fit['supplement_pairs']}；原训练 {fit['original_pairs']}；合计 {fit['training_pairs']}。",
            '下表为新增样本的支持；上表为原训练支持，树分裂数为扩样后模型。', '',
            '| 特征 | 新增真人侧 | 新增生成侧 |', '| --- | ---: | ---: |'])
        for name, support in fit['supplement_support'].items():
            lines.append(f"| {name} | {support['human']} | {support['generated']} |")
    lines.extend(['', f"## 对现用判官 {report['original_baseline_ref']} 的直接比较", '',
        '| 分层 | 成功题 | 胜 | 负 | 平 | 净胜 |', '| --- | ---: | ---: | ---: | ---: | ---: |'])
    for name, row in report['against_production'].items():
        lines.append(f"| {name} | {row['total']} | {row['improved']} | {row['regressed']} | {row['ties']} | {row['net']:+d} |")
    lines.extend(['', '## 判定翻转（机器统计，不是人工目标错误标签）'])
    for row in report['entries']:
        if row['cohort'] not in ('improved', 'regressed'):
            continue
        lines.extend(['', f"### {row['cohort']} / {row['chat_type']} / {row['case_id']}",
            f"真人：{' / '.join(row['replies']['human'])}",
            f"生成：{' / '.join(row['replies']['generated'])}",
            f"真人概率：{row['base_probability_human']:.4f} → {row['full_probability_human']:.4f}",
            f"新维度：{json.dumps(row['citation_cues'], ensure_ascii=False)}"])
    atomic_write(output / 'report.md', '\n'.join(lines) + '\n')


def run(directory, output, *, supplement=None):
    started = time.monotonic()
    directory, output = Path(directory), ablation.analysis_output(output)
    ablation._require(not (output / 'report.json').exists(), '已有诊断结果，请复用，不覆盖或重复运行')
    inputs = ablation.Inputs()
    for path in (__file__, cues.__file__, ablation.__file__):
        inputs.capture(path)
    spec, state, study, saved, pack = ablation.saved_development(directory, inputs)
    ablation._require(saved.channel is utterance, '引用诊断要求已有认证言论归属抽取')
    base_document, indices, fit = ablation.fit_base(study, inputs, saved, control='candidate-training')
    ablation._require(not set(fit['training_case_ids']).intersection(r['case_id'] for r in pack['rows']),
                     '训练与开发题目重合，停止引用诊断')
    document, addition_fit = fit_addition(study, inputs, saved, indices, fit)
    control_document, supplement_fit = base_document, None
    if supplement is not None:
        from . import citation_training
        supplement = Path(supplement)
        supplement_spec, supplemented, supplement_fit = citation_training.verified_fit(supplement)
        ablation._require(supplement_spec['proposal']['source_study'] == study.name
            and supplement_fit['original_matrix_sha256'] == addition_fit['matrix_sha256'],
            '补样必须继承本对照的原训练矩阵')
        for path in (citation_training.__file__, *supplement.glob('*.json')):
            inputs.capture(path)
        control_document, document = document, supplemented
    vectors, additions = [], []
    def observe(observation, original):
        extra = cues.option_additions(observation['features'], observation['blind'])
        vectors.append(tuple(np.concatenate((vector[indices], value))
                             for vector, value in zip(original, extra)))
        human = 0 if observation['human_option'] == 'A' else 1
        additions.append({origin: [name for name, value in zip(cues.OBSERVATIONS, extra[index]) if value]
                          for origin, index in (('human', human), ('generated', 1 - human))})
    entries, reproduction = ablation.compare_saved(directory, pack['rows'], inputs, saved,
        GBDTScorer(base_document), indices, completed_metrics=state['metrics'], observe=observe)
    failures = reproduction.pop('failed_entries')
    probabilities = GBDTScorer(document).probability_a(
        np.asarray([v[0] for v in vectors]), np.asarray([v[1] for v in vectors])) if entries else []
    if supplement is not None and entries:
        control_probabilities = GBDTScorer(control_document).probability_a(
            np.asarray([v[0] for v in vectors]), np.asarray([v[1] for v in vectors]))
        for row, probability in zip(entries, control_probabilities):
            row.update(baseline_correct=('A' if probability >= .5 else 'B') == row['human_option'],
                base_probability_a=float(probability),
                base_probability_human=float(probability if row['human_option'] == 'A' else 1 - probability))
    for row, probability, active in zip(entries, probabilities, additions):
        correct = ('A' if probability >= .5 else 'B') == row['human_option']
        row.update(previous_candidate_correct=row['candidate_correct'],
            previous_probability_a=row['full_probability_a'], candidate_correct=correct,
            full_probability_a=float(probability),
            full_probability_human=float(probability if row['human_option'] == 'A' else 1 - probability),
            citation_cues=active)
        row['cohort'] = ('both_correct' if row['baseline_correct'] and correct else
                        'regressed' if row['baseline_correct'] else 'improved' if correct else 'both_wrong')
    paired, coverage = summarize(entries, failures)
    production_paired, production_coverage = summarize(
        [dict(row, baseline_correct=row['original_baseline_correct']) for row in entries], failures)
    names = [*fit['base_feature_names'], *cues.FEATURE_NAMES]
    splits = split_counts(document, names)
    predecessor = fit['matched_predecessor']
    report = dict(schema=1, kind='saved_citation_supplement_v1' if supplement else 'saved_citation_addition_v1', experiment=directory.name,
        original_candidate_ref=spec['candidate_ref'], original_baseline_ref=spec['baseline_ref'],
        feature_encoding=cues.NAME, model_requests=0, adoption_changed=False, promotion_eligible=False,
        limitation=f"固定同一份候选训练抽取、配方和开发抽取；仅给基础{len(indices)}维新增引用形式与主体线索。"
            '抽取、训练标签、超参均不变；两侧均由GBDT直接判定，不应用评分后纠偏。'
            f"旧维训练与{predecessor['judge_ref']}存在{predecessor['changed_training_pairs']}条配对差异；"
            '基础组身份以所附训练证明为准。这是开发诊断，不是正式准入。'
            '表面措辞不是正确性标签，未知来源不视为错位。重新拟合可改变无新线索题目的判定。',
        dimensions=dict(base=len(names) if supplement else len(indices), full=len(names)), fit=fit, addition_fit=addition_fit,
        supplement_fit=supplement_fit, against_production=production_paired,
        against_production_coverage=production_coverage,
        added_split_counts={name: splits[name] for name in cues.FEATURE_NAMES},
        paired=paired, coverage=coverage, failed_entries=failures, reproduction=reproduction,
        diagnostic_outcome=('positive_requires_formal_comparison' if coverage['all']['net_lower'] > 0
                            else 'no_positive_increment'),
        evidence=inputs.evidence(), entries=entries, seconds=time.monotonic() - started)
    if supplement is not None:
        report['limitation'] = ('固定原392维特征、布局、抽取条件与GBDT配方，只增加经Data认证的训练案例。'
            '对照为原训练392维与扩样392维；另列对现用判官的直接结果。'
            '开发抽取复用，失败题保留；不应用评分后纠偏。这是开发诊断，不是正式准入。'
            '表面措辞不是正确性标签，未知来源不视为错位；重新拟合也可改变无新线索题目的判定。')
    write_json(output / 'base_scorer.json', control_document)
    write_json(output / 'scorer.json', document)
    write_json(output / 'feature_encoding.json', dict(name=cues.NAME, feature_names=names,
        source_channel=saved.channel.CHANNEL, training_recipe=fit['recipe']))
    write_report(report, output)
    return report
