"""Offline quality of certified supplement fits, without inventing a holdout."""
from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import time

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score

from src.infrastructure.cache import digest
from src.infrastructure.config import ConfigError, valid_name, sha256_file
from src.infrastructure.storage import atomic_write, write_json, write_once_json
from src.judge.gbdt import GBDTScorer
from . import citation_training as training, identity_ablation as reporting, versions
from .citation_recipe import certified_matrices


def paired_metrics(labels, baseline, candidate):
    """A is positive; .5 selects A, exactly as the serving ranker does."""
    labels, baseline, candidate = (np.asarray(value, dtype=float)
                                   for value in (labels, baseline, candidate))
    if (labels.ndim != 1 or labels.shape != baseline.shape or labels.shape != candidate.shape
            or not np.isin(labels, (0, 1)).all()
            or any(not np.isfinite(p).all() or ((p < 0) | (p > 1)).any()
                   for p in (baseline, candidate))):
        raise ConfigError('离线指标标签或配对概率无效')
    total = len(labels)
    def metrics(probability):
        correct = int(((probability >= .5) == labels).sum())
        auc = float(roc_auc_score(labels, probability)) if len(np.unique(labels)) == 2 else None
        return dict(correct=correct, accuracy=correct / total if total else None, roc_auc=auc,
            auc_reason=None if auc is not None else 'empty' if not total else 'single_class',
            log_loss=float(log_loss(labels, probability, labels=[0, 1])) if total else None)
    b, c = (baseline >= .5) == labels, (candidate >= .5) == labels
    wins, losses = int((c & ~b).sum()), int((b & ~c).sum())
    return dict(total=total, human_a=int(labels.sum()), human_b=total-int(labels.sum()),
        baseline=metrics(baseline), candidate=metrics(candidate), wins=wins, losses=losses,
        both_correct=int((b & c).sum()), both_wrong=int((~b & ~c).sum()), net=wins-losses)


def summaries(rows, matrices, original_count, names, added_names, baseline, candidate):
    left, right, labels = matrices
    all_indices = np.arange(len(rows))
    partitions = dict(all=all_indices, original=all_indices[:original_count],
                      supplement=all_indices[original_count:])
    result, support = {}, {}
    for partition, indices in partitions.items():
        strata = dict(all=indices)
        for chat in ('group', 'private'):
            strata[chat] = np.asarray([i for i in indices if rows[i]['blind']['relationship'] == chat], dtype=int)
        support[partition] = {}
        for name in added_names:
            column = names.index(name)
            active = (left[:, column] != 0) | (right[:, column] != 0)
            strata['feature:' + name] = indices[active[indices]]
            human = np.where(labels[indices] == 1, left[indices, column], right[indices, column])
            generated = np.where(labels[indices] == 1, right[indices, column], left[indices, column])
            support[partition][name] = dict(human=int(np.count_nonzero(human)),
                                            generated=int(np.count_nonzero(generated)))
        result[partition] = {key: paired_metrics(labels[ix], baseline[ix], candidate[ix])
                             for key, ix in strata.items()}
    return result, support


def write_report(report, output):
    lines = ['# 补样 GBDT 离线训练指标', '', report['limitation'], '',
        'AUC 正类为 A 是真人；概率为 sigmoid(score(A)-score(B))，不是校准概率。',
        '基线为同特征、同配方、仅原训练集重拟合；候选为已认证补样模型。', '',
        '| 材料 | 分层 | 题数 | 基线正确率 | 候选正确率 | 基线 AUC | 候选 AUC | 胜 | 负 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    def number(value):
        return '未评估' if value is None else f'{value:.4f}'
    for partition, strata in report['training'].items():
        for name in ('all', 'group', 'private'):
            row = strata[name]
            b, c = row['baseline'], row['candidate']
            lines.append(f"| {partition} | {name} | {row['total']} | {number(b['accuracy'])}"
                f" | {number(c['accuracy'])} | {number(b['roc_auc'])} | {number(c['roc_auc'])}"
                f" | {row['wins']} | {row['losses']} |")
    lines.extend(['', '## 损失与目标特征支持', '',
        '特征分层仅表示已有抽取观测，不是独立核对标签；不据此计算 Wiki 误伤／漏判。', '',
        '| 材料 | 基线 log loss | 候选 log loss |', '| --- | ---: | ---: |'])
    for name, strata in report['training'].items():
        row = strata['all']
        lines.append(f"| {name} | {number(row['baseline']['log_loss'])} | {number(row['candidate']['log_loss'])} |")
    lines.extend(['', '| 材料 | 特征 | 真人侧题数 | 生成侧题数 |', '| --- | --- | ---: | ---: |'])
    for partition, features in report['feature_support'].items():
        for name, counts in features.items():
            lines.append(f"| {partition} | {name} | {counts['human']} | {counts['generated']} |")
    lines.extend(['', '独立验证：未评估。没有事先冻结且与特征编码拟合隔离的留出数据。',
        '目标错误修复：未评估；没有独立核对标签。详细配对计数、特征分层和输入绑定见 report.json。'])
    atomic_write(output / 'report.md', '\n'.join(lines) + '\n')
    write_json(output / 'report.json', report)


def comparison_profile(features, labels, rows, crosses, *, ownership=False):
    """Reporting strata are cached proxies, never semantic error labels."""
    human_options = ['option_A' if label else 'option_B' for label in labels]
    generated_options = ['option_B' if label else 'option_A' for label in labels]
    masks = dict(all=np.ones(len(rows), dtype=bool),
        group=np.asarray([row['blind']['relationship'] == 'group' for row in rows]),
        private=np.asarray([row['blind']['relationship'] == 'private' for row in rows]))
    if ownership:
        for side, options in (('generated', generated_options), ('human', human_options)):
            for state in ('shifted', 'aligned', 'unknown', 'not_applicable'):
                masks[f'{side}_{state}_proxy'] = np.asarray([
                    value['response_role'][option]['state'] == state
                    for value, option in zip(features, options)], dtype=bool)
        return dict(masks=masks, target='generated_shifted_proxy',
            protected=('human_aligned_proxy', 'human_unknown_proxy', 'human_not_applicable_proxy'),
            title='人物归属交叉特征：内部留出比较',
            instructions='逐侧标注：明确主体错置／主体一致／不涉及主体归属／不确定；'
                '只有题内同一命题的主体或对象被明确倒置才标错置。正常接话、打趣、未知事实不自动算错。不猜真人身份。')
    human = [value['base'][option] for value, option in zip(features, human_options)]
    generated = [value['base'][option] for value, option in zip(features, generated_options)]
    masks.update(
        generated_repeat_proxy=np.asarray([v['repeats_context_needlessly'] for v in generated], dtype=bool),
        human_repeat_proxy=np.asarray([v['repeats_context_needlessly'] for v in human], dtype=bool),
        human_social_proxy=np.asarray([v['reply_action'] in crosses.SOCIAL_ACTIONS
            and v['context_fit'] >= 2 and not v['repeats_context_needlessly'] for v in human]),
        human_short_task_proxy=np.asarray([v['reply_action'] in crosses.TASK_ACTIONS
            and v['context_fit'] >= 2 and not v['repeats_context_needlessly']
            and v['length_band'] in ('very_short', 'short') for v in human]))
    return dict(masks=masks, target='generated_repeat_proxy',
        protected=('human_social_proxy', 'human_short_task_proxy'),
        title='信息增量交叉特征：内部留出比较',
        instructions='逐侧标注：无增量复述／正常社交或任务动作／其他／不确定；'
            '确认、共情、短答可有实际对话作用，无需新增事实。不猜真人身份。')


def holdout_comparison(directory, output, spec, receipt, matrices, rows, parent,
                       inputs, modules, started, *, ownership=False):
    """A single cached-feature ablation, with both arms refitted on train only."""
    isolation, crosses = modules
    inputs.capture(isolation.__file__)
    inputs.capture(crosses.__file__)
    entries = {}
    for study in (parent, directory):
        entries.update(inputs.read(study / 'features.json')['entries'])
    features = [entries[row['case_id']]['features'] for row in rows]
    additions = [crosses.option_additions(value) for value in features]
    left, right, labels = matrices
    profile = comparison_profile(features, labels, rows, crosses, ownership=ownership)
    if hasattr(crosses, 'ENCODING'):
        profile['title'] = '人物归属命题文本特征：内部留出比较'
    masks, target, protected = (profile[name] for name in ('masks', 'target', 'protected'))
    candidate_matrices = (np.column_stack((left, [value[0] for value in additions])),
                          np.column_stack((right, [value[1] for value in additions])), labels)
    split = isolation.chat_holdout(rows)
    # The certified full fit above reconstructs historical evidence only. Neither
    # of its predictions is an arm in this comparison. Freeze before both refits.
    plan = dict(schema=1, kind=crosses.VERSION, study=directory.name, split=split,
        recipe=spec['recipe'], added_features=list(crosses.FEATURE_NAMES),
        matrix_sha256=digest(dict(case_ids=[row['case_id'] for row in rows],
            left=candidate_matrices[0].tolist(), right=candidate_matrices[1].tolist(),
            labels=labels.tolist())),
        criteria=dict(test_net='>0', test_auc_delta='>=0', test_log_loss_delta='<=0',
            target_proxy=target, target_proxy_net='>0', protected_proxies=list(protected),
            protected_proxy_net='>=0', group_net='>=0', private_net='>=0',
            minimum_target_proxy_test=20, minimum_protected_human_test=20,
            require_each_protected_nonempty=not ownership,
            target_semantics='requires_separate_blind_review; proxies_are_not_target_labels'),
        inputs=inputs.evidence())
    if hasattr(crosses, 'ENCODING'):
        plan['encoding'] = crosses.ENCODING
    write_once_json(output / 'plan.json', plan)
    inputs.capture(output / 'plan.json')
    train_ix, test_ix = (np.asarray(split[name], dtype=int) for name in ('train', 'test'))
    models, probabilities = [], []
    for values in (matrices, candidate_matrices):
        model = training.joint._refit(spec['recipe'], *(value[train_ix] for value in values))
        models.append(model)
        probabilities.append(GBDTScorer(model).probability_a(*values[:2]))
    baseline, candidate = probabilities
    write_json(output / 'models.json', dict(baseline=models[0], candidate=models[1]))
    metrics = {}
    for name, indices in (('train', train_ix), ('test', test_ix)):
        metrics[name] = {key: paired_metrics(labels[ix], baseline[ix], candidate[ix])
            for key, mask in masks.items() for ix in (indices[mask[indices]],)}
    test = metrics['test']
    enough = (test[target]['total'] >= 20 and
        int(np.logical_or.reduce([masks[name][test_ix] for name in protected]).sum()) >= 20)
    all_test = test['all']
    positive = (all_test['net'] > 0 and all_test['candidate']['roc_auc'] is not None
        and all_test['candidate']['roc_auc'] >= all_test['baseline']['roc_auc']
        and all_test['candidate']['log_loss'] <= all_test['baseline']['log_loss']
        and test[target]['net'] > 0
        and all(test[name]['net'] >= 0 and (ownership or test[name]['total'] > 0)
                for name in protected)
        and all(test[name]['total'] > 0 and test[name]['net'] >= 0 for name in ('group', 'private')))
    chosen = set()
    for name in (target, *protected):
        available = test_ix[masks[name][test_ix]]
        chosen.update(sorted(available, key=lambda i: digest([crosses.VERSION, rows[i]['case_id']]))[:6])
    # No labels, model predictions or extraction flags in the semantic review.
    review = [dict(case_id=rows[i]['case_id'], chat_type=rows[i]['blind']['relationship'],
        context=rows[i]['blind']['context_original'], option_A=rows[i]['blind']['option_A'],
        option_B=rows[i]['blind']['option_B']) for i in sorted(chosen)]
    write_json(output / 'blind_review.json', dict(instructions=profile['instructions'], cases=review))
    result = dict(schema=1, kind=crosses.VERSION, study=directory.name,
        limitation='历史特征、编码和配方已接触过这些材料；两侧仅用同一训练子集重新拟合。'
            '这是冻结观测下的内部聊天留出比较，不是生产模型的独立测试，也不是正式验收。'
            '目标与保护分层是抽取代理，不能代替语义核对或推断目标误伤率。',
        recipe=spec['recipe'], dimensions=dict(baseline=left.shape[1], candidate=candidate_matrices[0].shape[1]),
        training=dict(refit_train=metrics['train']),
        validation=dict(status='controlled_internal_chat_holdout', strata=metrics['test']),
        target_repair=dict(status='not_evaluated', reason='proxy_observations_not_semantic_labels'),
        outcome='needs_blind_semantic_review' if enough and positive else
                'insufficient_target_support' if not enough else 'does_not_meet_prefrozen_criteria',
        formal_experiment_started=False, plan_sha256=digest(plan), fit_receipt=receipt,
        models=dict(baseline_sha256=digest(models[0]), candidate_sha256=digest(models[1])),
        rows=[dict(case_id=row['case_id'], split='test' if i in split['test'] else 'train',
            chat_type=row['blind']['relationship'], human_option=row['human_option'],
            baseline_probability_a=float(baseline[i]), candidate_probability_a=float(candidate[i]),
            strata=[name for name, mask in masks.items() if mask[i]],
            added_A=additions[i][0].tolist(), added_B=additions[i][1].tolist())
            for i, row in enumerate(rows)], evidence=inputs.evidence(), model_requests=0,
        adoption_changed=False, seconds=time.monotonic()-started)
    write_json(output / 'report.json', result)
    lines = ['# ' + profile['title'], '', result['limitation'], '',
        f'两侧同配方、同训练子集；候选只增加 {len(crosses.FEATURE_NAMES)} 列，GBDT 直接输出最终结果。', '',
        '| 集合 | 分层 | 题数 | 基线正确率 | 候选正确率 | 基线 AUC | 候选 AUC | 基线 loss | 候选 loss | 胜 | 负 | 净胜 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    def number(value):
        return '未评估' if value is None else f'{value:.4f}'
    for partition, strata in metrics.items():
        for name, value in strata.items():
            b, c = value['baseline'], value['candidate']
            fields = [number(arm[field]) for field in ('accuracy', 'roc_auc', 'log_loss') for arm in (b, c)]
            lines.append(f"| {partition} | {name} | {value['total']} | " + ' | '.join(fields)
                + f" | {value['wins']} | {value['losses']} | {value['net']:+d} |")
    lines.extend(['', '预冻结判据与来源聊天题单见 plan.json；语义盲审题单见 blind_review.json。',
        f"判断：{result['outcome']}；新增模型请求 0；未开展正式实验，未改变采用指针。"])
    atomic_write(output / 'report.md', '\n'.join(lines) + '\n')
    return result


def implicit_holdout_comparison(directory, output, spec, receipt, matrices, rows,
                                parent, inputs, modules, started):
    isolation, crosses = modules
    inputs.capture(crosses.__file__)
    for path in getattr(crosses, 'INPUT_FILES', ()):
        inputs.capture(path)
    entries = {}
    for study in (parent, directory):
        entries.update(inputs.read(study / 'features.json')['entries'])
    additions = [crosses.option_additions(entries[row['case_id']]['features'], row['blind'])
                 for row in rows]
    left, right, labels = matrices
    candidate = (np.column_stack((left, [value[0] for value in additions])),
                 np.column_stack((right, [value[1] for value in additions])), labels)
    return recipe_holdout_comparison(directory, output, spec, receipt, matrices, rows,
        inputs, isolation, started, addition=dict(matrices=candidate,
            names=list(crosses.FEATURE_NAMES), kind=crosses.VERSION,
            title=getattr(crosses, 'TITLE', '无显式引用承接特征'),
            description=getattr(crosses, 'DESCRIPTION', '追加无显式引用归属输入'),
            encoding=getattr(crosses, 'ENCODING', None)))


def reply_target_addition(ledger, rows, matrices, inputs):
    """Turn archived blind A/B reply references into one numerical column."""
    path = inputs.capture(Path(ledger).resolve())
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as db:
        db.execute('BEGIN')
        observations = db.execute('SELECT case_id, split, payload, anchor, result, error '
                                  'FROM cases ORDER BY seq').fetchall()
        requests = dict(db.execute("SELECT COALESCE(outcome, 'unresolved'), count(*) "
                                   "FROM sends GROUP BY 1"))
    by_id, missing, coverage = {}, {}, {}
    for case_id, split, _, anchor_raw, result_raw, error in observations:
        counts = coverage.setdefault(split, dict(planned=0, saved=0, unknown_options=0))
        counts['planned'] += 1
        if result_raw is None:
            missing[case_id] = error
            continue
        anchor = set(json.loads(anchor_raw))
        result = json.loads(result_raw)
        scores = []
        for option in ('option_A', 'option_B'):
            refs = result[option]['reply_target_refs']
            counts['unknown_options'] += int(not refs)
            scores.append(0 if not refs else 1 if anchor.intersection(refs) else -1)
        by_id[case_id] = scores
        counts['saved'] += 1

    left, right, labels = matrices
    targets = np.asarray([by_id.get(row['case_id'], (0, 0)) for row in rows])
    return dict(matrices=(np.column_stack((left, targets[:, 0])),
                          np.column_stack((right, targets[:, 1])), labels),
        names=['self_topic_reply_target'], kind='self_topic_reply_target_v4',
        title='群聊插话后回复承接对象', description='追加已存抽取中的前文承接对象',
        encoding={'self_topic_reply_target':
            '+1 指向插话前本人最近一轮，−1 只指向其他前文，0 为不确定或不适用'},
        target_ids=set(by_id), missing=missing, coverage=dict(extraction=coverage,
            historical_http_outcomes=requests, observation_sha256=digest(observations)))


def recipe_holdout_comparison(directory, output, spec, receipt, matrices, rows,
                              inputs, isolation, started, candidate_max_depth=None, *, addition=None):
    """Compare one recipe or additive-input change on the same train chats."""
    inputs.capture(isolation.__file__)
    split = isolation.chat_holdout(rows)
    target_report = addition is not None and 'target_ids' in addition
    missing = addition['missing'] if target_report else {}
    candidate_recipe = ({**spec['recipe'], 'max_depth': candidate_max_depth}
                        if addition is None else spec['recipe'])
    recipes = dict(baseline=spec['recipe'], candidate=candidate_recipe)
    arm_matrices = dict(baseline=matrices,
                        candidate=matrices if addition is None else addition['matrices'])
    left, right, labels = matrices
    candidate_left, candidate_right = arm_matrices['candidate'][:2]
    plan = dict(schema=1, kind='gbdt_depth_chat_holdout_v1' if addition is None else addition['kind'],
        study=directory.name,
        split=split, recipes=recipes,
        matrix_sha256=digest(dict(case_ids=[row['case_id'] for row in rows],
            left=candidate_left.tolist(), right=candidate_right.tolist(), labels=labels.tolist())),
        criteria=None if target_report else dict(test_net='>0', test_auc_delta='>=0', test_log_loss_delta='<=0',
                      group_net='>=0', private_net='>=0', require_both_chats_nonempty=True),
        inputs=inputs.evidence())
    if target_report:
        plan['reply_target_materials'] = {**addition['coverage'], 'excluded': missing}
    if addition is not None:
        plan['added_features'] = addition['names']
        if addition.get('encoding') is not None:
            plan['added_feature_encoding'] = addition['encoding']
    write_once_json(output / 'plan.json', plan)
    inputs.capture(output / 'plan.json')
    train_ix, test_ix = (np.asarray([i for i in split[name] if rows[i]['case_id'] not in missing],
                                   dtype=int) for name in ('train', 'test'))
    models, probabilities = {}, []
    for arm, recipe in recipes.items():
        values = arm_matrices[arm]
        models[arm] = training.joint._refit(recipe, *(value[train_ix] for value in values))
        probabilities.append(GBDTScorer(models[arm]).probability_a(*values[:2]))
    baseline, candidate = probabilities
    write_json(output / 'models.json', models)
    masks = dict(all=np.ones(len(rows), dtype=bool), **{chat: np.asarray([
        row['blind']['relationship'] == chat for row in rows]) for chat in ('group', 'private')})
    if target_report:
        masks['reply_target_cases'] = np.asarray(
            [row['case_id'] in addition['target_ids'] for row in rows], dtype=bool)
    metrics = {partition: {name: paired_metrics(labels[ix], baseline[ix], candidate[ix])
        for name, mask in masks.items() for ix in (indices[mask[indices]],)}
        for partition, indices in (('train', train_ix), ('test', test_ix))}
    test = metrics['test']
    overall = test['all']
    positive = (overall['net'] > 0 and overall['candidate']['roc_auc'] is not None
        and overall['candidate']['roc_auc'] >= overall['baseline']['roc_auc']
        and overall['candidate']['log_loss'] <= overall['baseline']['log_loss']
        and all(test[chat]['total'] > 0 and test[chat]['net'] >= 0 for chat in ('group', 'private')))
    test_ids = set(split['test'])
    result = dict(schema=1, kind=plan['kind'], study=directory.name, recipes=recipes,
        limitation='历史特征与切分已用于先前诊断；这是内部受控聊天留出比较，'
            '不是独立最终测试或正式1000题验收，不能据此宣称目标错误率改善。',
        dimensions=dict(baseline=left.shape[1], candidate=candidate_left.shape[1]),
        training=dict(refit_train=metrics['train']),
        validation=dict(status='controlled_internal_chat_holdout', strata=test),
        outcome='descriptive_only' if target_report else (
            'ready_for_formal_candidate' if positive else 'does_not_meet_prefrozen_criteria'),
        formal_experiment_started=False, plan_sha256=digest(plan), fit_receipt=receipt,
        models={arm + '_sha256': digest(model) for arm, model in models.items()},
        rows=[dict(case_id=row['case_id'], split='excluded' if row['case_id'] in missing else
            'test' if i in test_ids else 'train',
            chat_type=row['blind']['relationship'], human_option=row['human_option'],
            baseline_probability_a=float(baseline[i]), candidate_probability_a=float(candidate[i]))
            for i, row in enumerate(rows)], evidence=inputs.evidence(), model_requests=0,
        adoption_changed=False, seconds=time.monotonic()-started)
    if target_report:
        result['reply_target_materials'] = plan['reply_target_materials']
        result['prediction_changes'] = {
            partition: {name: dict(
                probabilities=int(np.count_nonzero(baseline[ix] != candidate[ix])),
                choices=int(np.count_nonzero((baseline[ix] >= .5) != (candidate[ix] >= .5))))
                for name, mask in masks.items() for ix in (indices[mask[indices]],)}
            for partition, indices in (('train', train_ix), ('test', test_ix))}
    if addition is not None:
        from .citation_ablation import split_counts
        added_names = addition['names']
        result['added_split_counts'] = split_counts(models['candidate'],
            [*receipt['feature_names'], *added_names])
        result['added_split_counts'] = {name: result['added_split_counts'][name] for name in added_names}
        result['feature_support'] = {}
        for partition, indices in (('train', train_ix), ('test', test_ix)):
            result['feature_support'][partition] = {}
            for j, name in enumerate(added_names, start=left.shape[1]):
                human = np.where(labels[indices] == 1, candidate_left[indices, j], candidate_right[indices, j])
                generated = np.where(labels[indices] == 1, candidate_right[indices, j], candidate_left[indices, j])
                result['feature_support'][partition][name] = dict(
                    human=int(np.count_nonzero(human)), generated=int(np.count_nonzero(generated)))
        for i, row in enumerate(result['rows']):
            row.update(added_A=candidate_left[i, left.shape[1]:].tolist(),
                       added_B=candidate_right[i, left.shape[1]:].tolist())
    write_json(output / 'report.json', result)
    description = (f"唯一变量 max_depth: {recipes['baseline']['max_depth']} → {candidate_max_depth}；特征列及其余配方相同。"
        if addition is None else f"唯一变量：{addition['description']}；原列、配方和切分相同。")
    title = '分类器深度' if addition is None else addition['title']
    lines = [f'# {title}：内部聊天留出比较', '', result['limitation'], '', description, '',
        '| 集合 | 分层 | 题数 | 基线正确率 | 候选正确率 | 基线AUC | 候选AUC | 基线loss | 候选loss | 胜 | 负 | 净胜 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for partition, strata in metrics.items():
        for name, value in strata.items():
            fields = [arm[field] for field in ('accuracy', 'roc_auc', 'log_loss')
                      for arm in (value['baseline'], value['candidate'])]
            values = ['未评估' if value is None else f'{value:.6f}' for value in fields]
            lines.append(f"| {partition} | {name} | {value['total']} | " + ' | '.join(values)
                + f" | {value['wins']} | {value['losses']} | {value['net']:+d} |")
    if addition is not None:
        lines.extend(['', '新增列是抽取观测，不是错误标签。', '',
            '| 特征 | train真人 | train生成 | test真人 | test生成 | 树分裂次数 |',
            '| --- | ---: | ---: | ---: | ---: | ---: |'])
        for name in addition['names']:
            train, test_support = (result['feature_support'][p][name] for p in ('train', 'test'))
            lines.append(f"| {name} | {train['human']} | {train['generated']} | "
                f"{test_support['human']} | {test_support['generated']} | {result['added_split_counts'][name]} |")
    if target_report:
        lines.extend(['', '回复对象抽取沿用已存账本。两侧同时剔除抽取失败的题，'
                      '留出仍按原聊天切分。此轮没有预冻结的专项放行标准。'])
        for partition, coverage in addition['coverage']['extraction'].items():
            lines.append(f"- {partition} 保存 {coverage['saved']}/{coverage['planned']} 题，"
                         f"{coverage['unknown_options']} 个回复的对象不确定。")
        changes = result['prediction_changes']['test']['all']
        lines.append(f"- 留出分数变化 {changes['probabilities']} 题，选择变化 {changes['choices']} 题。")
    lines.extend(['', f"判断：{result['outcome']}。零模型请求，未开展正式实验，未改变采用指针。",
                  '预冻结配方、完整聊天切分与输入绑定见 plan.json。'])
    atomic_write(output / 'report.md', '\n'.join(lines) + '\n')
    return result


def model_holdout_comparison(directory, baseline_study, output, spec, inputs, started, *,
                             ownership_only=False):
    """Compare two certified extractions; both GBDTs fit only frozen train chats."""
    from . import identity_training_evidence as proof
    baseline_study = Path(baseline_study)
    studies = dict(baseline=baseline_study, candidate=directory)
    specs, rows_by_arm, layouts, entries = {}, {}, {}, {}
    for arm, study in studies.items():
        specs[arm] = inputs.read(study / 'spec.json')
        rows_by_arm[arm] = inputs.read(study / 'training.json')['rows']
        layouts[arm] = inputs.read(study / 'base_layout.json')
        entries[arm] = inputs.read(study / 'features.json')['entries']
        inputs.capture(study / 'feature_channel.json')
    before, after = specs['baseline'], specs['candidate']
    if before.get('kind') != proof.FACTOR_KIND or after.get('kind') != proof.FACTOR_KIND:
        raise ConfigError('抽取模型对照只接受归属增量训练')
    matched_fields = ('source_spec_sha256', 'data_ref', 'generator_ref', 'information_end',
        'training_sha256', 'feature_channel', 'channel', 'recipe', 'packages', 'inputs',
        'context_render', 'internal_holdout', 'internal_criteria')
    same_source = all(before['proposal'][key] == after['proposal'][key]
        for key in ('source_study', 'source_arm', 'feature_examples', 'feature_examples_sha256'))
    configs = [{key: value for key, value in item['feature_config'].items() if key != 'model'}
               for item in (before, after)]
    if (not same_source or any(before.get(key) != after.get(key) for key in matched_fields)
            or configs[0] != configs[1]
            or before['feature_config']['model'] == after['feature_config']['model']
            or rows_by_arm['baseline'] != rows_by_arm['candidate']
            or layouts['baseline'] != layouts['candidate']):
        raise ConfigError('抽取模型对照必须同材料、示例、通道、配方与预冻结留出；唯一变量是模型')
    rows = rows_by_arm['candidate']
    split = spec['internal_holdout']
    matrices, receipts = {}, {}
    for arm, study in studies.items():
        item = specs[arm]
        proof.verify_training(study, item, rows, entries[arm], complete=True)
        matrices[arm] = proof.matrices(rows, entries[arm], layouts[arm], item['feature_channel'])
        scorer = inputs.read(study / 'scorer.json')
        receipts[arm] = inputs.read(study / 'fit_receipt.json')
        if (scorer != proof._refit(item['recipe'], *matrices[arm])
                or receipts[arm] != proof.receipt(study, item, rows, entries[arm], layouts[arm])):
            raise ConfigError('抽取模型训练无法复现冻结GBDT或拟合凭据')
    channel_binding = {}
    if ownership_only:
        base_count = len(layouts['baseline']['feature_names'])
        matrices['candidate'] = tuple(np.column_stack((base[:, :base_count], candidate[:, base_count:]))
            for base, candidate in zip(matrices['baseline'][:2], matrices['candidate'][:2])) + (
                matrices['candidate'][2],)
        channel_binding = dict(base_dimensions=base_count, feature_sources={
            arm: dict(base=baseline_study.name, ownership_factors=study.name)
            for arm, study in studies.items()}, matrix_sha256={
            arm: digest(dict(case_ids=[row['case_id'] for row in rows],
                left=values[0].tolist(), right=values[1].tolist(), labels=values[2].tolist()))
            for arm, values in matrices.items()})
    inputs.capture(__file__)
    inputs.capture(proof.__file__)
    kind = ('ownership_extractor_ownership_only_chat_holdout_v1' if ownership_only
            else 'ownership_extractor_model_chat_holdout_v1')
    plan = dict(schema=1, kind=kind, **channel_binding,
        studies={arm: study.name for arm, study in studies.items()}, split=split,
        criteria=spec['internal_criteria'], recipe=spec['recipe'],
        feature_configs={arm: item['feature_config'] for arm, item in specs.items()},
        fit_receipts=receipts, inputs=inputs.evidence())
    write_once_json(output / 'plan.json', plan)
    inputs.capture(output / 'plan.json')
    train_ix, test_ix = (np.asarray(split[key], dtype=int) for key in ('train', 'test'))
    models, probabilities = {}, {}
    for arm, values in matrices.items():
        models[arm] = proof._refit(spec['recipe'], *(value[train_ix] for value in values))
        probabilities[arm] = GBDTScorer(models[arm]).probability_a(*values[:2])
    labels = matrices['candidate'][2]
    masks = dict(all=np.ones(len(rows), dtype=bool), **{chat: np.asarray([
        row['blind']['relationship'] == chat for row in rows]) for chat in ('group', 'private')})
    metrics = {partition: {name: paired_metrics(labels[ix], probabilities['baseline'][ix],
        probabilities['candidate'][ix]) for name, mask in masks.items()
        for ix in (indices[mask[indices]],)}
        for partition, indices in (('train', train_ix), ('test', test_ix))}
    test, overall = metrics['test'], metrics['test']['all']
    positive = (overall['net'] > 0 and overall['candidate']['roc_auc'] is not None
        and overall['candidate']['roc_auc'] >= overall['baseline']['roc_auc']
        and overall['candidate']['log_loss'] <= overall['baseline']['log_loss']
        and all(test[chat]['total'] > 0 and test[chat]['net'] >= 0 for chat in ('group', 'private')))
    result = dict(schema=1, kind=plan['kind'], **channel_binding,
        studies=plan['studies'], recipe=spec['recipe'],
        feature_configs=plan['feature_configs'],
        limitation='两侧使用相同预冻结来源聊天留出，示例聊天仅用于训练。基础编码已接触父训练材料；'
            '这是内部受控验证，不能代替原1000题正式评测，也不能解释为归属错误率。',
        dimensions={arm: values[0].shape[1] for arm, values in matrices.items()},
        training=dict(refit_train=metrics['train']),
        validation=dict(status='controlled_internal_chat_holdout', strata=test),
        outcome='ready_for_formal_candidate' if positive else 'does_not_meet_prefrozen_criteria',
        formal_experiment_started=False, plan_sha256=digest(plan), fit_receipts=receipts,
        models={arm + '_sha256': digest(model) for arm, model in models.items()},
        rows=[dict(case_id=row['case_id'], split='test' if i in split['test'] else 'train',
            chat_type=row['blind']['relationship'], human_option=row['human_option'],
            baseline_probability_a=float(probabilities['baseline'][i]),
            candidate_probability_a=float(probabilities['candidate'][i])) for i, row in enumerate(rows)],
        evidence=inputs.evidence(), model_requests=0, adoption_changed=False,
        seconds=time.monotonic()-started)
    if ownership_only:
        result['limitation'] += '该留出已用于前轮分析和本轮方案选择，不能作为新的独立测试。'
    write_json(output / 'models.json', models)
    write_json(output / 'report.json', result)
    lines = ['# 抽取模型内部聊天留出对照', '', result['limitation'], '',
        ('两侧基础特征均沿用基线，只替换候选的归属抽取；同配方重训单个GBDT直接输出。'
         if ownership_only else '仅改变抽取模型；基础与归属特征均由该模型抽取，单个GBDT直接输出。'), '',
        '| 集合 | 分层 | 题数 | 基线正确率 | 候选正确率 | 基线AUC | 候选AUC | 基线loss | 候选loss | 胜 | 负 | 净胜 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for partition, strata in metrics.items():
        for name, value in strata.items():
            fields = [arm[field] for field in ('accuracy', 'roc_auc', 'log_loss')
                      for arm in (value['baseline'], value['candidate'])]
            values = ['未评估' if value is None else f'{value:.6f}' for value in fields]
            lines.append(f"| {partition} | {name} | {value['total']} | " + ' | '.join(values)
                + f" | {value['wins']} | {value['losses']} | {value['net']:+d} |")
    lines.extend(['', f"判断：{result['outcome']}。零模型请求，未改变采用指针。",
        '训练前冻结的切分与内部继续依据见两份 spec.json；本次认证输入见 plan.json。'])
    atomic_write(output / 'report.md', '\n'.join(lines) + '\n')
    return result


def load_or_run_model_report(directory, baseline_study, output, *, ownership_only=False):
    """Resume the controlled report, authenticating its direct data evidence once.

    Code hashes are provenance, not material identity. Legacy run() continues to
    refuse overwrites; only this model-comparison entry supports interruption.
    """
    from src.infrastructure.storage import read_json, file_lock
    directory, baseline_study = Path(directory), Path(baseline_study)
    output = reporting.analysis_output(output)
    with file_lock(output / '.report.lock', blocking=False):
        path = output / 'report.json'
        plan_path = output / 'plan.json'
        studies = dict(baseline=baseline_study.name, candidate=directory.name)
        if path.exists():
            result, plan = read_json(path), read_json(plan_path)
            kind = ('ownership_extractor_ownership_only_chat_holdout_v1' if ownership_only
                    else 'ownership_extractor_model_chat_holdout_v1')
            if (result.get('kind') != kind or (ownership_only and plan.get('kind') != kind)
                    or result.get('studies') != studies or plan.get('studies') != studies
                    or result.get('plan_sha256') != digest(plan)):
                raise ConfigError('已有模型对照报告与所选训练不一致')
            required = {str((study / name).resolve()) for study in (directory, baseline_study)
                for name in ('spec.json', 'training.json', 'base_layout.json', 'features.json',
                             'feature_channel.json', 'scorer.json', 'fit_receipt.json')}
            evidence = result.get('evidence', {})
            if not required <= evidence.keys():
                raise ConfigError('已有模型对照报告缺少训练证据')
            for source, expected in evidence.items():
                if Path(source).suffix != '.py' and sha256_file(Path(source)) != expected:
                    raise ConfigError('已有模型对照报告的输入已改变')
            return result
        inputs = reporting.Inputs()
        spec = inputs.read(directory / 'spec.json')
        # write_once_json in the report owner checks any interrupted plan.
        options = dict(ownership_only=True) if ownership_only else {}
        return model_holdout_comparison(directory, baseline_study, output, spec, inputs,
                                        time.monotonic(), **options)


def run(directory, output, *, contribution_holdout=False, ownership_holdout=False,
        ownership_text_holdout=False, contribution_modules=None, candidate_max_depth=None,
        holdout_module=None, implicit_attribution_holdout=False, unsupported_holdout=False,
        continuation_holdout=False, clarification_holdout=False, repetition_holdout=False,
        self_continuation_holdout=False, self_continuation_targets=None,
        baseline_study=None, ownership_only=False):
    started = time.monotonic()
    if ownership_only and baseline_study is None:
        raise ConfigError('仅替换归属抽取必须指定基线训练')
    if sum((contribution_holdout, ownership_holdout, ownership_text_holdout,
            implicit_attribution_holdout, unsupported_holdout, continuation_holdout, clarification_holdout, repetition_holdout,
            self_continuation_holdout, self_continuation_targets is not None,
            candidate_max_depth is not None, baseline_study is not None)) > 1:
        raise ConfigError('一次只能选择一种内部留出比较')
    if candidate_max_depth is not None and (type(candidate_max_depth) is not int or candidate_max_depth < 1):
        raise ConfigError('候选树深必须为正整数')
    directory, output = Path(directory), reporting.analysis_output(output)
    if (output / 'report.json').exists() or (output / 'plan.json').exists():
        raise ConfigError('已有离线训练报告，请复用，不覆盖或重复运行')
    inputs = reporting.Inputs()
    spec = inputs.read(directory / 'spec.json')
    if baseline_study is not None:
        return model_holdout_comparison(directory, baseline_study, output, spec, inputs, started,
                                        ownership_only=ownership_only)
    parent = versions.PRIVATE / 'judge_training' / valid_name(spec['proposal']['source_study'])
    for study in (directory, parent):
        for name in ('spec.json', 'training.json', 'features.json', 'scorer.json', 'fit_receipt.json',
                     'base_layout.json'):
            inputs.capture(study / name)
    inputs.capture(__file__)
    inputs.capture(training.__file__)
    # Existing entry owns provenance, source isolation and complete checkpoint checks.
    spec, document, receipt, matrices = certified_matrices(directory)
    rows = inputs.read(directory / 'training.json')['rows']
    old_rows = inputs.read(parent / 'training.json')['rows']
    if (len(old_rows) != receipt['original_pairs'] or len(rows) != receipt['supplement_pairs']
            or len(matrices[2]) != len(old_rows) + len(rows)):
        raise ConfigError('报告行与已认证拟合矩阵数量不符')
    names, added_names = receipt['feature_names'], list(receipt['supplement_support'])
    if self_continuation_targets is not None:
        if holdout_module is None:
            from src.data import judge_holdout as holdout_module
        all_rows = [*old_rows, *rows]
        addition = reply_target_addition(self_continuation_targets, all_rows, matrices, inputs)
        return recipe_holdout_comparison(directory, output, spec, receipt, matrices,
            all_rows, inputs, holdout_module, started, addition=addition)
    if any((implicit_attribution_holdout, unsupported_holdout, continuation_holdout,
            clarification_holdout, repetition_holdout, self_continuation_holdout)):
        if contribution_modules is None:
            from src.data import judge_holdout
            if self_continuation_holdout:
                from src.judge.features import self_continuation_v3_crosses as crosses
            elif repetition_holdout:
                from src.judge.features import repetition_crosses as crosses
            elif clarification_holdout:
                from src.judge.features import clarification_crosses as crosses
            elif continuation_holdout:
                from src.judge.features import continuation_crosses as crosses
            elif unsupported_holdout:
                from src.judge.features import unsupported_crosses as crosses
            else:
                from src.judge.features import implicit_attribution_crosses as crosses
            contribution_modules = judge_holdout, crosses
        return implicit_holdout_comparison(directory, output, spec, receipt, matrices,
            [*old_rows, *rows], parent, inputs, contribution_modules, started)
    if candidate_max_depth is not None:
        if candidate_max_depth == spec['recipe']['max_depth']:
            raise ConfigError('候选树深必须与原配方不同')
        if holdout_module is None:
            from src.data import judge_holdout as holdout_module
        return recipe_holdout_comparison(directory, output, spec, receipt, matrices,
            [*old_rows, *rows], inputs, holdout_module, started, candidate_max_depth)
    if contribution_holdout or ownership_holdout or ownership_text_holdout:
        if contribution_modules is None:
            from src.data import judge_holdout
            if ownership_text_holdout:
                from src.judge.features import ownership_text_crosses as crosses
            elif ownership_holdout:
                from src.judge.features import ownership_crosses as crosses
            else:
                from src.judge.features import contribution_crosses as crosses
            contribution_modules = judge_holdout, crosses
        return holdout_comparison(directory, output, spec, receipt, matrices,
            [*old_rows, *rows], parent, inputs, contribution_modules, started,
            ownership=ownership_holdout or ownership_text_holdout)
    old = tuple(value[:len(old_rows)] for value in matrices)
    baseline_document = training.joint._refit(spec['recipe'], *old)
    baseline = GBDTScorer(baseline_document).probability_a(*matrices[:2])
    candidate = GBDTScorer(document).probability_a(*matrices[:2])
    rows = [*old_rows, *rows]
    metrics, support = summaries(rows, matrices, len(old_rows), names, added_names, baseline, candidate)
    report = dict(schema=1, kind='supplement_training_metrics_v1', study=directory.name,
        data_ref=spec['data_ref'], feature_channel=spec['feature_channel'], recipe=spec['recipe'],
        limitation='仅报告训练表现；全部材料已用于候选拟合，原训练也用于基线拟合。'
            '补样对基线虽未参与拟合，也不构成预先冻结的独立验证。不能据此证明泛化或目标问题修复。',
        baseline_scope='same_recipe_original_training', candidate_scope='certified_supplement_fit',
        decision=dict(positive='human_option=A', probability='sigmoid(score(A)-score(B))',
                      threshold=.5, tie='A', calibrated_probability=False),
        training=metrics, feature_support=support, fit_receipt=receipt,
        validation=dict(status='not_evaluated', reason='no_predetermined_isolated_holdout'),
        target_repair=dict(status='not_evaluated', reason='no_independent_target_labels'),
        models=dict(baseline_sha256=digest(baseline_document), candidate_sha256=digest(document)),
        rows=[dict(case_id=row['case_id'], partition='original' if i < len(old_rows) else 'supplement',
            chat_type=row['blind']['relationship'], human_option=row['human_option'],
            baseline_probability_a=float(baseline[i]), candidate_probability_a=float(candidate[i]))
            for i, row in enumerate(rows)], evidence=inputs.evidence(), model_requests=0,
        adoption_changed=False, seconds=time.monotonic()-started)
    write_report(report, output)
    return report
