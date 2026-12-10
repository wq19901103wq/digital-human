"""Cross-score saved base feature draws and weights without fitting or requests."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import time

import numpy as np

from src.infrastructure import tracing
from src.infrastructure.config import sha256_file, valid_name
from src.infrastructure.storage import atomic_write, write_json
from src.judge.corrected_v1 import load_formal_judge
from src.judge.diagnostics.identity_report import _changes, _observation, _unique
from src.judge.gbdt import GBDTScorer, option_vectors
from src.judge.scoring import ownership
from . import protocol, versions
from .identity_ablation import Inputs, _require, _summary


CELLS = ('baseline_final', 'old_old', 'old_new', 'new_old', 'new_new')
CONTRASTS = dict(correction_removed=('baseline_final', 'old_old'),
    extraction_old_weights=('old_old', 'old_new'),
    weights_new_extraction=('old_new', 'new_new'),
    weights_old_extraction=('old_old', 'new_old'),
    extraction_new_weights=('new_old', 'new_new'), base_total=('old_old', 'new_new'),
    total=('baseline_final', 'new_new'))
LIMITATION = ('旧／新分别指原对照与已有消融模型；交叉打分只拆分保存的开发抽取与权重。'
    '原对照的最终分包含已存归属纠正，另列去除纠正后的纯GBDT结果，不混为同一个基线。'
    '新权重来自变化后的训练抽取，不能据此区分训练抽取随机性与提示词的影响，'
    '不能归因于本人背景单因素，也不是新评测或采用依据。')


def _prediction(probability, human):
    return dict(probability_human=float(probability if human == 'A' else 1 - probability),
                correct=bool(('A' if probability >= .5 else 'B') == human))


def _contrast(entries, before, after):
    return _summary([dict(baseline_correct=entry['cells'][before]['correct'],
                          candidate_correct=entry['cells'][after]['correct']) for entry in entries])


def _baseline_score(trace, observation, policy):
    operation = _unique([value for value in trace['operations']
        if value.get('kind') == 'judge' and value.get('branch') == 'baseline'
        and value.get('round') == 0 and value.get('status') == 'ok'], 'baseline round zero')
    events = [event['data'] for event in operation['events'] if event.get('kind') == 'ownership_features']
    if policy is None:
        _require(not events, '未绑定归属纠正的对照出现了纠正结果')
        return observation['probability_a'], None
    event = _unique(events, 'saved ownership correction')
    decision = event['decision']
    base = decision['base_probability_a']
    _require(type(base) in (int, float) and np.isfinite(base) and 0 <= base <= 1
        and decision['policy'] == policy, '归属纠正的基础概率或策略不符')
    probability, replayed = ownership.decide_verified(base, event['parsed'],
        event.get('verified'), event['input'])
    _require(replayed == decision and probability == observation['probability_a'],
             '已有归属纠正无法从保存特征复现')
    return base, decision


def compare(directory, report, inputs, model, old, new, policy):
    records, _ = protocol.summarize_final_records(directory / 'cases.jsonl')
    entries = report['entries']
    _require(entries and len({entry['case_id'] for entry in entries}) == len(entries)
        and set(records) == {entry['case_id'] for entry in entries}
        and all(record.get('status') == 'ok' for record in records.values()), '开发记录与已有消融人口不符')
    matrices = {branch: [[], []] for branch in ('baseline', 'candidate')}
    observations, results = [], []
    for entry in entries:
        record = records[entry['case_id']]
        path = directory / 'traces' / (valid_name(record['trace_ref']) + '.json')
        inputs.capture(path)
        _require(report['evidence'].get(str(path.resolve())) == sha256_file(path),
                 '开发实录已不同于已有消融证据')
        trace = tracing.read(directory, record['trace_ref'])
        _require(trace.get('status') == 'ok' and trace.get('case_id') == entry['case_id']
            and record['trace_ref'] == entry['trace_ref']
            and trace['case']['human_reply'] == entry['replies']['human']
            and trace['case']['ai_replies'] == entry['replies']['generated']
            and trace['case']['context'] == entry['context']
            and trace['case']['chat_type'] == entry['chat_type'], '消融与开发实录题目或回复不符')
        pair = {branch: _observation(trace, record, branch) for branch in matrices}
        pair['baseline']['raw_probability_a'], correction = _baseline_score(trace, pair['baseline'], policy)
        final = _prediction(pair['baseline']['probability_a'], pair['baseline']['human_option'])
        _require(final['correct'] == entry['original_baseline_correct'], '原对照结果与已有消融不符')
        for branch, observation in pair.items():
            features = observation['features']
            if branch == 'candidate':
                features = features['base']
            vectors = option_vectors(model, features, observation['blind'], observation['metadata'])
            for matrix, vector in zip(matrices[branch], vectors):
                matrix.append(vector)
        observations.append(pair)
        results.append(dict(case_id=entry['case_id'], trace_ref=entry['trace_ref'],
            chat_type=entry['chat_type'], replies=entry['replies'], context=entry['context'],
            ownership_correction=correction,
            base_changes=_changes(pair['baseline'], pair['candidate']), cells=dict(baseline_final=final)))
    errors = dict(old_old=0., new_new=0.)
    for name, scorer, branch in (('old_old', old, 'baseline'), ('old_new', old, 'candidate'),
                                 ('new_old', new, 'baseline'), ('new_new', new, 'candidate')):
        probabilities = scorer.probability_a(*[np.asarray(matrix) for matrix in matrices[branch]])
        for result, pair, entry, probability in zip(results, observations, entries, probabilities):
            result['cells'][name] = _prediction(probability, pair[branch]['human_option'])
            if name in errors:
                expected = pair[branch]['raw_probability_a'] if name == 'old_old' else entry['base_probability_a']
                error = abs(float(probability) - expected)
                errors[name] = max(errors[name], error)
                correct = (_prediction(expected, pair[branch]['human_option'])['correct']
                           if name == 'old_old' else entry['baseline_correct'])
                _require(error <= 1e-5 and result['cells'][name]['correct'] == correct,
                         f"交叉打分无法复现 {name} / {entry['case_id']}："
                         f"概率 {float(probability):.10f} != {expected:.10f}；"
                         f"判定 {result['cells'][name]['correct']} != {correct}")
    return results, errors


def _population(entries):
    counts = {name: sum(entry['cells'][name]['correct'] for entry in entries) for name in CELLS}
    changed = {}
    for contrast, (before, after) in CONTRASTS.items():
        lost = [entry for entry in entries if entry['cells'][before]['correct']
                and not entry['cells'][after]['correct']]
        changed[contrast] = {origin: dict(Counter(feature for entry in lost
            for feature in entry['base_changes'][origin]).most_common()) for origin in ('human', 'generated')}
    return dict(total=len(entries), correct=counts,
        ownership_corrections=sum(bool(entry.get('ownership_correction', {}).get('triggered'))
                                  for entry in entries if entry.get('ownership_correction')),
        probability_ties={name: sum(entry['cells'][name]['probability_human'] == .5 for entry in entries)
                          for name in CELLS},
        contrasts={name: _contrast(entries, *cells) for name, cells in CONTRASTS.items()},
        interaction_net=counts['new_new'] - counts['old_new'] - counts['new_old'] + counts['old_old'],
        changed_fields_in_losses=changed)


def write_report(report, output):
    write_json(output / 'report.json', report)
    lines = ['# 基础特征退步：离线交叉打分', '', report['limitation'], '',
        '不重新拟合，不新增模型请求，不改变实验、版本或指针。每个格子均用保存的盲选顺序处理概率恰为0.5的情况。', '',
        '| 人口 | 题数 | 原对照最终分（含纠正） | 旧权重×旧抽取（无纠正） | 旧权重×新抽取 | 新权重×旧抽取 | 新权重×新抽取 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for population, value in report['populations'].items():
        lines.append(f"| {population} | {value['total']} | "
                     + ' | '.join(str(value['correct'][name]) for name in CELLS) + ' |')
    lines.extend(['', '## 配对分解', '', '| 人口 | 对比 | 胜 | 负 | 平 | 净 |',
                  '| --- | --- | ---: | ---: | ---: | ---: |'])
    for population, value in report['populations'].items():
        for name, paired in value['contrasts'].items():
            lines.append(f"| {population} | {name} | {paired['improved']} | {paired['regressed']}"
                         f" | {paired['ties']} | {paired['net']:+d} |")
    lines.extend(['', '不同路径的增量不可混加；交互存在时没有唯一的加法因果归因。',
                  '下列字段变化频数可重叠，是定位线索，不是该字段造成损失的题数。'])
    for name in ('correction_removed', 'extraction_old_weights', 'weights_new_extraction'):
        before, after = CONTRASTS[name]
        lines.extend(['', '## ' + name, '',
            str(report['populations']['all']['changed_fields_in_losses'][name])])
        for correct_before, correct_after, label in ((True, False, '退步'), (False, True, '改善')):
            selected = [entry for entry in report['entries']
                if entry['cells'][before]['correct'] == correct_before
                and entry['cells'][after]['correct'] == correct_after]
            selected.sort(key=lambda entry: abs(entry['cells'][after]['probability_human']
                - entry['cells'][before]['probability_human']), reverse=True)
            for entry in selected[:4]:
                lines.extend(['', f"### {label} / {entry['chat_type']} / {entry['case_id']}",
                    '真人：' + ' / '.join(entry['replies']['human']),
                    '生成：' + ' / '.join(entry['replies']['generated']),
                    f"真人概率：{entry['cells'][before]['probability_human']:.4f} → "
                    f"{entry['cells'][after]['probability_human']:.4f}",
                    '基础抽取变化：' + str(entry['base_changes'])])
    atomic_write(output / 'report.md', '\n'.join(lines) + '\n')


def run(directory, ablation, output):
    directory, ablation, output = Path(directory), Path(ablation), Path(output).resolve()
    analysis = (versions.PRIVATE / 'analysis').resolve()
    _require(output != analysis and output.is_relative_to(analysis)
        and not output.is_relative_to(ablation.resolve())
        and not ablation.resolve().is_relative_to(output), '交叉打分须写入独立的实例 analysis 子目录')
    started, inputs = time.monotonic(), Inputs()
    report = inputs.read(ablation / 'report.json')
    spec, state = inputs.read(directory / 'spec.json'), inputs.read(directory / 'state.json')
    inputs.capture(directory / 'cases.jsonl')
    _require(report.get('kind') == 'saved_identity_ablation_v1' and report['experiment'] == directory.name
        and spec.get('kind') == 'judge_eval' and spec.get('dataset') == 'development'
        and state.get('status') == 'finished' and spec['protocol']['flip_extra_rounds'] == 0
        and report['candidate_ref'] == spec['candidate_ref']
        and report['original_baseline_ref'] == spec['baseline_ref'], '需使用同一已完成开发实验及其已有消融')
    for path in tuple(inputs.stamps):
        if path.parent == directory:
            _require(report['evidence'].get(str(path.resolve())) == sha256_file(path), '原开发绑定已变化')
    judge = versions.PRIVATE / 'judges' / valid_name(spec['baseline_ref'])
    config = inputs.read(judge / 'config.json')
    policy = config.get('ownership_correction')
    _require(config.get('decision_policy') == 'gbdt_only' and not config.get('feature_channel')
        and policy in (None, ownership.VERIFIED_POLICY)
        and not config.get('ownership_role_correction') and not config.get('contribution_correction'),
             '原对照必须是基础GBDT，可带已有独立核验归属纠正，不支持其他改分策略')
    for name in ('correction.json', 'scorer.json'):
        _require(sha256_file(inputs.capture(judge / name)) == config['assets'].get(name), '原对照资产绑定不符')
    model = load_formal_judge(judge / 'correction.json')
    candidate = versions.PRIVATE / 'judges' / valid_name(spec['candidate_ref'])
    layout = inputs.read(candidate / 'base_layout.json')
    _require(sha256_file(candidate / 'base_layout.json')
        == report['evidence'].get(str((candidate / 'base_layout.json').resolve()))
        and list(model.feature_names) == layout['feature_names']
        and {key: list(value) for key, value in model.context_schema.items()} == layout['context_schema'],
        '交叉打分的基础特征布局或上下文词表不相同')
    old = GBDTScorer(inputs.read(judge / 'scorer.json'))
    new = GBDTScorer(inputs.read(ablation / 'base_scorer.json'))
    _require(old.dimensions == new.dimensions == len(model.feature_names) == report['dimensions']['base'],
             '交叉打分维度不同')
    entries, errors = compare(directory, report, inputs, model, old, new, policy)
    result = dict(schema=1, kind='saved_base_feature_drift_v1', experiment=directory.name,
        original_baseline_ref=spec['baseline_ref'], candidate_ref=spec['candidate_ref'],
        ablation=str(ablation.resolve()), limitation=LIMITATION, model_requests=0, training_started=False,
        evaluation_started=False, adoption_changed=False, promotion_eligible=False,
        reproduction=errors, populations={name: _population(rows) for name, rows in dict(all=entries,
            group=[entry for entry in entries if entry['chat_type'] == 'group'],
            private=[entry for entry in entries if entry['chat_type'] == 'private']).items()},
        entries=entries, evidence=inputs.evidence(), seconds=time.monotonic() - started)
    write_report(result, output)
    return result
