"""Compare saved single-vote Judge decisions without replaying an experiment."""
import math
from pathlib import Path

from src.infrastructure import tracing
from src.infrastructure.config import sha256_file
from src.infrastructure.storage import read_json, write_json
from src.iteration.protocol import decide, sign_test_two_sided, summarize_final_records
from src.judge.diagnostics.identity_report import _decision, _paired


CONDITIONS = ('kind', 'dataset', 'data_ref', 'pack_ref', 'pack_sha256', 'protocol')


def _source(directory, branch):
    directory = Path(directory)
    spec = read_json(directory / 'spec.json')
    if (spec.get('kind') != 'judge_eval'
            or spec.get('protocol', {}).get('flip_extra_rounds') != 0
            or any(not spec.get(name) for name in CONDITIONS)
            or not spec.get(branch + '_ref')):
        raise ValueError('saved comparison requires bound single-vote Judge results')
    final, retries = summarize_final_records(directory / 'cases.jsonl')
    evidence = dict(experiment=directory.name, branch=branch, judge_ref=spec[branch + '_ref'],
        inputs={name: sha256_file(directory / name) for name in ('spec.json', 'cases.jsonl')},
        final_cases=len(final), failed_cases=sum(row.get('status') != 'ok' for row in final.values()),
        retries=retries)
    return directory, spec, final, evidence


def _saved(directory, spec, record, branch, *, trace=None):
    if trace is None:
        trace = tracing.read(directory, record.get('trace_ref', ''))
    case_id = record['case_id']
    if (trace.get('case_id') != case_id or trace.get('status') != 'ok'
            or trace.get('case', {}).get('case_id') != case_id):
        raise ValueError('trace identity/status differs')
    for name in ('kind', 'dataset', 'data_ref', 'pack_ref', branch + '_ref'):
        if trace.get('versions', {}).get(name) != spec[name]:
            raise ValueError('trace version differs: ' + name)
    if trace['case'].get('chat_type') not in ('group', 'private'):
        raise ValueError('unknown chat type')
    _, observation = _decision(trace, record, branch)
    evidence = dict(trace_ref=record['trace_ref'],
        trace_sha256=sha256_file(directory / 'traces' / (record['trace_ref'] + '.json')),
        human_option=observation['human_option'], probability_human=observation['probability_human'])
    return trace['case'], evidence


def _summary(rows):
    result = _paired(rows)
    result.update(ties=result['both_correct'] + result['both_wrong'],
                  sign_p=sign_test_two_sided(result['improved'], result['regressed']))
    return result


def build_report(baseline_directory, candidate_directory):
    baseline = _source(baseline_directory, 'baseline')
    candidate = _source(candidate_directory, 'candidate')
    for name in CONDITIONS:
        if baseline[1][name] != candidate[1][name]:
            raise ValueError('saved comparison conditions differ: ' + name)
    entries, excluded, gaps = [], [], []
    identifiers = sorted(set(baseline[2]) | set(candidate[2]))
    for case_id in identifiers:
        records = [source[2].get(case_id) for source in (baseline, candidate)]
        unavailable = {branch: 'missing' if row is None else row.get('status')
                       for branch, row in zip(('baseline', 'candidate'), records)
                       if row is None or row.get('status') != 'ok'}
        if unavailable:
            excluded.append(dict(case_id=case_id, unavailable=unavailable))
            continue
        try:
            before, after = [_saved(source[0], source[1], row, branch)
                for source, row, branch in zip((baseline, candidate), records, ('baseline', 'candidate'))]
            if before[0] != after[0]:
                raise ValueError('original case/context/human/generated replies differ')
            entries.append(dict(case_id=case_id, chat_type=before[0]['chat_type'],
                baseline_correct=records[0]['baseline_correct'],
                candidate_correct=records[1]['candidate_correct'],
                baseline=before[1], candidate=after[1]))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            gaps.append(dict(case_id=case_id, reason=str(exc)))
    return dict(schema=1, diagnostic_only=True, model_requests=0, evaluation_started=False,
        training_started=False, adoption_changed=False,
        conditions={name: candidate[1][name] for name in CONDITIONS},
        sources=dict(baseline=baseline[3], candidate=candidate[3]),
        population=dict(union_cases=len(identifiers), compared_cases=len(entries),
                        excluded_cases=len(excluded), evidence_gap_cases=len(gaps)),
        paired={name: _summary([entry for entry in entries
                               if name == 'all' or entry['chat_type'] == name])
                for name in ('all', 'group', 'private')},
        entries=entries, excluded=excluded, evidence_gaps=gaps)


def build_probe_report(directory, probe_directory):
    """Pair a completed additive probe with its original baseline, without refitting.

    Reuse the probe's material certification; inspect only its saved predictions
    and their direct source records. This is not a promotable experiment.
    """
    from src.infrastructure.config import valid_name
    from src.iteration.identity_ablation import Inputs, _coverage, _require
    from src.iteration.materials.seals import InputSeal

    directory, probe_directory = Path(directory).resolve(), Path(probe_directory).resolve()
    inputs = Inputs()
    path = probe_directory / 'report.json'
    probe = inputs.read(path)
    kinds = {'saved_citation_addition_v1': 'original_candidate_ref',
             'saved_identity_ablation_v1': 'candidate_ref'}
    _require(probe.get('schema') == 1 and probe.get('kind') in kinds,
             '只支持已完成的身份或引用特征诊断')
    for name in ('spec.json', 'cases.jsonl', 'state.json'):
        source = inputs.capture(directory / name)
        _require(probe['evidence'].get(str(source)) == sha256_file(source),
                 '诊断所绑定的原实验已改变：' + name)
    _, spec, final, baseline = _source(directory, 'baseline')
    _require(spec['dataset'] == 'development'
        and inputs.read(directory / 'state.json').get('status') == 'finished'
        and probe['experiment'] == directory.name
        and probe['original_baseline_ref'] == spec['baseline_ref']
        and probe[kinds[probe['kind']]] == spec['candidate_ref']
        and probe['fit']['evaluation_used_for_fit'] is False,
        '诊断与已完成开发实验或原对照绑定不同')
    successful, failed = probe['entries'], probe['failed_entries']
    rows = successful + failed
    _require(bool(rows) and len({row['case_id'] for row in rows}) == len(rows)
        and {row['case_id'] for row in rows} == set(final), '诊断题单缺失或重复')
    success_ids = {row['case_id'] for row in successful}
    entries, failures = [], []
    for row in rows:
        record = final[row['case_id']]
        trace_path = inputs.capture(directory / 'traces' / (valid_name(record['trace_ref']) + '.json'))
        trace = inputs.read(trace_path)
        _require(row['trace_ref'] == record['trace_ref']
            and trace.get('case_id') == row['case_id']
            and trace.get('case', {}).get('case_id') == row['case_id']
            and trace.get('status') == record.get('status')
            and trace['case']['chat_type'] == row['chat_type']
            and row['chat_type'] in ('group', 'private'), '诊断与原实录题目绑定不同')
        if row['case_id'] not in success_ids:
            _require(record.get('status') == 'failed'
                and row['reason'] == record.get('reason', '')
                and probe['evidence'].get(str(trace_path)) == sha256_file(trace_path),
                '诊断失败题与原记录不符')
            failures.append(dict(row))
            continue
        _require(record.get('status') == 'ok', '诊断成功题与原记录状态不符')
        case, before = _saved(directory, spec, record, 'baseline', trace=trace)
        _, original = _decision(trace, record, 'candidate')
        _require(probe['evidence'].get(str(trace_path)) == before['trace_sha256']
            and trace['versions'].get('candidate_ref') == spec['candidate_ref']
            and row['context'] == case['context']
            and row['replies'] == dict(human=case['human_reply'], generated=case['ai_replies'])
            and row['human_option'] == original['human_option']
            and row['original_baseline_correct'] is record['baseline_correct'],
            '诊断内容、盲映射或原对照判定与保存实录不符')
        probability, human = row['full_probability_a'], row['human_option']
        _require(type(probability) in (int, float) and math.isfinite(probability)
            and 0 <= probability <= 1, '诊断候选概率无效')
        correct = ('A' if probability >= .5 else 'B') == human
        probability_human = probability if human == 'A' else 1 - probability
        _require(row['candidate_correct'] is correct
            and row['full_probability_human'] == probability_human, '诊断候选概率与判定不符')
        entries.append(dict(case_id=row['case_id'], chat_type=row['chat_type'],
            baseline_correct=record['baseline_correct'], candidate_correct=correct,
            baseline=before, candidate=dict(human_option=human, probability_human=probability_human),
            citation_cues=row.get('citation_cues')))
    paired = {name: _summary([row for row in entries if name == 'all' or row['chat_type'] == name])
              for name in ('all', 'group', 'private')}
    coverage = {name: _coverage(summary, [row for row in failures
                if name == 'all' or row['chat_type'] == name]) for name, summary in paired.items()}
    all_pairs, all_cases = paired['all'], coverage['all']
    metrics = dict(pairs=all_pairs['total'], wins_confirmed=all_pairs['improved'],
        losses_confirmed=all_pairs['regressed'], net_win_confirmed=all_pairs['net'],
        failures=len(failures), attempted=len(rows), failure_rate=len(failures) / len(rows))
    gate = decide(metrics, 'development', spec['protocol'], higher_is_better=True)
    report_sha256 = sha256_file(path)
    InputSeal(inputs.stamps).check()
    return dict(schema=1, diagnostic_only=True, model_requests=0, evaluation_started=False,
        training_started=False, adoption_changed=False, promotion_eligible=False,
        conditions={name: spec[name] for name in CONDITIONS},
        sources=dict(baseline=baseline, candidate=dict(judge_ref=None, experiment=directory.name,
            label=f"{probe.get('feature_encoding', probe['kind'])} / {probe['dimensions']['full']} 维（未注册版本）",
            branch='saved_probe', report=str(path), report_sha256=report_sha256)),
        population=dict(union_cases=len(rows), compared_cases=len(entries),
                        excluded_cases=len(failures), evidence_gap_cases=0),
        paired=paired, coverage=coverage, diagnostic_gate=gate,
        diagnostic_outcome=('not_selected' if gate['verdict'] == 'reject' else
            'requires_formal_comparison' if gate['verdict'] == 'merge_to_iteration_baseline'
            else 'insufficient_evidence'),
        full_population_net_bounds=[all_cases['net_lower'], all_cases['net_upper']],
        entries=entries, excluded=failures, evidence_gaps=[],
        limitation='直接复用原对照单票与诊断候选已存分数，不重训或请求模型。'
            '候选使用的训练及开发抽取与原对照可能不同，总差异不能单独归因于新增特征。'
            '引用已认证诊断报告的材料证明，仅复核直接来源；不是固定准入，不产生采用资格。')


def write_report(report, output):
    output = Path(output)
    write_json(output / 'report.json', report)
    sources = report['sources']
    lines = ['# 已存候选与 base 直接比较', '',
        '零模型请求；不重跑、不训练、不修改实验记录或版本指针。仅为开发诊断，不是固定验收或采用结论。', '',
        f"基线：{sources['baseline']['judge_ref']}，取自 {sources['baseline']['experiment']} 的 baseline 侧。",
        f"候选：{sources['candidate'].get('label', sources['candidate']['judge_ref'])}，"
        f"取自 {sources['candidate']['experiment']} 的 {sources['candidate'].get('branch', 'candidate')} 侧。", '',
        '按最终记录逐题核对同包、协议、原题、上下文、真人/生成回复和各自盲映射；不相加历轮净胜。', '',
        '| 人口 | 题数 | 基线正确 | 候选正确 | 胜 | 负 | 平 | 净胜 | 双侧符号检验 p |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name, row in report['paired'].items():
        lines.append('| ' + ' | '.join(str(value) for value in (name, row['total'],
            row['baseline_correct'], row['candidate_correct'], row['improved'], row['regressed'],
            row['ties'], row['net'], row['sign_p'])) + ' |')
    if 'diagnostic_gate' in report:
        coverage = report['coverage']['all']
        lines.extend(['', report['limitation'], '',
            f"完整题单 {coverage['population']}，失败 {coverage['failed']}（不计平局）；"
            f"净胜界限 [{coverage['net_lower']}, {coverage['net_upper']}]。",
            f"冻结开发规则的诊断判定：{report['diagnostic_gate']['verdict']}；"
            f"{report['diagnostic_gate']['reason']}。",
            f"本轮去留：{report['diagnostic_outcome']}；该报告不触发晋级或采用。"])
    lines.extend(['', '跨实验复用的是已保存单票，不能排除抽取波动；不能把整体差异归因于最后一项改动。',
        '符号检验以题为单位，未消除群内相关性；不替代既定晋级流程。', '',
        '## 人口与证据缺口', '', '失败、缺失、内容不一致均显式保留，不当作平局或默认为正确。', '',
        '```json'])
    import json
    lines.extend([json.dumps({name: report[name] for name in
        ('population', 'excluded', 'evidence_gaps')}, ensure_ascii=False, indent=2), '```'])
    (output / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
