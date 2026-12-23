"""Read-only experiment summaries and status derivation for dashboard views."""
from __future__ import annotations

import json
from pathlib import Path

from ..iteration import experiment, gates, promote, protocol
from ..iteration.progress import is_active
from .read_scope import once


_LABELS = {
    'merge_to_iteration_baseline': ('开发评测达标', 'success'),
    'adopt': ('固定验收通过', 'success'),
    'reject': ('未达到采用条件', 'danger'),
    'observe': ('改善不足，继续观察', 'warning'),
}


@once
def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}


def _phase(spec: dict) -> tuple[str, str]:
    if spec.get('comparison'):
        return '专项判别比较', 'comparison'
    if spec.get('smoke'):
        return '连接检查', 'smoke'
    if spec.get('material_repair') or spec.get('lr_retrain'):
        return '重训控制实验', 'development'
    if spec.get('dataset') == 'fixed_test':
        return '固定验收', 'fixed'
    if spec.get('purpose') == 'gen_optimization':
        return '生成器策略优化', 'development'
    return ('裁判抽样校准' if spec.get('kind') == 'judge_eval' else '生成器开发评测'), 'development'


def _status(spec: dict, state: dict) -> tuple[str, str]:
    if state.get('status') in ('paused', 'stopped', 'interrupted', 'queued'):
        return {'paused': '已暂停', 'stopped': '已停止', 'interrupted': '已中断', 'queued': '等待执行'}[state['status']], 'neutral'
    if (state.get('resolution') or {}).get('verified_by'):
        return '历史失败 · 新配置已验证', 'neutral'
    if is_active(state.get('progress') or {}):
        return '运行中', 'success'
    if state.get('verdict') == 'experiment_incomplete':
        return '执行失败，待重试', 'danger'
    if state.get('status') != 'finished':
        return '尚未完成', 'neutral'
    if spec.get('smoke'):
        return '连接检查通过', 'success'
    if gates.diagnostic_reason(spec):
        return '诊断对比完成', 'neutral'
    if spec.get('kind') == 'judge_eval' and state.get('verdict') == 'merge_to_iteration_baseline':
        return '本轮校准达标', 'success'
    return _LABELS.get(state.get('verdict'), ('已结束，暂无结论', 'neutral'))


def _reason(spec: dict, state: dict) -> str:
    if is_active(state.get('progress') or {}):
        return '任务正在运行，以下识别率来自已完成的有效题，结束后才形成结论。'
    resolution = state.get('resolution') or {}
    if resolution.get('verified_by'):
        return str(resolution.get('reason') or '同一组失败题已由新任务验证通过；原始失败结果保留。')
    if spec.get('smoke') and state.get('status') == 'finished':
        return '本次连接检查已完成，不形成效果改善或版本采用结论。'
    if state.get('status') == 'finished' and gates.diagnostic_reason(spec):
        return gates.diagnostic_reason(spec)
    reason = str(state.get('reason') or '暂无最终结论；这里不代表后台进程一定仍在运行。')
    if state.get('verdict') == 'merge_to_iteration_baseline':
        reason = reason.replace('，并入开发基线', '，满足开发基线晋升条件')
    # 历史账单沿用生成器措辞；裁判的优化方向是识别数上升。原文仍保留在诊断区。
    return reason.replace('严格下降', '严格上升') if spec.get('kind') == 'judge_eval' else reason


def _load_run(exp_dir: Path, include_records: bool = True) -> dict:
    spec, state = experiment.spec_of(exp_dir), experiment.state_of(exp_dir)
    review = promote.threshold_review(exp_dir)
    if review:
        state = {**state, 'verdict': review['decision']['verdict'],
                 'reason': '按修订门槛复核：' + review['decision']['reason'] +
                           '；原协议结论保留为 ' + review['original_verdict'],
                 'threshold_review': review}
    # 固定集报告只读汇总，不能把答案藏进折叠区或原始 JSON。
    records = {}
    if include_records and spec.get('dataset') != 'fixed_test':
        records, _ = protocol.summarize_final_records(exp_dir / 'cases.jsonl')
    metrics = state.get('metrics') or {}
    progress = state.get('progress') or {}
    if progress and state.get('status') != 'finished':
        metrics = {**progress.get('counts', {}), 'attempted': progress.get('total', 0)}
    attempted = metrics.get('attempted', metrics.get('n', spec.get('smoke_limit') or len(records)))
    failures = metrics.get('failures', sum(r.get('status') == 'failed' for r in records.values()))
    pairs = metrics.get('pairs', sum(r.get('status') != 'failed' for r in records.values()))
    return {'spec': spec, 'state': state, 'metrics': metrics, 'records': list(records.values()),
            'attempted': attempted, 'failures': failures, 'pairs': pairs, 'dir': exp_dir,
            'instance_dir': exp_dir.parent.parent}


@once
def _runs(exp_root: Path) -> list[dict]:
    items = [_load_run(p.parent, include_records=False) for p in exp_root.glob('*/spec.json')]
    return sorted(items, key=lambda r: (r['spec'].get('created', ''), r['spec']['id']), reverse=True)


def _current_run(runs: list) -> dict:
    return next((r for r in runs if is_active(r['state'].get('progress') or {})), runs[0])


def _previous_task(run: dict) -> dict | None:
    order = (run['spec'].get('created', ''), run['spec']['id'])
    for item in _runs(run['dir'].parent):
        if item['spec'].get('kind') == run['spec'].get('kind') and (item['spec'].get('created', ''), item['spec']['id']) < order:
            return item
    return None


def _local_delta(run: dict) -> dict:
    from .changes import snapshot_delta
    spec = run['spec']
    return snapshot_delta(run['instance_dir'], 'judges' if spec.get('kind') == 'judge_eval' else 'generators',
                          spec.get('baseline_ref', ''), spec.get('candidate_ref', ''))


def _initial_net(run: dict) -> int | None:
    """Initial net uses the same counts as initial accuracy, never confirmed votes."""
    baseline = run['metrics'].get('identified_baseline')
    candidate = run['metrics'].get('identified_candidate')
    if not run['pairs'] or baseline is None or candidate is None:
        return None
    return candidate - baseline if run['spec'].get('kind') == 'judge_eval' else baseline - candidate


def _status_bucket(spec: dict, state: dict) -> str:
    """列表状态筛选桶：running / passed / failed / done（已完成其他）。"""
    if is_active(state.get('progress') or {}) or state.get('status') != 'finished':
        return 'running'
    if state.get('verdict') == 'experiment_incomplete' and not (state.get('resolution') or {}).get('verified_by'):
        return 'failed'
    if state.get('verdict') in ('adopt', 'merge_to_iteration_baseline'):
        return 'passed'
    return 'done'


def _promoted(run: dict, ptr: dict) -> bool:
    """已晋升 = 指针切换或推全凭证等硬证据；数值达标（verdict）不算晋升。"""
    spec = run['spec']
    ref = spec.get('candidate_ref')
    if not ref or spec.get('comparison'):
        return False
    if ptr.get('branch_promotions', {}).get(spec.get('id')) == ref:
        return True
    if spec.get('branch_round'):
        return False
    return any(ptr.get(key) == ref for key in
               ('production_gen', 'iteration_gen', 'production_judge', 'iteration_judge'))
