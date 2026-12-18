"""Local JEV fixed-set accounting for archived Gen participation decisions."""
from collections import Counter
import json
import math
from pathlib import Path

from src.data.history.sources import digest
from src.infrastructure.config import load_settings, sha256_file
from src.infrastructure.storage import read_json, write_once_json
from src.iteration import datasets, experiment, protocol, record_contract, versions
from .legacy import local_entry, require


def cached_pairs(directories, manifest, summary_sha, weights):
    pairs, excluded = {}, set()
    for root in directories:
        source = read_json(root / 'materials.json')
        run = read_json(root / 'inference.json')
        scores = read_json(root / 'predictions.local.json')
        require(source['summary'] == summary_sha and source['channel'] == manifest['channel']
                and source['fixed'] == manifest['fixed'] and source['judge'] == manifest['judge']
                and source['gen'] == manifest['generator'] and source['dataset'] == manifest['data']
                and run['adapter'] == weights['adapter.safetensors']
                and run['features'] == weights['features.safetensors']
                and run['inputs'] == source['inputs'] == digest(read_json(root / 'panel.local.json'))
                and run['scores'] == digest(scores), '固定题判分缓存不属于本次模型或归档')
        for missing in read_json(root / 'missing.local.json'):
            if missing['reason'] == 'training_context':
                excluded.add(missing['case'])
        for item in read_json(root / 'index.local.json'):
            key = item['case']
            require(key not in pairs, '同一固定题有多份判分缓存')
            pred = scores.get(item['inputs'])
            if pred is None:
                continue
            a, b = pred['logits']
            require(math.isfinite(a - b) and a - b == pred['margin'] and item['y'] in (0, 1),
                    '固定题分数或盲序无效')
            pairs[key] = (item, (a >= b) == bool(item['y']))
    require(pairs.keys().isdisjoint(excluded), '隔离题出现判分')
    return pairs, excluded


def confirmed_silence(root, row, summary):
    base = row['base']
    if not base.get('steps') or not base.get('trace_id'):
        return False
    step = (root / base['steps']).resolve()
    require(step.is_relative_to(root) and step.parent.name == 'steps', '归档路径不符')
    folder = step.parent.parent
    result = read_json(folder / 'results' / f"{row['number']:04d}.json", default={})
    draft = result.get('draft', {})
    binding = draft.get('binding', {})
    archived = read_json(folder / 'binding.json', default={}).get('binding', {})
    return (result.get('case_id') == row['case_id'] and result.get('trace_id') == base['trace_id']
            and result.get('web') == base['web'] and result.get('sent') is False
            and result.get('status') == draft.get('status') == 'silence'
            and draft.get('replies') == [] and not result.get('error') and base.get('ai') is None
            and binding.get('generator') == summary['baseline']
            and binding.get('parent_data') == summary['dataset']
            and binding.get('config_sha256') and binding['config_sha256'] == archived.get('config_sha256'))


def outcome(row, root, summary, pairs, excluded, *, reuse_web_drafts=False):
    cid = row['case_id']
    base = row.get('base') or {}
    if cid in excluded:
        return 'training_context', None
    if base.get('web') == 'missing':
        if not (reuse_web_drafts and base.get('status') == 'scored' and cid in pairs):
            return 'historical_web_missing', None
        item, _ = pairs[cid]
        trace = base.get('steps')
        if base.get('supplemental_score'):
            trace = read_json(root / base['supplemental_score'], default={}).get('score_steps')
        if not trace or item.get('web') != 'missing' or item.get('trace') != trace:
            return 'historical_web_missing', None
    elif base.get('web') not in ('unused', 'archived'):
        return 'missing_record', None
    if base.get('status') == 'silence':
        if confirmed_silence(root, row, summary):
            return 'silence', [0, 0]
        return 'unconfirmed_silence', None
    if base.get('status') != 'scored' or type(base.get('ai')) is not bool:
        return 'generation_or_scoring_error', None
    if cid not in pairs:
        return 'missing_pair', None
    item, new = pairs[cid]
    require(item['draft_trace'] == base['trace_id'] and item['n'] == row['number']
            and item['judge'] is base['ai'], '历史判定与当前回复不匹配')
    return 'judged', [int(base['ai']), int(new)]


def summarize(rows):
    counts = Counter(r['reason'] for r in rows)
    points = [r['points'] for r in rows if r['points'] is not None]
    n = len(points)
    base = sum(b for b, _ in points)
    candidate = sum(c for _, c in points)
    wins = sum(c > b for b, c in points)
    losses = sum(c < b for b, c in points)
    failures = len(rows) - n - counts['training_context']
    return dict(attempted=len(rows), pairs=n, judged=counts['judged'], silence=counts['silence'],
                excluded=counts['training_context'], failures=failures, reasons=dict(counts),
                failure_rate=failures / len(rows) if rows else None,
                identified_baseline=base, identified_candidate=candidate,
                score_rate_baseline=base / n if n else None,
                score_rate_candidate=candidate / n if n else None,
                wins=wins, losses=losses, ties=n - wins - losses, net_win_confirmed=wins - losses)


def run(path, approval, archive, directories=(), *, reuse_web_drafts=False, scorer=None, output=None, entry=None):
    require((directories or scorer is not None) and sha256_file(path) == approval, '需指定开发清单及本机判分缓存')
    manifest = read_json(path)
    proto = experiment._protocol_snapshot(load_settings())
    dev = record_contract.directory('judge-jev-cache-' + digest([approval, proto])[:20])
    spec = experiment.spec_of(dev)
    entry = entry or local_entry(dev, approval, proto)
    inventory = read_json(dev / 'jev-inventory.json')
    require(entry['eligible'] and inventory['fixed_entry'] == entry
            and inventory['fixed_inventory']['training_conflicts'] == 0
            and inventory['experiment'] == dev.name and proto['flip_extra_rounds'] == 0,
            '缺少同条件开发准入或固定题隔离记录')
    fixed = datasets.case_path(versions.data_version_dir(spec['data_ref']), 'fixed_test')
    assets = spec['evaluation_materials']['versions']
    summary = read_json(archive)
    require(summary['dataset_sha256'] == manifest['fixed'] == sha256_file(fixed)
            and summary['dataset'] == spec['data_ref'] and summary['baseline'] == spec['generator_ref']
            and summary['judge'] == spec['baseline_ref']
            and summary['judge_sha256'] == assets[spec['baseline_ref']]['config.json'],
            '固定清单、基线生成器或原 Judge 不符')
    archive_sha = sha256_file(archive)
    if scorer is None:
        pairs, excluded = cached_pairs(directories, manifest, archive_sha, assets[spec['candidate_ref']])
    stored = {}
    for name in summary['checkpoints']:
        require(Path(name).name == name, '非法分段存档名')
        chunk = read_json(archive.parent / name, default=None)
        if chunk is None:
            continue
        require(all(chunk[k] == summary[k] for k in ('dataset_sha256', 'baseline', 'judge_sha256',
                    'baseline_manifest_sha256')), 'RPA 分段与汇总来源不符')
        for row in chunk['rows']:
            require(row['case_id'] not in stored, '固定题重复')
            stored[row['case_id']] = row
    cases = [json.loads(line) for line in fixed.read_text().splitlines()]
    require(set(stored).issubset({case['case_id'] for case in cases}) and len(cases) == inventory['fixed_inventory']['planned'],
            '固定题与原清单不符')
    if scorer is not None:
        pairs, excluded = scorer(archive.parent.parent, summary, stored, cases)
    rows = []
    for number, case in enumerate(cases, 1):
        cid = case['case_id']
        row = stored.pop(cid, None)
        reason, points = 'missing_record', None
        if row:
            require(row['number'] == number and row['chat_type'] == case['chat_type'], '固定题序不符')
            reason, points = outcome(row, archive.parent.parent, summary, pairs, excluded,
                                     reuse_web_drafts=reuse_web_drafts)
        result = dict(number=number, case_id=cid, chat_type=case['chat_type'], reason=reason, points=points)
        if reuse_web_drafts and reason == 'judged' and row['base']['web'] == 'missing':
            result['web_missing'] = True
        rows.append(result)
    metrics = summarize(rows)
    coverage = metrics
    if reuse_web_drafts:
        uncovered = metrics['failures'] + metrics['excluded']
        coverage = dict(metrics, failures=uncovered, failure_rate=uncovered / metrics['attempted'])
    verdict = protocol.decide(coverage, 'fixed_test', proto, higher_is_better=True)['verdict']
    if metrics['excluded'] and not reuse_web_drafts:
        verdict = 'experiment_incomplete'
    report = dict(scope='local_rpa_cache_only', development=dev.name, candidate=spec['candidate_ref'],
                  baseline=spec['baseline_ref'], generator=spec['generator_ref'], adoption_allowed=False,
                  policy='confirmed_silence_zero_both_v1', force_reply=False, archive_sha256=archive_sha,
                  fixed_sha256=manifest['fixed'], implementation=sha256_file(Path(__file__)),
                  max_failure_rate=proto['max_failure_rate'], formal_min_net_win_rate=proto['formal_min_net_win_rate'],
                  verdict='local_pass' if verdict == 'adopt' else verdict, metrics=metrics,
                  by_chat_type={kind: summarize([r for r in rows if r['chat_type'] == kind])
                                for kind in ('group', 'private')})
    if reuse_web_drafts:
        report.update(policy='scored_web_drafts_silence_zero_v2', uncovered=coverage['failures'],
                      uncovered_rate=coverage['failure_rate'],
                      required_net_win=max(1, math.ceil(proto['formal_min_net_win_rate'] * metrics['pairs'])),
                      web_missing_judged=summarize([r for r in rows if r.get('web_missing')]))
    receipt = dict(report, rows=rows)
    target = (output or path.parent) / ('jev-fixed-rpa-' + digest(receipt)[:20] + '.local.json')
    write_once_json(target, receipt)
    return dict(report, receipt=str(target))
