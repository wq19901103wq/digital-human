"""Resumable direct-API feature-model probe on saved development replies.

This diagnostic changes the extractor, not the fitted scorer. It never creates
formal measurements, trains a model, or updates an iteration/production pointer.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import statistics
from threading import Event
import time

from src.infrastructure import cache, tracing
from src.infrastructure.config import ConfigError, load_settings, sha256_file, valid_name
from src.infrastructure.storage import file_lock, read_json, write_json
from src.iteration import versions
from src.iteration.materials.seals import RunSeal, runtime_inputs
from src.iteration.parallel import completed_map
from src.judge.diagnostics.identity_report import _decision
from src.judge.diagnostics.saved_comparison import _source, _summary
from src.judge.features import citation_features as channel
from src.judge.gbdt import GBDTScorer
from src.judge.scoring.identity_bindings import bound_channel
from src.llm import ChatClient, LLMError


def _messages(part):
    # Only the blinded prompt, format, and developer instructions cross the API.
    # request_parts.expected and saved labels must never enter model messages.
    messages = []
    if part.get('developer'):
        messages.append(dict(role='system', content=part['developer']['content']))
    messages.append(dict(role='user', content=part['prompt'] + '\n\nJSON Schema:\n'
                         + json.dumps(part['schema'], ensure_ascii=False)))
    return messages


def _select(directory, final, sample):
    """Stable 3:1 chat-type selection, independent of correctness and model scores."""
    quotas = dict(group=sample * 3 // 4, private=sample // 4)
    selected = []
    for case_id in sorted(final, key=lambda key: cache.digest(['direct_api_v1', key])):
        record = final[case_id]
        if record.get('status') != 'ok':
            continue
        trace = tracing.read(directory, record['trace_ref'])
        kind = trace.get('case', {}).get('chat_type')
        if kind in quotas and quotas[kind]:
            quotas[kind] -= 1
            selected.append((record, trace))
        if not any(quotas.values()):
            return selected
    raise ConfigError('开发结果不足以按群私 3:1 选择诊断题目')


def _load_inputs(experiment, branch, judge_ref, sample):
    directory, spec, final, evidence = _source(experiment, branch)
    if spec['dataset'] != 'development' or spec[branch + '_ref'] != judge_ref:
        raise ConfigError('直连诊断只接受所选 Judge 的已有开发结果')
    judge = versions.judge_dir(judge_ref)
    config, assets = judge['config'], judge['config'].get('assets', {})
    channel.require_policy(config)
    paths = [directory / 'spec.json', directory / 'cases.jsonl', judge['dir'] / 'config.json']
    for name, digest in assets.items():
        if Path(name).name != name or name in ('', '.', '..'):
            raise ConfigError('Judge 资产名称无效')
        path = judge['dir'] / name
        if sha256_file(path) != digest:
            raise ConfigError('Judge 冻结资产变化：' + name)
        paths.append(path)
    document = read_json(judge['dir'] / 'base_layout.json')
    layout = channel.load_layout(document)
    current = channel.channel_document(document)
    bound_channel(read_json(judge['dir'] / 'feature_channel.json'), current)
    scorer = GBDTScorer(read_json(judge['dir'] / 'scorer.json'))
    if scorer.dimensions != len(current['feature_names']):
        raise ConfigError('Judge 特征和评分器维度不符')
    saved = {}
    for record, trace in _select(directory, final, sample):
        case_id = valid_name(record['case_id'])
        if trace.get('case_id') != case_id or trace.get('status') != 'ok':
            raise ConfigError('开发实录与结果不符')
        for name in ('kind', 'dataset', 'data_ref', 'pack_ref', branch + '_ref'):
            if trace.get('versions', {}).get(name) != spec[name]:
                raise ConfigError('开发实录冻结版本不符：' + name)
        operation, decision = _decision(trace, record, branch)
        old = next(event['data']['parsed'] for event in reversed(operation['events'])
                   if event['kind'] == 'features' and event['data'].get('valid')
                   and 'utterance_attribution' in event['data'].get('parsed', {}))
        old = channel.parse_response(json.dumps(old), decision['blind'])
        probability = _probability(scorer, layout, old, decision)
        if not math.isclose(probability, decision['probability_a'], abs_tol=1e-10):
            raise ConfigError('固定评分器无法复现原判分，禁止进行替换比较')
        path = directory / 'traces' / (record['trace_ref'] + '.json')
        paths.append(path)
        saved[case_id] = dict(case=trace['case'], decision=decision,
            baseline_correct=record[branch + '_correct'], source_trace=record['trace_ref'],
            source_trace_sha256=sha256_file(path), parts=channel.request_parts(decision['blind'], old),
            baseline_real_request_ms=[event['elapsed_ms'] for event in operation['events']
                if event['kind'] in ('codex', 'llm') and 'elapsed_ms' in event])
    seal = runtime_inputs(RunSeal(files=paths))
    return saved, spec, config, current, layout, scorer, evidence, seal


def _probability(scorer, layout, features, decision):
    left, right = channel.option_vectors(layout, features, decision['blind'], decision['metadata'])
    value = float(scorer.probability_a(left[None, :], right[None, :])[0])
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ConfigError('Judge 评分器返回非法概率')
    return value


def _latencies(values):
    values = sorted(values)
    return dict(count=len(values), total_ms=round(sum(values), 3),
                median_ms=round(statistics.median(values), 3) if values else None,
                p95_ms=round(values[max(0, math.ceil(len(values) * .95) - 1)], 3) if values else None)


def _report(output, manifest, entries, runs):
    rows = [entry for entry in entries.values() if entry.get('status') == 'ok']
    attempts = [attempt for entry in entries.values() for part in entry['parts'].values()
                for attempt in part['attempts']]
    requests = [event for attempt in attempts for event in attempt.get('requests', [])]
    complete = len(rows) == len(entries)
    paired = _summary(rows)
    result = dict(schema=1, diagnostic_only=True, formal_accuracy_evidence=False,
        status='complete' if complete else 'incomplete', manifest_sha256=cache.digest(manifest),
        selected=len(entries), completed=len(rows), failed_or_pending=len(entries) - len(rows),
        paired=paired,
        chat_types={kind: _summary([row for row in rows if row['chat_type'] == kind])
                    for kind in ('group', 'private')},
        real_requests=_latencies([event['elapsed_ms'] for event in requests]),
        request_failures=sum(event['status'] != 'ok' for event in requests),
        format_failures=sum(attempt.get('error_kind') == 'format' for attempt in attempts),
        cached_parts=sum(not attempt.get('requests') and attempt['status'] == 'ok' for attempt in attempts),
        runs=runs, entries=list(entries.values()))
    # A single fresh pass gives a useful end-to-end projection. Never turn a
    # resumed/cache-only pass into an apparent network throughput improvement.
    result['projected_1000_wall_hours'] = (
        round(runs[0]['elapsed_ms'] / len(rows) / 3600, 3)
        if complete and len(runs) == 1 and runs[0]['status'] == 'complete'
        and not result['cached_parts'] else None)
    result['baseline_saved_real_requests'] = _latencies([
        value for item in manifest['cases'].values() for value in item['baseline_real_request_ms']])
    result['recommendation'] = (
        'incomplete_no_replacement' if not complete else
        'reject_extractor_swap' if paired['net'] < 0 else 'eligible_for_formal_comparison_only')
    write_json(output / 'report.json', result)
    return result


def probe(experiment, judge_ref, output, *, branch='baseline', sample=24,
          model='deepseek-v4-flash', workers=2, attempts=2, timeout_seconds=90,
          max_tokens=6000, thinking=None, effort=None, client=None):
    """Probe a fixed extractor/scorer combination; successful parts survive restart."""
    if sample < 4 or sample % 4 or workers not in range(1, 9) or attempts not in (1, 2):
        raise ConfigError('题数须为四的倍数；并发 1–8；每部分最多尝试两次')
    if timeout_seconds <= 0 or max_tokens <= 0:
        raise ConfigError('请求等待与输出预算必须为正数')
    if thinking not in (None, 'disabled', 'adaptive'):
        raise ConfigError('直连诊断仅支持默认、关闭或自适应思考')
    if effort is not None and (effort not in ('low', 'high', 'max') or thinking != 'adaptive'):
        raise ConfigError('思考强度须为 low/high/max，且显式启用 adaptive 思考')
    experiment, output = Path(experiment).resolve(), Path(output).resolve()
    analysis = (versions.PRIVATE / 'analysis').resolve()
    if not output.is_relative_to(analysis) or output == analysis:
        raise ConfigError('直连诊断输出必须为当前实例 analysis 内的独立子目录')
    with file_lock(output / '.lock', blocking=False):
        started = time.monotonic()
        saved, spec, config, current, layout, scorer, evidence, seal = _load_inputs(
            experiment, branch, judge_ref, sample)
        settings = deepcopy(load_settings())
        settings['llm']['max_retries'] = 0  # One retry budget, owned by saved part attempts.
        execution = dict(model=model, temperature=0, max_tokens=max_tokens,
                         timeout_seconds=timeout_seconds)
        if thinking is not None:
            execution['thinking'] = dict(type=thinking)
        if effort is not None:
            execution['output_config'] = dict(effort=effort)
        client = client or ChatClient(settings, execution)
        manifest = dict(schema=1, adapter_sha256=sha256_file(Path(__file__)),
            source=evidence, judge_ref=judge_ref, judge_config=config, channel=current,
            client=client.cache_identity(), execution=execution, attempts=attempts,
            selection=dict(method='sha256_case_id_chat_type_3_to_1_v1', sample=sample),
            cases={key: dict(source_trace=item['source_trace'],
                source_trace_sha256=item['source_trace_sha256'],
                baseline_real_request_ms=item['baseline_real_request_ms'],
                requests_sha256=cache.digest({name: _messages(part) for name, part in item['parts'].items()}))
                for key, item in saved.items()})
        path = output / 'manifest.json'
        if read_json(path, default=manifest) != manifest:
            raise ConfigError('直连诊断条件变化，请使用新的输出目录')
        seal.check()
        write_json(path, manifest)
        entries = {}
        for key, item in saved.items():
            entry = read_json(output / key / 'report.json', default=dict(case_id=key,
                chat_type=item['case']['chat_type'], baseline_correct=item['baseline_correct'],
                context_messages=len(item['case'].get('context', [])), status='pending',
                parts={name: dict(status='pending', attempts=[]) for name in item['parts']}))
            for name, part in entry['parts'].items():
                if part['status'] == 'ok':
                    part['parsed'] = item['parts'][name]['parser'](json.dumps(part['parsed']))
            entries[key] = entry
        runs = read_json(output / 'report.json', default={}).get('runs', [])
        for prior in runs:
            if prior['status'] == 'running':
                prior['status'] = 'interrupted'
        run = dict(status='running', started_at=time.time(), workers=workers)
        runs.append(run)
        _report(output, manifest, entries, runs)
        stopped = Event()

        def one(key):
            entry, item = entries[key], saved[key]
            trace = tracing.CaseTrace(output, item['case'],
                {**spec, 'kind': 'direct_api_diagnostic', 'dataset': 'diagnostic'})
            try:
                for name, part in item['parts'].items():
                    result = entry['parts'][name]
                    while (result['status'] != 'ok' and not result.get('terminal')
                           and len(result['attempts']) < attempts):
                        if stopped.is_set():
                            raise ConfigError('直连接口不可用，停止提交新请求')
                        seal.check()  # Direct files actually read; no provenance traversal.
                        attempt = dict(status='running', trace_ref=trace.ref, requests=[])
                        result['attempts'].append(attempt)
                        write_json(output / key / 'report.json', entry)
                        try:
                            with trace.operation('direct_api_feature', name, 0,
                                                 dict(messages=_messages(part))) as operation:
                                with cache.validation(part['parser']):
                                    raw = client.chat(_messages(part), json_mode=True)
                                try:
                                    parsed = part['parser'](raw)
                                except (ValueError, KeyError, TypeError) as exc:
                                    attempt['error_kind'] = 'format'
                                    raise ValueError('结构化特征解析失败：' + str(exc)) from exc
                                operation['result'] = parsed
                            seal.check()
                            result.update(status='ok', parsed=parsed)
                            attempt['status'] = 'ok'
                        except Exception as exc:
                            attempt.update(status='failed', error=str(exc),
                                error_kind=attempt.get('error_kind', 'request'))
                            if isinstance(exc, ConfigError) or (isinstance(exc, LLMError) and not exc.retryable):
                                result['terminal'] = True
                                stopped.set()
                                raise
                        finally:
                            attempt['requests'] = [dict(status=event['status'], elapsed_ms=event['elapsed_ms'])
                                for event in trace.value['operations'][-1]['events']
                                if event['kind'] == 'llm' and 'elapsed_ms' in event]
                            write_json(output / key / 'report.json', entry)
                    if result['status'] != 'ok':
                        entry['status'] = 'incomplete'
                        break
                else:
                    features = {name: part['parsed'] for name, part in entry['parts'].items()}
                    probability = _probability(scorer, layout, features, item['decision'])
                    entry.update(status='ok', probability_a=probability,
                        candidate_correct=('A' if probability >= .5 else 'B') == item['decision']['human_option'])
                trace.finish('ok' if entry['status'] == 'ok' else 'failed')
            except BaseException:
                trace.finish('failed')
                raise
            finally:
                write_json(output / key / 'report.json', entry)
            return key

        try:
            pending = [key for key in entries if entries[key]['status'] != 'ok']
            for key in completed_map(one, pending, workers):
                _report(output, manifest, entries, runs)
                print(f"direct-api: {sum(e['status'] == 'ok' for e in entries.values())}/{sample} completed", flush=True)
            seal.check()
            run['status'] = 'complete' if all(e['status'] == 'ok' for e in entries.values()) else 'incomplete'
        except BaseException:
            run['status'] = 'interrupted'
            raise
        finally:
            run.update(ended_at=time.time(), elapsed_ms=round((time.monotonic() - started) * 1000, 3))
            result = _report(output, manifest, entries, runs)
        return result
