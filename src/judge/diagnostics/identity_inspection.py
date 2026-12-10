"""Resumable, blinded joint-feature diagnostics on existing experiment cases."""
from __future__ import annotations

import json
import re
import time
from copy import deepcopy
from pathlib import Path
from threading import Event

from src.infrastructure import cache
from src.infrastructure import tracing
from src.infrastructure.config import ConfigError
from src.infrastructure.config import sha256_file
from src.iteration import versions
from src.iteration.materials.seals import RunSeal, runtime_inputs
from src.iteration.parallel import completed_map
from src.infrastructure.storage import file_lock
from src.infrastructure.storage import read_json
from src.infrastructure.storage import write_json
from src.iteration.training_operations import _feature_environment_unavailable
from src.judge.scoring import identity_channels
from src.judge.codex_transport import client as feature_client
from .feature_inspection import saved_case


def _attempt(trace):
    operations = trace['operations']
    events = [event for operation in operations for event in operation['events']]
    return dict(trace_ref=trace['trace_ref'], status=trace['status'],
        elapsed_ms=sum(operation.get('elapsed_ms', 0) for operation in operations),
        requests=sum(event['kind'] == 'codex' for event in events),
        cache_hits=sum(event['kind'] == 'cache_hit' for event in events),
        request_ms=sum(event.get('elapsed_ms', 0) for event in events if event['kind'] == 'codex'),
        error=next((operation['error'] for operation in reversed(operations) if 'error' in operation), None))


def _load_entry(output, case_id, joint, blind):
    path = output / case_id / 'report.json'
    entry = read_json(path, default=dict(case_id=case_id, status='pending', attempts=[]))
    for index, attempt in enumerate(entry['attempts']):
        trace = tracing.read(output, attempt['trace_ref'])
        entry['attempts'][index] = _attempt(trace)
        if trace['status'] == 'ok':
            if (len(trace['operations']) != 1 or trace['operations'][0]['kind'] != 'feature_diagnostic'
                    or trace['operations'][0]['input'] != joint.build_input(blind)):
                raise ConfigError('诊断实录输入或操作不符')
            parsed = joint.parse_response(json.dumps(trace['operations'][0]['result']), blind)
            if entry.get('parsed') is not None and entry['parsed'] != parsed:
                raise ConfigError('诊断结果与原始抽取实录不符')
            entry.update(status='ok', parsed=parsed)
    if entry['status'] == 'ok' and not any(attempt['status'] == 'ok' for attempt in entry['attempts']):
        raise ConfigError('诊断成功结果缺少成功实录')
    return entry


def _retry_budget_used(entry):
    used = 0
    for attempt in entry['attempts']:
        error = attempt.get('error') or {}
        if error.get('type') == 'PermissionError':
            continue
        if error.get('type') == 'RuntimeError' and _feature_environment_unavailable(
                RuntimeError(error.get('message', ''))):
            continue
        used += 1
    return used


def _summary(entries, runs):
    attempts = [attempt for entry in entries for attempt in entry['attempts']]
    successful = [attempt for attempt in attempts if attempt['status'] == 'ok']
    uncached = [attempt for attempt in successful if attempt['requests'] and not attempt['cache_hits']]
    return dict(cases=len(entries), complete=sum(entry['status'] == 'ok' for entry in entries),
        attempts=len(attempts), requests=sum(attempt['requests'] for attempt in attempts),
        cache_hits=sum(attempt['cache_hits'] for attempt in attempts),
        failed_or_interrupted_attempts=sum(attempt['status'] != 'ok' for attempt in attempts),
        failed_or_interrupted_ms=sum(attempt['elapsed_ms'] for attempt in attempts if attempt['status'] != 'ok'),
        extraction_ms=sum(attempt['elapsed_ms'] for attempt in attempts),
        uncached_success_mean_ms=(sum(attempt['elapsed_ms'] for attempt in uncached) / len(uncached)
                                  if uncached else None),
        uncached_success_cases=len(uncached),
        finished_run_wall_ms=sum(run.get('elapsed_ms', 0) for run in runs),
        interrupted_runs=sum(run['status'] == 'interrupted' for run in runs))


def _save_report(output, manifest, entries, runs, status):
    from src.judge.features import ownership_semantic_factor_features as factors
    if manifest['channel']['channel'] == factors.CHANNEL:
        for entry in entries:
            if entry['status'] == 'ok':
                entry['feature_vectors'] = dict(zip(('option_A', 'option_B'),
                    (vector.tolist() for vector in factors.FactorChannel.option_additions(entry['parsed']))))
    report = dict(schema=1, diagnostic_only=True, formal_accuracy_evidence=False,
        status=status, conditions=manifest, runs=runs, entries=entries, summary=_summary(entries, runs))
    write_json(output / 'report.json', report)
    lines = ['# 既有错例的联合特征诊断', '',
        '仅抽取特征，不生成回复、不判定、不训练；不计入正式识别率。',
        '未知和信息不足不是错误。理由和事实比较不进入评分向量。', '',
        '## 运行统计', '', '```json', json.dumps(report['summary'], ensure_ascii=False, indent=2), '```',
        '', '各次运行壁钟与并行累计抽取耗时分开；中断运行不伪造完整壁钟耗时。']
    for entry in entries:
        lines.extend(['', '## ' + entry['case_id'], '', '状态：' + entry['status'],
            '原实录：' + entry['source_trace'], '', '盲输入：', '```json',
            json.dumps(entry['input'], ensure_ascii=False, indent=2), '```', '',
            '选项来源（未传给抽取模型）：' + json.dumps(entry['option_origins'], ensure_ascii=False), '',
            '旧抽取：', '```json', json.dumps(entry['old_features'], ensure_ascii=False, indent=2), '```', '',
            '新抽取：', '```json', json.dumps(entry.get('parsed'), ensure_ascii=False, indent=2), '```'])
    (output / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return report


def _material_cases(materials, inputs):
    """Bind review annotations to their saved training input; never relabel it."""
    document = inputs.read(materials)
    if (document.get('schema') != 'ownership-retained-materials-v1'
            or document.get('kind') != 'review_annotations_only' or not document.get('rows')):
        raise ConfigError('需要已有来源定位的归属审阅材料')
    saved, reviews, paths, identities = {}, {}, [], {}
    training_root = (versions.PRIVATE / 'judge_training').resolve()
    for review in document['rows']:
        case_id = review['case_id']
        path = Path(review['source']['source_path']).resolve()
        if not path.is_relative_to(training_root) or path.name != 'training.json':
            raise ConfigError('归属审阅只读取当前实例已有训练材料')
        source = inputs.read(path)
        matches = [row for row in source['rows'] if row['case_id'] == case_id]
        if len(matches) != 1 or case_id in saved:
            raise ConfigError('归属审阅来源题不唯一')
        row = matches[0]
        blind = row['blind']
        if (blind['context_original'] != review['context'] or blind['option_A'] != review['A']
                or blind['option_B'] != review['B'] or review['focus_option'] not in ('A', 'B')
                or review['category'] not in ('confirmed_error', 'protected_response')
                or row['split'] != 'train' or row['human_option'] not in ('A', 'B')
                or not review['decision'].get('retained')):
            raise ConfigError('归属审阅必须逐字复用已保留的训练内回复')
        saved[case_id] = dict(case=dict(case_id=case_id), versions={},
            source_trace=str(path) + '#' + case_id, old_features=None,
            mapping=dict(blind_case=blind, human_option=row['human_option'],
                candidate_option='B' if row['human_option'] == 'A' else 'A'))
        reviews[case_id] = review
        identities[case_id] = dict(chat=row.get('source_chat_id'),
            question=cache.digest(blind['context_original']))
        paths.append(path)
    return saved, reviews, paths, identities


def material_summary(entries, reviews):
    """Observation agreement only: this does not measure final GBDT choices."""
    result = dict(confirmed_errors=0, detected_errors=0, protected_responses=0,
                  false_alarms=0, incomplete=0, rows=[])
    for entry in entries:
        review = reviews[entry['case_id']]
        option = 'option_' + review['focus_option']
        complete = entry['status'] == 'ok'
        comparisons = [unit['comparison'] for unit in entry.get('parsed', {}).get(option, [])]
        detected = any(state in ('changed_subject', 'reversed_direction') for state in comparisons)
        error = review['category'] == 'confirmed_error'
        result['confirmed_errors' if error else 'protected_responses'] += 1
        result['detected_errors' if error else 'false_alarms'] += int(complete and detected)
        result['incomplete'] += int(not complete)
        result['rows'].append(dict(case_id=entry['case_id'], focus_option=option,
            expected=review['category'], comparisons=comparisons, detected=detected, complete=complete))
    result['ready_for_training_test'] = (result['incomplete'] == 0 and result['confirmed_errors'] > 0
        and result['protected_responses'] > 0 and result['detected_errors'] == result['confirmed_errors']
        and result['false_alarms'] == 0)
    result['final_miss_rate_evaluated'] = False
    return result


def inspect_cases(experiment, case_ids, judge_ref, output, *, channel='identity_joint_v2',
                  branch='candidate', round_index=0, workers=2, attempts=3, client=None,
                  materials=None, feature_examples=None, reasoning_effort=None, model=None):
    """Reuse successes; retry only extraction errors, never relabel or decide."""
    if reasoning_effort not in (None, 'low', 'medium', 'high'):
        raise ValueError('不支持的诊断思考深度')
    if model is not None and (not isinstance(model, str) or not model.strip() or model != model.strip()):
        raise ValueError('诊断模型必须为非空名称且无首尾空白')
    overrides = {key: value for key, value in dict(model=model, reasoning_effort=reasoning_effort).items()
                 if value is not None}
    if overrides and client is not None:
        raise ValueError('自定义客户端与模型或思考深度覆盖不能同时使用')
    if materials is not None and (experiment is not None or case_ids or branch != 'candidate' or round_index != 0):
        raise ValueError('材料诊断不得混入实验、题目、分支或轮次参数')
    if (branch not in ('baseline', 'candidate') or isinstance(round_index, bool)
            or not isinstance(round_index, int) or round_index < 0
            or isinstance(attempts, bool) or not isinstance(attempts, int) or not 1 <= attempts <= 3
            or isinstance(workers, bool) or not isinstance(workers, int) or not 1 <= workers <= 8):
        raise ValueError('诊断分支、轮次、并发或重试参数无效')
    from src.judge.features import ownership_semantic_fewshot_features as fewshot
    from src.judge.features import ownership_semantic_factor_features as factors
    example_channels = {fewshot.CHANNEL: fewshot.FewshotChannel, factors.CHANNEL: factors.FactorChannel}
    if (feature_examples is not None) != (channel in example_channels) or (feature_examples and materials is None):
        raise ValueError('few-shot 仅用于训练材料诊断，且必须提供 --feature-examples')
    material_source, example_source, review_inputs = None, None, None
    if materials is not None:
        from src.iteration.identity_ablation import Inputs
        inputs = Inputs()
        material_source = _material_cases(Path(materials).resolve(), inputs)
        if feature_examples is not None:
            example_source = _material_cases(Path(feature_examples).resolve(), inputs)
            examples, diagnostic = example_source[3], material_source[3]
            if (any(not row['chat'] for row in [*examples.values(), *diagnostic.values()])
                    or set(examples) & set(diagnostic)
                    or {row['chat'] for row in examples.values()} & {row['chat'] for row in diagnostic.values()}
                    or {row['question'] for row in examples.values()} & {row['question'] for row in diagnostic.values()}):
                raise ConfigError('few-shot 示例与诊断题须按训练聊天和题目分开')
        review_inputs = inputs.evidence()
    case_ids = list(material_source[0]) if material_source else list(dict.fromkeys(case_ids))
    if not case_ids or any(not isinstance(case_id, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', case_id)
                           for case_id in case_ids):
        raise ValueError('诊断需要合法的已有 case_id')
    experiment = Path(materials if materials is not None else experiment).resolve()
    output = Path(output).resolve()
    judge = versions.judge_dir(judge_ref)
    directory, config = Path(judge['dir']).resolve(), judge['config']
    if any(output.is_relative_to(source) for source in (experiment, directory)):
        raise ConfigError('诊断输出不得写入冻结 Judge 或源实验')
    if materials is not None:
        from src.judge.features import ownership_semantic_features
        from src.judge.features import ownership_semantic_parallel_features
        from src.iteration.identity_ablation import analysis_output
        output = analysis_output(output)
        channels = {module.CHANNEL: module for module in
                    (ownership_semantic_features, ownership_semantic_parallel_features)}
        if example_source:
            channels[channel] = example_channels[channel]([
                (value['mapping']['blind_case'], example_source[1][case_id]['features'])
                for case_id, value in example_source[0].items()])
        if channel not in channels:
            raise ConfigError('归属审阅材料仅用于事件语义诊断')
        joint = channels[channel]
    else:
        joint = identity_channels.resolve(channel)
    if not isinstance(config.get('feature_llm'), dict):
        raise ConfigError('诊断需要已有 Judge 的 feature_llm；不回退初判模型')
    with file_lock(output / '.diagnostic.lock', blocking=False):
        source_cases = experiment if material_source else experiment / 'cases.jsonl'
        seal = RunSeal(directories=[] if material_source else [directory],
                       files=[source_cases, directory / 'config.json'] +
                             ([Path(feature_examples).resolve()] if example_source else []))
        for name, digest in ({} if material_source else config.get('assets', {})).items():
            if Path(name).name != name or name in ('', '.', '..') or sha256_file(directory / name) != digest:
                raise ConfigError('诊断 Judge 冻结资产不符：' + name)
        layout = None if material_source else read_json(directory / 'base_layout.json')
        saved = material_source[0] if material_source else {
            case_id: saved_case(experiment, case_id, branch, round_index) for case_id in case_ids}
        trace_paths = material_source[2] if material_source else [
            experiment / 'traces' / (value['source_trace'] + '.json') for value in saved.values()]
        if example_source:
            trace_paths = [*trace_paths, *example_source[2]]
        trace_seal = RunSeal(files=trace_paths)
        source_hashes = {path: sha256_file(path) for path in dict.fromkeys(trace_paths)}
        execution = dict(config['feature_llm'])
        execution.update(overrides)
        client = client or feature_client(execution)
        manifest = dict(schema=1, channel=joint.channel_document(layout), judge_ref=judge_ref,
            judge_config=config, client=client.cache_identity(), source_experiment=str(experiment),
            branch=branch, round_index=round_index, case_ids=case_ids,
            cases={case_id: dict(saved_sha256=cache.digest(value),
                source_trace_sha256=source_hashes[trace_paths[index]],
                prompt_sha256=cache.digest(joint.prompt_for(value['mapping']['blind_case'])),
                schema_sha256=cache.digest(joint.response_schema(value['mapping']['blind_case'])))
                for index, (case_id, value) in enumerate(saved.items())})
        if material_source:
            manifest.update(materials=str(experiment), review_inputs=review_inputs)
        if overrides:
            manifest['diagnostic_overrides'] = overrides
        path = output / 'manifest.json'
        if read_json(path, default=manifest) != manifest:
            raise ConfigError('诊断条件变化，禁止复用；请使用新的诊断输出目录')
        seal.check()
        trace_seal.check()
        seal, trace_seal = runtime_inputs(seal), runtime_inputs(trace_seal)
        write_json(path, manifest)
        entries = {case_id: _load_entry(output, case_id, joint, value['mapping']['blind_case'])
                   for case_id, value in saved.items()}
        for case_id, entry in entries.items():
            value = saved[case_id]
            entry.update(source_trace=value['source_trace'], old_features=value['old_features'],
                input=joint.build_input(value['mapping']['blind_case']),
                option_origins={key: value['mapping'][key] for key in ('human_option', 'candidate_option')})
        previous = read_json(output / 'report.json', default={})
        runs = previous.get('runs', [])
        for run in runs:
            if run['status'] == 'running':
                run['status'] = 'interrupted'
        run = dict(started_at=time.time(), status='running', workers=workers, attempt_limit=attempts)
        runs.append(run)
        started = time.monotonic()
        report = _save_report(output, manifest, list(entries.values()), runs, 'running')
        stopped = Event()

        def check_sources():
            seal.check()
            trace_seal.check()

        def one(case_id):
            entry = deepcopy(entries[case_id])
            blind = saved[case_id]['mapping']['blind_case']
            for _ in range(max(0, attempts - _retry_budget_used(entry))):
                if stopped.is_set():
                    raise ConfigError('诊断环境不可用，停止提交新的抽取请求')
                check_sources()
                spec = {**saved[case_id]['versions'], 'kind': 'feature_diagnostic',
                        'dataset': 'diagnostic', 'judge_ref': judge_ref}
                trace = tracing.CaseTrace(output, saved[case_id]['case'], spec)
                entry['attempts'].append(_attempt(trace.value))
                entry['status'] = 'running'
                write_json(output / case_id / 'report.json', entry)
                try:
                    with trace.operation('feature_diagnostic', channel, round_index,
                                         joint.build_input(blind)) as operation:
                        parsed = joint.extract(client, blind, check_sources)
                        operation['result'] = parsed
                    trace.finish('ok')
                    entry.update(status='ok', parsed=parsed)
                except BaseException as exc:
                    trace.finish('failed')
                    entry.update(status='incomplete')
                    entry['attempts'][-1] = _attempt(trace.value)
                    write_json(output / case_id / 'report.json', entry)
                    if _feature_environment_unavailable(exc) or not isinstance(exc, Exception) or isinstance(exc, ConfigError):
                        stopped.set()
                        raise
                else:
                    entry['attempts'][-1] = _attempt(trace.value)
                    write_json(output / case_id / 'report.json', entry)
                    return entry
            return entry

        pending = [case_id for case_id, entry in entries.items() if entry['status'] != 'ok']
        try:
            for entry in completed_map(one, pending, workers):
                entries[entry['case_id']] = entry
                check_sources()
                _save_report(output, manifest, list(entries.values()), runs, 'running')
        except BaseException:
            for case_id, value in saved.items():
                if (output / case_id / 'report.json').exists():
                    entries[case_id] = _load_entry(output, case_id, joint, value['mapping']['blind_case'])
            run.update(status='interrupted', ended_at=time.time(), elapsed_ms=(time.monotonic() - started) * 1000)
            _save_report(output, manifest, list(entries.values()), runs, 'incomplete')
            raise
        check_sources()
        state = 'complete' if all(entry['status'] == 'ok' for entry in entries.values()) else 'incomplete'
        run.update(status=state, ended_at=time.time(), elapsed_ms=(time.monotonic() - started) * 1000)
        report = _save_report(output, manifest, list(entries.values()), runs, state)
        if material_source:
            summary = material_summary(list(entries.values()), material_source[1])
            write_json(output / 'material-summary.json', summary)
            report['material_summary'] = summary
            write_json(output / 'report.json', report)
            with (output / 'report.md').open('a', encoding='utf-8') as stream:
                stream.write('\n## 训练内归属语义对照（不代表最终漏判改善）\n\n```json\n'
                             + json.dumps(summary, ensure_ascii=False, indent=2) + '\n```\n')
        return report
