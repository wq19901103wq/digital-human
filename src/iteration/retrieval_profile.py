"""Offline old/new retrieval timing using the authenticated experiment executor."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager, nullcontext, redirect_stdout
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import MethodType
from unittest.mock import patch


def measure_ranking(*, sizes=(512, 8192, 65536), repeats=5):
    from itertools import islice
    from random import Random
    from statistics import median
    from src.infrastructure.config import sha256_file
    from src.generator.fewshot import rank

    repeats = positive(repeats)
    if not sizes or any(not isinstance(size, int) or not 1 <= size <= 1000000 for size in sizes):
        raise ValueError('ranking profile sizes must be within [1, 1000000]')
    results = []
    for size in sizes:
        for order in ('mixed', 'ordered', 'tied'):
            random = Random(0)
            scored = [(-random.random() if order != 'tied' else 0.0,
                       f'id-{position % 17}' if order != 'tied' else 'same-id',
                       {'position': position}) for position in range(size)]

            def sort_key(item):
                return (0, 1, item[0], item[1])

            if order == 'ordered':
                scored.sort(key=sort_key)
            for consumption, consumed in (('prefix', min(12, size)), ('all', size)):
                expected = sorted(scored, key=sort_key)[:consumed]
                warmup = list(islice(rank._ranked_candidates(list(scored), sort_key), consumed))
                if warmup != expected:
                    raise ValueError('ranking profile changed stable selection order')
                timings = {'stable_sort': [], 'current_ranking': []}
                for repeat in range(repeats):
                    routes = ('stable_sort', 'current_ranking') if repeat % 2 == 0 else \
                        ('current_ranking', 'stable_sort')
                    for route in routes:
                        working = list(scored)
                        started = time.perf_counter()
                        if route == 'stable_sort':
                            working.sort(key=sort_key)
                            selected = working[:consumed]
                        else:
                            selected = list(islice(rank._ranked_candidates(working, sort_key), consumed))
                        timings[route].append(time.perf_counter() - started)
                        if selected != expected:
                            raise ValueError('ranking profile changed stable selection order')
                medians = {name: median(values) for name, values in timings.items()}
                results.append(dict(candidates=size, input_order=order, consumption=consumption,
                                    consumed=consumed, seconds=timings, median_seconds=medians,
                                    kernel_speedup=medians['stable_sort'] / medians['current_ranking']
                                    if medians['current_ranking'] else None))
    return dict(schema=1, scope='synthetic_ranking_kernel_only', equivalent=True,
                model_calls=0, experiment_results_written=False, repeats=repeats,
                rank_sha256=sha256_file(Path(rank.__file__)), results=results)


def measure_eligibility(*, sizes=(512, 8192, 100000), repeats=5):
    import sqlite3
    from statistics import median
    from tempfile import TemporaryDirectory
    from types import SimpleNamespace

    from src.infrastructure.config import sha256_file
    from src.generator import disk_history
    from src.generator.fewshot import recall_engines
    from src.generator.history_eligibility import PreparedEligibility

    repeats = positive(repeats)
    if not sizes or any(not isinstance(size, int) or not 8 <= size <= 1000000 for size in sizes):
        raise ValueError('eligibility profile sizes must be within [8, 1000000]')
    results = []
    memory_results = []
    pool = SimpleNamespace(_minimum_identity_length=24)
    with TemporaryDirectory(prefix='dh-eligibility-profile-') as temporary:
        source = Path(temporary) / 'source.jsonl'
        source.touch()
        for size in sizes:
            connection = sqlite3.connect(':memory:')
            query_count = 0
            def count_query(statement):
                nonlocal query_count
                if statement.lstrip().upper().startswith('SELECT '):
                    query_count += 1
            connection.set_trace_callback(count_query)
            connection.executescript('''
                CREATE TABLE examples(position INTEGER PRIMARY KEY, id TEXT, chat TEXT,
                                      end_timestamp REAL, end_index INTEGER, order_verified INTEGER);
                CREATE TABLE example_messages(message_id TEXT, position INTEGER,
                                              PRIMARY KEY(message_id, position));
                CREATE INDEX example_ids ON examples(id, position);
                CREATE INDEX example_times ON examples(end_timestamp);
                CREATE INDEX example_chats ON examples(chat);
            ''')
            connection.executemany('INSERT INTO examples VALUES (?,?,?,?,?,?)',
                ((position, f'{position:024x}', f'chat-{position % 4}', position, position, 1)
                 for position in range(size)))
            connection.execute('INSERT INTO examples VALUES (?,?,?,?,?,?)',
                               (size, f'{size - 2:024x}', 'chat-0', 0, 0, 1))
            connection.execute('INSERT INTO example_messages VALUES (?,?)', ('target', 0))
            prepared_at = time.perf_counter()
            metadata = PreparedEligibility.from_rows(
                dict(id=f'{position:024x}' if position < size else f'{size - 2:024x}',
                     source_span=dict(chat_id=f'chat-{position % 4}' if position < size else 'chat-0',
                                      end_timestamp=position if position < size else 0,
                                      end=position if position < size else 0, order_verified=True),
                     context_message_ids=['target' if position == 0 else f'context-{position}'],
                     reply_message_ids=[f'reply-{position}'])
                for position in range(size + 1))
            preparation_seconds = time.perf_counter() - prepared_at
            reader = disk_history.BoundedReader(source, connection)
            try:
                for fraction in (0.1, 0.5, 0.9):
                    boundary = int(size * fraction)
                    case = dict(input_cutoff=dict(timestamp=boundary, index=boundary, order_verified=True),
                                source_span=dict(chat_id=f'chat-{boundary % 4}'),
                                context_message_ids=['context'], reply_message_ids=['target'],
                                history_excluded_chat_ids=['chat-3'])
                    query = SimpleNamespace(history_case=case, exclude_ids={'explicit'})
                    expected = reader.excluded_ids(case, query.exclude_ids)
                    memory_seconds = []
                    query_count = 0
                    for _ in range(repeats):
                        started = time.perf_counter()
                        actual = metadata.excluded_ids(case, query.exclude_ids)
                        memory_seconds.append(time.perf_counter() - started)
                        if actual != expected:
                            raise ValueError('eligibility profile changed exclusion IDs')
                    memory_results.append(dict(rows=size + 1, cutoff_fraction=fraction,
                        preparation_seconds=preparation_seconds, seconds=memory_seconds,
                        median_seconds=median(memory_seconds), sql_query_count=query_count))
                    for temperature in ('cold_pair', 'warm_pair'):
                        timings = {name: [] for name in ('uncached', 'cached')}
                        first_seconds = {name: [] for name in timings}
                        second_seconds = {name: [] for name in timings}
                        sql_query_counts = {name: [] for name in timings}
                        route_order = []
                        cached_bytes = []
                        admissions = []
                        for repeat in range(repeats):
                            routes = ('uncached', 'cached') if repeat % 2 == 0 else ('cached', 'uncached')
                            route_order.append(routes)
                            for route in routes:
                                engine = recall_engines.SqliteIndexedRecallEngine(reader,
                                    **dict(eligibility_cache_entries=0) if route == 'uncached' else {})
                                if temperature == 'warm_pair':
                                    if engine.excluded_ids(pool, query) != expected:
                                        raise ValueError('eligibility profile changed exclusion IDs')
                                query_count = 0
                                started = time.perf_counter()
                                first = engine.excluded_ids(pool, query)
                                split = time.perf_counter()
                                second = engine.excluded_ids(pool, query)
                                ended = time.perf_counter()
                                if first != expected or second != expected:
                                    raise ValueError('eligibility profile changed exclusion IDs')
                                first_seconds[route].append(split - started)
                                second_seconds[route].append(ended - split)
                                timings[route].append(ended - started)
                                sql_query_counts[route].append(query_count)
                                if route == 'cached':
                                    cached_bytes.append(engine._eligibility_cache_bytes)
                                    admissions.append(any(value[0] is not None
                                                          for value in engine._eligibility_cache.values()))
                        medians = {name: median(values) for name, values in timings.items()}
                        paired_speedups = [uncached / cached if cached else None
                                           for uncached, cached in zip(timings['uncached'], timings['cached'])]
                        results.append(dict(rows=size + 1, cutoff_fraction=fraction,
                            temperature=temperature, excluded_ids=len(expected) - 1,
                            seconds=timings, first_seconds=first_seconds, second_seconds=second_seconds,
                            sql_query_counts=sql_query_counts, route_order=route_order,
                            paired_speedups=paired_speedups,
                            median_paired_speedup=median(value for value in paired_speedups if value is not None)
                            if any(value is not None for value in paired_speedups) else None,
                            median_seconds=medians, estimated_cache_payload_bytes=cached_bytes,
                            cache_admitted=all(admissions),
                            pair_speedup=medians['uncached'] / medians['cached'] if medians['cached'] else None))
            finally:
                reader.close()
    return dict(schema=1, scope='synthetic_eligibility_kernel_only', equivalent=True,
                model_calls=0, experiment_results_written=False, repeats=repeats,
                recall_routes_per_case=2, eligibility_cache_entries=8,
                eligibility_cache_budget_bytes=4 * 1024 * 1024, synthetic_id_length=24,
                prepared_minimum_identity_length=pool._minimum_identity_length,
                recall_engines_sha256=sha256_file(Path(recall_engines.__file__)), results=results,
                memory_filter_results=memory_results)


def positive(value):
    value = int(value)
    if not 1 <= value <= 50:
        raise argparse.ArgumentTypeError('value must be within [1, 50]')
    return value


def inspect(instance, experiment, *, cases=3, repeats=1, materials=False, candidate_terms=False,
            preparation_reference=None, full_history=False, retrieval_detail=None, workers=1):
    from src.infrastructure.config import valid_name
    from src.iteration import runtime, versions
    from src.iteration.pack_transport import connection_env_file
    directory = versions.PRIVATE / 'experiments' / valid_name(experiment)
    snapshot = runtime.verify(directory / 'runtime.json')
    command = [sys.executable, '-B', str(Path(__file__).resolve()),
               '--snapshot', str(snapshot), '--instance', valid_name(instance),
               '--experiment', directory.name, '--cases', str(positive(cases)),
               '--repeats', str(positive(repeats))]
    if workers != 1:
        command.extend(('--workers', str(workers)))
    if materials:
        command.append('--materials')
    if candidate_terms:
        command.append('--candidate-terms')
    if preparation_reference:
        command.extend(('--preparation-reference', str(Path(preparation_reference).resolve())))
    if full_history:
        command.append('--full-history')
    if retrieval_detail:
        command.extend(('--retrieval-detail', retrieval_detail))
    result = subprocess.run(command, cwd=snapshot, text=True, stdout=subprocess.PIPE,
                            stderr=None, env={**os.environ,
                                'DH_ENV_FILE': connection_env_file(),
                                'DH_INSTANCES_ROOT': str(versions.PRIVATE.parent),
                                'DH_SETTINGS_FILE': str(snapshot / 'settings.snapshot.yaml')})
    if result.returncode:
        raise RuntimeError(f'frozen retrieval profile failed (exit {result.returncode}); see stage output')
    return json.loads(result.stdout)


def measure_materials(reuse, guard, data_ref, directories, dataset, *, profile, disk):
    calls = []
    try:
        for unused in range(2):
            with reuse.verified_materials(guard, profile=profile, disk_rows=disk):
                started = time.perf_counter()
                guard.require_materials(data_ref, directories, dataset)
                calls.append(time.perf_counter() - started)
    except Exception as exc:
        return dict(status='failed', error=f'{type(exc).__name__}: {exc}',
                    calls_seconds=calls, metrics=profile.snapshot()['metrics'])
    return dict(status='passed', calls_seconds=calls, metrics=profile.snapshot()['metrics'])


def compare(retriever, original, recall, cases, *, repeats):
    optimized = retriever.retrieve
    def old(subject, **options):
        return [dict(row) for row in original(subject, **options)]
    legacy = MethodType(old, retriever)
    timings = {name: dict(recall_seconds=0.0, render_seconds=0.0, calls=0)
               for name in ('original', 'indexed')}
    strata = {}
    try:
        for repeat in range(repeats):
            for position, case in enumerate(cases):
                outputs = {}
                names = ('original', 'indexed') if (repeat + position) % 2 == 0 else ('indexed', 'original')
                for name in names:
                    retriever.retrieve = legacy if name == 'original' else optimized
                    started = time.perf_counter()
                    rows = recall(retriever, case)
                    timings[name]['recall_seconds'] += time.perf_counter() - started
                    started = time.perf_counter()
                    rendered = retriever.render_selected(rows)
                    timings[name]['render_seconds'] += time.perf_counter() - started
                    timings[name]['calls'] += 1
                    outputs[name] = rows, rendered
                if outputs['original'] != outputs['indexed']:
                    raise ValueError('indexed recall changed selected rows, features, order or rendering')
                if repeat == 0:
                    kind = case.get('chat_type', 'unknown')
                    strata[kind] = strata.get(kind, 0) + 1
    finally:
        retriever.retrieve = optimized
    before, after = (timings[name]['recall_seconds'] for name in ('original', 'indexed'))
    return dict(timings=timings, recall_speedup=before / after if after else None,
                equivalent=True, cases=len(cases), repeats=repeats, strata=strata,
                recall_routes_per_case=2, scope='recall_and_render_only',
                model_calls=0, experiment_results_written=False)


def _load_transport():
    """独立加载 pack_transport（profiler 子进程入口在冻结快照内运行，
    必须与活树 src.iteration.pack_transport 模块对象隔离）。"""
    transport_path = Path(__file__).with_name('pack_transport.py')
    spec = importlib.util.spec_from_file_location('_retrieval_profile_transport', transport_path)
    transport = importlib.util.module_from_spec(spec)
    exec(compile(transport_path.read_bytes(), str(transport_path), 'exec'), transport.__dict__)
    return transport


def frozen(args):
    transport = _load_transport()
    with transport.authenticated_snapshot_imports(args.snapshot):
        return _frozen_authenticated(args, transport)


def _frozen_authenticated(args, transport):
    from src.iteration import runtime, versions
    versions.switch_instance(args.instance)
    directory = versions.PRIVATE / 'experiments' / args.experiment
    snapshot = runtime.verify(directory / 'runtime.json')
    if snapshot.resolve() != args.snapshot.resolve():
        raise ValueError('experiment runtime does not match profiler snapshot')
    runtime.require_current(directory)
    # 认证 manifest 分代（pack_transport.snapshot_generation 同款判定）：旧代快照
    # 走归档 few_shot profiler；新代（fewshot 包）快照没有 few_shot.py，旧 profiler
    # 的 import 会炸，改为对新包做身份核验（清单字节一致），profile 由冻结
    # 运行器内 fewshot_profile_instrument 承担（transport receipt）。
    if transport.snapshot_generation(snapshot, runtime) == 'fewshot':
        if getattr(args, 'candidate_terms', False):
            return _frozen_candidate_terms(args, snapshot, directory, transport)
        return _frozen_modern(args, snapshot, directory)
    if getattr(args, 'candidate_terms', False):
        raise ValueError('candidate term profiling requires a modern frozen runtime')
    return _frozen_legacy(args, snapshot, directory, transport)


def _frozen_modern(args, snapshot, directory):
    """新代快照：旧 profiler 跳过；核验快照内 fewshot 包字节与认证清单一致。"""
    from src.infrastructure.config import sha256_file
    from src.infrastructure.storage import read_json
    try:
        manifest = json.loads((snapshot / 'manifest.json').read_text())
        files = manifest['files']
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(f'cannot verify modern snapshot package identity: {exc}') from exc
    package = sorted(name for name in files
                     if name == 'src/generator/fewshot' or name.startswith('src/generator/fewshot/'))
    if not package:
        raise RuntimeError('modern snapshot manifest lists no fewshot package files')
    changed = [name for name in package if not (snapshot / name).is_file()
               or sha256_file(snapshot / name) != files[name]]
    if changed:
        raise RuntimeError('modern snapshot fewshot package identity mismatch: ' + ', '.join(changed))
    result = dict(schema=1, equivalent=True, generation='fewshot_package_v1',
                  scope='snapshot_package_identity_only', model_calls=0,
                  experiment_results_written=False, package_files=package,
                  runtime_ref=read_json(directory / 'runtime.json')['ref'])
    if args.materials:
        # 新代材料复用耗时由冻结运行器 validation.verified_materials 在 transport
        # receipt 内计时；旧 profiler 的 learning_guard/disk 适配器测量不再适用。
        result['materials'] = dict(status='skipped',
            reason='modern generation measures material reuse inside the frozen runner receipt')
    return result


def compare_candidate_terms(sessions, package, adapter, drive, cases, *, repeats):
    """Paired serial wall times, independent session caches, alternating order.

    Shared immutable pool/reader preparation is excluded. Neither variant uses
    the exact-call cache: each sample performs both real retrieval routes.
    """
    from statistics import median
    samples, evidence, observations = [], [], []
    for repeat in range(positive(repeats)):
        for position, case in enumerate(cases):
            outputs, seconds, term_reads = {}, {}, {}
            order = ('before', 'after') if (repeat + position) % 2 == 0 else ('after', 'before')
            for name in order:
                term_reads[name] = []
                with adapter.candidate_terms(package, observations=term_reads[name],
                                             resident=name == 'after'):
                    started = time.perf_counter()
                    outputs[name] = drive(sessions[name], case)
                    seconds[name] = time.perf_counter() - started
                observations.extend(term_reads[name])
            if outputs['before'] != outputs['after']:
                raise ValueError('candidate term reads changed selected rows, features, order or rendering')
            samples.append(dict(case_id=case['case_id'], repeat=repeat, order=order,
                                seconds=seconds, term_reads=term_reads))
            print('[retrieval terms] ' + json.dumps(samples[-1], ensure_ascii=False),
                  file=sys.stderr, flush=True)
            if repeat == 0:
                evidence.append(dict(case_id=case['case_id'], routes=outputs['after']))
    if not samples:
        raise ValueError('frozen case pool is empty')
    totals = {name: sum(item['seconds'][name] for item in samples) for name in sessions}
    return dict(schema=2, scope='paired_serial_two_route_recall_and_render', equivalent=True,
        comparison='candidate_scoped_sql_vs_resident_postings',
        model_calls=0, experiment_results_written=False, cases=len(cases), repeats=repeats,
        recall_routes_per_case=2, samples=samples, outputs=evidence, term_reads=observations,
        total_seconds=totals, mean_seconds_per_case={name: value / len(samples)
                                                   for name, value in totals.items()},
        median_seconds_per_case={name: median(item['seconds'][name] for item in samples)
                                 for name in sessions},
        speedup=totals['before'] / totals['after'] if totals['after'] else None,
        cache_policy='independent_session_caches_shared_reader_no_exact_call_cache',
        selection='first_existing_frozen_cases_no_new_draw')


def compare_candidate_term_batch(sessions, package, adapter, drive, cases, *, repeats, workers,
                                 profiling=nullcontext, reference=None):
    """Measure batch wall time, including demand loads, with two uncached sides."""
    from concurrent.futures import ThreadPoolExecutor

    samples, evidence, observations = [], [], []
    for repeat in range(positive(repeats)):
        outputs, seconds, metrics = {}, {}, {}
        order = ('after',) if reference is not None else (
            ('before', 'after') if repeat % 2 == 0 else ('after', 'before'))
        if reference is not None:
            saved = reference['samples'][repeat]
            seconds['before'] = saved['seconds']['after']
            metrics['before'] = saved.get('metrics', {}).get('after', {})
            outputs['before'] = [[item['routes'], item['routes']] for item in reference['outputs']]
        for name in order:
            reads = []
            def run(case):
                return [drive(sessions[name], case) for _ in range(2)]
            # Match the live wrapper order: rank includes candidate-term work.
            # Term reads already carry their own per-call measurements.
            with adapter.candidate_terms(package, observations=reads, resident=name == 'after'), \
                    profiling() as profile:
                started = time.perf_counter()
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    outputs[name] = list(executor.map(run, cases))
                seconds[name] = time.perf_counter() - started
            if profile is not None:
                metrics[name] = profile.snapshot()['metrics']
            observations.extend(reads)
        if outputs['before'] != outputs['after']:
            raise ValueError('candidate term reads changed selected rows, features, order or rendering')
        samples.append(dict(repeat=repeat, order=order, seconds=seconds, metrics=metrics))
        print('[retrieval batch] ' + json.dumps(dict(repeat=repeat, order=order, seconds=seconds)),
              file=sys.stderr, flush=True)
        if repeat == 0:
            evidence = [dict(case_id=case['case_id'], routes=output[0])
                        for case, output in zip(cases, outputs['after'])]
    totals = {name: sum(sample['seconds'][name] for sample in samples) for name in sessions}
    return dict(schema=2, scope='parallel_batch_two_sides_two_routes_wall_time', equivalent=True,
        comparison=('saved_resident_reference_vs_current' if reference is not None else
                    'candidate_scoped_sql_vs_resident_postings'),
        workers=workers, generations_per_case=2, recall_routes_per_case=4,
        cases=len(cases), repeats=repeats, samples=samples, outputs=evidence,
        total_seconds=totals, term_reads=observations,
        timings_are_nested=True,
        model_calls=0, experiment_results_written=False,
        cache_policy='no_generation_or_exact_retrieval_result_cache_demand_loads_included',
        selection='first_existing_frozen_cases_no_new_draw')


def candidate_batch_cost(result, preparation, stages, *, reference=None):
    """Keep shared preparation separate and charge added setup to the new arm."""
    first = result['samples'][0]['seconds']
    if reference is not None:
        preparations = dict(before=reference['preparation_seconds'], after=preparation)
        totals = {name: preparations[name] + seconds for name, seconds in first.items()}
        return dict(scope='offline_retrieval_only_excludes_generation_and_judging',
            timing_comparison='independent_runs_subject_to_system_load_variation',
            preparation_seconds=preparations, first_batch_total_seconds=totals,
            first_batch_saved_seconds=totals['before'] - totals['after'])
    added = stages['resident_terms']
    shared = preparation - added
    per_case_saved = (first['before'] - first['after']) / result['cases']
    return dict(scope='offline_retrieval_only_excludes_generation_and_judging',
        shared_preparation_seconds=shared, added_preparation_seconds=added,
        first_batch_total_seconds={name: shared + seconds + (added if name == 'after' else 0)
                                   for name, seconds in first.items()},
        first_batch_saved_seconds=first['before'] - first['after'] - added,
        projection=dict(cases=1000, processes=1,
            saved_seconds=per_case_saved * 1000 - added,
            assumption='linear_first_batch_wall_time_including_demand_loads_not_end_to_end_measurement'))


@contextmanager
def preparation_stage(timings, name):
    """Expose cold preparation separately from the measured retrieval calls."""
    print(f'[retrieval preparation] {name}: started', file=sys.stderr, flush=True)
    started = time.perf_counter()
    try:
        yield
    finally:
        timings[name] = time.perf_counter() - started
        print(f'[retrieval preparation] {name}: {timings[name]:.3f}s',
              file=sys.stderr, flush=True)


def preparation_reference(reference_path):
    """Read the reusable offline result written by the unified check entry."""
    reference = json.loads(Path(reference_path).read_text())
    if 'checks' in reference:
        reference = next(item['detail'] for item in reference['checks']
                         if item['name'] == 'candidate_term_retrieval_profile'
                         and item['status'] == 'passed')
    if reference.get('equivalent') is not True or reference.get('model_calls') != 0:
        raise ValueError('preparation reference is not a successful offline comparison')
    return reference


def compare_preparation(reference_path, result, *, reference=None):
    """Compare independently prepared runs using the saved complete outputs."""
    if reference is None:
        reference = preparation_reference(reference_path)
    fields = ('runtime_ref', 'cases', 'recall_routes_per_case', 'outputs')
    if result.get('workers', 1) > 1:
        fields += ('workers', 'repeats')
    for field in fields:
        if reference.get(field) != result.get(field):
            raise ValueError(f'preparation changed {field}')
    before, after = reference['preparation_seconds'], result['preparation_seconds']
    return dict(equivalent=True, reference=str(reference_path),
                scope='independent_process_preparation_same_frozen_cases',
                before_seconds=before, after_seconds=after,
                saved_seconds=before - after,
                reduction_fraction=(before - after) / before if before else None,
                before_stages=reference.get('preparation_stages_seconds'),
                after_stages=result['preparation_stages_seconds'])


@contextmanager
def approval_profile(source, *, sample_rows=64):
    """Profile a bounded prefix of real validations, without skipping any row."""
    import cProfile
    import pstats

    result = dict(scope='first_source_validations_only', sampled_rows=0, total_rows=0)
    if source is None:
        yield result
        return
    profiler = cProfile.Profile()
    original = source.validate

    def summarize():
        entries = pstats.Stats(profiler).stats
        result['functions'] = [dict(file=Path(file).name, line=line, function=name,
                                    calls=counts[1], self_seconds=counts[2],
                                    cumulative_seconds=counts[3])
            for (file, line, name), counts in sorted(entries.items(),
                key=lambda item: item[1][3], reverse=True)[:30]]

    def validate(row, **options):
        result['total_rows'] += 1
        if result['sampled_rows'] >= sample_rows:
            return original(row, **options)
        result['sampled_rows'] += 1
        profiler.enable()
        try:
            return original(row, **options)
        finally:
            profiler.disable()
            if result['sampled_rows'] == sample_rows:
                summarize()
                print('[retrieval approval sample] ' + json.dumps(result, ensure_ascii=False),
                      file=sys.stderr, flush=True)

    with patch.object(source, 'validate', validate):
        try:
            yield result
        finally:
            if result['sampled_rows']:
                summarize()


def retrieval_calls(session, package, adapter, diagnostic, drive, cases, *, reference_path,
                    runtime_ref, full_history, detail, optimization=None,
                    baseline_optimization=None, repeats=1):
    """Measure the complete drive; reuse saved outputs instead of unrelated A/B work."""
    import cProfile
    import pstats

    reference = json.loads(Path(reference_path).read_text())
    if 'checks' in reference:
        reference = next(item['detail'] for item in reference['checks']
                         if item['name'] == 'candidate_term_retrieval_profile'
                         and item['status'] == 'passed')
    if (reference.get('equivalent') is not True or reference.get('model_calls') != 0
            or reference.get('runtime_ref') != runtime_ref):
        raise ValueError('retrieval reference must use the same authenticated runtime')
    name = 'full_history' if full_history else 'current'
    expected = reference['full_history']['samples']
    if [item['case_id'] for item in expected] != [case['case_id'] for case in cases]:
        raise ValueError('retrieval reference cases changed')
    paired = detail == 'timing'
    if paired and (optimization is None or set(session) != {'before', 'after'}):
        raise ValueError('timing requires independent before/after sessions and an optimization scope')
    samples = []
    repeats = positive(repeats)
    visits = (pair for repeat in range(repeats) for pair in zip(cases, expected))
    for visit, (case, saved) in enumerate(visits):
        repeat, position = divmod(visit, len(cases))
        print(f'[retrieval calls] repeat {repeat + 1}/{repeats} case {position + 1}/{len(cases)}: started',
              file=sys.stderr, flush=True)
        order = (('before', 'after') if (position + repeat) % 2 == 0
                 else ('after', 'before')) if paired else ('calls',)
        measurements = {}
        for route in order:
            observations = []
            profiler = cProfile.Profile() if detail == 'calls' else None
            with ExitStack() as scope:
                if baseline_optimization is not None:
                    scope.enter_context(baseline_optimization())
                if route == 'after':
                    scope.enter_context(optimization())
                scope.enter_context(adapter.candidate_terms(package))
                scope.enter_context(diagnostic.candidate_scope(
                    package, full_history=full_history, observations=observations))
                started = time.perf_counter()
                if profiler:
                    profiler.enable()
                try:
                    output = drive(session[route] if paired else session, case)
                finally:
                    if profiler:
                        profiler.disable()
                seconds = time.perf_counter() - started
            if output != saved['outputs'][name]:
                raise ValueError('retrieval changed selected rows, features, order or rendering')
            measurement = dict(seconds=seconds, observations=observations)
            if profiler:
                entries = pstats.Stats(profiler).stats
                functions = [dict(file=file, line=line, function=function, calls=counts[1],
                                  self_seconds=counts[2], cumulative_seconds=counts[3])
                             for (file, line, function), counts in entries.items()]
                measurement['cumulative'] = sorted(functions, key=lambda row: -row['cumulative_seconds'])[:50]
                measurement['self'] = sorted(functions, key=lambda row: -row['self_seconds'])[:30]
            measurements[route] = measurement
        sample = dict(case_id=case['case_id'], repeat=repeat, **(dict(order=order,
            seconds={route: value['seconds'] for route, value in measurements.items()},
            observations={route: value['observations'] for route, value in measurements.items()})
            if paired else measurements['calls']))
        samples.append(sample)
        print('[retrieval calls] ' + json.dumps(sample, ensure_ascii=False),
              file=sys.stderr, flush=True)
    totals = ({route: sum(item['seconds'][route] for item in samples) for route in ('before', 'after')}
              if paired else sum(item['seconds'] for item in samples))
    phases = ({label: {route: sum(item['seconds'][route] for item in subset)
                      for route in ('before', 'after')}
               for label, subset in (('cold_first_case', samples[:1]),
                                     ('first_pass_later_cases', samples[1:len(cases)]),
                                     ('repeated_warm_cases', samples[len(cases):]))} if paired else {})
    return dict(schema=3, scope='complete_retrieve_render_and_diagnostic_output',
                equivalent=True, model_calls=0, experiment_results_written=False,
                cases=len(cases), repeats=repeats, recall_routes_per_case=2, samples=samples,
                reference=str(reference_path), candidate_scope=name,
                profile_overhead_included=detail == 'calls',
                comparison='same_process_alternating_independent_sessions' if paired else 'call_profile',
                cache_policy='cold_session_first_case_then_reused_session_no_exact_call_cache',
                total_seconds=totals,
                phases_seconds=phases,
                speedup=totals['before'] / totals['after'] if paired and totals['after'] else None,
                reference_seconds=reference['full_history']['total_seconds'][name])


@contextmanager
def retrieval_optimization(transport, source_reader, package):
    with source_reader.retrieval_reads(package), transport.history_feature_cache(package.rank):
        yield


def _frozen_candidate_terms(args, snapshot, directory, transport):
    from src.generator import disk_history, fewshot
    from src.iteration import versions
    from src.judge.corrected import CodexJudgeClient
    from src.llm import ChatClient
    identity = _frozen_modern(args, snapshot, directory)
    pointers = versions.POINTERS_PATH.read_bytes()
    adapter = transport.load_external_module('_profile_candidate_terms',
        Path(__file__).with_name('candidate_term_transport.py'))
    comparison = transport.load_external_module('src.iteration._profile_retrieval_compare',
        Path(__file__).with_name('retrieval_compare.py'))
    cases, pool_path, _ = comparison.select_cases(args.instance, args.experiment, positive(args.cases))
    source_reader = transport.live_disk_source_reads()
    source_preparation = []

    def forbidden(*unused, **options):
        raise RuntimeError('offline profiler prohibits model requests')

    with ExitStack() as stack:
        for owner, name in ((CodexJudgeClient, 'run'), (ChatClient, 'chat'), (ChatClient, '_send')):
            stack.enter_context(patch.object(owner, name, forbidden))
        stack.enter_context(source_reader.source_reads(disk_history))
        stack.enter_context(transport.indexed_source_transport(fewshot, observations=source_preparation))
        stack.enter_context(transport.indexed_eligibility_transport(fewshot))
        stack.enter_context(transport.prepared_approval_transport(fewshot))
        rendering = stack.enter_context(transport.prepared_render_transport(fewshot))
        started = time.perf_counter()
        # Require an existing authenticated index; never turn a timing request
        # into an index build or a full memory-pool load.
        stages = {}
        with preparation_stage(stages, 'history_bind'):
            pool = fewshot.PreparedPool(pool_path)
            pool._bind_history()
        with preparation_stage(stages, 'index_open_and_hydrate'):
            engine = fewshot.recall_engines.prepare_engine(pool, 'use_if_present')
        if engine is None:
            raise ValueError('candidate term profile requires an existing frozen history index')
        original = fewshot.RecallSession(pool, engine)
        stack.callback(original.close)
        with preparation_stage(stages, 'first_pool_approval'), \
                approval_profile(pool.history_sources) as approval:
            if not original.is_approved():
                raise ValueError('frozen history pool is not approved')
        reader = engine._reader
        with preparation_stage(stages, 'context_lengths'):
            reader.context_length('__profile_missing_id__')
        with preparation_stage(stages, 'resident_terms'):
            resident_terms = adapter.prepare_terms(reader)
        sessions = {name: fewshot.RecallSession(pool, fewshot.SqliteIndexedRecallEngine(reader))
                    for name in ('before', 'after')}
        preparation = time.perf_counter() - started
        reference = None
        if getattr(args, 'retrieval_detail', None):
            diagnostic = transport.load_external_module('_profile_full_history',
                Path(__file__).with_name('retrieval_full_history.py'))
            result = retrieval_calls(sessions if args.retrieval_detail == 'timing' else sessions['after'],
                fewshot, adapter, diagnostic,
                comparison.drive, cases, reference_path=args.preparation_reference,
                runtime_ref=identity['runtime_ref'], full_history=args.full_history,
                detail=args.retrieval_detail, repeats=args.repeats,
                optimization=lambda: retrieval_optimization(transport, source_reader, fewshot))
            result['optimization'] = dict(
                history_feature_cache=transport.HISTORY_FEATURE_CACHE_MODE,
                source_reads=source_reader.MODE, candidate_terms=adapter.MODE)
        else:
            with retrieval_optimization(transport, source_reader, fewshot):
                workers = getattr(args, 'workers', 1)
                if workers > 1:
                    if args.preparation_reference:
                        reference = preparation_reference(args.preparation_reference)
                    @contextmanager
                    def profiling():
                        profile = transport.live_transport_profile().TransportProfile(
                            directory / 'unused-profile.json', {})
                        with transport.fewshot_profile_instrument(profile, fewshot):
                            yield profile

                    result = compare_candidate_term_batch(sessions, fewshot, adapter, comparison.drive,
                        cases, repeats=args.repeats, workers=workers, profiling=profiling,
                        reference=reference)
                    result['batch_cost'] = candidate_batch_cost(result, preparation, stages,
                                                               reference=reference)
                else:
                    result = compare_candidate_terms(sessions, fewshot, adapter, comparison.drive,
                                                     cases, repeats=args.repeats)
        result.update(preparation_seconds=preparation, preparation_stages_seconds=stages,
                      resident_terms=resident_terms.stats,
                      prepared_render=dict(mode=rendering.MODE, **pool._render_examples.stats),
                      approval_profile=approval,
                      preparation_includes_index_build=any(
                          item['mode'] == 'authenticated_source_offsets_built'
                          for item in source_preparation),
                      runtime_ref=identity['runtime_ref'], mode=adapter.MODE,
                      history_source_reads=source_reader.MODE,
                      source_preparation=source_preparation)
        if getattr(args, 'preparation_reference', None) and not getattr(args, 'retrieval_detail', None):
            result['preparation_comparison'] = compare_preparation(args.preparation_reference, result,
                                                                  reference=reference)
        if getattr(args, 'full_history', False) and not getattr(args, 'retrieval_detail', None):
            diagnostic = transport.load_external_module('_profile_full_history',
                Path(__file__).with_name('retrieval_full_history.py'))
            diagnostic_sessions = {name: fewshot.RecallSession(pool, fewshot.SqliteIndexedRecallEngine(reader))
                                   for name in ('current', 'full_history')}
            result['full_history'] = diagnostic.compare(diagnostic_sessions, fewshot, adapter,
                                                       comparison.drive, cases)
    if versions.POINTERS_PATH.read_bytes() != pointers:
        raise ValueError('version pointers changed during offline profiling')
    return result


def _frozen_legacy(args, snapshot, directory, transport):
    from src.generator import few_shot
    from src.generator.fewshot import learned_selection as learned_selection
    from src.iteration import datasets, gbdt_evidence, learning_guard, runtime, versions
    from src.infrastructure.storage import read_json
    from src.judge.corrected import CodexJudgeClient
    from src.llm import ChatClient
    pointers = versions.POINTERS_PATH.read_bytes()
    frozen_spec = read_json(directory / 'spec.json')
    data = versions.data_version_dir(frozen_spec['data_ref'])
    with datasets.case_path(data, frozen_spec['dataset']).open() as stream:
        cases = [json.loads(line) for line in stream if line.strip()]
    cases = cases[:args.cases]
    if not cases:
        raise ValueError('frozen case pool is empty')
    disk = transport.live_disk_history()
    adapter_path = Path(disk.__file__).with_name('indexed_retrieval.py')
    spec = importlib.util.spec_from_file_location('_retrieval_profile_indexed', adapter_path)
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    original = few_shot.PersonaFewShotRetriever.retrieve
    if adapter.indexed_retrieve(original) is original:
        raise ValueError('frozen retrieval is not supported by the exact indexed adapter')
    profile = transport.live_transport_profile().TransportProfile(directory / 'unused-profile.json', {})
    def forbidden(*unused, **options):
        raise RuntimeError('offline profiler prohibits model requests')
    with ExitStack() as stack:
        for owner, name in ((CodexJudgeClient, 'run'), (ChatClient, 'chat'), (ChatClient, '_send')):
            stack.enter_context(patch.object(owner, name, forbidden))
        stack.enter_context(transport.archived_runtime_paths(runtime))
        stack.enter_context(transport.archived_gbdt_paths(gbdt_evidence, runtime))
        stack.enter_context(transport.history_feature_cache(few_shot))
        stack.enter_context(disk.disk_storage(few_shot))
        started = time.perf_counter()
        retriever = few_shot.PersonaFewShotRetriever(data / 'fewshot_pool.jsonl')
        if not retriever.is_approved():
            raise ValueError('frozen history pool is not approved')
        preparation = time.perf_counter() - started
        result = compare(retriever, original, learned_selection.recall, cases, repeats=args.repeats)
        result.update(preparation_seconds=preparation, storage=disk.MODE,
                      runtime_ref=read_json(directory / 'runtime.json')['ref'],
                      selection='first_existing_frozen_cases_no_new_draw',
                      preparation_includes_index_open_or_build=True)
        if args.materials:
            directories = learning_guard._directories(frozen_spec)
            reuse = transport.live_material_reuse()
            result['materials'] = measure_materials(reuse, learning_guard, frozen_spec['data_ref'],
                directories, frozen_spec['dataset'], profile=profile, disk=disk)
    if versions.POINTERS_PATH.read_bytes() != pointers:
        raise ValueError('version pointers changed during offline profiling')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', required=True, type=Path)
    parser.add_argument('--instance', required=True)
    parser.add_argument('--experiment', required=True)
    parser.add_argument('--cases', type=positive, default=3)
    parser.add_argument('--repeats', type=positive, default=1)
    parser.add_argument('--workers', type=int, choices=range(1, 17), default=1)
    parser.add_argument('--materials', action='store_true')
    parser.add_argument('--candidate-terms', action='store_true')
    parser.add_argument('--preparation-reference', type=Path)
    parser.add_argument('--full-history', action='store_true')
    parser.add_argument('--retrieval-detail', choices=('calls', 'timing'))
    with redirect_stdout(sys.stderr):
        result = frozen(parser.parse_args())
    print(json.dumps(result, ensure_ascii=False))
