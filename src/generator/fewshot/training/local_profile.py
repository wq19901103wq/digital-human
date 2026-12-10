"""Offline timing of cached semantic and model-free feature construction."""
from pathlib import Path
import platform
from statistics import median
import time

from src.data.history.sources import digest, require
from src.generator.fewshot import extraction, features, local_features, schema
from src.infrastructure.config import ROOT, sha256_file
from src.infrastructure.storage import atomic_write, file_lock, read_json, write_once_json
from . import optimization
from .identity_comparison import completed, seal
from .report import load_completed


def measure(groups, identity, cache, expected_rows, feature_binding, *, repeats=4):
    """Alternate complete matrix builds; never fill a missing semantic cache."""
    require(repeats >= 2, 'Use at least two alternating timing rounds')
    trials = []
    for repeat in range(repeats):
        order = ('semantic_cached', 'local') if repeat % 2 == 0 else ('local', 'semantic_cached')
        trial = dict(order=list(order))
        for method in order:
            started = time.perf_counter()
            if method == 'semantic_cached':
                tasks, refs = extraction.prepare(groups, identity)
                prepared = time.perf_counter()
                values = {key: extraction.cached(cache, key, request) for key, request in tasks.items()}
                loaded = time.perf_counter()
                require(all(value is not None for value in values.values()),
                        'Semantic cache incomplete; offline profile will not request a model')
                rows = optimization.assemble(groups, refs, values)
                ended = time.perf_counter()
                trial[method] = dict(seconds=ended-started, prepare_seconds=prepared-started,
                    cache_seconds=loaded-prepared, assemble_seconds=ended-loaded)
                if repeat == 0:
                    require(len(tasks) == feature_binding['count'] and
                            digest(sorted(tasks)) == feature_binding['request_keys_sha256'],
                            'Profile requests differ from the frozen extraction')
                    require(rows == expected_rows, 'Cached feature matrix differs from saved training input')
            else:
                rows = local_features.assemble(groups)
                trial[method] = dict(seconds=time.perf_counter()-started)
            require(len(rows) == len(expected_rows), 'Profile pair count changed')
            del rows
        trials.append(trial)
        print(f'Feature timing round {repeat+1}/{repeats}: '
              f'cached={trial["semantic_cached"]["seconds"]:.3f}s '
              f'local={trial["local"]["seconds"]:.3f}s', flush=True)
    timings = {}
    for method in ('semantic_cached', 'local'):
        samples = [trial[method]['seconds'] for trial in trials]
        timings[method] = dict(median_seconds=median(samples), min_seconds=min(samples),
            max_seconds=max(samples), ms_per_pair=1000*median(samples)/len(expected_rows))
    cached, local = (timings[name]['median_seconds'] for name in ('semantic_cached', 'local'))
    return dict(trials=trials, timings=timings, speedup=cached/local,
                time_reduction_fraction=1-local/cached)


def render(value):
    lines = ['# Few-shot feature speed comparison', '',
        f'Same {value["pairs"]:,} frozen pairs / {value["contexts"]:,} target contexts. '
        f'{value["repeats"]} rounds, alternating order, one process and machine. '
        'All semantic requests hit existing caches; zero new model requests.', '',
        '| Feature path | Median seconds | Range seconds | ms / pair |',
        '|---|---:|---:|---:|']
    for name, item in value['timings'].items():
        lines.append(f'| {name} | {item["median_seconds"]:.3f} | '
                     f'{item["min_seconds"]:.3f}–{item["max_seconds"]:.3f} | {item["ms_per_pair"]:.3f} |')
    lines += ['', f'Local speedup: **{value["speedup"]:.2f}×**; '
        f'time reduction: **{value["time_reduction_fraction"]:.1%}**.', '',
        'Both timers start with the same loaded records and end with a complete pair feature matrix. '
        'Semantic timing includes request preparation, validated cache reads and pair construction. '
        'Local timing includes view preparation and pair construction. Dataset loading, entry validation, '
        'imports, model scoring, training and reply generation are outside both timers. '
        'OS file caches are not flushed; these are repeated cached-path measurements, not online latency.', '']
    if value.get('historical_extraction'):
        old = value['historical_extraction']
        lines += [f'Historical extraction: {old["new_tasks"]:,} new / {old["total_tasks"]:,} unique tasks, '
            f'{old["reused_tasks"]:,} reused, {old["workers"]} workers, '
            f'{old["seconds"]:.1f} seconds. This excludes the initial cache read and includes request '
            'execution/retries. Different work and timing boundaries: no speedup ratio is inferred.', '']
    lines += ['Offline feature construction only. Existing quality comparison and production version remain unchanged.']
    return '\n'.join(lines) + '\n'


def run(source, reference, output, *, repeats=4):
    source, reference, output = (Path(p).resolve() for p in (source, reference, output))
    require(output not in (source, reference), 'Use a separate speed profile output')
    with file_lock(output/'.run.lock', blocking=False):
        manifest, groups, observations, _, _, _ = load_completed(source)
        ref = read_json(reference/'manifest.json')
        require(ref['kind'] == 'local_fewshot_feature_comparison' and
                ref['source_manifest_sha256'] == digest(manifest) and
                ref['source_completed_sha256'] == sha256_file(source/'completed.json') and
                ref['dataset'] == manifest['dataset'] and
                ref['feature_transform'] == local_features.VERSION and completed(reference, ref),
                'Local comparison is not bound to this frozen source')
        cache = Path(read_json(source/'transport.json')['feature_cache']).resolve()
        modules = (extraction, features, schema, local_features, optimization)
        paths = [Path(__file__), ROOT/'scripts/train_fewshot_ranker.py',
                 *[Path(module.__file__) for module in modules]]
        binding = dict(schema=1, kind='local_fewshot_feature_speed_profile', source=str(source),
            source_completed_sha256=sha256_file(source/'completed.json'),
            reference=str(reference), reference_completed_sha256=sha256_file(reference/'completed.json'),
            dataset=manifest['dataset'], feature_transform=local_features.VERSION,
            feature_cache=str(cache), repeats=repeats,
            runtime={str(p.relative_to(ROOT)): sha256_file(p) for p in paths},
            environment=dict(python=platform.python_version(), platform=platform.platform(),
                             machine=platform.machine(), processor=platform.processor()))
        write_once_json(output/'manifest.json', binding)
        if completed(output, binding):
            return read_json(output/'report.json')
        expected = read_json(source/'feature_matrix.json')['rows']
        require(len(expected) == len(observations) > 0, 'Empty or inconsistent profile dataset')
        measured = measure(groups, manifest['features']['client'], cache, expected,
                           manifest['features'], repeats=repeats)
        historical = None
        progress = read_json(source/'feature_progress.json', default={})
        if progress.get('status') == 'complete' and progress.get('total') == manifest['features']['count']:
            historical = dict(total_tasks=progress['total'], reused_tasks=progress['reused'],
                new_tasks=progress['completed']-progress['reused'], workers=progress['workers'],
                seconds=progress['updated_at']-progress['started_at'])
        value = dict(status='complete', manifest_sha256=digest(binding), pairs=len(expected),
            contexts=len(groups), repeats=repeats, new_model_requests=0,
            historical_extraction=historical, **measured)
        write_once_json(output/'report.json', value)
        atomic_write(output/'REPORT.md', render(value))
        seal(output, binding, ['report.json', 'REPORT.md'])
        return value
