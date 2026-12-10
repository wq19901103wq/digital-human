"""Paired full-generation timing with hot history and a cold target feature cache.

This diagnostic uses development inputs, never an acceptance population. It
does not judge, promote, change pointers, or use the experiment result cache.
"""
from contextlib import ExitStack, contextmanager
from itertools import zip_longest
import faulthandler
import gc
import json
from pathlib import Path
import shutil
from statistics import median
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

from src.data.history import sources
from src.data.history.sources import digest, require
from src.generator import fewshot
from src.generator.fewshot import extraction, learned_selection, shared_history
from src.generator.generator import ReplyGenerator
from src.infrastructure import cache, tracing
from src.infrastructure.config import load_settings, settings_path, sha256_file
from src.infrastructure.storage import file_lock, read_json, write_json, write_once_json
from src.llm import build_clients
from . import datasets, pack_transport, runtime, versions
from .materials import seals, validation
from .transport_profile import TransportProfile


@contextmanager
def bulk_initialization():
    """Avoid scanning growing, long-lived containers during initialization only."""
    enabled = gc.isenabled()
    if enabled:
        gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


@contextmanager
def startup_trace(output):
    """Capture one stack if history preparation stalls, without polling its inputs."""
    with (output / 'startup-stack.log').open('w') as stream:
        faulthandler.dump_traceback_later(60, file=stream)
        try:
            yield
        finally:
            faulthandler.cancel_dump_traceback_later()


@contextmanager
def prepared_history(inputs):
    """Reuse a valid index or the existing memory engine; never build for a timing sample."""
    from src.generator import generator

    def factory(*, path):
        # Bulk freezing creates many long-lived containers. Avoid repeatedly
        # scanning the growing pool; restore normal GC before any timed trial.
        with bulk_initialization():
            return fewshot.open_session(path=path, index_policy='use_if_present')

    with patch.object(generator, 'open_session', factory):
        with shared_history.shared_history_index(inputs) as retrievers:
            try:
                yield retrievers
            finally:
                for retriever in retrievers.values():
                    retriever.close()


@contextmanager
def shared_background(profile):
    """Prepare one Wiki background for sequential trials with identical inputs.

    Wiki-tool queries keep case state in local variables and reapply isolation
    for every call. Sharing this object avoids retaining deep copies of the
    history graph. Each generator still runs its own normal material admission.
    This is limited to this in-process timing comparison, never serving workers.
    """
    from src.generator import background
    from src.generator.context import wiki_tools

    original = background.create_background
    prepared = None
    binding = None

    def create(config, share, history):
        nonlocal prepared, binding
        current = (digest(config), share['dir'].resolve(), id(history))
        require(config.get('background', {}).get('policy') in wiki_tools.POLICIES,
                'Shared profile preparation requires the stateless Wiki-tool background')
        if prepared is None:
            with profile.span('wiki_background_preparation'):
                prepared = original(config, share, history)
            require(type(prepared) is wiki_tools.Background,
                    'Shared profile preparation requires the original Wiki-tool background')
            binding = current
        else:
            require(current == binding, 'Profile Wiki background inputs differ')
            with profile.span('wiki_background_reuse'):
                prepared.check()
        return prepared

    with patch.object(background, 'create_background', create):
        yield


def select_cases(rows, count):
    """Deterministic interleaved group/private inputs, independent of timings."""
    require(type(count) is int and 1 <= count <= 20, 'profile cases must be within 1–20')
    groups = [[row for row in rows if row.get('chat_type') == kind]
              for kind in ('group', 'private')]
    ordered = [row for pair in zip_longest(*groups) for row in pair if row is not None]
    require(len(ordered) >= count, 'Not enough development inputs for the profile')
    return ordered[:count]


def seed_history(selector, case, rows, destination):
    """Copy only verified historical features; never warm the target or write back."""
    tasks, refs = selector.tasks(case, rows)
    require(tasks and refs and all(len(ref) == 3 for ref in refs.values()),
            'Cold-target profile requires the original independent semantic features')
    targets = {ref[0] for ref in refs.values()}
    require(len(targets) == 1, 'Expected one independent target feature task')
    history = {key: request for key, request in tasks.items() if key not in targets}
    destination.mkdir(parents=True, exist_ok=False)
    for key, request in history.items():
        require(extraction.cached(selector.cache, key, request) is not None,
                'Historical feature cache incomplete; profile will not request missing history')
        shutil.copyfile(selector.cache / (key + '.json'), destination / (key + '.json'))
    return dict(target_cold=len(targets), history_hot=len(history),
                task_keys=sorted(tasks), target_keys=sorted(targets))


@contextmanager
def measured(owner, name, profile, metric):
    original = getattr(owner, name)

    def call(*args, **kwargs):
        with profile.span(metric):
            return original(*args, **kwargs)

    with patch.object(owner, name, call):
        yield


def measure(generator, case, path, metadata):
    """Time generate itself, including prompt construction, with no cache scope."""
    require(cache._scope.get() is None, 'Generation profiling cannot run inside a result cache scope')
    profile = TransportProfile(path, metadata)
    selected = []
    original_note = tracing.note

    def note(kind, value):
        if kind == 'retrieval':
            selected.append(value.get('selected_ids', []))
        original_note(kind, value)

    with profile, ExitStack() as stack:
        stack.enter_context(pack_transport.fewshot_profile_instrument(profile, fewshot))
        stack.enter_context(measured(generator, 'build_prompt', profile, 'build_prompt'))
        if generator._learned.client is not None:
            stack.enter_context(measured(generator._learned.client, 'run', profile, 'feature_model'))
        stack.enter_context(patch.object(tracing, 'note', note))
        with profile.span('generation_total'):
            result = generator.generate(case)
    return dict(**metadata, status='complete', result=result, selected_ids=selected,
                metrics=profile.metrics, timings_are_nested=True)


def summarize(records, expected):
    complete = [row for row in records if row['status'] == 'complete']
    sides = {}
    for side in ('baseline', 'candidate'):
        values = [row['metrics']['generation_total']['total_seconds']
                  for row in complete if row['side'] == side]
        sides[side] = dict(completed=len(values), median_seconds=median(values) if values else None)
    pairs = {}
    for row in complete:
        pairs.setdefault((row['case_id'], row['repeat']), {})[row['side']] = row
    saved = [pair['baseline']['metrics']['generation_total']['total_seconds'] -
             pair['candidate']['metrics']['generation_total']['total_seconds']
             for pair in pairs.values() if len(pair) == 2]
    return dict(status='complete' if len(complete) == expected else 'incomplete',
                expected_trials=expected, sides=sides, paired_cases=len(saved),
                median_seconds_saved=median(saved) if saved else None,
                quality_conclusion='not_measured', startup_included=False,
                generation_cache_enabled=False, timings_are_nested=True)


def run(output, *, base, candidate, data, cases=3, repeats=1):
    """Resume successful measurements; preserve failures without automatic retries."""
    require(type(repeats) is int and 1 <= repeats <= 5, 'profile repeats must be within 1–5')
    output = Path(output)
    with file_lock(output / '.run.lock', blocking=False):
        settings = load_settings()
        infos = {side: versions.load_generator(ref)
                 for side, ref in (('baseline', base), ('candidate', candidate))}
        require(infos['baseline']['config'] == infos['candidate']['config'],
                'Profile sides must differ only in their frozen ranker assets')
        directory = versions.data_version_dir(data)
        case_path = datasets.case_path(directory, 'development')
        rows = [json.loads(line) for line in case_path.read_text().splitlines() if line.strip()]
        selected = select_cases(rows, cases)
        inputs = {str(path.resolve()): sha256_file(path) for path in
                  (directory / 'fewshot_pool.jsonl', directory / 'report.json')}
        assets = {side: {name: sha256_file(info['dir'] / name) for name in
                  ('config.json', 'ranker/model.json', 'ranker/provenance.json')}
                  for side, info in infos.items()}
        binding = dict(schema=1, kind='full_generation_local_features_profile',
                       base=base, candidate=candidate, data=data, repeats=repeats,
                       case_ids=[row['case_id'] for row in selected],
                       cases_sha256=digest(selected), assets=assets, history=inputs,
                       settings_sha256=sha256_file(settings_path()),
                       profile_sha256=sha256_file(Path(__file__)),
                       target_features='cold_per_trial', history_features='verified_hot',
                       result_cache=False, startup_included=False,
                       history_index_policy='use_if_present', history_index_build=False,
                       initialization_gc='paused_until_both_generators_ready',
                       wiki_preparation='one_background_for_sequential_identical_inputs')
        write_once_json(output / 'manifest.json', binding)
        plan = [(index, repeat, side, case) for repeat in range(repeats)
                for index, case in enumerate(selected)
                for side in (('baseline', 'candidate') if (index + repeat) % 2 == 0
                             else ('candidate', 'baseline'))]
        paths = {(index, repeat, side): output / 'trials' / f'{index:03d}-{repeat}-{side}.json'
                 for index, repeat, side, _ in plan}
        records = [read_json(path) for path in paths.values() if path.exists()]
        if len(records) == len(plan):
            return summarize(records, len(plan))
        started = time.perf_counter()
        with ExitStack() as stack:
            with TransportProfile(output / 'startup.profile.json',
                    dict(stage='startup', included_in_generation=False)) as startup, \
                    startup_trace(output), bulk_initialization(), startup.span('initialization_total'):
                stack.enter_context(validation.verified_materials())
                stack.enter_context(pack_transport.online_history_transport())
                stack.enter_context(pack_transport.evidence_watch_transport(runtime, sources, seals,
                                    request_owner=ReplyGenerator, tracing=tracing))
                stack.enter_context(prepared_history(inputs))
                stack.enter_context(shared_background(startup))
                clients = build_clients(settings, infos['baseline']['config']['llm'])
                generators = {}
                for side, info in infos.items():
                    with startup.span(side + '_initialization'):
                        generators[side] = ReplyGenerator(settings, info['config'], clients,
                            prompt_root=info['dir'], pool_path=directory / 'fewshot_pool.jsonl')
                require(not generators['baseline']._learned.uses_local_features and
                        generators['candidate']._learned.uses_local_features,
                        'Profile requires semantic baseline and local-feature candidate')
            write_json(output / 'startup.json', dict(seconds=time.perf_counter() - started,
                       same_initialized_runtime=True, included_in_generation=False))
            for index, repeat, side, case in plan:
                path = paths[index, repeat, side]
                if path.exists():
                    continue
                metadata = dict(side=side, case_id=case['case_id'], chat_type=case['chat_type'],
                                repeat=repeat, result_cache=False)
                generator = generators[side]
                preparation = time.perf_counter()
                try:
                    with TemporaryDirectory(prefix='dh-generation-profile-') as temporary:
                        if side == 'baseline':
                            recalled = learned_selection.recall(generator._retriever, case,
                                same_sender_recall=generator._cfg.get('retriever', {}).get('same_sender_recall'),
                                source_overlap_policy=generator._cfg.get('retriever', {}).get(
                                    'source_overlap_policy'))
                            metadata['feature_cache'] = seed_history(generator._learned, case,
                                                        recalled, Path(temporary) / 'features')
                            context = patch.object(generator._learned, 'cache', Path(temporary) / 'features')
                        else:
                            metadata['feature_cache'] = dict(target_cold=0, history_hot=0)
                            context = ExitStack()
                        metadata['preparation_seconds'] = time.perf_counter() - preparation
                        with context:
                            record = measure(generator, case, path.with_suffix('.profile.json'), metadata)
                except Exception as exc:
                    record = dict(**metadata, status='failed',
                                  error=dict(type=type(exc).__name__, message=str(exc)))
                write_once_json(path, record)
                records.append(record)
                summary = summarize(records, len(plan))
                write_json(output / 'summary.json', summary)
                print(json.dumps(dict(side=side, case_id=case['case_id'], status=record['status'],
                                      **({'error': record['error']} if 'error' in record else {})),
                                 ensure_ascii=False), flush=True)
                if record['status'] != 'complete':
                    return summary
        return summary
