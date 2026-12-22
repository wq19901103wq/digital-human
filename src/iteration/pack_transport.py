"""Recorded transport and historical-code path compatibility for frozen workers."""
from __future__ import annotations

import argparse
import ast
import fcntl
from contextlib import ExitStack, contextmanager, nullcontext
from functools import lru_cache, wraps
import hashlib
import importlib.util
import inspect
from itertools import islice
import json
import math
import os
from pathlib import Path
import runpy
import subprocess
import sys
from threading import Lock, RLock, local
import time
from types import FunctionType
import uuid


LEARNED_SOURCE_SCAN_RUNTIME = '9c8756278d7a6809a8756e79c33c0b392197180f22a879d11d5b6398e976068e'
LEARNED_SOURCE_SCAN_REPLACEMENT = 'de66d0f61bf708245fe6aac4e88790fcbaa0876e93b95c3a1a5440a515827ac1'
HISTORY_FEATURE_CACHE_MODE = 'canonical_text_and_flags_fresh_copy_v2'
HISTORY_QUEUE_QUANTUM_SECONDS = 900
DEVELOPMENT_CHECKPOINT = 200


def development_screen(spec):
    return (spec.get('kind') == 'gen_ab' and spec.get('dataset') == 'development'
            and spec.get('branch_round') and spec.get('branch_stage') == 'development'
            and not spec.get('smoke') and spec.get('protocol', {}).get('flip_extra_rounds') == 0
            and len(spec.get('record_contract', {}).get('case_ids', ())) > DEVELOPMENT_CHECKPOINT)


def stop_nonpositive_development(directory, spec, successful):
    """Check once, after the last admitted pair has been journaled."""
    from src.infrastructure.storage import read_json
    from src.iteration import branches, control, runner, versions
    if len(successful) != DEVELOPMENT_CHECKPOINT:
        return
    net = runner._metrics(successful, attempted=len(successful), failures=0)['net_win_confirmed']
    print(f'Development checkpoint: {len(successful)} pairs, net={net:+d}', flush=True)
    if net > 0:
        return

    @versions.transaction
    def pause_current():
        record = branches.round_of(spec['branch_round'])
        name = record['name']
        state = read_json(branches._root(name) / 'state.json')
        if (state['rounds'][-1:] == [record['id']] and state['revision'] == record['revision']
                and record['phase'] == 'development' and directory.name == branches._trial_id(record, 'development')):
            branches.set_paused(name, True)

    pause_current()
    raise control.StopRequested('development_nonpositive_at_200')


@contextmanager
def development_budget(directory):
    """Bound the pool inside the archive's time slice, without changing the frozen evaluation."""
    from src.infrastructure.storage import read_json
    spec = read_json(directory / 'spec.json', default={})
    if not development_screen(spec):
        yield
        return
    from src.iteration import runner
    original = runner.completed_map

    def completed(function, items, workers=1):
        records, _ = runner._final_records(directory / 'cases.jsonl')
        ok = [row for row in records.values() if row['status'] == 'ok']
        pending = iter(items)
        while len(ok) < DEVELOPMENT_CHECKPOINT:
            # Do not even submit case 201 until every in-flight pair is saved.
            batch = islice(pending, DEVELOPMENT_CHECKPOINT - len(ok))
            received = False
            for row in original(function, batch, workers):
                yield row
                received = True
                if row['status'] == 'ok':
                    ok.append(row)
            if not received:
                return
        stop_nonpositive_development(directory, spec, ok)
        yield from original(function, pending, workers)

    runner.completed_map = completed
    try:
        yield
    finally:
        runner.completed_map = original


@contextmanager
def history_queue_waiter():
    """A kernel-owned shared lock witnesses waiting, without stale PID files."""
    from src.iteration import versions
    path = versions.PRIVATE.parent / '.history_memory.waiters.lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as stream:
        fcntl.flock(stream, fcntl.LOCK_SH)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def history_queue_contended():
    """Probe only the queue witness, never material directories or provenance."""
    from src.iteration import versions
    path = versions.PRIVATE.parent / '.history_memory.waiters.lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(stream, fcntl.LOCK_UN)
    return False


def live_disk_history():
    """Load the storage adapter outside the authenticated historical snapshot."""
    path = Path(__file__).resolve().parents[1] / 'generator' / 'disk_history.py'
    spec = importlib.util.spec_from_file_location('_digital_human_disk_history', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def live_transport_profile():
    path = Path(__file__).resolve().with_name('transport_profile.py')
    spec = importlib.util.spec_from_file_location('_digital_human_transport_profile', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def live_retrieval_cache():
    path = Path(__file__).resolve().parents[1] / 'generator' / 'fewshot' / 'recall_cache.py'
    spec = importlib.util.spec_from_file_location('_digital_human_retrieval_cache', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def live_disk_source_reads():
    path = Path(__file__).resolve().parents[1] / 'generator' / 'disk_source_reads.py'
    spec = importlib.util.spec_from_file_location('_digital_human_disk_source_reads', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def live_material_reuse():
    path = Path(__file__).resolve().with_name('material_reuse.py')
    spec = importlib.util.spec_from_file_location('_digital_human_material_reuse', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def snapshot_code_evidence(runtime, name, expected):
    """Resolve only exact historical Python bytes in authenticated snapshots."""
    if (not isinstance(expected, str) or len(expected) != 64
            or any(c not in '0123456789abcdef' for c in expected)):
        raise runtime.ConfigError('invalid historical evidence digest')
    p = Path(name)
    if p.suffix != '.py':
        return None
    for manifest in sorted((runtime.versions.PRIVATE / 'runtimes').glob('*/manifest.json')):
        value = runtime.json.loads(manifest.read_text())
        if runtime.digest(value) != manifest.parent.name:
            continue
        for relative, checksum in value.get('files', {}).items():
            path = Path(relative)
            if (checksum != expected or path.is_absolute() or '..' in path.parts
                    or not str(p).endswith('/' + relative) or path.suffix != '.py'):
                continue
            candidate = manifest.parent / path
            if (candidate.resolve().is_relative_to(manifest.parent.resolve())
                    and not candidate.is_symlink() and candidate.is_file()
                    and runtime.sha256_file(candidate) == expected):
                return candidate
    return None


@contextmanager
def archived_runtime_paths(runtime):
    """Give old executors the same exact-code lookup used by the live runtime."""
    original = runtime.evidence_path
    def resolve(name, expected):
        try:
            return original(name, expected)
        except runtime.ConfigError:
            archived = snapshot_code_evidence(runtime, name, expected)
            if archived is None:
                raise
            return archived
    runtime.evidence_path = resolve
    try:
        yield
    finally:
        runtime.evidence_path = original


def history_memory_capacity():
    """Keep the serial default; allow one measured extra archive resident."""
    value = os.environ.get('DH_HISTORY_MEMORY_LANES', '1')
    if value not in {'1', '2'}:
        raise ValueError('DH_HISTORY_MEMORY_LANES must be 1 or 2')
    return int(value)


def needs_history_memory(directory, kind):
    """Only jobs performing generation need a resident history-recall slot."""
    from src.iteration.storage import read_json
    if kind in {'experiment', 'promotion'}:
        return read_json(Path(directory) / 'spec.json').get('kind') != 'judge_eval'
    if kind == 'training':
        # These studies reconstruct certified saved replies and fit features;
        # they never open a generation recall session. Supplement studies do
        # generate new replies and deliberately remain subject to the lane.
        try:
            from src.judge.scoring.identity_channels import KINDS
        except ModuleNotFoundError:
            return True  # Older archives have no saved-reply training branch.
        proposal = read_json(Path(directory) / 'proposal.json', default={})
        return proposal.get('kind') not in KINDS
    return True


@contextmanager
def history_memory_lane(output, *, required=True):
    """Bound archive residents across processes, including old single-lane jobs.

    锁位于 instances 根（versions.PRIVATE.parent），是兼容旧单车道作业的已知取舍：
    并发槽全局有界，但不按实例隔离；多实例部署需要更强隔离时应改配置而非散锁。
    """
    from src.iteration import control, versions
    from src.iteration.storage import LockBusy, file_lock, write_json
    output = Path(output)
    if not required:
        control.check(output)
        yield
        return
    capacity = history_memory_capacity()
    started = time.time()
    slot = None
    def state(phase):
        write_json(output / 'memory_lane.json', dict(phase=phase, pid=os.getpid(),
            capacity=capacity, slot=slot, requested_at=started, updated_at=time.time()))
    state('waiting')
    try:
        with ExitStack() as stack:
            with history_queue_waiter():
                while slot is None:
                    control.check(output)
                    for index in range(capacity):
                        # Slot zero also counts a live frozen single-lane worker.
                        name = '.history_memory.lock' if index == 0 else '.history_memory.1.lock'
                        try:
                            stack.enter_context(file_lock(versions.PRIVATE.parent / name, blocking=False))
                        except LockBusy:
                            continue
                        slot = index
                        break
                    if slot is None:
                        time.sleep(.1)
            control.check()
            state('active')
            yield
    finally:
        state('idle')


@contextmanager
def history_feature_cache(module):
    """Share immutable terms and memoize pure analysis with fresh mutable results.

    Keys include the complete text and all feature flags. Per-case history
    eligibility and row overrides are deliberately outside this cache.
    """
    if (not hasattr(module, '_situation_tags') or
            getattr(module._situation_tags, '_history_feature_cache_mode', None) == HISTORY_FEATURE_CACHE_MODE):
        yield
        return
    originals = {}
    def wrap(original):
        results = {}
        lock = Lock()
        signature = inspect.signature(original)
        @lru_cache(maxsize=256)
        def cached(*args, **kwargs):
            result = original(*args, **kwargs)
            identity = (type(result), tuple(result.items()) if isinstance(result, dict)
                        else tuple(result))
            with lock:
                if identity in results:
                    return results[identity]
                if len(results) < 4096:
                    results[identity] = result
            return result
        @wraps(original)
        def call(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            return cached(*bound.args, **bound.kwargs).copy()
        call._history_feature_cache_mode = HISTORY_FEATURE_CACHE_MODE
        return call
    original_terms = module._terms
    @wraps(original_terms)
    def terms(*args, **kwargs):
        return [sys.intern(term) for term in original_terms(*args, **kwargs)]
    try:
        originals['_terms'] = original_terms
        module._terms = terms
        for name in ('_situation_tags', '_situation_profile'):
            originals[name] = getattr(module, name)
            setattr(module, name, wrap(originals[name]))
        yield
    finally:
        for name, original in originals.items():
            setattr(module, name, original)


def timeout_value(value):
    value = float(value)
    if not math.isfinite(value) or not 0 < value <= 3600:
        raise ValueError('request timeout must be finite and within (0, 3600] seconds')
    return value


def time_slice_value(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError('time slice must be finite and positive')
    return value


def preflight_case_order(items, count):
    if type(count) is not int or count < 4:
        raise ValueError('preflight cases must be an integer of at least four')
    groups = {}
    for item in items:
        groups.setdefault(item[1]['chat_type'], []).append(item)
    selected = []
    for chat_type, share in (('group', .75), ('private', .25)):
        pool = groups.get(chat_type, [])
        quota = min(len(pool), int(count * share))
        longest = sorted(pool, key=lambda item: len(item[1]['context']), reverse=True)[:min(2, quota)]
        selected.extend(longest)
        selected_ids = {item[0] for item in selected}
        remaining = [item for item in pool if item[0] not in selected_ids]
        needed = quota - len(longest)
        selected.extend(remaining[index * len(remaining) // needed] for index in range(needed))
    selected_ids = {item[0] for item in selected}
    remaining = [item for item in items if item[0] not in selected_ids]
    return selected + remaining


@contextmanager
def case_time_slice(seconds, *, profile=None, unattempted_results=None, preflight_cases=None,
                    retry_failed_results=None, retained_failed_results=None, yield_when=None):
    """Start the work budget after lazy preparation, then drain all results."""
    if preflight_cases is not None and (seconds is None or type(preflight_cases) is not int or preflight_cases < 4):
        raise ValueError('preflight cases require a time slice and an integer of at least four')
    if retry_failed_results is not None and (seconds is None or preflight_cases is not None
                                             or unattempted_results is not None
                                             or retained_failed_results is not None):
        raise ValueError('failed-only retries require an exclusive experiment time slice')
    if retained_failed_results is not None and (seconds is None or preflight_cases is not None
                                                or unattempted_results is not None):
        raise ValueError('retaining failed records requires an exclusive experiment time slice')
    if seconds is None:
        yield
        return
    from src.iteration import control, progress, runner
    seconds = time_slice_value(seconds)
    original = runner.completed_map
    attempted = set(runner._final_records(Path(unattempted_results))[0]) if unattempted_results is not None else None
    failed = None
    if retry_failed_results is not None:
        records, _ = runner._final_records(Path(retry_failed_results))
        failed = {case_id for case_id, record in records.items() if record.get('status') == 'failed'}
    retained = set()
    if retained_failed_results is not None:
        records, _ = runner._final_records(Path(retained_failed_results))
        retained = {case_id for case_id, record in records.items() if record.get('status') == 'failed'}

    def completed(function, items, workers=1):
        selection_drained = False
        if retained:
            items = [item for item in items if str(item[1]['case_id']) not in retained]
        if failed is not None:
            pending = list(items)
            items = [item for item in pending if str(item[1]['case_id']) in failed]
            selection_drained = len(items) < len(pending)
        if attempted is not None:
            items = sorted(items, key=lambda item: str(item[1]['case_id']) in attempted)
        if preflight_cases is not None:
            items = preflight_case_order(list(items), preflight_cases)
        started = time.monotonic()
        deadline = started + seconds
        drained = False
        ready = False
        warmup = 0.0
        saved = failures = 0
        lock = Lock()

        def stage_wrapper(original_stage):
            @wraps(original_stage)
            def stage(instance, phase, **fields):
                nonlocal deadline, ready, warmup
                if phase in {'generating', 'judging'}:
                    with lock:
                        if not ready:
                            warmup = time.monotonic() - started
                            deadline = started + warmup + seconds
                            ready = True
                            print(f'Time slice ready: lazy preparation={warmup:.3f}s; '
                                  f'credited={warmup:.3f}s; '
                                  f'work budget={seconds:g}s', flush=True)
                return original_stage(instance, phase, **fields)
            return stage

        def bounded():
            nonlocal drained
            submitted = 0
            for item in items:
                with lock:
                    drained = bool(submitted and ((time.monotonic() >= deadline and
                        (yield_when is None or yield_when())) or
                        (preflight_cases is not None and submitted >= preflight_cases)))
                if drained:
                    return
                submitted += 1
                yield item

        stages = {kind: kind.stage for kind in (progress.RunProgress, progress.ParallelCaseProgress)}
        try:
            for kind, original_stage in stages.items():
                kind.stage = stage_wrapper(original_stage)
            for result in original(function, bounded(), workers):
                yield result
                if isinstance(result, dict):
                    saved += result.get('status') == 'ok'
                    failures += result.get('status') == 'failed'
        finally:
            for kind, original_stage in stages.items():
                kind.stage = original_stage
            drained = drained or selection_drained
            elapsed = time.monotonic() - started
            if profile is not None:
                profile.record_slice(elapsed_seconds=elapsed, lazy_preparation_seconds=warmup,
                    budget_seconds=seconds, success=saved, failed=failures, workers=workers,
                    drain_requested=drained, preflight_cases=preflight_cases)
            print(f'Time slice ended: elapsed={elapsed:.3f}s; lazy preparation={warmup:.3f}s; '
                  f'persisted success={saved}; failed={failures}', flush=True)
        if drained:
            raise control.StopRequested('time_slice_complete')

    runner.completed_map = completed
    try:
        yield
    finally:
        runner.completed_map = original


def connection_env_file():
    """Keep credentials in the live project, outside the frozen executor."""
    return str(Path(os.environ.get('DH_ENV_FILE',
        Path(__file__).resolve().parents[2] / '.env')).resolve())


@contextmanager
def timeout_floor(client_type, seconds):
    """Change only the local wait limit; preserve request and cache identities."""
    seconds = timeout_value(seconds)
    original = client_type.__init__

    def initialize(self, settings, model_cfg):
        config = {**model_cfg, 'timeout_seconds': max(
            float(model_cfg.get('timeout_seconds', 60)), seconds)}
        original(self, settings, config)

    client_type.__init__ = initialize
    try:
        yield
    finally:
        client_type.__init__ = original


def worker_timeout_floor(client_type, seconds):
    return nullcontext() if seconds == 0 else timeout_floor(client_type, seconds)


@contextmanager
def feature_response_cache_validation(module_name='src.generator.fewshot.supplemental'):
    """Reject cached responses using the frozen extractor's own evidence rules."""
    from src.infrastructure import cache
    supplemental = importlib.import_module(module_name)
    from src.generator.history import HistoryError
    from src.llm import LLMError
    original = supplemental.extract_one
    original_failed = getattr(supplemental, 'failed', None)
    failures = local()

    @wraps(original)
    def extract(directory, key, request, client):
        if request['kind'] != supplemental.concern.KIND:
            schema = supplemental.extraction.schema
            if request['kind'] in schema.DEFINITIONS:
                def validate(raw):
                    value = json.loads(raw)
                    try:
                        return schema.validate(request['kind'], value)
                    except schema.ConfigError as exc:
                        raise ValueError(str(exc)) from exc

                with cache.validation(validate):
                    return original(directory, key, request, client)
            return original(directory, key, request, client)
        previous = getattr(failures, 'rejected', None)
        rejected = failures.rejected = []
        try:
            with cache.validation(lambda raw: supplemental.concern.validate(json.loads(raw), request)):
                return original(directory, key, request, client)
        except HistoryError as exc:
            if rejected and rejected[-1] is exc:
                raise LLMError(str(exc), retryable=True) from exc
            raise
        finally:
            failures.rejected = previous

    supplemental.extract_one = extract
    if original_failed is not None:
        @wraps(original_failed)
        def failed(directory, key, request, raw, exc):
            original_failed(directory, key, request, raw, exc)
            rejected = getattr(failures, 'rejected', None)
            if rejected is not None:
                rejected.append(exc)
        supplemental.failed = failed
    try:
        yield
    finally:
        supplemental.extract_one = original
        if original_failed is not None:
            supplemental.failed = original_failed


@contextmanager
def archived_gbdt_paths(module, runtime):
    """Adapt the old audit's physical-path manifest to verified code archives.

    The frozen verifier still reconstructs the complete model. Only its in-memory
    evidence-key view changes; original records, hashes and executor stay intact.
    """
    original_verify = module.verify
    if getattr(original_verify, '_archived_gbdt_paths', False):
        yield
        return

    def verify(directory, record, original, study, source_spec, arm):
        descriptor = module.read(directory / 'scorer_source.json')
        sweep = module.versions.PRIVATE / 'judge_training' / module._name(descriptor['study'])
        inputs = module.read(sweep / 'spec.json')['inputs']
        inherited = module.read(original / 'learning.json')['evidence_files']
        evidence = dict(record['evidence_files'])
        for name, expected in inputs.items():
            actual = runtime.evidence_path(name, expected)
            if str(actual.resolve()) == str(Path(name).resolve()):
                continue
            module.require(evidence.get(name) == expected,
                           'archived GBDT source is missing from original evidence')
            alias = str(actual.resolve())
            module.require(alias not in evidence or evidence[alias] == expected,
                           'archived GBDT source identity conflicts')
            evidence[alias] = expected
            if name not in inherited:
                del evidence[name]
        return original_verify(directory, {**record, 'evidence_files': evidence},
                               original, study, source_spec, arm)

    verify._archived_gbdt_paths = True
    module.verify = verify
    try:
        yield
    finally:
        module.verify = original_verify


def snapshot_feature_module(snapshot, runtime):
    """Select scoring hooks only from the authenticated snapshot manifest."""
    try:
        files = json.loads((Path(snapshot) / 'manifest.json').read_text())['files']
    except (OSError, ValueError, KeyError) as exc:
        raise runtime.ConfigError(f'cannot classify snapshot scoring: {exc}') from exc
    if not isinstance(files, dict):
        raise runtime.ConfigError('cannot classify snapshot scoring: manifest has no files map')
    modules = ('src.generator.fewshot_ranker.supplemental',
               'src.generator.fewshot.supplemental')
    selected = [module for module in modules if module.replace('.', '/') + '.py' in files]
    if len(selected) > 1:
        raise runtime.ConfigError('cannot classify snapshot scoring: mixed implementations')
    return selected[0] if selected else None


def snapshot_generation(snapshot, runtime):
    """Classify an authenticated snapshot by its manifest file list (design §2.3a).

    The verified manifest decides the generation before any import that could
    reach a retrieval module: legacy archives carry ``src/generator/few_shot.py``;
    modern archives carry the self-contained ``src/generator/fewshot/`` package.
    Anything else is rejected (fail-closed).
    """
    try:
        manifest = json.loads((Path(snapshot) / 'manifest.json').read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise runtime.ConfigError(f'cannot classify snapshot generation: {exc}') from exc
    files = manifest.get('files')
    if not isinstance(files, dict):
        raise runtime.ConfigError('cannot classify snapshot generation: manifest has no files map')
    legacy = any(name in files for name in ('src/generator/few_shot.py',
                                            'src/digital_human/generator/few_shot.py'))
    modern = any(name == 'src/generator/fewshot' or name.startswith('src/generator/fewshot/')
                 for name in files)
    if legacy and modern:
        raise runtime.ConfigError('cannot classify snapshot generation: manifest contains both '
                                  'src/generator/few_shot.py and src/generator/fewshot/')
    if not legacy and not modern:
        raise runtime.ConfigError('cannot classify snapshot generation: manifest contains neither '
                                  'src/generator/few_shot.py nor src/generator/fewshot/')
    return 'few_shot' if legacy else 'fewshot'


@contextmanager
def prepared_render_transport(fewshot):
    """Let archived sessions consume the same prepared rendering implementation."""
    rendering = load_external_module('_digital_human_prepared_render',
        Path(__file__).resolve().parents[1] / 'generator' / 'fewshot' / 'rendering.py')
    owner = fewshot.PreparedPool
    original_freeze = owner._freeze
    original_render = fewshot.RecallSession.render_selected

    @wraps(original_freeze)
    def freeze(pool):
        original_freeze(pool)
        if pool.history_sources is not None and not hasattr(pool, '_render_examples'):
            object.__setattr__(pool, '_render_examples', rendering.PreparedExamples(pool.rows))

    owner._freeze = freeze
    fewshot.RecallSession.render_selected = rendering.render_selected
    try:
        yield rendering
    finally:
        owner._freeze = original_freeze
        fewshot.RecallSession.render_selected = original_render


@contextmanager
def prepared_approval_transport(fewshot, *, profile=None):
    """Reuse complete approval only for unchanged, deeply frozen prepared pools."""
    owner = fewshot.PreparedPool
    original = owner.is_approved
    approved = {}
    lock = RLock()

    @wraps(original)
    def is_approved(pool):
        if not getattr(pool, '_frozen', False):
            return original(pool)
        pool.check()
        report = pool.report or {}
        identity = (report.get('review_status'), report.get('examples_sha256'), pool.examples_sha256)
        with lock:
            entry = approved.get(id(pool))
            if entry is not None and entry[0] is pool and entry[1] == identity:
                if profile is not None:
                    profile.record('history_pool_approval_reused', 0.0)
                return entry[2]
        result = original(pool)
        pool.check()
        with lock:
            approved[id(pool)] = (pool, identity, result)
        return result

    try:
        owner.is_approved = is_approved
        yield
    finally:
        owner.is_approved = original


@contextmanager
def indexed_eligibility_transport(fewshot, *, profile=None):
    """Prepare resident headers once; eligibility then needs no SQL or reader lock."""
    eligibility = load_external_module('_digital_human_history_eligibility',
        Path(__file__).resolve().parents[1] / 'generator' / 'history_eligibility.py')
    engine = fewshot.SqliteIndexedRecallEngine
    owner = fewshot.PreparedPool
    original_excluded = engine.excluded_ids
    original_freeze = owner._freeze
    prepared = {}

    def prepare(pool):
        entry = prepared.get(id(pool))
        if entry is None:
            timing = profile.span('retrieval_eligibility_prepare') if profile is not None else nullcontext()
            with timing:
                entry = (pool, eligibility.PreparedEligibility.from_rows(pool.rows))
            prepared[id(pool)] = entry
        return entry[1]

    @wraps(original_freeze)
    def freeze(pool):
        original_freeze(pool)
        if pool.history_policy:
            prepare(pool)

    @wraps(original_excluded)
    def excluded_ids(reader_engine, pool, request):
        reader = reader_engine._reader
        # No disk resource is used below, so close need not wait for this filter.
        if reader.closing or reader.closed:
            raise ValueError('disk history reader is closed')
        metadata = prepare(pool)  # Also supports pools created before this scope.
        timing = profile.span('retrieval_excluded_memory_filter') if profile is not None else nullcontext()
        with timing:
            return metadata.excluded_ids(request.history_case, request.exclude_ids)

    try:
        owner._freeze = freeze
        engine.excluded_ids = excluded_ids
        yield
    finally:
        owner._freeze = original_freeze
        engine.excluded_ids = original_excluded
        prepared.clear()


@contextmanager
def fewshot_profile_instrument(profile, fewshot):
    """Hang transport timing spans on the new fewshot package entry points.

    Legacy snapshots keep using transport_profile.instrument, which patches the
    old PersonaFewShotRetriever; modern archives do not contain that class.
    """
    from src.infrastructure import tracing
    from src.generator import generator, history_sources
    from src.generator.fewshot import extraction, learned_selection, supplemental
    from src.iteration import control, runtime
    from src.iteration.materials import seals
    originals = []

    def replace(owner, name, wrapper):
        original = getattr(owner, name)
        originals.append((owner, name, original))
        setattr(owner, name, wrapper(original))

    def measured(name):
        def wrap(original):
            @wraps(original)
            def call(*args, **kwargs):
                with profile.span(name):
                    return original(*args, **kwargs)
            return call
        return wrap

    def approval(original):
        @wraps(original)
        def call(session, *args, **kwargs):
            result = original(session, *args, **kwargs)
            engine = getattr(session, '_engine', None)
            if engine is not None:
                profile.record('recall_engine_' + type(engine).__name__, 0.0)
            return result
        return call

    def model_step(original):
        @wraps(original)
        @contextmanager
        def call(kind, request):
            span = profile.span('model_' + kind) if kind in {'llm', 'codex'} else nullcontext()
            with span, original(kind, request) as value:
                yield value
        return call

    try:
        for owner, method, metric in (
            (generator.ReplyGenerator, '_check_sources', 'generation_source_check'),
            (generator.ReplyGenerator, '_check_request_sources', 'generation_request_source_check'),
            (seals.RunSeal, '__init__', 'material_seal_capture'),
            (seals.RunSeal, 'check', 'material_seal_check'),
            (seals.MaterialSeal, '__init__', 'material_source_capture'),
            (seals.MaterialSeal, 'check', 'material_source_check'),
            (seals.MaterialSeal, '_stamps', 'material_directory_stamps'),
            (runtime, 'evidence_path', 'evidence_path_resolve'),
            (history_sources.HistorySources, 'check', 'history_source_stamp_check'),
            (control, 'check', 'control_check'),
            (learned_selection.LearnedSelector, 'select', 'learned_selection'),
            (learned_selection.LearnedSelector, 'tasks', 'learned_feature_tasks'),
            (extraction, 'extract_one', 'learned_feature_extract'),
            (extraction, 'cached', 'learned_feature_cache_read'),
            (supplemental, 'extract_one', 'learned_supplemental_extract'),
            (supplemental, 'cached', 'learned_supplemental_cache_read'),
        ):
            replace(owner, method, measured(metric))
        replace(fewshot.RecallSession, 'is_approved', measured('history_pool_approval'))
        replace(fewshot.RecallSession, 'is_approved', approval)
        replace(fewshot.RecallSession, 'retrieve', measured('retrieval_compute'))
        if hasattr(fewshot.RecallSession, '_candidate_rows'):
            replace(fewshot.RecallSession, '_candidate_rows', measured('retrieval_candidate_selection'))
        if hasattr(fewshot.RecallSession, '_sparse_candidates'):
            replace(fewshot.RecallSession, '_sparse_candidates', measured('retrieval_sparse_selection'))
        for engine in (fewshot.InMemoryRecallEngine, fewshot.SqliteIndexedRecallEngine):
            replace(engine, 'excluded_ids', measured('retrieval_excluded_ids'))
            replace(engine, 'term_features', measured('retrieval_term_features'))
        replace(fewshot.rank, 'score_and_select', measured('retrieval_rank'))
        replace(fewshot.RecallSession, 'render_selected', measured('retrieval_render'))
        replace(tracing, 'step', model_step)
        yield
    finally:
        for owner, name, original in reversed(originals):
            setattr(owner, name, original)


def launch(directory, *, instance, job, workers, seconds, kind='pack', feature_output=None,
           time_slice_seconds=None, preflight_cases=None, cache_only=False, training_preflight_only=False,
           cooperative_history=False, stop_on_service_failure=False):
    from . import runtime, versions
    if cooperative_history:
        if kind != 'experiment' or cache_only or preflight_cases is not None or time_slice_seconds is not None:
            raise ValueError('cooperative history requires an exclusive experiment resume')
        time_slice_seconds = HISTORY_QUEUE_QUANTUM_SECONDS
    if cache_only and (kind != 'experiment' or time_slice_seconds is not None or preflight_cases is not None):
        raise ValueError('cache-only requires an exclusive experiment resume')
    if training_preflight_only and (kind != 'training' or cache_only or time_slice_seconds is not None
                                   or preflight_cases is not None or feature_output is not None):
        raise ValueError('training preflight requires an exclusive training worker')
    if time_slice_seconds is not None:
        time_slice_seconds = time_slice_value(time_slice_seconds)
        if kind != 'experiment':
            raise ValueError('time slices require an experiment worker')
    if preflight_cases is not None:
        if time_slice_seconds is None or type(preflight_cases) is not int or preflight_cases < 4:
            raise ValueError('preflight cases require an experiment time slice and at least four cases')
    if not (cache_only and seconds == 0):
        seconds = timeout_value(seconds)
    snapshot = runtime.verify(Path(directory) / 'runtime.json')
    if stop_on_service_failure and (kind not in {'experiment', 'pack'}
                                   or snapshot_generation(snapshot, runtime) != 'fewshot'):
        raise ValueError('service pauses require an authenticated modern experiment or pack')
    transport = Path(__file__).resolve()
    if snapshot_generation(snapshot, runtime) == 'fewshot':
        archived_transport = snapshot / 'src' / 'iteration' / 'pack_transport.py'
        if not archived_transport.is_file():
            raise runtime.ConfigError('modern snapshot is missing src/iteration/pack_transport.py')
    command = [sys.executable, '-B', '-u', str(transport),
               '--snapshot', str(snapshot), '--instance', instance, '--job', job,
               '--workers', str(workers), '--kind', kind]
    if seconds:
        command.extend(['--timeout-seconds', str(seconds)])
    if feature_output is not None:
        if kind != 'features':
            raise ValueError('feature output requires features operation')
        command.extend(['--feature-output', str(Path(feature_output).resolve())])
    if time_slice_seconds is not None:
        command.extend(['--time-slice-seconds', str(time_slice_seconds)])
    if preflight_cases is not None:
        command.extend(['--preflight-cases', str(preflight_cases)])
    if cache_only:
        command.append('--cache-only')
    if training_preflight_only:
        command.append('--training-preflight-only')
    if cooperative_history:
        command.append('--cooperative-history')
    if stop_on_service_failure:
        command.append('--stop-on-service-failure')
    return subprocess.call(command, cwd=snapshot, env={**os.environ,
        'DH_ENV_FILE': connection_env_file(),
        'DH_INSTANCES_ROOT': str(versions.PRIVATE.parent),
        'DH_JOB_DIR': str(directory),
        'DH_SETTINGS_FILE': str(snapshot / 'settings.snapshot.yaml')})


def launch_queued_experiment(directory, **kwargs):
    """Automatically resume voluntary handoffs without spending failure retries."""
    from src.iteration import control
    from src.iteration.storage import read_json
    directory = Path(directory)
    while True:
        control.check(directory)
        state = read_json(directory / 'state.json', default={})
        if state.get('status') == 'finished':
            return 0
        code = launch(directory, kind='experiment', cooperative_history=True, **kwargs)
        state = read_json(directory / 'state.json', default={})
        if code != 75 or state.get('reason') != 'time_slice_complete':
            return code


def complete_saved_features(directory, output, workers, *, generation=None):
    """Extract only a complete frozen recall checkpoint, without history loading.

    generation: 'few_shot' 旧代快照走归档自带 src/generator/history_sources.py；
    'fewshot' 新代快照走 src/data/history/sources.py；None 默认新包（活树 shim 与
    新包同源，保持旧调用方在当前树进程中的行为）。两代路径由 _run_legacy /
    _run_modern 显式注入。
    """
    from src.infrastructure.config import sha256_file
    if generation in (None, 'fewshot'):
        from src.data.history.sources import digest
        from src.data.history.sources import require
    elif generation == 'few_shot':
        from src.generator.history_sources import digest, require
    else:
        raise ValueError(f'unknown snapshot generation: {generation}')
    from src.iteration import control, experiment, learned_gen, learning_guard, runtime, versions
    from src.iteration.parallel import worker_limit
    from src.infrastructure.storage import file_lock
    from src.infrastructure.storage import read_json
    from src.infrastructure.storage import write_json

    directory, output = Path(directory).resolve(), Path(output).resolve()
    require(output.is_dir() and output != directory, 'Existing feature output is required')
    with file_lock(output / '.run.lock', blocking=False), \
            file_lock(directory / '.run.lock', blocking=False), control.job(output):
        control.check(directory)
        spec = experiment.spec_of(directory)
        state = read_json(output / 'state.json')
        manifest = read_json(output / 'manifest.json')
        candidate = spec['candidate_ref']
        require(spec['kind'] == 'gen_ab' and state.get('experiment') == directory.name
                and state.get('candidate') == candidate and manifest.get('data') == spec['data_ref']
                and manifest.get('base') == spec['baseline_ref']
                and manifest.get('name') == state.get('branch')
                and manifest.get('policy') == learned_gen.POLICY,
                'Feature output does not match the frozen experiment')
        materials = spec.get('learning_snapshot', {}).get('materials', {})
        require(str(versions.generator_dir(candidate).resolve()) in materials,
                'Frozen candidate materials are missing')
        checkpoint = output / 'features/recall_tasks.json'
        files = [directory / 'spec.json', output / 'manifest.json', checkpoint,
                 *runtime.require_current(directory)]
        data_dir = versions.data_version_dir(spec['data_ref'])
        seal = learning_guard.RunSeal([data_dir, *materials], files)
        for name, expected in materials.items():
            material = Path(name)
            actual = {str(path.relative_to(material)): sha256_file(path)
                      for path in material.rglob('*')
                      if path.is_file() and path.relative_to(material) != Path('meta.json')}
            require(actual == expected, 'Frozen feature materials changed')
        switches = versions.load_generator(candidate)['config'].get('retriever', {})
        selector = learned_gen.LearnedSelector(versions.generator_dir(candidate) / 'ranker',
            versions.PRIVATE / '.cache/fewshot_ranker_features')
        cases = learned_gen.datasets.rows_for(spec)
        binding, _, _ = learned_gen.recall_binding(spec, cases, switches, selector, data_dir)
        saved = read_json(checkpoint)
        require(saved.get('binding') == binding, 'Frozen recall checkpoint binding differs')
        require(saved.get('payload_sha256') == digest({key: value for key, value in saved.items()
                                                     if key != 'payload_sha256'}),
                'Recall checkpoint content changed')
        tasks = saved.get('tasks')
        require(type(saved.get('completed')) is int and saved['completed'] == len(cases)
                and isinstance(tasks, dict) and all(key == digest(request)
                    and request.get('client') == selector.client.cache_identity()
                    for key, request in tasks.items()), 'Complete frozen recall checkpoint required')
        limit = control.policy().get('max_active_requests', 16)
        require(type(workers) is int and 1 <= workers <= limit, 'Invalid feature worker count')
        original_check = control.check

        def check(directory=None):
            original_check(directory)
            original_check(output)
            original_check(experiment_directory)

        class CheckedClient:
            def cache_identity(self):
                return selector.client.cache_identity()

            def run(self, *args, **kwargs):
                seal.check()
                result = selector.client.run(*args, **kwargs)
                seal.check()
                return result

        experiment_directory = directory
        control.check = check
        try:
            seal.check()
            state.pop('error', None)
            state.update(status='precomputing', pid=os.getpid(), updated_at=time.time())
            write_json(output / 'state.json', state)
            with worker_limit(limit):
                learned_gen.extraction.run(tasks, selector.cache, output / 'features',
                                          CheckedClient(), workers=workers)
            seal.check()
            state.update(status='features_ready', updated_at=time.time())
            write_json(output / 'state.json', state)
        except Exception as exc:
            state.update(status='needs_attention', error=f'{type(exc).__name__}: {exc}',
                         updated_at=time.time())
            write_json(output / 'state.json', state)
            raise
        finally:
            control.check = original_check


def promote_saved(directory):
    """Run the frozen promotion gates, without preparing or evaluating a job."""
    from src.infrastructure.config import ConfigError
    from src.iteration import experiment, promote, versions
    kind = experiment.spec_of(directory)['kind']
    functions = {'gen_ab': promote.promote_gen, 'judge_eval': promote.promote_judge}
    if kind not in functions:
        raise ConfigError('unsupported experiment kind for frozen promotion')
    previous = versions.load_pointers()['production_gen']
    pointers = functions[kind](Path(directory).name)
    print('指针:', pointers, flush=True)
    if kind == 'gen_ab' and pointers['production_gen'] != previous:
        print('生产生成器已更新；Judge 保持原版本', flush=True)
    return pointers


def load_external_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    exec(compile(Path(path).read_bytes(), str(path), 'exec'), module.__dict__)
    return module


def authenticate_snapshot(snapshot):
    module = load_external_module('_digital_human_runtime_auth',
                                  Path(__file__).with_name('runtime_auth.py'))
    return module.authenticate(snapshot)


def snapshot_source_imports():
    module = load_external_module('_digital_human_runtime_source_imports',
                                  Path(__file__).with_name('runtime_auth.py'))
    return module.source_only_imports()


@contextmanager
def authenticated_snapshot_imports(snapshot):
    authenticate_snapshot(snapshot)
    previous_path = sys.path.copy()
    with snapshot_source_imports():
        sys.path.insert(0, str(snapshot))
        try:
            yield
        finally:
            sys.path[:] = previous_path


@contextmanager
def promotion_materials(snapshot, *, generation=None):
    """Reuse existing material receipts inside the authenticated adoption executor."""
    from src.infrastructure.config import ConfigError
    from src.iteration import runtime

    snapshot = Path(snapshot).resolve()
    generation = generation or snapshot_generation(snapshot, runtime)
    if generation == 'fewshot':
        from src.iteration.materials import validation

        if not Path(validation.__file__).resolve().is_relative_to(snapshot):
            raise ConfigError('Promotion material reuse requires authenticated archive validation')
        adapter = load_external_module('_digital_human_promotion_material_asset_reuse',
                                       Path(__file__).with_name('materials') / 'asset_reuse.py')
        with validation.verified_materials(), adapter.verified_assets(validation):
            yield
    elif generation == 'few_shot':
        from src.iteration import learning_guard

        if not Path(learning_guard.__file__).resolve().is_relative_to(snapshot):
            raise ConfigError('Promotion material reuse requires authenticated archive validation')
        with live_material_reuse().verified_materials(learning_guard):
            yield
    else:
        raise ConfigError('Promotion material reuse requires a known snapshot generation')


def install_judge_transport(snapshot, directory, driver, *, stop_on_service_failure=False):
    from src.judge import codex_transport, corrected
    adapter = load_external_module('_digital_human_codex_transport',
        Path(__file__).resolve().parents[1] / 'judge' / 'codex_transport.py')
    adapter.settings()
    authentication = load_external_module('_digital_human_runtime_auth_receipt',
                                         Path(__file__).with_name('runtime_auth.py'))
    adapter.install(corrected, expected_root=snapshot,
        stop_on_service_failure=stop_on_service_failure,
        receipt_directory=directory / 'codex_transport_overrides',
        diagnostic_directory=directory / 'codex_transport_failures', provenance={
            'bootstrap_sha256': authentication.file_digest(__file__),
            'archive_driver_sha256': authentication.file_digest(driver.__file__),
            'snapshot_bytecode_policy': 'empty_external_cache_prefix_v1',
            'runtime_ref': snapshot.name})
    @wraps(adapter.install)
    def install(module=None, **kwargs):
        kwargs.setdefault('diagnostic_directory', directory / 'codex_transport_failures')
        kwargs.setdefault('stop_on_service_failure', stop_on_service_failure)
        return adapter.install(corrected if module is None else module, **kwargs)

    codex_transport.install = install
    scheduling = load_external_module('_digital_human_judge_parallel_transport',
        Path(__file__).resolve().parents[1] / 'judge' / 'parallel_transport.py')
    scheduling.install_builder(importlib.import_module('src.judge.judge'))
    return adapter


@contextmanager
def service_pause_transport(adapter, directory, *, kind='experiment'):
    """Stop admission on a service block, then persist every admitted case."""
    from src.iteration import branch_packs, control, runner
    from src.judge import corrected
    from src.llm import LLMError
    owner = branch_packs if kind == 'pack' else runner
    original = owner.completed_map
    service_errors = []
    failed = object()

    def reason():
        if kind == 'pack':
            # Generation has its own provider; Judge quota must not block it.
            return 'service_unavailable' if service_errors else None
        try:
            adapter.check_available(corrected)
        except adapter.CodexServiceBlocked as error:
            return adapter.service_failure_reason(error)
        return None

    def completed(function, items, workers=1):
        def evaluate(item):
            try:
                return function(item)
            except LLMError as error:
                if kind != 'pack' or not error.retryable:
                    raise
                service_errors.append(error)
                return failed

        def admitted():
            for item in items:
                if reason():
                    return
                yield item
        for result in original(evaluate, admitted(), workers):
            if result is not failed:
                yield result
        stopped = reason()
        if stopped:
            control.check(directory)
            raise control.StopRequested(stopped)

    owner.completed_map = completed
    try:
        yield
    finally:
        owner.completed_map = original


@contextmanager
def training_connection_transport(kind, adapter):
    if kind != 'training':
        yield
        return
    from src.iteration import training_operations as operations
    from src.llm import LLMError
    generator = operations.ReplyGenerator
    original = generator.generate

    @wraps(original)
    def generate(*args, **kwargs):
        try:
            return original(*args, **kwargs)
        except operations.ConfigError as error:
            if adapter.retryable_connection_failure(error.__cause__):
                raise LLMError(str(error.__cause__), retryable=True) from error
            raise

    generator.generate = generate
    try:
        yield
    finally:
        generator.generate = original


def install_modern_judge_input_transport(snapshot, directory, driver):
    from src.infrastructure.config import ConfigError
    from src.infrastructure.storage import write_once_json
    from src.judge.corrected import CorrectedJudge
    from src.iteration.materials import validation

    shares = importlib.import_module('src.iteration.shares')
    if any(not Path(module_path).resolve().is_relative_to(snapshot.resolve())
           for module_path in (validation.__file__, shares.__file__,
                               sys.modules[CorrectedJudge.__module__].__file__)):
        raise ConfigError('Judge input transport requires authenticated archive modules')
    if (snapshot / 'src/judge/ownership.py').is_file():
        importlib.import_module('src.judge.ownership')
    input_seals = load_external_module('_digital_human_judge_runtime_input_seals',
                                      Path(__file__).with_name('materials') / 'seals.py')
    asset_reuse = load_external_module('_digital_human_judge_material_asset_reuse',
                                      Path(__file__).with_name('materials') / 'asset_reuse.py')
    authentication = load_external_module('_digital_human_judge_input_auth',
                                         Path(__file__).with_name('runtime_auth.py'))
    write_once_json(directory / 'runtime_input_transport_overrides' / (uuid.uuid4().hex + '.json'),
        dict(schema=1, kind='modern_judge_runtime_inputs', runtime_ref=snapshot.name,
             bootstrap_sha256=authentication.file_digest(__file__),
             archive_driver_sha256=authentication.file_digest(driver.__file__),
             archive_validation_sha256=authentication.file_digest(validation.__file__),
             runtime_input_seals_sha256=authentication.file_digest(input_seals.__file__),
             asset_reuse_sha256=authentication.file_digest(asset_reuse.__file__),
             material_reuse_policy='independent_asset_receipts_v1',
             evidence_watch_policy='full_provenance_at_entry_direct_inputs_at_effect_boundaries_v4',
             created_at=time.time(), pid=os.getpid()))
    original_instrument = driver.fewshot_profile_instrument

    @contextmanager
    def instrument(profile, package):
        from src.infrastructure import tracing
        from src.generator import history_sources
        from src.iteration import runtime
        from src.iteration.materials import seals

        sources = sys.modules[history_sources.HistorySources.__module__]
        original_check = input_seals.InputSeal.check

        @wraps(original_check)
        def checked(seal):
            with profile.span('runtime_input_check'):
                return original_check(seal)

        input_seals.InputSeal.check = checked
        try:
            with asset_reuse.verified_assets(validation), \
                    runtime_inputs_transport(validation, input_seals.runtime_inputs, CorrectedJudge), \
                    evidence_watch_transport(runtime, sources, seals, profile=profile,
                                             judge_owner=CorrectedJudge, tracing=tracing), \
                    original_instrument(profile, package):
                yield
        finally:
            input_seals.InputSeal.check = original_check

    driver.fewshot_profile_instrument = instrument


def learned_source_check_override(module):
    from src.infrastructure.config import ConfigError

    archived_path = Path(module.__file__)
    archived_source = archived_path.read_bytes()
    archived_digest = hashlib.sha256(archived_source).hexdigest()
    evidence = dict(archived_learned_selection_sha256=archived_digest,
                    learned_selection_sha256=None)
    if archived_digest != LEARNED_SOURCE_SCAN_RUNTIME:
        return None, evidence
    # Derive the already reviewed optimization from the authenticated archive.
    # Live selection can evolve independently without changing frozen behavior.
    replacement_source = archived_source.replace(
        b'        from src.generator.fewshot.boosting import score_document\n',
        b'        from src.generator.fewshot.boosting import score_document\n'
        b'        from src.iteration import control\n')
    replacement_source = replacement_source.replace(
        b'            check()\n', b'            control.check()\n')
    replacement_source = replacement_source.replace(
        b'        scores =', b'        check()\n        scores =')
    replacement_digest = hashlib.sha256(replacement_source).hexdigest()
    if replacement_digest != LEARNED_SOURCE_SCAN_REPLACEMENT:
        raise ConfigError('learned source-check transport requires reviewed selection bytes')
    namespace = dict(__name__='_digital_human_learned_source_checks', __file__=str(archived_path))
    exec(compile(replacement_source, str(archived_path), 'exec'), namespace)
    source = namespace['LearnedSelector'].select
    original = module.LearnedSelector.select
    replacement = FunctionType(source.__code__, original.__globals__, source.__name__,
                               source.__defaults__, source.__closure__)
    replacement.__kwdefaults__ = source.__kwdefaults__
    evidence['learned_selection_sha256'] = replacement_digest
    return replacement, evidence


@contextmanager
def learned_source_check_transport(module, replacement):
    if replacement is None:
        yield
        return
    original = module.LearnedSelector.select
    module.LearnedSelector.select = replacement
    try:
        yield
    finally:
        module.LearnedSelector.select = original


@contextmanager
def runtime_inputs_transport(validation, runtime_inputs, *owners):
    """Apply the direct-input policy after archived entry checks and initialization."""
    originals = [(validation, name, getattr(validation, name))
                 for name in ('execution_seal', 'verify_generation')]
    originals.extend((owner, '__init__', owner.__init__) for owner in owners)

    def entry(original):
        @wraps(original)
        def call(*args, **kwargs):
            return runtime_inputs(original(*args, **kwargs))
        return call

    def initialize(original):
        @wraps(original)
        def call(self, *args, **kwargs):
            original(self, *args, **kwargs)
            seal = getattr(self, '_material_seal', None)
            if seal is not None:
                self._material_seal = runtime_inputs(seal)
        return call

    try:
        for owner, name, original in originals:
            setattr(owner, name, initialize(original) if name == '__init__' else entry(original))
        yield
    finally:
        for owner, name, original in originals:
            setattr(owner, name, original)


@contextmanager
def training_input_transport(snapshot, runtime, validation, isolation, directory):
    """Repair bookkeeping classification without changing an archived study's identity."""
    directory = Path(directory)
    if directory.parent.resolve() != (runtime.versions.PRIVATE / 'judge_training').resolve():
        yield
        return
    spec_path = directory / 'spec.json'
    if not spec_path.is_file():
        yield
        return
    spec = json.loads(spec_path.read_text())
    if spec.get('kind') not in ('history_lr_training', 'history_gbdt_training'):
        yield
        return
    if spec.get('id') != directory.name:
        raise runtime.ConfigError('training input transport requires the owning study specification')
    snapshot = Path(snapshot).resolve()
    manifest = json.loads((snapshot / 'manifest.json').read_text())['files']
    source_root = Path(__file__).parent
    targets = [(runtime, source_root / 'runtime.py',
                ('training_material_paths', 'material_inputs', 'verify_inputs')),
               (validation, source_root / 'materials/validation.py', ('verify_generation', 'judge_dependencies')),
               (isolation, source_root.parent / 'data/judge_isolation.py', ('generation_permits',))]
    for owner, path, names in targets:
        relative = str(path.relative_to(source_root.parent.parent))
        archived = snapshot / relative
        if (Path(owner.__file__).resolve() != archived or relative not in manifest
                or runtime.sha256_file(archived) != manifest[relative]):
            raise runtime.ConfigError('training input transport requires authenticated archive modules')
    missing = object()
    originals, sources = [], {}
    try:
        replacements = []
        for owner, path, names in targets:
            source = path.read_bytes()
            sources[str(path)] = hashlib.sha256(source).hexdigest()
            definitions = {node.name: node for node in ast.parse(source).body
                           if isinstance(node, ast.FunctionDef) and node.name in names}
            if set(definitions) != set(names):
                raise runtime.ConfigError('training input transport source entrypoints changed')
            namespace = dict(owner.__dict__)
            exec(compile(ast.Module(body=[definitions[name] for name in names], type_ignores=[]),
                         str(path), 'exec'), namespace)
            replacements.append((owner, names, namespace))
        inputs = spec['inputs']
        projected = replacements[0][2]['material_inputs'](inputs)
        if projected == inputs:
            yield
            return
        if any(Path(name).parent != directory for name in inputs if name not in projected):
            raise runtime.ConfigError('training input transport cannot exclude another study inputs')
        for owner, names, namespace in replacements:
            for name in names:
                originals.append((owner, name, getattr(owner, name, missing)))
                replacement = namespace[name]
                setattr(owner, name, FunctionType(replacement.__code__, owner.__dict__, name,
                                                 replacement.__defaults__, replacement.__closure__))
        from src.infrastructure.storage import write_once_json
        write_once_json(directory / 'recall_transport_overrides' / (uuid.uuid4().hex + '.json'),
            dict(schema=1, kind='training_material_input_projection',
                 policy='own_training_bookkeeping_only_v1',
                 spec_sha256=hashlib.sha256(spec_path.read_bytes()).hexdigest(),
                 excluded_inputs={name: value for name, value in inputs.items() if name not in projected},
                 implementation=sources))
        yield
    finally:
        for owner, name, original in reversed(originals):
            if original is missing:
                delattr(owner, name)
            else:
                setattr(owner, name, original)


@contextmanager
def evidence_watch_transport(runtime, sources, seals, *, profile=None, request_owner=None,
                             judge_owner=None, tracing=None):
    """Reuse thread-local scans between effect boundaries, never across requests or returns."""
    original_hash = runtime.sha256_file
    original_stamp = sources.stamp
    original_checks = [(owner, 'check', owner.check) for owner in (seals.RunSeal, seals.MaterialSeal)]
    if request_owner is not None:
        original_checks.extend((request_owner, name, getattr(request_owner, name))
                               for name in ('_check_sources', '_check_request_sources'))
    if judge_owner is not None:
        original_checks.append((judge_owner, '_check_sources', judge_owner._check_sources))
    original_operations = []
    if request_owner is not None and tracing is not None:
        original_operations.extend((request_owner, name, getattr(request_owner, name))
                                   for name in ('generate', 'build_prompt')
                                   if hasattr(request_owner, name))
    if judge_owner is not None and tracing is not None:
        original_operations.append((judge_owner, 'is_ai', judge_owner.is_ai))
    original_step = tracing.step if tracing is not None else None
    digests = {}
    digest_locks = {}
    digest_locks_guard = Lock()
    scan = local()

    def timing(name):
        return profile.span(name) if profile is not None else nullcontext()

    @wraps(original_hash)
    def verified_hash(path):
        path = Path(path)
        with digest_locks_guard:
            digest_lock = digest_locks.setdefault(path, Lock())
        with timing('evidence_digest_lock_wait'):
            digest_lock.acquire()
        try:
            before = original_stamp(path)
            saved = digests.get(path)
            if saved is not None and saved[0] == before:
                if profile is not None:
                    profile.record('evidence_digest_reused', 0.0)
                return saved[1]
            with timing('evidence_digest_full'):
                value = original_hash(path)
            if original_stamp(path) != before:
                raise runtime.ConfigError('历史来源在摘要读取期间变化；禁止复用来源核验')
            digests[path] = before, value
            return value
        finally:
            digest_lock.release()

    @wraps(original_stamp)
    def boundary_stamp(path):
        stamps = getattr(scan, 'stamps', None)
        if stamps is None:
            return original_stamp(path)
        if path in stamps:
            scan.reused += 1
            return stamps[path]
        value = original_stamp(path)
        stamps[path] = value
        return value

    def fresh_scan(original):
        @wraps(original)
        def check(*args, **kwargs):
            if getattr(scan, 'stamps', None) is not None:
                return original(*args, **kwargs)
            reused = getattr(scan, 'operation_stamps', None)
            if reused is not None:
                scan.stamps = reused
                scan.reused = 0
                try:
                    if profile is not None:
                        profile.record('source_watch_local_boundary_reused', 0.0)
                    return original(*args, **kwargs)
                finally:
                    scan.stamps = None
            scan.stamps = {}
            scan.reused = 0
            try:
                with timing('source_watch_scan'):
                    result = original(*args, **kwargs)
                if getattr(scan, 'operation_guard', None) is not None:
                    scan.operation_stamps = scan.stamps
                return result
            finally:
                try:
                    if profile is not None:
                        profile.record('source_watch_unique_paths', 0.0, count=len(scan.stamps))
                        profile.record('source_watch_duplicate_paths', 0.0, count=scan.reused)
                finally:
                    scan.stamps = None
        return check

    def effect_boundary():
        guard = getattr(scan, 'operation_guard', None)
        if guard is not None:
            scan.operation_stamps = None
            guard()

    def operation(original, owner):
        @wraps(original)
        def call(component, *args, **kwargs):
            if getattr(scan, 'operation_component', None) is component:
                return original(component, *args, **kwargs)
            previous_guard = getattr(scan, 'operation_guard', None)
            previous_component = getattr(scan, 'operation_component', None)
            if owner is request_owner:
                scan.operation_guard = lambda: component._check_request_sources(kwargs.get('constraints'))
            else:
                scan.operation_guard = component._check_sources
            scan.operation_component = component
            scan.operation_stamps = None
            try:
                effect_boundary()
                result = original(component, *args, **kwargs)
                effect_boundary()
                return result
            finally:
                scan.operation_guard = previous_guard
                scan.operation_component = previous_component
                scan.operation_stamps = None
        return call

    @contextmanager
    def model_step(kind, request):
        guarded = kind in {'llm', 'codex'}
        if guarded:
            effect_boundary()
        try:
            with original_step(kind, request) as value:
                yield value
        finally:
            if guarded:
                effect_boundary()

    runtime.sha256_file = verified_hash
    sources.stamp = boundary_stamp
    try:
        for owner, name, original in original_checks:
            setattr(owner, name, fresh_scan(original))
        for owner, name, original in original_operations:
            setattr(owner, name, operation(original, owner))
        if tracing is not None:
            tracing.step = model_step
        yield
    finally:
        runtime.sha256_file = original_hash
        sources.stamp = original_stamp
        for owner, name, original in original_checks:
            setattr(owner, name, original)
        for owner, name, original in original_operations:
            setattr(owner, name, original)
        if tracing is not None:
            tracing.step = original_step


def initialize_generation_workers():
    """Finish archived compatibility imports before generation threads start."""
    from src.infrastructure.config import ConfigError

    dependencies = (
        ('src.iteration.shares', 'require_runtime'),
        ('src.generator.source_projection', 'validate_policy'),
        ('src.generator.background', 'Background'),
        ('src.generator.learned_selection', 'LearnedSelector'),
        ('src.generator.selection', 'POLICY'),
        ('src.generator.reranker', 'FewShotReranker'),
    )
    # Gen comparisons also construct a Judge on each worker. The ownership
    # compatibility module replaces its sys.modules entry during import, so
    # concurrent from-imports can observe the unfinished alias. Older archives
    # without this Judge continue to use their original dependencies.
    if importlib.util.find_spec('src.judge.ownership') is not None:
        dependencies += (('src.judge.ownership', 'OwnershipJudge'),)
    for module_name, attribute in dependencies:
        module = importlib.import_module(module_name)
        if not hasattr(module, attribute):
            raise ConfigError(f'archived generation dependency is incomplete: {module_name}.{attribute}')


@contextmanager
def training_history_transport(operations, shared_history):
    """Share the archived, approved pool across a training generation batch."""

    original = operations.generate

    @wraps(original)
    def generate(directory, spec, *args, **kwargs):
        initialize_generation_workers()
        with shared_history.shared_history_index(spec['inputs']):
            return original(directory, spec, *args, **kwargs)

    try:
        operations.generate = generate
        yield
    finally:
        operations.generate = original


@contextmanager
def indexed_source_transport(fewshot, *, observations=None, source_chats=None):
    """Build or reuse the established, bounded raw-message offset index.

    This adapter uses the same source module/binding as disk_storage. The
    archive's database still verifies the checksum and SQLite integrity, and
    HistorySources.validate still checks every example against raw messages.
    On a clean miss the original streaming builder validates raw messages and
    publishes their offsets once, avoiding a second full in-memory copy.
    """
    from src.generator import disk_history, history_sources
    original_init = history_sources.HistorySources.__init__
    original_validate = history_sources.HistorySources.validate
    original_database = disk_history.database
    readers = []
    modes = {}

    def existing_database(source, binding, build):
        if binding.get('kind') != 'messages':
            return original_database(source, binding, build)
        target, manifest = fewshot.recall_engines.index_target(Path(source), binding)
        published = any(path.exists() or path.is_symlink() for path in (target, manifest))
        built = False

        def build_missing(connection):
            nonlocal built
            if published:
                raise ValueError('source index disappeared between probe and open')
            build(connection)
            built = True

        connection = original_database(source, binding, build_missing)
        modes[Path(source)] = ('authenticated_source_offsets_built' if built
                               else 'authenticated_source_offsets')
        return connection

    def initialize(subject, directory):
        disk_history.load_sources(subject, directory, history_sources)
        readers.append(subject._disk_reader)
        if source_chats is not None:
            subject._online_source_chats = source_chats(subject, original_database)
        mode = modes.pop(subject.files[0])
        if observations is not None:
            observations.append(dict(mode=mode, hashes=dict(subject.hashes)))

    def validate(subject, *args, **kwargs):
        reader = getattr(subject, '_disk_reader', None)
        if reader is None:
            return original_validate(subject, *args, **kwargs)
        # Keep the reader open for the complete original validation. Nested
        # message accesses may reuse this read scope; no source check is skipped.
        with reader.reading():
            return original_validate(subject, *args, **kwargs)

    history_sources._load.cache_clear()
    history_sources.HistorySources.__init__ = initialize
    history_sources.HistorySources.validate = validate
    disk_history.database = existing_database
    try:
        yield
    finally:
        history_sources.HistorySources.__init__ = original_init
        history_sources.HistorySources.validate = original_validate
        disk_history.database = original_database
        history_sources._load.cache_clear()
        for reader in readers:
            reader.close()


@contextmanager
def online_history_transport():
    from src.data.online import source_chat_mapping
    from src.generator import disk_history, disk_source_reads, fewshot

    with disk_source_reads.source_reads(disk_history, retrievers=fewshot), \
            indexed_source_transport(fewshot, source_chats=source_chat_mapping):
        yield


def install_modern_recall_transport(snapshot, directory, driver):
    from src.infrastructure.config import ConfigError
    from src.generator import disk_history, fewshot
    from src.generator.fewshot import shared_history
    from src.generator.fewshot import learned_selection
    from src.infrastructure.storage import write_once_json
    if any(not Path(module.__file__).resolve().is_relative_to(snapshot.resolve())
           for module in (disk_history, fewshot, shared_history, learned_selection)):
        raise ConfigError('modern recall transport requires authenticated archive modules')
    reuse = live_retrieval_cache()
    source_reader = live_disk_source_reads()
    index_builder = load_external_module('_digital_human_index_build_transport',
                                        Path(__file__).with_name('index_build_transport.py'))
    term_reader = load_external_module('_digital_human_candidate_term_transport',
                                      Path(__file__).with_name('candidate_term_transport.py'))
    input_seals = load_external_module('_digital_human_runtime_input_seals',
                                      Path(__file__).with_name('materials') / 'seals.py')
    training_selection = load_external_module('_digital_human_training_selection_transport',
                                              Path(__file__).with_name('training_selection_transport.py'))
    wiki_preparation = load_external_module('_digital_human_wiki_preparation_transport',
                                            Path(__file__).with_name('wiki_preparation_transport.py'))
    training_preparation = load_external_module('_digital_human_training_preparation_transport',
                                                Path(__file__).with_name('training_preparation_transport.py'))
    authentication = load_external_module('_digital_human_recall_auth',
                                         Path(__file__).with_name('runtime_auth.py'))
    selection_override, selection_evidence = learned_source_check_override(learned_selection)
    receipt = dict(schema=1, kind='modern_exact_recall_transport', runtime_ref=snapshot.name,
        bootstrap_sha256=authentication.file_digest(__file__),
        archive_driver_sha256=authentication.file_digest(driver.__file__),
        recall_reuse_sha256=authentication.file_digest(reuse.__file__),
        recall_reuse_mode=reuse.MODE, capacity=reuse.CAPACITY, max_bytes=reuse.MAX_BYTES,
        history_source_reads=source_reader.MODE,
        history_source_reads_sha256=authentication.file_digest(source_reader.__file__),
        history_feature_cache=HISTORY_FEATURE_CACHE_MODE,
        history_source_storage='authenticated_source_offsets_build_or_reuse_v2',
        history_index_build=index_builder.MODE,
        history_index_build_sha256=authentication.file_digest(index_builder.__file__),
        candidate_term_reads=term_reader.MODE,
        candidate_term_reads_sha256=authentication.file_digest(term_reader.__file__),
        eligibility_policy='prepared_history_memory_filter_v1',
        eligibility_sha256=authentication.file_digest(
            Path(__file__).resolve().parents[1] / 'generator' / 'history_eligibility.py'),
        approval_policy='full_once_per_frozen_pool_direct_source_checks_v1',
        prepared_render_sha256=authentication.file_digest(
            Path(__file__).resolve().parents[1] / 'generator' / 'fewshot' / 'rendering.py'),
        training_history_policy='shared_approved_archive_pool_per_generation_batch_v1',
        wiki_preparation=wiki_preparation.MODE,
        wiki_preparation_sha256=authentication.file_digest(wiki_preparation.__file__),
        worker_dependencies='generation_and_judge_dependencies_initialized_before_threads_v3',
        source_guards='pool_and_history_before_and_after_including_hits_v1',
        learned_source_check_policy='cached_batch_and_actual_request_boundaries_v1',
        learned_source_check_override=selection_override is not None,
        evidence_watch_policy='full_provenance_at_entry_direct_inputs_at_effect_boundaries_v4',
        runtime_input_seals_sha256=authentication.file_digest(input_seals.__file__),
        **selection_evidence,
        model_timing='recorded_transport_attempts_v1', created_at=time.time(), pid=os.getpid())
    write_once_json(directory / 'recall_transport_overrides' / (uuid.uuid4().hex + '.json'), receipt)

    @contextmanager
    def instrument(profile, package):
        from src.infrastructure import tracing
        from src.generator import history_sources
        from src.generator.generator import ReplyGenerator
        from src.judge.corrected import CorrectedJudge
        from src.iteration import runtime
        from src.iteration import training_operations
        from src.iteration.materials import seals, validation
        from src.data import judge_isolation
        # Compatibility aliases replace sys.modules entries while importing.
        # Resolve them on the parent thread for experiments as well as training.
        initialize_generation_workers()
        sources = sys.modules[history_sources.HistorySources.__module__]
        checkpoint_transport = load_external_module('_digital_human_training_checkpoint',
                                                   Path(__file__).with_name('training_checkpoint.py'))
        feature_reuse = load_external_module('_digital_human_training_feature_reuse',
                                             Path(__file__).with_name('training_feature_reuse.py'))
        with ExitStack() as stack:
            stack.enter_context(training_selection.install(snapshot, runtime, directory))
            stack.enter_context(checkpoint_transport.install(snapshot, training_operations, directory))
            stack.enter_context(checkpoint_transport.candidate_dependencies(snapshot, directory))
            stack.enter_context(checkpoint_transport.supplement_fit(snapshot, directory))
            stack.enter_context(training_preparation.install(snapshot, directory, profile=profile))
            stack.enter_context(feature_reuse.install(snapshot, validation, directory))
            stack.enter_context(training_input_transport(snapshot, runtime, validation, judge_isolation, directory))
            stack.enter_context(learned_source_check_transport(learned_selection, selection_override))
            stack.enter_context(runtime_inputs_transport(validation, input_seals.runtime_inputs,
                                                         ReplyGenerator, CorrectedJudge))
            stack.enter_context(evidence_watch_transport(runtime, sources, seals, profile=profile,
                                request_owner=ReplyGenerator, judge_owner=CorrectedJudge, tracing=tracing))
            stack.enter_context(source_reader.source_reads(disk_history, retrievers=package, profile=profile))
            stack.enter_context(history_feature_cache(package.rank))
            stack.enter_context(indexed_source_transport(package))
            stack.enter_context(wiki_preparation.prepared_libraries(snapshot, profile=profile))
            stack.enter_context(index_builder.index_builds(package.recall_engines, profile=profile))
            stack.enter_context(indexed_eligibility_transport(package, profile=profile))
            stack.enter_context(term_reader.candidate_terms(package, profile=profile))
            stack.enter_context(prepared_approval_transport(package, profile=profile))
            stack.enter_context(prepared_render_transport(package))
            stack.enter_context(training_history_transport(training_operations, shared_history))
            stack.enter_context(fewshot_profile_instrument(profile, package))
            stack.enter_context(reuse.exact_retrieval_calls(shared_history, profile=profile))
            yield

    driver.fewshot_profile_instrument = instrument


@contextmanager
def generation_routes(snapshot, directory, driver):
    if not os.environ.get('DH_LLM_DIRECT_HOSTS'):
        yield
        return
    adapter = load_external_module('_digital_human_generation_transport',
                                   Path(__file__).with_name('generation_transport.py'))
    authentication = load_external_module('_digital_human_generation_auth',
                                         Path(__file__).with_name('runtime_auth.py'))
    with adapter.worker_routes(snapshot, directory, provenance={
            'bootstrap_sha256': authentication.file_digest(__file__),
            'archive_driver_sha256': authentication.file_digest(driver.__file__),
            'generation_transport_sha256': authentication.file_digest(adapter.__file__)}):
        yield


@contextmanager
def preflight_transport(args, snapshot, directory, driver):
    count = getattr(args, 'preflight_cases', None)
    retry_failed_only = getattr(args, 'retry_failed_only', False)
    retain_failed = getattr(args, 'retain_failed', False)
    if count is None and not retry_failed_only and not retain_failed:
        yield
        return
    from src.config import sha256_file
    from src.iteration.storage import write_once_json
    original = driver.case_time_slice

    def bounded(seconds, **kwargs):
        if retain_failed:
            selection = {'retained_failed_results': directory / 'cases.jsonl'}
        elif retry_failed_only:
            selection = {'retry_failed_results': directory / 'cases.jsonl'}
        else:
            selection = {'preflight_cases': count}
        return case_time_slice(seconds, **{**kwargs, **selection})

    driver.case_time_slice = bounded
    try:
        if retain_failed:
            receipt_directory = 'retained_failure_transports'
            selection_policy = 'retain_latest_failed_records_v1'
            selection_description = 'Retained failure transport: keep latest failed records; fill missing cases'
        elif retry_failed_only:
            receipt_directory = 'failed_retry_transports'
            selection_policy = 'latest_failed_records_only_v1'
            selection_description = 'Failed retry transport: only latest failed cases'
        else:
            receipt_directory = 'preflight_transports'
            selection_policy = 'chat_strata_long_context_spread_v1'
            selection_description = f'Preflight transport: at most {count} stratified cases'
        write_once_json(directory / receipt_directory / (uuid.uuid4().hex + '.json'),
            dict(schema=1, runtime_ref=snapshot.name, bootstrap_sha256=sha256_file(Path(__file__)),
                 archive_driver_sha256=sha256_file(Path(driver.__file__)), preflight_cases=count,
                 time_slice_seconds=args.time_slice_seconds, workers=args.workers,
                 selection_policy=selection_policy,
                 created_at=time.time(), pid=os.getpid()))
        print(f'{selection_description}; '
              f'work budget={args.time_slice_seconds:g}s; archived runtime retained', flush=True)
        yield
    finally:
        driver.case_time_slice = original


@contextmanager
def trigger_transport(args, snapshot, directory):
    if getattr(args, 'kind', None) != 'experiment':
        yield
        return
    spec = json.loads((directory / 'spec.json').read_text())
    if spec.get('kind') != 'gen_ab' or spec.get('smoke') or not spec.get('trigger_preflight', True):
        yield
        return
    adapter = load_external_module('_digital_human_trigger_check',
                                   Path(__file__).with_name('trigger_check.py'))
    with adapter.archived(snapshot, directory):
        yield


@contextmanager
def relation_response_transport(snapshot, directory):
    """Apply the frozen relation validator before caching a model response."""
    path = Path(snapshot) / 'src/generator/fewshot/relation_extraction.py'
    if not path.is_file():
        yield
        return
    from src.infrastructure import cache
    from src.infrastructure.config import sha256_file
    from src.infrastructure.storage import write_once_json
    from src.generator.history import HistoryError
    module = importlib.import_module('src.generator.fewshot.relation_extraction')
    if Path(module.__file__).resolve() != path.resolve():
        raise RuntimeError('Relation validator is outside the authenticated runtime')
    original = module.extract
    evidence_directory = Path(directory) / 'relation_response_failures'

    def response_validator(validate_value, task, metadata):
        failed_responses = set()

        def validate(raw):
            try:
                return validate_value(json.loads(raw), task)
            except (HistoryError, ValueError) as exc:
                # Preflight runs outside the per-case trace. Retain the exact
                # safe request and rejected response so failures can be
                # diagnosed without changing or repeatedly rerunning inputs.
                if raw not in failed_responses:
                    write_once_json(evidence_directory / (uuid.uuid4().hex + '.json'),
                        dict(schema=1, runtime_ref=Path(snapshot).name,
                             **metadata,
                             request=task, response=raw, error=str(exc),
                             created_at=time.time(), pid=os.getpid()))
                    failed_responses.add(raw)
                # Only malformed model output participates in the existing
                # bounded transport retry. Cache/source binding failures from
                # original() retain their original fail-closed behavior.
                raise ValueError(str(exc)) from exc
        return validate

    @wraps(original)
    def extract(record, directory, client, *, example=False):
        task = module.request(record, client.cache_identity(), example=example)
        validate = response_validator(module.validate, task,
            dict(case_id=str(record.get('case_id', '')), example=example))
        with cache.validation(validate):
            return original(record, directory, client, example=example)

    def wrapped_assessor(applicability, original_assess):
        @wraps(original_assess)
        def assess(case, row, directory, client):
            task = applicability.request(case, row, client.cache_identity())
            validate = response_validator(applicability.validate, task,
                dict(case_id=str(case.get('case_id', '')), example_id=str(row.get('id', '')),
                     validator=applicability.VERSION))

            class ValidatedClient:
                def cache_identity(self):
                    return client.cache_identity()

                def run(self, prompt, schema):
                    # The frozen assessor registers its own HistoryError-based
                    # validator. Normalize only the model-response boundary;
                    # source/cache validation outside run() stays fail-closed.
                    if prompt == task['prompt'] and schema == task['schema']:
                        with cache.validation(validate):
                            return client.run(prompt, schema)
                    return client.run(prompt, schema)

            return original_assess(case, row, directory, ValidatedClient())
        return assess

    assessors = []
    for name in ('relation_applicability', 'relation_witness'):
        path_to_assessor = Path(snapshot) / f'src/generator/fewshot/{name}.py'
        if not path_to_assessor.is_file():
            continue
        applicability = importlib.import_module(f'src.generator.fewshot.{name}')
        if Path(applicability.__file__).resolve() != path_to_assessor.resolve():
            raise RuntimeError('Relation applicability validator is outside the authenticated runtime')
        assessors.append((applicability, applicability.assess,
                          wrapped_assessor(applicability, applicability.assess), path_to_assessor))

    write_once_json(Path(directory) / 'relation_response_transports' / (uuid.uuid4().hex + '.json'),
        dict(schema=1, policy='frozen_relation_response_validation_v1',
             runtime_ref=Path(snapshot).name, extractor_sha256=sha256_file(path),
             applicability_sha256=next((sha256_file(p) for m, _, _, p in assessors
                 if m.__name__.endswith('.relation_applicability')), None),
             witness_sha256=next((sha256_file(p) for m, _, _, p in assessors
                 if m.__name__.endswith('.relation_witness')), None),
             implementation_sha256=sha256_file(Path(__file__)),
             request_identity='unchanged', retry_policy='existing_codex_format_retry',
             created_at=time.time(), pid=os.getpid()))
    module.extract = extract
    for assessor, _, wrapped, _ in assessors:
        assessor.assess = wrapped
    try:
        yield
    finally:
        module.extract = original
        for assessor, original_assess, _, _ in assessors:
            assessor.assess = original_assess


@contextmanager
def history_queue_transport(args, snapshot, directory, driver):
    """Apply only scheduling to archived workers; keep their request code intact."""
    required = needs_history_memory(directory, args.kind)
    if not required and args.kind == 'training':
        from src.config import sha256_file
        from src.iteration.storage import write_once_json
        original = driver.needs_history_memory
        write_once_json(directory / 'queue_transports' / (uuid.uuid4().hex + '.json'),
            dict(schema=1, policy='saved_training_history_admission_v1', runtime_ref=snapshot.name,
                 bootstrap_sha256=sha256_file(Path(__file__)),
                 archive_driver_sha256=sha256_file(Path(driver.__file__)),
                 history_memory_required=False, created_at=time.time(), pid=os.getpid()))
        driver.needs_history_memory = needs_history_memory
        try:
            yield
        finally:
            driver.needs_history_memory = original
        return
    if not required or args.kind == 'features':
        yield
        return
    from src.config import sha256_file
    from src.iteration.storage import write_once_json
    cooperative = getattr(args, 'cooperative_history', False)
    original_lane = driver.history_memory_lane
    original_slice = driver.case_time_slice
    current_slice = case_time_slice

    def bounded(seconds, **kwargs):
        return current_slice(seconds, **kwargs, yield_when=history_queue_contended)

    driver.history_memory_lane = history_memory_lane
    if cooperative:
        driver.case_time_slice = bounded
    try:
        write_once_json(directory / 'queue_transports' / (uuid.uuid4().hex + '.json'),
            dict(schema=1, policy='contended_history_handoff_v1', runtime_ref=snapshot.name,
                 bootstrap_sha256=sha256_file(Path(__file__)),
                 archive_driver_sha256=sha256_file(Path(driver.__file__)),
                 cooperative=cooperative, time_slice_seconds=args.time_slice_seconds,
                 created_at=time.time(), pid=os.getpid()))
        yield
    finally:
        driver.history_memory_lane = original_lane
        driver.case_time_slice = original_slice


_IDENTITY_XML_LEGACY_SHA256 = '4ba06c0b406075f90a79e824b94f9924f69fb0d802d3b77db5284b291abd77ff'


@contextmanager
def identity_xml_transport(snapshot, directory):
    """Accept XML-equivalent source line endings in the affected archive only.

    Successful prompts keep their bytes; the repair only admits examples that
    previously failed before generation. Source rows and frozen files stay intact.
    """
    from src.config import sha256_file
    from src.iteration.storage import write_once_json
    path = Path(snapshot) / 'src/generator/context/identity.py'
    if not path.is_file() or sha256_file(path) != _IDENTITY_XML_LEGACY_SHA256:
        yield
        return
    module = importlib.import_module('src.generator.context.identity')
    if Path(module.__file__).resolve() != path.resolve():
        raise ValueError('Identity XML repair requires the authenticated archive module')
    repair = load_external_module('_digital_human_identity_xml',
        Path(__file__).parent.parent / 'generator/context/identity.py')
    original = module.NamedIdentity.examples
    write_once_json(Path(directory) / 'identity_xml_transports' / (uuid.uuid4().hex + '.json'),
        dict(schema=1, policy='xml_source_line_endings_v1', runtime_ref=Path(snapshot).name,
             archived_identity_sha256=_IDENTITY_XML_LEGACY_SHA256,
             repair_sha256=sha256_file(Path(repair.__file__)),
             bootstrap_sha256=sha256_file(Path(__file__)),
             successful_prompt_bytes='unchanged', selected_examples='unchanged',
             created_at=time.time(), pid=os.getpid()))
    module.NamedIdentity.examples = repair.NamedIdentity.examples
    try:
        yield
    finally:
        module.NamedIdentity.examples = original


_CITATION_SHARE_LEGACY_SHA256 = '2c4ec6bc6295b89752c771cc53936a88221a34f36f6a63238d6c09e6212edd18'


@contextmanager
def citation_share_transport(snapshot, directory):
    """Register the frozen citation policy without changing any scoring assets."""
    from src.config import sha256_file
    from src.iteration.storage import write_once_json
    path = Path(snapshot) / 'src/share/versions.py'
    channel_path = Path(snapshot) / 'src/judge/features/citation_features.py'
    if (not path.is_file() or not channel_path.is_file()
            or sha256_file(path) != _CITATION_SHARE_LEGACY_SHA256):
        yield
        return
    module = importlib.import_module('src.share.versions')
    channel = importlib.import_module('src.judge.features.citation_features')
    if (Path(module.__file__).resolve() != path.resolve()
            or Path(channel.__file__).resolve() != channel_path.resolve()):
        raise ValueError('Citation policy repair requires authenticated archive modules')
    original = module.require_runtime

    @wraps(original)
    def require_runtime(config, *, consumer=None):
        background = config.get('background')
        if (consumer in (None, 'judge') and config.get('feature_channel') == channel.CHANNEL
                and isinstance(background, dict) and background.get('policy') == 'judge_self_wiki_v1'):
            channel.require_policy(config)
            return original(channel.compatible_config(config), consumer=consumer)
        return original(config, consumer=consumer)

    write_once_json(Path(directory) / 'citation_share_transports' / (uuid.uuid4().hex + '.json'),
        dict(schema=1, policy='citation_background_registration_v1', runtime_ref=Path(snapshot).name,
             archived_share_sha256=_CITATION_SHARE_LEGACY_SHA256,
             archived_channel_sha256=sha256_file(channel_path),
             bootstrap_sha256=sha256_file(Path(__file__)),
             scoring_assets='unchanged', source_and_share_checks='unchanged',
             created_at=time.time(), pid=os.getpid()))
    module.require_runtime = require_runtime
    try:
        yield
    finally:
        module.require_runtime = original


@contextmanager
def identity_channel_transport(snapshot, directory):
    """Expose reviewed document transitions to authenticated archive callers.

    Keep the archive's binding function and frozen identities. Only the closed
    set of complete-document pairs is extended; prompts and scoring stay frozen.
    """
    relative = 'src/judge/scoring/identity_bindings.py'
    archived = Path(snapshot) / relative
    if not archived.is_file():
        yield
        return
    from src.infrastructure.config import ConfigError, sha256_file
    from src.infrastructure.storage import write_once_json
    module = importlib.import_module('src.judge.scoring.identity_bindings')
    manifest = json.loads((Path(snapshot) / 'manifest.json').read_text())['files']
    if (Path(module.__file__).resolve() != archived.resolve()
            or sha256_file(archived) != manifest.get(relative)):
        raise ConfigError('Identity channel transport requires authenticated archive bindings')
    reviewed = load_external_module('_digital_human_identity_bindings',
        Path(__file__).parents[1] / 'judge/scoring/identity_bindings.py')
    original = module.DOCUMENT_TRANSITIONS
    additions = reviewed.DOCUMENT_TRANSITIONS - original
    if not additions:
        yield
        return
    write_once_json(Path(directory) / 'identity_channel_transports' / (uuid.uuid4().hex + '.json'),
        dict(schema=1, policy='reviewed_complete_channel_documents_v1',
             runtime_ref=Path(snapshot).name, archive_bindings_sha256=sha256_file(archived),
             reviewed_bindings_sha256=sha256_file(Path(reviewed.__file__)),
             bootstrap_sha256=sha256_file(Path(__file__)),
             document_transitions=sorted(additions), frozen_identity='preserved',
             binding_function='authenticated_archive', created_at=time.time(), pid=os.getpid()))
    module.DOCUMENT_TRANSITIONS = original | additions
    try:
        yield
    finally:
        module.DOCUMENT_TRANSITIONS = original


@contextmanager
def citation_recipe_transport(snapshot, directory, *, include_candidate=True):
    """Use recorded depth-derivation proof code with archived vector builders."""
    archived = Path(snapshot) / 'src/iteration/citation_candidate.py'
    current = Path(__file__).with_name('citation_candidate.py')
    manifest_path = Path(snapshot) / 'manifest.json'
    archive_key = 'src/iteration/citation_candidate.py'
    if not archived.is_file() and not manifest_path.is_file():
        yield
        return
    from src.infrastructure.config import sha256_file
    from src.infrastructure.storage import write_once_json
    package = importlib.import_module('src.iteration')
    manifest = json.loads(manifest_path.read_text())['files']
    archived_sha256 = sha256_file(archived) if archived.is_file() else None
    if ((archived_sha256 is None and archive_key in manifest)
            or (archived_sha256 is not None and archived_sha256 != manifest.get(archive_key))):
        raise ValueError('recipe proof transport requires authenticated archive modules')
    if include_candidate and archived_sha256 == sha256_file(current):
        yield
        return
    if include_candidate and archived_sha256 is not None:
        original = importlib.import_module('src.iteration.citation_candidate')
        if Path(original.__file__).resolve() != archived.resolve():
            raise ValueError('recipe proof transport requires authenticated archive modules')
    missing = object()
    originals = []
    sources = {}
    try:
        names = ('citation_recipe', 'citation_candidate') if include_candidate else ('citation_recipe',)
        for name in names:
            qualified = 'src.iteration.' + name
            path = Path(__file__).with_name(name + '.py')
            originals.append((name, sys.modules.get(qualified, missing), getattr(package, name, missing)))
            module = load_external_module(qualified, path)
            sys.modules[qualified] = module
            setattr(package, name, module)
            sources[str(path.resolve())] = sha256_file(path)
        write_once_json(Path(directory) / 'citation_recipe_transports' / (uuid.uuid4().hex + '.json'),
            dict(schema=1, policy='certified_matrices_depth_derivation_v1',
                 runtime_ref=Path(snapshot).name, archive_candidate_sha256=archived_sha256,
                 implementation=sources, vector_builders='authenticated_archive',
                 extraction_and_features='unchanged'))
        yield
    finally:
        for name, module, attribute in reversed(originals):
            qualified = 'src.iteration.' + name
            if module is missing:
                sys.modules.pop(qualified, None)
            else:
                sys.modules[qualified] = module
            if attribute is missing and hasattr(package, name):
                delattr(package, name)
            elif attribute is not missing:
                setattr(package, name, attribute)


@contextmanager
def learning_source_transport(snapshot, directory):
    """Resolve composed learning sources with recorded code, keeping archive scoring."""
    relative = 'src/iteration/material_compatibility.py'
    archived = Path(snapshot) / relative
    if not archived.is_file():
        yield
        return
    from src.infrastructure.config import ConfigError, sha256_file
    from src.infrastructure.storage import read_json, write_once_json
    from src.judge.features.ownership_parts_features import KIND
    module = importlib.import_module('src.iteration.material_compatibility')
    manifest = read_json(Path(snapshot) / 'manifest.json')['files']
    if (Path(module.__file__).resolve() != archived.resolve()
            or sha256_file(archived) != manifest.get(relative)):
        raise ConfigError('Learning source transport requires authenticated archive modules')
    current = Path(__file__).with_name('material_compatibility.py')
    if sha256_file(archived) == sha256_file(current):
        yield
        return
    reviewed = load_external_module('src.iteration._learning_source_compatibility', current)
    original = module.judge_sources

    @wraps(original)
    def judge_sources(candidate, bindings, *, detailed=False):
        origin = Path(candidate) / 'source_judge.json'
        if origin.is_file() and read_json(origin).get('origin') == KIND:
            return reviewed.judge_sources(candidate, bindings, detailed=detailed)
        return original(candidate, bindings, detailed=detailed)

    write_once_json(Path(directory) / 'learning_source_transports' / (uuid.uuid4().hex + '.json'),
        dict(schema=1, policy='bound_ownership_parts_sources_v1', runtime_ref=Path(snapshot).name,
             archived_sources_sha256=sha256_file(archived),
             reviewed_sources_sha256=sha256_file(current),
             bootstrap_sha256=sha256_file(Path(__file__)),
             scoring_assets='unchanged', source_bindings='preserved'))
    module.judge_sources = judge_sources
    try:
        yield
    finally:
        module.judge_sources = original


def wiki_evidence_transport(snapshot, directory):
    if not (Path(snapshot) / 'src/judge/features/wiki_conflict_features.py').is_file():
        return nullcontext()
    repair = load_external_module('_digital_human_wiki_evidence_transport',
                                   Path(__file__).with_name('wiki_evidence_transport.py'))
    return repair.install(snapshot, directory)


@contextmanager
def blind_order_transport(snapshot, directory):
    """Reuse exact Gen/Judge blind inputs without changing assigned draws or request keys."""
    from src.infrastructure import cache
    from src.infrastructure.config import ConfigError, sha256_file
    from src.infrastructure.storage import read_json, write_once_json

    if read_json(Path(directory) / 'spec.json').get('kind') != 'judge_eval':
        yield
        return
    if Path(cache.__file__).resolve() != (Path(snapshot) / 'src/infrastructure/cache.py').resolve():
        raise ConfigError('Blind-order reuse requires the authenticated archive cache')
    if not hasattr(cache.Store, 'compatible_blind_order'):
        raise ConfigError('Archive cache does not support exact blind-order aliases')
    reuse = load_external_module('_digital_human_blind_input_reuse',
                                 Path(__file__).resolve().parents[1] / 'infrastructure/cache.py')
    original_input = cache.blind_input
    original_alias = cache.Store.save_blind_alias
    write_once_json(Path(directory) / 'blind_order_transports' / (uuid.uuid4().hex + '.json'),
        dict(schema=1, policy='exact_reply_copy_blind_alias_v1', runtime_ref=Path(snapshot).name,
             archive_cache_sha256=sha256_file(Path(cache.__file__)),
             reuse_sha256=sha256_file(Path(reuse.__file__)),
             bootstrap_sha256=sha256_file(Path(__file__)),
             request_identity='unchanged', assigned_draws='preserved',
             created_at=time.time(), pid=os.getpid()))
    cache.blind_input = reuse.blind_input
    cache.Store.save_blind_alias = reuse.Store.save_blind_alias
    try:
        yield
    finally:
        cache.blind_input = original_input
        cache.Store.save_blind_alias = original_alias


def dispatch_worker(args, snapshot, directory, generation):
    if getattr(args, 'cache_only', False):
        if (args.kind != 'experiment' or args.time_slice_seconds is not None
                or args.preflight_cases is not None or getattr(args, 'retry_failed_only', False)
                or getattr(args, 'retain_failed', False)
                or getattr(args, 'unattempted_first', False)):
            raise ValueError('cache-only requires an exclusive experiment resume')
        adapter = load_external_module('_digital_human_cache_only',
                                       Path(__file__).with_name('cache_only.py'))
        args.cache_only = False
        try:
            with adapter.comparison(directory):
                return dispatch_worker(args, snapshot, directory, generation)
        except importlib.import_module('src.iteration.control').StopRequested as exc:
            if exc.reason != 'cache_only_incomplete':
                raise
            raise SystemExit(75) from exc
        finally:
            args.cache_only = True
    materials = (promotion_materials(snapshot, generation=generation)
                 if getattr(args, 'kind', None) == 'promotion' else nullcontext())
    if generation == 'fewshot':
        driver = load_external_module('_digital_human_authenticated_transport',
                                     snapshot / 'src/iteration/pack_transport.py')
        if args.timeout_seconds == 0:
            driver.timeout_floor = worker_timeout_floor
        stopping = getattr(args, 'stop_on_service_failure', False)
        adapter = (install_judge_transport(snapshot, directory, driver, stop_on_service_failure=True)
                   if stopping else install_judge_transport(snapshot, directory, driver))
        # Saved-reply training needs checkpoint/feature-reuse adapters even
        # though it does not need a resident history-recall slot.
        if (getattr(args, 'kind', None) == 'training'
                or needs_history_memory(directory, getattr(args, 'kind', None))):
            install_modern_recall_transport(snapshot, directory, driver)
        elif args.kind == 'experiment':
            install_modern_judge_input_transport(snapshot, directory, driver)
        with materials, training_connection_transport(getattr(args, 'kind', None), adapter), \
                service_pause_transport(adapter, directory, kind=args.kind) if stopping else nullcontext(), \
                history_queue_transport(args, snapshot, directory, driver), \
                preflight_transport(args, snapshot, directory, driver), \
                generation_routes(snapshot, directory, driver), \
                relation_response_transport(snapshot, directory), \
                identity_xml_transport(snapshot, directory), \
                citation_share_transport(snapshot, directory), \
                identity_channel_transport(snapshot, directory), \
                citation_recipe_transport(snapshot, directory), \
                learning_source_transport(snapshot, directory), \
                wiki_evidence_transport(snapshot, directory), \
                blind_order_transport(snapshot, directory) if args.kind == 'experiment' else nullcontext(), \
                trigger_transport(args, snapshot, directory):
            return driver._run_modern(args, snapshot, directory)
    if os.environ.get('DH_LLM_DIRECT_HOSTS'):
        raise ValueError('generation direct routes require the authenticated modern worker')
    if getattr(args, 'stop_on_service_failure', False):
        raise ValueError('service pauses require an authenticated modern experiment or pack')
    if getattr(args, 'retry_failed_only', False):
        raise ValueError('failed-only retries require the authenticated modern worker')
    if getattr(args, 'retain_failed', False):
        raise ValueError('retaining failed records requires the authenticated modern worker')
    with materials, history_queue_transport(args, snapshot, directory, sys.modules[__name__]):
        return _run_legacy(args, snapshot, directory)


def main():
    # A long-running parent may have imported an older launch function. Resolve
    # the default here too, before frozen load_settings() looks under its ROOT.
    os.environ.setdefault('DH_ENV_FILE', connection_env_file())
    # Bound native model-loader threads before importing a frozen executor.
    # Request concurrency is controlled separately by --workers.
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    import faulthandler
    faulthandler.enable()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', required=True)
    parser.add_argument('--instance', required=True)
    parser.add_argument('--job', required=True)
    parser.add_argument('--kind', choices=['pack', 'experiment', 'training', 'promotion', 'features'], default='pack')
    parser.add_argument('--feature-output', type=Path)
    parser.add_argument('--workers', type=int, required=True)
    parser.add_argument('--max-model-requests', type=int,
                        help='Worker-local real-attempt allowance, including retries; cache hits are free')
    parser.add_argument('--min-request-interval-seconds', type=time_slice_value,
                        default=os.environ.get('DH_WORKER_MIN_REQUEST_INTERVAL_SECONDS'),
                        help='Default minimum spacing between real request starts in this worker')
    parser.add_argument('--llm-min-request-interval-seconds', type=time_slice_value,
                        default=os.environ.get('DH_WORKER_LLM_MIN_REQUEST_INTERVAL_SECONDS'),
                        help='Pace ChatClient requests independently of Codex CLI requests')
    parser.add_argument('--wall-clock-seconds', type=float,
                        help='Worker-local deadline including preparation; admitted requests drain safely')
    parser.add_argument('--timeout-seconds', type=timeout_value, default=0,
                        help='Optional wait floor; omitted preserves frozen client timeouts')
    parser.add_argument('--time-slice-seconds', type=time_slice_value)
    parser.add_argument('--cooperative-history', action='store_true',
                        help='Yield a time slice only when another history job is waiting')
    parser.add_argument('--preflight-cases', type=int,
                        help='Bound a representative group/private/long-context experiment preflight')
    parser.add_argument('--unattempted-first', action='store_true',
                        help='Run untouched experiment cases before failed retries within a time slice')
    parser.add_argument('--retry-failed-only', action='store_true',
                        help='Retry only latest failed experiment records; leave untouched cases pending')
    parser.add_argument('--retain-failed', action='store_true',
                        help='Keep latest failed experiment records and complete only missing cases')
    parser.add_argument('--resume', action='store_true',
                        help='Explicitly clear cancellation after verifying the frozen experiment')
    parser.add_argument('--stop-on-service-failure', action='store_true',
                        help='Drain admitted cases and yield on a structured Judge service failure')
    parser.add_argument('--cache-only', action='store_true',
                        help='Resume all pending Judge cases without allowing any model request')
    parser.add_argument('--training-preflight-only', action='store_true',
                        help='Audit representative training cases without fitting or development generation')
    args = parser.parse_args()
    if args.resume and args.kind != 'experiment':
        parser.error('--resume requires an experiment worker')
    if args.stop_on_service_failure and args.kind not in {'experiment', 'pack'}:
        parser.error('--stop-on-service-failure requires an experiment or pack worker')
    if args.max_model_requests is not None and args.max_model_requests < 0:
        parser.error('--max-model-requests must be non-negative')
    if args.wall_clock_seconds is not None and (not math.isfinite(args.wall_clock_seconds)
                                               or args.wall_clock_seconds <= 0):
        parser.error('--wall-clock-seconds must be positive and finite')
    if args.cooperative_history and (args.kind != 'experiment' or args.time_slice_seconds is None
            or args.cache_only or args.preflight_cases is not None or args.retry_failed_only
            or args.unattempted_first or args.retain_failed):
        parser.error('--cooperative-history requires an exclusive experiment time slice')
    if args.training_preflight_only and (args.kind != 'training' or args.cache_only
            or args.time_slice_seconds is not None or args.preflight_cases is not None
            or args.unattempted_first or args.retry_failed_only or args.retain_failed):
        parser.error('--training-preflight-only requires an exclusive training worker')
    if args.retry_failed_only and (args.kind != 'experiment' or args.time_slice_seconds is None
                                   or args.preflight_cases is not None or args.unattempted_first
                                   or args.retain_failed):
        parser.error('--retry-failed-only requires an exclusive experiment time slice')
    if args.retain_failed and (args.kind != 'experiment' or args.time_slice_seconds is None
                              or args.preflight_cases is not None or args.unattempted_first
                              or args.cache_only):
        parser.error('--retain-failed requires an exclusive experiment time slice')
    if args.unattempted_first and (args.kind != 'experiment' or args.time_slice_seconds is None):
        parser.error('--unattempted-first requires an experiment time slice')
    if (args.kind == 'features') != (args.feature_output is not None):
        parser.error('features operation requires --feature-output, exclusively')
    if args.time_slice_seconds is not None and args.kind != 'experiment':
        parser.error('time slices require an experiment worker')
    if args.preflight_cases is not None and (args.time_slice_seconds is None or args.preflight_cases < 4):
        parser.error('--preflight-cases requires an experiment time slice and at least four cases')
    snapshot = Path(args.snapshot).resolve()
    with authenticated_snapshot_imports(snapshot):
        from src.config import valid_name
        from src.iteration import runtime, versions
        versions.switch_instance(valid_name(args.instance))
        from src.iteration import jobs
        directory = jobs.directory({'kind': 'experiment' if args.kind in {'promotion', 'features'} else args.kind,
                                    'id': valid_name(args.job)})
        budget = load_external_module('_digital_human_worker_budget',
                                      Path(__file__).with_name('worker_budget.py'))
        from src.iteration import control
        try:
            with budget.limited(directory, max_requests=args.max_model_requests,
                                seconds=args.wall_clock_seconds, min_interval=args.min_request_interval_seconds,
                                llm_min_interval=args.llm_min_request_interval_seconds):
                verified = runtime.verify(directory / 'runtime.json')
                if verified.resolve() != snapshot:
                    raise RuntimeError('timeout worker must use the recorded frozen runtime')
                runtime.require_current(directory)
                if args.resume:
                    control.resume(directory)
                with development_budget(directory) if args.kind == 'experiment' else nullcontext():
                    dispatch_worker(args, snapshot, directory, snapshot_generation(verified, runtime))
        except control.StopRequested as error:
            if error.reason == 'development_nonpositive_at_200':
                print('Development stopped at 200 valid pairs; checkpoint retained', flush=True)
                raise SystemExit(75) from error
            if error.reason in {'service_rate_limited', 'service_unavailable', 'service_blocked'}:
                print(f'Judge service paused: {error.reason}; saved results retained', flush=True)
                raise SystemExit(75) from error
            if error.reason not in {'worker_request_budget_exhausted', 'worker_wall_clock_exhausted'}:
                raise
            print(f'Worker allowance reached: {error.reason}; saved results retained', flush=True)
            raise SystemExit(75) from error


def _run_legacy(args, snapshot, directory):
    """Legacy snapshot generation: the original assembly, kept verbatim (§2.3a)."""
    from src.infrastructure.config import sha256_file
    from src.generator import few_shot
    from src.iteration import gbdt_evidence, runtime
    from src.infrastructure.storage import read_json
    from src.infrastructure.storage import write_once_json
    from src.llm import ChatClient
    needs_history = args.kind != 'features' and needs_history_memory(directory, args.kind)
    disk_history = live_disk_history() if needs_history else None
    history_storage = disk_history.disk_storage(few_shot) if needs_history else nullcontext()
    profile_module = live_transport_profile()
    feature_module = snapshot_feature_module(snapshot, runtime)
    feature_validation = feature_module is not None
    retrieval_cache = live_retrieval_cache() if needs_history and args.kind not in {'features', 'promotion'} else None
    source_reader = live_disk_source_reads() if needs_history and args.kind not in {'features', 'promotion'} else None
    material_reuse = live_material_reuse() if args.kind != 'features' else None
    receipt = {'schema': 1, 'kind': 'transport_timeout_floor',
               'operation': args.kind,
               'timeout_seconds': args.timeout_seconds, 'workers': args.workers,
               'historical_code_path_compatibility': 'verified_runtime_and_gbdt_archives_v2',
               'history_feature_cache': HISTORY_FEATURE_CACHE_MODE,
               'history_feature_cache_capacity': 256,
               'history_term_storage': 'intern_equal_terms_v1',
               'history_feature_storage': 'shared_equal_results_v1',
               'history_storage': disk_history.MODE if needs_history else 'not_required',
               'history_storage_adapter_sha256': sha256_file(Path(disk_history.__file__)) if needs_history else None,
               'history_storage_cache_capacity': disk_history.CAPACITY if needs_history else None,
               'transport_profile': profile_module.MODE if args.kind not in {'features', 'promotion'} else 'not_required',
               'transport_profile_sha256': sha256_file(Path(profile_module.__file__)),
               'feature_response_cache_validation': 'frozen_concern_evidence_v2' if feature_validation else 'not_required',
               'history_retrieval_cache': retrieval_cache.MODE if retrieval_cache else 'not_required',
               'history_retrieval_cache_sha256': sha256_file(Path(retrieval_cache.__file__)) if retrieval_cache else None,
               'history_retrieval_cache_capacity': retrieval_cache.CAPACITY if retrieval_cache else None,
               'history_retrieval_cache_max_bytes': retrieval_cache.MAX_BYTES if retrieval_cache else None,
               'history_source_reads': source_reader.MODE if source_reader else 'not_required',
               'history_source_reads_sha256': sha256_file(Path(source_reader.__file__)) if source_reader else None,
               'history_source_offset_capacity': source_reader.CAPACITY if source_reader else None,
               'history_source_record_capacity_per_worker': source_reader.RECORD_CAPACITY if source_reader else None,
               'history_source_sqlite_cache_kib_per_worker': source_reader.SQLITE_CACHE_KIB if source_reader else None,
               'material_validation_reuse': material_reuse.MODE if material_reuse else 'not_required',
               'material_validation_reuse_sha256': sha256_file(Path(material_reuse.__file__)) if material_reuse else None,
               'history_memory_lane': 'bounded_archive_slots_legacy_lock_v2',
               'history_memory_capacity': history_memory_capacity(),
               'history_memory_required': needs_history,
               'time_slice_seconds': args.time_slice_seconds,
               'preflight_cases': args.preflight_cases,
               'pending_case_order': 'unattempted_before_retries_v1' if args.unattempted_first else 'original',
               'time_slice_clock': 'first_operation_full_warmup_v2',
               'runtime': read_json(directory / 'runtime.json'),
               'launcher_sha256': sha256_file(Path(__file__)),
               'created_at': time.time(), 'pid': os.getpid()}
    write_once_json(directory / 'transport_overrides' / (uuid.uuid4().hex + '.json'), receipt)
    if args.kind == 'features':
        complete_saved_features(directory, args.feature_output, args.workers, generation='few_shot')
        return
    if args.kind == 'promotion':
        print('Frozen promotion: reusing saved results; all original adoption gates retained', flush=True)
        with history_memory_lane(directory, required=needs_history), archived_runtime_paths(runtime), \
                archived_gbdt_paths(gbdt_evidence, runtime), history_feature_cache(few_shot), history_storage:
            promote_saved(directory)
        return
    print(f'Frozen {args.kind} resume: request timeout floor={args.timeout_seconds:g}s; '
          'original requests and saved rows retained', flush=True)
    sys.argv = [str(snapshot / 'scripts/iterate_branches.py'), '--instance', args.instance,
                'worker', '--kind', args.kind, '--job', args.job, '--workers', str(args.workers)]
    if args.training_preflight_only:
        sys.argv.append('--training-preflight-only')
    from src.iteration import control
    try:
        profile = profile_module.TransportProfile(directory / 'transport_profiles' / (uuid.uuid4().hex + '.json'),
            dict(job=args.job, kind=args.kind, workers=args.workers,
                 timeout_seconds=args.timeout_seconds, time_slice_seconds=args.time_slice_seconds,
                 preflight_cases=args.preflight_cases))
        from src.generator.fewshot import shared_history
        retrieval_reuse = retrieval_cache.exact_retrieval_calls(shared_history, profile=profile) if retrieval_cache else nullcontext()
        source_read_reuse = source_reader.source_reads(disk_history, retrievers=few_shot,
                                                      profile=profile) if source_reader else nullcontext()
        from src.iteration import learning_guard
        material_validation_reuse = material_reuse.verified_materials(learning_guard, profile=profile,
                                                                     disk_rows=disk_history)
        feature_response_reuse = feature_response_cache_validation(feature_module) if feature_validation else nullcontext()
        with profile, profile.admission(history_memory_lane(directory, required=needs_history), 'history_lane_wait'), \
                worker_timeout_floor(ChatClient, args.timeout_seconds), \
                archived_runtime_paths(runtime), archived_gbdt_paths(gbdt_evidence, runtime), \
                history_feature_cache(few_shot), history_storage, source_read_reuse, retrieval_reuse, \
                feature_response_reuse, material_validation_reuse, \
                profile.instrument(history_required=needs_history, disk_history=disk_history), \
                case_time_slice(args.time_slice_seconds, profile=profile,
                                preflight_cases=args.preflight_cases,
                                unattempted_results=directory / 'cases.jsonl' if args.unattempted_first else None):
            runpy.run_path(sys.argv[0], run_name='__main__')
    except control.StopRequested as exc:
        if exc.reason != 'time_slice_complete':
            raise
        print('Time slice complete; all in-flight cases persisted; safe to resume', flush=True)
        raise SystemExit(75)


def _run_modern(args, snapshot, directory):
    """Modern snapshot generation: the archive is self-contained (fewshot package
    and materials package ship inside it), so no live adapter layer is loaded.
    Only the hooks the new code needs are assembled, mirroring the legacy
    with-stack semantics (profile admission, history lane, timeout floor,
    archived evidence paths, case time slice). All imports resolve against the
    archived snapshot via sys.path and stay inside this branch."""
    from src.infrastructure.config import sha256_file
    from src.generator import fewshot
    from src.iteration import control, gbdt_evidence, runtime, transport_profile
    from src.iteration.materials import validation
    from src.infrastructure.storage import read_json
    from src.infrastructure.storage import write_once_json
    from src.llm import ChatClient
    needs_history = args.kind != 'features' and needs_history_memory(directory, args.kind)
    feature_module = snapshot_feature_module(snapshot, runtime)
    feature_validation = feature_module is not None
    receipt = {'schema': 1, 'kind': 'transport_timeout_floor',
               'operation': args.kind,
               'timeout_seconds': args.timeout_seconds, 'workers': args.workers,
               'snapshot_generation': 'fewshot_package_v1',
               'fewshot_package_sha256': sha256_file(Path(fewshot.__file__)),
               'material_validation': validation.MODE,
               'material_validation_sha256': sha256_file(Path(validation.__file__)),
               'history_feature_cache': HISTORY_FEATURE_CACHE_MODE,
               'history_feature_cache_target': 'fewshot.rank',
               'history_memory_lane': 'bounded_archive_slots_legacy_lock_v2',
               'history_memory_capacity': history_memory_capacity(),
               'history_memory_required': needs_history,
               'time_slice_seconds': args.time_slice_seconds,
               'preflight_cases': args.preflight_cases,
               'pending_case_order': 'unattempted_before_retries_v1' if args.unattempted_first else 'original',
               'time_slice_clock': 'first_operation_full_warmup_v2',
               'runtime': read_json(directory / 'runtime.json'),
               'launcher_sha256': sha256_file(Path(__file__)),
               'created_at': time.time(), 'pid': os.getpid()}
    write_once_json(directory / 'transport_overrides' / (uuid.uuid4().hex + '.json'), receipt)
    if args.kind == 'features':
        complete_saved_features(directory, args.feature_output, args.workers, generation='fewshot')
        return
    if args.kind == 'promotion':
        print('Frozen promotion: reusing saved results; all original adoption gates retained', flush=True)
        with history_memory_lane(directory, required=needs_history), archived_runtime_paths(runtime), \
                archived_gbdt_paths(gbdt_evidence, runtime):
            promote_saved(directory)
        return
    print(f'Frozen {args.kind} resume: request timeout floor={args.timeout_seconds:g}s; '
          'original requests and saved rows retained', flush=True)
    sys.argv = [str(snapshot / 'scripts/iterate_branches.py'), '--instance', args.instance,
                'worker', '--kind', args.kind, '--job', args.job, '--workers', str(args.workers)]
    if args.training_preflight_only:
        sys.argv.append('--training-preflight-only')
    try:
        profile = transport_profile.TransportProfile(directory / 'transport_profiles' / (uuid.uuid4().hex + '.json'),
            dict(job=args.job, kind=args.kind, workers=args.workers,
                 timeout_seconds=args.timeout_seconds, time_slice_seconds=args.time_slice_seconds,
                 preflight_cases=args.preflight_cases))
        material_validation_reuse = validation.verified_materials(profile=profile)
        feature_response_reuse = feature_response_cache_validation(feature_module) if feature_validation else nullcontext()
        with profile, profile.admission(history_memory_lane(directory, required=needs_history), 'history_lane_wait'), \
                worker_timeout_floor(ChatClient, args.timeout_seconds), \
                archived_runtime_paths(runtime), archived_gbdt_paths(gbdt_evidence, runtime), \
                history_feature_cache(fewshot.rank), feature_response_reuse, material_validation_reuse, \
                fewshot_profile_instrument(profile, fewshot), \
                case_time_slice(args.time_slice_seconds, profile=profile,
                                preflight_cases=args.preflight_cases,
                                unattempted_results=directory / 'cases.jsonl' if args.unattempted_first else None):
            runpy.run_path(sys.argv[0], run_name='__main__')
    except control.StopRequested as exc:
        if exc.reason != 'time_slice_complete':
            raise
        print('Time slice complete; all in-flight cases persisted; safe to resume', flush=True)
        raise SystemExit(75)


if __name__ == '__main__':
    main()
