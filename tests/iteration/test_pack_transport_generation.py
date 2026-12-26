"""Snapshot generation dispatch for pack_transport (design §2.3a)."""
import json
import sqlite3
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from src.infrastructure.config import ConfigError
from src.iteration import pack_transport, runtime
from test_leakage_guards import env as env


LEGACY_MANIFEST = {'files': {'src/generator/few_shot.py': 'ab' * 32}}
MODERN_MANIFEST = {'files': {'src/generator/fewshot/__init__.py': 'cd' * 32,
                             'src/iteration/materials/validation.py': 'ef' * 32}}


@pytest.fixture(autouse=True)
def bootstrap_environment(monkeypatch):
    monkeypatch.delenv('DH_ENV_FILE', raising=False)
    monkeypatch.delenv('OMP_NUM_THREADS', raising=False)
    # These tests isolate model/input adapters. Queue scheduling has its own
    # archived-driver integration coverage in test_history_queue.py.
    monkeypatch.setattr(pack_transport, 'history_queue_transport', lambda *args: nullcontext())


def write_manifest(snapshot, manifest):
    snapshot.mkdir(parents=True, exist_ok=True)
    (snapshot / 'manifest.json').write_text(json.dumps(manifest))
    return snapshot


@pytest.fixture
def archived_training_inputs(env, tmp_path):
    from src.data import judge_isolation
    from src.iteration.materials import validation
    directory = runtime.versions.PRIVATE / 'judge_training' / 'archived-inputs'
    directory.mkdir(parents=True)
    for path in runtime.training_material_paths(directory):
        path.write_text('material')
    lane = directory / 'memory_lane.json'
    lane.write_text('waiting')
    inputs = {str(path): runtime.sha256_file(path)
              for path in [*runtime.training_material_paths(directory), lane]}
    (directory / 'spec.json').write_text(json.dumps(dict(
        id=directory.name, kind='history_gbdt_training', inputs=inputs)))
    snapshot = tmp_path / 'snapshot'
    modules, files = [], {}
    for module in (runtime, validation, judge_isolation):
        relative = Path(module.__file__).relative_to(Path(pack_transport.__file__).parents[2])
        archived = snapshot / relative
        archived.parent.mkdir(parents=True, exist_ok=True)
        archived.write_bytes(Path(module.__file__).read_bytes())
        owner = ModuleType(module.__name__)
        owner.__dict__.update(module.__dict__)
        owner.__file__ = str(archived)
        modules.append(owner)
        files[str(relative)] = runtime.sha256_file(archived)
    write_manifest(snapshot, {'files': files})
    return snapshot, directory, modules


@pytest.mark.parametrize('failures', [1, 5])
def test_training_connection_transport_uses_existing_checkpoint_retry_limit(
        tmp_path, monkeypatch, failures):
    from src.iteration import training_operations as operations
    from src.judge import codex_transport
    from src.llm import LLMError
    attempts = []

    class Generator:
        def generate(self, case):
            attempts.append(case['case_id'])
            if len(attempts) <= failures:
                error = codex_transport.CodexTransportError(dict(
                    exit_code=1, signals=['stream_disconnected'],
                    terminal_signals=['stream_disconnected']))
                raise ConfigError('constrained retrieval failed') from error
            return {'replies': ['saved']}

    monkeypatch.setattr(operations, 'ReplyGenerator', Generator)
    monkeypatch.setattr(operations, 'status', lambda *args, **kwargs: None)
    original = Generator.generate
    completed = dict(status='ok', replies=['existing'], trace_ref='existing-trace')
    checkpoint = {'entries': {'existing': completed}}
    rows = [{'case_id': 'existing'}, {'case_id': 'pending'}]

    def execute(case):
        entry = {'trace_ref': f'trace-{len(attempts) + 1}'}
        try:
            Generator().generate(case)
            entry.update(status='ok', replies=['saved'])
        except LLMError as error:
            assert error.retryable
            entry.update(status='failed', error=str(error))
        return case['case_id'], entry

    with pack_transport.training_connection_transport('training', codex_transport):
        successful = operations._run_pending(tmp_path, 'generating', rows, [rows[1]], checkpoint,
            tmp_path / 'generations.json', execute, SimpleNamespace(check=lambda: None), 1)
    expected_attempts = min(failures + 1, 3)
    assert successful is (failures < 3)
    assert attempts == ['pending'] * expected_attempts
    assert checkpoint['entries']['existing'] is completed
    assert checkpoint['entries']['pending']['attempts'] == expected_attempts
    assert len(checkpoint['entries']['pending']['previous_traces']) == expected_attempts - 1
    assert Generator.generate is original
    assert json.loads((tmp_path / 'generations.json').read_text()) == checkpoint


@pytest.mark.parametrize('kind,cause', [
    ('training', None), ('training', 'material'), ('training', 'service'),
    ('experiment', 'connection'),
])
def test_training_connection_transport_preserves_fail_closed_errors(monkeypatch, kind, cause):
    from src.iteration import training_operations as operations
    from src.judge import codex_transport
    causes = {None: None, 'material': ConfigError('input changed'),
        'service': codex_transport.CodexTransportError(dict(
            exit_code=1, signals=['rate_limit', 'stream_disconnected'],
            terminal_signals=['rate_limit', 'stream_disconnected'])),
        'connection': codex_transport.CodexTransportError(dict(
            exit_code=1, signals=['stream_disconnected'],
            terminal_signals=['stream_disconnected']))}
    failure = ConfigError('constrained retrieval failed')

    class Generator:
        def generate(self):
            raise failure from causes[cause]

    monkeypatch.setattr(operations, 'ReplyGenerator', Generator)
    original = Generator.generate
    with pack_transport.training_connection_transport(kind, codex_transport):
        with pytest.raises(ConfigError) as caught:
            Generator().generate()
        assert caught.value is failure
    assert Generator.generate is original


def test_training_input_transport_restores_hooks_and_records_projection(archived_training_inputs):
    snapshot, directory, modules = archived_training_inputs
    archived, validation, isolation = modules
    original = archived.verify_inputs
    original_dependencies = validation.judge_dependencies
    original_spec = (directory / 'spec.json').read_bytes()
    (directory / 'memory_lane.json').write_text('released')
    with pytest.raises(RuntimeError, match='interrupted'):
        with pack_transport.training_input_transport(snapshot, *modules, directory):
            assert archived.verify_inputs.__globals__ is archived.__dict__
            assert validation.judge_dependencies.__globals__ is validation.__dict__
            assert isolation.generation_permits.__globals__ is isolation.__dict__
            assert len(archived.verify_inputs(json.loads(original_spec)['inputs'])) == 7
            raise RuntimeError('interrupted')
    assert archived.verify_inputs is original
    assert validation.judge_dependencies is original_dependencies
    assert (directory / 'spec.json').read_bytes() == original_spec
    receipt, = (directory / 'recall_transport_overrides').glob('*.json')
    record = json.loads(receipt.read_text())
    assert record['excluded_inputs'] == {
        str(directory / 'memory_lane.json'): json.loads(original_spec)['inputs'][str(directory / 'memory_lane.json')]}
    assert len(record['implementation']) == 3
    assert all(runtime.sha256_file(Path(path)) == expected for path, expected in record['implementation'].items())


@pytest.mark.parametrize('damage', ['foreign_module', 'tampered_module', 'clean_inputs',
                                  'wrong_study_id', 'foreign_owner'])
def test_training_input_transport_is_narrow(archived_training_inputs, damage):
    snapshot, directory, modules = archived_training_inputs
    archived = modules[0]
    original = archived.verify_inputs
    if damage == 'foreign_module':
        modules[2].__file__ = runtime.__file__
    elif damage == 'tampered_module':
        Path(modules[1].__file__).write_text('changed archive')
    elif damage in ('wrong_study_id', 'foreign_owner'):
        spec_path = directory / 'spec.json'
        spec = json.loads(spec_path.read_text())
        if damage == 'wrong_study_id':
            spec['id'] = 'different-study'
        else:
            other = directory.with_name('foreign-owner')
            other.mkdir()
            inputs = {}
            for name in spec['inputs']:
                target = other / Path(name).name
                target.write_bytes(Path(name).read_bytes())
                inputs[str(target)] = runtime.sha256_file(target)
            spec['inputs'] = inputs
            (other / 'spec.json').write_text(json.dumps({**spec, 'id': other.name}))
        spec_path.write_text(json.dumps(spec))
        with pytest.raises(ConfigError, match='owning study|another study'):
            with pack_transport.training_input_transport(snapshot, *modules, directory):
                pytest.fail('foreign study transport entered')
        assert archived.verify_inputs is original
        assert not (directory / 'recall_transport_overrides').exists()
        return
    else:
        spec_path = directory / 'spec.json'
        spec = json.loads(spec_path.read_text())
        spec['inputs'].pop(str(directory / 'memory_lane.json'))
        spec_path.write_text(json.dumps(spec))
        with pack_transport.training_input_transport(snapshot, *modules, directory):
            assert archived.verify_inputs is original
        assert not (directory / 'recall_transport_overrides').exists()
        return
    with pytest.raises(ConfigError, match='authenticated archive modules'):
        with pack_transport.training_input_transport(snapshot, *modules, directory):
            pytest.fail('unauthenticated transport entered')
    assert archived.verify_inputs is original


def test_snapshot_generation_classifies_legacy_and_modern(tmp_path):
    legacy = write_manifest(tmp_path / 'legacy', LEGACY_MANIFEST)
    modern = write_manifest(tmp_path / 'modern', MODERN_MANIFEST)
    assert pack_transport.snapshot_generation(legacy, runtime) == 'few_shot'
    assert pack_transport.snapshot_generation(modern, runtime) == 'fewshot'


@pytest.mark.parametrize('package', ('fewshot_ranker', 'fewshot'))
def test_snapshot_scoring_hooks_follow_authenticated_manifest(tmp_path, package):
    path = 'src/generator/' + package + '/supplemental.py'
    snapshot = write_manifest(tmp_path, {'files': {path: 'ab' * 32}})
    assert pack_transport.snapshot_feature_module(snapshot, runtime) == 'src.generator.' + package + '.supplemental'


def test_snapshot_scoring_ignores_unlisted_files_and_rejects_mixed_manifest(tmp_path):
    snapshot = write_manifest(tmp_path, {'files': {}})
    path = snapshot / 'src/generator/fewshot/supplemental.py'
    path.parent.mkdir(parents=True)
    path.write_text('not authenticated')
    assert pack_transport.snapshot_feature_module(snapshot, runtime) is None
    write_manifest(snapshot, {'files': {
        'src/generator/fewshot/supplemental.py': 'ab' * 32,
        'src/generator/fewshot_ranker/supplemental.py': 'cd' * 32}})
    with pytest.raises(ConfigError, match='mixed implementations'):
        pack_transport.snapshot_feature_module(snapshot, runtime)


@pytest.mark.parametrize('manifest', ({}, {'files': []}))
def test_snapshot_scoring_rejects_invalid_manifest(tmp_path, manifest):
    snapshot = write_manifest(tmp_path, manifest)
    with pytest.raises(ConfigError, match='cannot classify snapshot scoring'):
        pack_transport.snapshot_feature_module(snapshot, runtime)


def test_modern_dispatch_calls_authenticated_archive_driver(tmp_path, monkeypatch):
    events = []
    driver = SimpleNamespace(_run_modern=lambda *args: events.append('archived_worker'))
    monkeypatch.setattr(pack_transport, 'load_external_module', lambda name, path:
                        events.append(('archive_load', path)) or driver)
    monkeypatch.setattr(pack_transport, 'install_judge_transport', lambda *args:
                        events.append('transport_installed'))
    monkeypatch.setattr(pack_transport, 'install_modern_recall_transport', lambda *args:
                        events.append('recall_installed'))
    monkeypatch.setattr(pack_transport, '_run_modern', lambda *args: pytest.fail('not live worker'))
    pack_transport.dispatch_worker(SimpleNamespace(kind='pack', timeout_seconds=300), tmp_path, tmp_path / 'job', 'fewshot')
    assert events == [('archive_load', tmp_path / 'src/iteration/pack_transport.py'),
                      'transport_installed', 'recall_installed', 'archived_worker']


@pytest.mark.parametrize('rejected', [False, True])
def test_modern_promotion_dispatch_scopes_material_reuse_around_archive_driver(
        tmp_path, monkeypatch, rejected):
    events = []

    @contextmanager
    def materials(snapshot, *, generation):
        assert snapshot == tmp_path and generation == 'fewshot'
        events.append('reuse_enter')
        try:
            yield
        finally:
            events.append('reuse_exit')

    def run(*args):
        events.append('archived_promotion')
        if rejected:
            raise ConfigError('original adoption gate rejected')
        return 'adopted'

    driver = SimpleNamespace(_run_modern=run)
    monkeypatch.setattr(pack_transport, 'load_external_module', lambda *args: driver)
    monkeypatch.setattr(pack_transport, 'install_judge_transport', lambda *args: None)
    monkeypatch.setattr(pack_transport, 'needs_history_memory', lambda *args: False)
    monkeypatch.setattr(pack_transport, 'promotion_materials', materials)
    monkeypatch.setattr(pack_transport, '_run_modern', lambda *args: pytest.fail('not live worker'))
    args = SimpleNamespace(kind='promotion', timeout_seconds=300)
    outcome = pytest.raises(ConfigError, match='original adoption gate') if rejected else nullcontext()
    with outcome:
        assert pack_transport.dispatch_worker(args, tmp_path, tmp_path / 'job', 'fewshot') == 'adopted'
    assert events == ['reuse_enter', 'archived_promotion', 'reuse_exit']


@pytest.mark.parametrize('manifest', [MODERN_MANIFEST, LEGACY_MANIFEST])
def test_promotion_material_reuse_requires_authenticated_validation(tmp_path, manifest):
    snapshot = write_manifest(tmp_path, manifest)
    with pytest.raises(ConfigError, match='authenticated archive validation'):
        with pack_transport.promotion_materials(snapshot):
            pytest.fail('must not adopt using validation outside the archive')


@pytest.mark.parametrize('mode', [None, 'jev_mlx', 'jev_joint_mlx', 'pairwise_llm'])
def test_default_modern_worker_installs_provenance_and_preserves_timeouts(tmp_path, monkeypatch, mode):
    from src.judge import codex_transport, corrected, judge
    from src.iteration import versions
    if mode:
        (tmp_path / 'job').mkdir()
        (tmp_path / 'job/spec.json').write_text(json.dumps(dict(
            kind='gen_ab', judge_ref='j-local', trigger_preflight=False)))
        monkeypatch.setattr(versions, 'judge_dir', lambda ref: dict(config=dict(mode=mode)))
    monkeypatch.setattr(judge, '_build_judge', judge._build_judge)
    from src.iteration.runtime_auth import file_digest
    original_init = type('Client', (), {'__init__': lambda self: None}).__init__
    client = type('FrozenClient', (), {'__init__': original_init})
    target = tmp_path / 'src/judge/corrected.py'
    target.parent.mkdir(parents=True)
    target.write_text('authenticated = True\n')
    driver_path = tmp_path / 'src/iteration/pack_transport.py'
    driver_path.parent.mkdir(parents=True)
    driver_path.write_text('authenticated = True\n')
    monkeypatch.setattr(corrected, '__file__', str(target))
    monkeypatch.setattr(corrected, 'subprocess', SimpleNamespace())
    monkeypatch.setattr(corrected, 'CodexJudgeClient', type('IsolatedClient', (corrected.CodexJudgeClient,), {}))
    monkeypatch.setattr(corrected.cache, '_CODE_DIGEST_ALIASES', dict(corrected.cache._CODE_DIGEST_ALIASES))
    monkeypatch.setattr(codex_transport, 'install', codex_transport.install)
    monkeypatch.setattr(pack_transport, 'install_modern_recall_transport', lambda *args: None)

    def run(args, snapshot, directory):
        assert corrected.subprocess._provenance == {
            'bootstrap_sha256': file_digest(pack_transport.__file__),
            'archive_driver_sha256': file_digest(driver_path),
            'snapshot_bytecode_policy': 'empty_external_cache_prefix_v1',
            'runtime_ref': tmp_path.name}
        assert corrected.subprocess._receipt_directory == directory / 'codex_transport_overrides'
        installed = corrected.subprocess
        codex_transport.install()
        assert corrected.subprocess is installed
        assert installed._diagnostic_directory == directory / 'codex_transport_failures'
        with pytest.raises(RuntimeError, match='diagnostic directory'):
            codex_transport.install(diagnostic_directory=directory / 'other')
        with driver.timeout_floor(client, args.timeout_seconds):
            assert client.__init__ is original_init
        return 'default-worker'

    driver = SimpleNamespace(__file__=str(driver_path), _run_modern=run)
    original_load = pack_transport.load_external_module
    preflights = []

    def load(name, path):
        if path == driver_path:
            return driver
        module = original_load(name, path)
        if name == '_digital_human_codex_transport':
            monkeypatch.setattr(module, 'settings', lambda: preflights.append('checked'))
        return module

    monkeypatch.setattr(pack_transport, 'load_external_module', load)
    args = SimpleNamespace(kind='experiment' if mode else 'pack', timeout_seconds=0)
    assert pack_transport.dispatch_worker(args, tmp_path, tmp_path / 'job', 'fewshot') == 'default-worker'
    assert preflights == ([] if mode in ('jev_mlx', 'jev_joint_mlx') else ['checked'])


def test_transport_preflight_stops_before_archived_worker(tmp_path, monkeypatch):
    driver = SimpleNamespace(_run_modern=lambda *args: pytest.fail('worker must not start'))

    def preflight():
        raise RuntimeError('transport configuration unavailable')

    adapter = SimpleNamespace(settings=preflight,
        install=lambda *args, **kwargs: pytest.fail('transport must not install'))
    monkeypatch.setattr(pack_transport, 'load_external_module', lambda name, path:
                        adapter if name == '_digital_human_codex_transport' else driver)
    monkeypatch.setattr(pack_transport, 'install_modern_recall_transport', lambda *args:
                        pytest.fail('retrieval preparation must not start'))
    with pytest.raises(RuntimeError, match='transport configuration unavailable'):
        pack_transport.dispatch_worker(SimpleNamespace(kind='pack', timeout_seconds=0), tmp_path,
                                       tmp_path / 'job', 'fewshot')


def test_saved_reply_judge_resume_does_not_install_live_recall_adapter(tmp_path, monkeypatch):
    directory = tmp_path / 'job'
    directory.mkdir()
    (directory / 'spec.json').write_text(json.dumps({'kind': 'judge_eval'}))
    events = []
    driver = SimpleNamespace(_run_modern=lambda *args: events.append('archived_worker'))
    monkeypatch.setattr(pack_transport, 'load_external_module', lambda *args: driver)
    monkeypatch.setattr(pack_transport, 'install_judge_transport',
                        lambda *args: events.append('judge_transport'))
    monkeypatch.setattr(pack_transport, 'install_modern_judge_input_transport',
                        lambda *args: events.append('judge_input_transport'))
    monkeypatch.setattr(pack_transport, 'blind_order_transport', lambda *args: nullcontext())
    monkeypatch.setattr(pack_transport, 'install_modern_recall_transport',
                        lambda *args: pytest.fail('saved replies do not retrieve history'))
    monkeypatch.delenv('DH_LLM_DIRECT_HOSTS', raising=False)
    pack_transport.dispatch_worker(SimpleNamespace(kind='experiment', timeout_seconds=0),
                                   tmp_path, directory, 'fewshot')
    assert events == ['judge_transport', 'judge_input_transport', 'archived_worker']


@pytest.mark.parametrize('kind', ['identity_feature_gbdt_v1', 'wiki_search_gbdt_v1'])
def test_saved_reply_training_installs_reuse_without_history_admission(tmp_path, monkeypatch, kind):
    directory = tmp_path / 'job'
    directory.mkdir()
    (directory / 'proposal.json').write_text(json.dumps({'kind': kind}))
    assert not pack_transport.needs_history_memory(directory, 'training')
    events = []
    driver = SimpleNamespace(_run_modern=lambda *args: events.append('archived_worker'))
    monkeypatch.setattr(pack_transport, 'load_external_module', lambda *args: driver)
    monkeypatch.setattr(pack_transport, 'install_judge_transport',
                        lambda *args: events.append('judge_transport'))
    monkeypatch.setattr(pack_transport, 'install_modern_recall_transport',
                        lambda *args: events.append('training_reuse_transport'))
    monkeypatch.setattr(pack_transport, 'install_modern_judge_input_transport',
                        lambda *args: pytest.fail('training requires the training adapters'))
    monkeypatch.delenv('DH_LLM_DIRECT_HOSTS', raising=False)
    pack_transport.dispatch_worker(SimpleNamespace(kind='training', timeout_seconds=360),
                                   tmp_path, directory, 'fewshot')
    assert events == ['judge_transport', 'training_reuse_transport', 'archived_worker']
    assert not pack_transport.needs_history_memory(directory, 'training')


def test_snapshot_generation_accepts_legacy_nested_prefix(tmp_path):
    nested = write_manifest(tmp_path / 'nested',
                            {'files': {'src/digital_human/generator/few_shot.py': 'ab' * 32}})
    assert pack_transport.snapshot_generation(nested, runtime) == 'few_shot'


@pytest.mark.parametrize('manifest', [
    {'files': {'src/generator/few_shot.py': 'ab' * 32, 'src/generator/fewshot/__init__.py': 'cd' * 32}},
    {'files': {'src/generator/other.py': 'ab' * 32}},
    {},
])
def test_snapshot_generation_rejects_ambiguous_or_missing(tmp_path, manifest):
    snapshot = write_manifest(tmp_path / str(abs(hash(json.dumps(manifest, sort_keys=True)))), manifest)
    with pytest.raises(ConfigError, match='cannot classify snapshot generation'):
        pack_transport.snapshot_generation(snapshot, runtime)


def test_snapshot_generation_rejects_absent_manifest(tmp_path):
    with pytest.raises(ConfigError, match='cannot classify snapshot generation'):
        pack_transport.snapshot_generation(tmp_path, runtime)


class DummyProfile:
    def __init__(self):
        self.spans = []
        self.admitted = []
        self.records = []

    def record(self, name, seconds, **kwargs):
        self.records.append((name, seconds))

    @contextmanager
    def span(self, name):
        self.spans.append(name)
        yield

    def admission(self, context, name='request_admission'):
        self.admitted.append(name)
        return context

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def approval_pool(tmp_path, *, row_count=2, frozen=True):
    from src.generator.fewshot.prepare import PreparedPool

    sources = SimpleNamespace(checks=0, validations=0, changed=False)

    def check():
        sources.checks += 1
        if sources.changed:
            raise ConfigError('source changed')

    def validate(row, *, example):
        assert example is True
        sources.validations += 1

    sources.check = check
    sources.validate = validate
    pool = PreparedPool(tmp_path / 'examples.jsonl')
    pool.history_sources = sources
    pool.examples_sha256 = 'pool-hash'
    pool.report = dict(review_status='approved', examples_sha256='pool-hash')
    pool._rows = [dict(id=str(index), source_provenance='explicit_human_marker')
                  for index in range(row_count)]
    if frozen:
        pool._freeze()
    return pool, sources


@pytest.mark.parametrize('row_count', [1, 64])
def test_prepared_approval_reuses_rows_but_keeps_source_watch(tmp_path, row_count):
    from src.generator import fewshot

    pool, sources = approval_pool(tmp_path, row_count=row_count)
    original = fewshot.PreparedPool.is_approved
    profile = DummyProfile()
    with pack_transport.prepared_approval_transport(fewshot, profile=profile):
        assert pool.is_approved()
        # Live pools validate rows during initialization; approval only watches sources.
        assert sources.validations == 0
        initial_checks = sources.checks
        for attempt in range(3):
            assert pool.is_approved()
        assert sources.validations == 0
        assert sources.checks == initial_checks + 3
        assert profile.records == [('history_pool_approval_reused', 0.0)] * 3
        sources.changed = True
        with pytest.raises(ConfigError, match='source changed'):
            pool.is_approved()
    assert fewshot.PreparedPool.is_approved is original


@pytest.mark.parametrize('field,value', [
    ('review_status', 'pending'), ('examples_sha256', 'different-hash'),
])
def test_prepared_approval_rechecks_changed_report(tmp_path, field, value):
    from src.generator import fewshot

    pool, sources = approval_pool(tmp_path)
    with pack_transport.prepared_approval_transport(fewshot):
        assert pool.is_approved()
        previous = pool.report[field]
        pool.report[field] = value
        assert not pool.is_approved()
        pool.report[field] = previous
        assert pool.is_approved()
        assert sources.validations == 0


def test_prepared_approval_never_caches_mutable_pool(tmp_path):
    from src.generator import fewshot

    pool, sources = approval_pool(tmp_path, frozen=False)
    with pack_transport.prepared_approval_transport(fewshot):
        assert pool.is_approved()
        pool._rows[0]['source_provenance'] = 'untrusted'
        assert not pool.is_approved()
        assert sources.validations == 0


def main_argv(snapshot, instance, job='synthetic', kind='experiment'):
    return ['pack_transport', '--snapshot', str(snapshot), '--instance', instance,
            '--job', job, '--kind', kind, '--workers', '1', '--timeout-seconds', '300']


def test_main_authenticates_before_snapshot_imports(tmp_path, monkeypatch):
    snapshot = tmp_path / 'untrusted'
    original_path = list(sys.path)
    monkeypatch.setattr(sys, 'argv', main_argv(snapshot, 'demo'))
    monkeypatch.setattr(pack_transport, 'authenticate_snapshot', lambda path:
                        (_ for _ in ()).throw(ValueError('untrusted archive')))
    monkeypatch.setattr(pack_transport, 'dispatch_worker', lambda *args:
                        pytest.fail('must reject before executing archive'))
    with pytest.raises(ValueError, match='untrusted archive'):
        pack_transport.main()
    assert sys.path == original_path


def prepare_main(monkeypatch, env, tmp_path, snapshot, argv):
    import faulthandler
    from src.iteration import jobs
    from src.infrastructure.storage import write_json
    directory = env.root / 'experiments/synthetic'
    monkeypatch.setenv('DH_INSTANCES_ROOT', str(env.root.parent))
    write_json(directory / 'spec.json', {'kind': 'gen_ab'})
    write_json(directory / 'runtime.json', {'frozen': 'unchanged'})
    monkeypatch.setattr(jobs, 'directory', lambda job: directory)
    monkeypatch.setattr(runtime, 'verify', lambda path: snapshot)
    monkeypatch.setattr(runtime, 'require_current', lambda path: None)
    monkeypatch.setattr(pack_transport, 'authenticate_snapshot', lambda path: None)
    monkeypatch.setattr(pack_transport, 'snapshot_source_imports', nullcontext)
    budget = SimpleNamespace(limited=lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(pack_transport, 'load_external_module', lambda name, path:
                        budget if name == '_digital_human_worker_budget' else pack_transport)
    monkeypatch.setattr(pack_transport, 'install_judge_transport', lambda *args: None)
    monkeypatch.setattr(pack_transport, 'install_modern_recall_transport', lambda *args: None)
    monkeypatch.setattr(pack_transport, 'trigger_transport', lambda *args: nullcontext())
    monkeypatch.setattr(faulthandler, 'enable', lambda: None)
    monkeypatch.setattr(sys, 'path', sys.path.copy())
    monkeypatch.setattr(sys, 'argv', argv)
    return directory


@pytest.mark.parametrize('valid_inputs', [False, True])
def test_main_resumes_only_after_verifying_frozen_inputs(env, tmp_path, monkeypatch, valid_inputs):
    from src.iteration import control
    snapshot = write_manifest(tmp_path / 'snap', MODERN_MANIFEST)
    argv = main_argv(snapshot, env.root.name) + [
        '--resume', '--wall-clock-seconds', '600', '--time-slice-seconds', '600', '--retain-failed']
    directory = prepare_main(monkeypatch, env, tmp_path, snapshot, argv)
    calls = []

    def require_current(path):
        assert path == directory
        calls.append('verified')
        if not valid_inputs:
            raise ValueError('changed frozen inputs')

    def dispatch(args, snapshot_arg, directory_arg, generation):
        assert snapshot_arg == snapshot and directory_arg == directory
        assert args.wall_clock_seconds == args.time_slice_seconds == 600
        assert args.retain_failed
        calls.append('dispatch')

    monkeypatch.setattr(runtime, 'require_current', require_current)
    monkeypatch.setattr(control, 'resume', lambda path: calls.append(('resume', path)))
    monkeypatch.setattr(pack_transport, 'dispatch_worker', dispatch)
    if valid_inputs:
        pack_transport.main()
        assert calls == ['verified', ('resume', directory), 'dispatch']
    else:
        with pytest.raises(ValueError, match='changed frozen inputs'):
            pack_transport.main()
        assert calls == ['verified']


def test_main_rejects_resume_for_non_experiment_before_authentication(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, 'argv', main_argv(tmp_path, 'demo', kind='training') + ['--resume'])
    monkeypatch.setattr(pack_transport, 'authenticate_snapshot', lambda path:
                        pytest.fail('invalid resume must not authenticate or execute an archive'))
    with pytest.raises(SystemExit) as stopped:
        pack_transport.main()
    assert stopped.value.code == 2


def test_main_dispatches_legacy_manifest_to_legacy_runner(env, tmp_path, monkeypatch):
    snapshot = write_manifest(tmp_path / 'snap', LEGACY_MANIFEST)
    argv = main_argv(snapshot, env.root.name)
    directory = prepare_main(monkeypatch, env, tmp_path, snapshot, argv)
    calls = []
    monkeypatch.setattr(pack_transport, '_run_legacy',
                        lambda *args: calls.append(('legacy', args)))
    monkeypatch.setattr(pack_transport, '_run_modern',
                        lambda *args: pytest.fail('legacy manifest must not run the modern branch'))
    pack_transport.main()
    kind, (args, snap, directory_arg) = calls[0]
    assert kind == 'legacy' and snap == snapshot and directory_arg == directory
    assert args.job == 'synthetic' and args.kind == 'experiment'


def test_main_dispatches_modern_manifest_without_importing_few_shot(env, tmp_path, monkeypatch):
    snapshot = write_manifest(tmp_path / 'snap', MODERN_MANIFEST)
    argv = main_argv(snapshot, env.root.name)
    directory = prepare_main(monkeypatch, env, tmp_path, snapshot, argv)
    real_import = __import__

    def guarding_import(name, *args, **kwargs):
        fromlist = kwargs.get('fromlist') or (args[2] if len(args) > 2 else ())
        if name == 'src.generator.few_shot' or (name == 'src.generator'
                                                and 'few_shot' in (fromlist or ())):
            raise AssertionError('modern branch must not import few_shot')
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr('builtins.__import__', guarding_import)
    from src.generator import fewshot
    from src.iteration import transport_profile
    from src.iteration.materials import validation
    reuse = DummyProfile()
    profile = DummyProfile()
    entered = []
    monkeypatch.setattr(validation, 'verified_materials',
                        lambda **kwargs: entered.append(('materials', kwargs)) or contextmanager(lambda: (yield))())
    monkeypatch.setattr(transport_profile, 'TransportProfile', lambda *args, **kwargs: profile)
    monkeypatch.setattr(pack_transport, 'history_memory_lane',
                        lambda output, **kwargs: contextmanager(lambda: (yield))())
    monkeypatch.setattr(pack_transport, 'timeout_floor',
                        lambda client, seconds: contextmanager(lambda: (yield))())
    monkeypatch.setattr(pack_transport, 'archived_runtime_paths',
                        lambda module: contextmanager(lambda: (yield))())
    monkeypatch.setattr(pack_transport, 'archived_gbdt_paths',
                        lambda module, rt: contextmanager(lambda: (yield))())
    monkeypatch.setattr(pack_transport, 'case_time_slice',
                        lambda seconds, **kwargs: contextmanager(lambda: (yield))())
    original_retrieve = fewshot.RecallSession.retrieve
    executed = []

    def run_worker(path, **kwargs):
        assert path == str(snapshot / 'scripts/iterate_branches.py')
        assert fewshot.RecallSession.retrieve is not original_retrieve
        assert entered and entered[0][1]['profile'] is profile
        assert profile.admitted == ['history_lane_wait']
        executed.append(True)

    monkeypatch.setattr(pack_transport.runpy, 'run_path', run_worker)
    pack_transport.main()
    assert executed == [True]
    assert fewshot.RecallSession.retrieve is original_retrieve
    receipt, = [json.loads(path.read_text())
                for path in (directory / 'transport_overrides').glob('*.json')]
    assert receipt['snapshot_generation'] == 'fewshot_package_v1'
    assert receipt['operation'] == 'experiment'
    assert receipt['runtime'] == {'frozen': 'unchanged'}
    assert receipt['history_memory_required'] is True


@pytest.mark.parametrize('with_sparse_filter', [False, True])
def test_fewshot_profile_instrument_times_and_restores(with_sparse_filter):
    from src.infrastructure import tracing

    class FakeMemoryEngine:
        def excluded_ids(self):
            return set()

        def term_features(self):
            return None

    class FakeIndexedEngine:
        def excluded_ids(self):
            return set()

        def term_features(self):
            return {}

    class FakeSession:
        _engine = FakeMemoryEngine()

        def is_approved(self):
            return True

        def retrieve(self):
            self._engine.excluded_ids()
            self._candidate_rows()
            if with_sparse_filter:
                self._sparse_candidates()
            self._engine.term_features()
            fake.rank.score_and_select()
            return 'rows'

        def _candidate_rows(self):
            return 'candidates'

        def _sparse_candidates(self):
            return 'sparse candidates'

        def render_selected(self, rows):
            return rows

    if not with_sparse_filter:
        del FakeSession._sparse_candidates
    fake = SimpleNamespace(RecallSession=FakeSession, InMemoryRecallEngine=FakeMemoryEngine,
                           SqliteIndexedRecallEngine=FakeIndexedEngine,
                           rank=SimpleNamespace(score_and_select=lambda: 'rows'))
    owners = [(FakeSession, name) for name in ('is_approved', 'retrieve', 'render_selected', '_candidate_rows')]
    if with_sparse_filter:
        owners.append((FakeSession, '_sparse_candidates'))
    owners.extend((engine, name) for engine in (FakeMemoryEngine, FakeIndexedEngine)
                  for name in ('excluded_ids', 'term_features'))
    owners.append((fake.rank, 'score_and_select'))
    originals = [(owner, name, getattr(owner, name)) for owner, name in owners]
    original_step = tracing.step
    profile = DummyProfile()
    with pack_transport.fewshot_profile_instrument(profile, fake):
        assert FakeSession().retrieve() == 'rows'
        assert FakeSession().render_selected('rows') == 'rows'
        assert FakeSession().is_approved() is True
        with tracing.step('llm', {'body': {'model': 'same'}}) as event:
            assert event['request'] == {'body': {'model': 'same'}}
        assert event['status'] == 'ok'
        with pytest.raises(ValueError, match='same error'):
            with tracing.step('codex', {}) as failed_event:
                raise ValueError('same error')
        assert failed_event['status'] == 'failed'
        with tracing.step('other', {}):
            pass
    assert profile.spans == ['retrieval_compute', 'retrieval_excluded_ids', 'retrieval_candidate_selection'] + (
        ['retrieval_sparse_selection'] if with_sparse_filter else []
    ) + ['retrieval_term_features', 'retrieval_rank', 'retrieval_render', 'history_pool_approval',
         'model_llm', 'model_codex']
    assert profile.records == [('recall_engine_FakeMemoryEngine', 0.0)]
    assert tracing.step is original_step
    assert all(getattr(owner, name) is original for owner, name, original in originals)


@pytest.mark.parametrize('owner_name,method,metric', [

    ('InMemoryRecallEngine', 'excluded_ids', 'retrieval_excluded_ids'),
    ('SqliteIndexedRecallEngine', 'excluded_ids', 'retrieval_excluded_ids'),
    ('InMemoryRecallEngine', 'term_features', 'retrieval_term_features'),
    ('SqliteIndexedRecallEngine', 'term_features', 'retrieval_term_features'),
    ('rank', 'score_and_select', 'retrieval_rank'),
])
def test_fewshot_profile_substage_errors_preserve_failure_and_restore(monkeypatch, owner_name, method, metric):
    from src.generator import fewshot

    owner = getattr(fewshot, owner_name)

    def fail():
        raise ValueError('original substage error')

    monkeypatch.setattr(owner, method, fail)
    profile = DummyProfile()
    with pytest.raises(ValueError, match='original substage error'):
        with pack_transport.fewshot_profile_instrument(profile, fewshot):
            getattr(owner, method)()
    assert profile.spans == [metric]
    assert getattr(owner, method) is fail


@pytest.mark.parametrize('module_name,owner_name,method,metric', [
    ('src.generator.generator', 'ReplyGenerator', '_check_sources', 'generation_source_check'),
    ('src.generator.generator', 'ReplyGenerator', '_check_request_sources', 'generation_request_source_check'),
    ('src.iteration.materials.seals', 'RunSeal', '__init__', 'material_seal_capture'),
    ('src.iteration.materials.seals', 'RunSeal', 'check', 'material_seal_check'),
    ('src.iteration.materials.seals', 'MaterialSeal', '__init__', 'material_source_capture'),
    ('src.iteration.materials.seals', 'MaterialSeal', 'check', 'material_source_check'),
    ('src.iteration.materials.seals', 'MaterialSeal', '_stamps', 'material_directory_stamps'),
    ('src.iteration.runtime', None, 'evidence_path', 'evidence_path_resolve'),
    ('src.generator.history_sources', 'HistorySources', 'check', 'history_source_stamp_check'),
    ('src.iteration.control', None, 'check', 'control_check'),
    ('src.generator.fewshot.learned_selection', 'LearnedSelector', 'select', 'learned_selection'),
    ('src.generator.fewshot.learned_selection', 'LearnedSelector', 'tasks', 'learned_feature_tasks'),
    ('src.generator.fewshot.extraction', None, 'extract_one', 'learned_feature_extract'),
    ('src.generator.fewshot.extraction', None, 'cached', 'learned_feature_cache_read'),
    ('src.generator.fewshot.supplemental', None, 'extract_one', 'learned_supplemental_extract'),
    ('src.generator.fewshot.supplemental', None, 'cached', 'learned_supplemental_cache_read'),
])
@pytest.mark.parametrize('failed', [False, True])
def test_fewshot_profile_covers_source_and_learned_stages(monkeypatch, module_name, owner_name,
                                                        method, metric, failed):
    from importlib import import_module
    from src.generator import fewshot

    module = import_module(module_name)
    owner = getattr(module, owner_name) if owner_name else module
    calls = []

    def original(*args, **kwargs):
        calls.append((args, kwargs))
        if failed:
            raise ValueError('source or feature failure')
        return 'unchanged'

    monkeypatch.setattr(owner, method, original)
    profile = DummyProfile()
    with pack_transport.fewshot_profile_instrument(profile, fewshot):
        if failed:
            with pytest.raises(ValueError, match='source or feature failure'):
                getattr(owner, method)('same', option=True)
        else:
            assert getattr(owner, method)('same', option=True) == 'unchanged'
    assert calls == [(('same',), {'option': True})]
    assert profile.spans == [metric]
    assert getattr(owner, method) is original


@pytest.mark.parametrize('ownership_state', ['available', 'absent', 'incomplete'])
def test_generation_workers_initialize_optional_archived_judge(monkeypatch, ownership_state):
    import threading

    imported = []
    original_import = pack_transport.importlib.import_module
    original_find = pack_transport.importlib.util.find_spec

    def find_spec(name, *args, **kwargs):
        if name == 'src.judge.ownership':
            return None if ownership_state == 'absent' else SimpleNamespace()
        return original_find(name, *args, **kwargs)

    def import_module(name, *args, **kwargs):
        if name == 'src.judge.ownership':
            assert threading.current_thread() is threading.main_thread()
            imported.append(name)
            return (SimpleNamespace(OwnershipJudge=object)
                    if ownership_state == 'available' else SimpleNamespace())
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(pack_transport.importlib.util, 'find_spec', find_spec)
    monkeypatch.setattr(pack_transport.importlib, 'import_module', import_module)
    if ownership_state == 'incomplete':
        with pytest.raises(ConfigError, match=r'src.judge.ownership.OwnershipJudge'):
            pack_transport.initialize_generation_workers()
    else:
        pack_transport.initialize_generation_workers()
    assert imported == ([] if ownership_state == 'absent' else ['src.judge.ownership'])


def test_modern_recall_transport_records_and_restores_authenticated_hooks(tmp_path, monkeypatch):
    import threading
    from src.generator import disk_history, fewshot
    from src.generator.fewshot import learned_selection, shared_history
    from src.iteration import training_operations
    from src.iteration.runtime_auth import file_digest

    paths = [tmp_path / 'src/generator/fewshot/__init__.py',
             tmp_path / 'src/generator/fewshot/shared_history.py',
             tmp_path / 'src/iteration/pack_transport.py',
             tmp_path / 'src/generator/fewshot/learned_selection.py',
             tmp_path / 'src/generator/disk_history.py']
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('authenticated = True\n')
    operations_path = tmp_path / 'src/iteration/training_operations.py'
    operations_path.write_bytes(Path(training_operations.__file__).read_bytes())
    paths.append(operations_path)
    (tmp_path / 'manifest.json').write_text(json.dumps({'files': {
        str(path.relative_to(tmp_path)): file_digest(path) for path in paths}}))
    monkeypatch.setattr(training_operations, '__file__', str(operations_path))
    monkeypatch.setattr(fewshot, '__file__', str(paths[0]))
    monkeypatch.setattr(shared_history, '__file__', str(paths[1]))
    monkeypatch.setattr(learned_selection, '__file__', str(paths[3]))
    monkeypatch.setattr(disk_history, '__file__', str(paths[4]))
    driver = SimpleNamespace(__file__=str(paths[2]))
    original_retrieve = shared_history.PinnedRetriever.retrieve
    original_session = fewshot.RecallSession.retrieve
    original_approval = fewshot.PreparedPool.is_approved
    original_query = disk_history.BoundedReader.query
    original_getitem = disk_history.Chat.__getitem__
    from src.generator import history_sources
    original_sources = history_sources.HistorySources.__init__
    directory = tmp_path / 'job'
    archive_bytes = {path: path.read_bytes() for path in paths}
    initialized = []
    original_initialize = pack_transport.initialize_generation_workers

    def initialize():
        assert threading.current_thread() is threading.main_thread()
        original_initialize()
        initialized.append(True)

    monkeypatch.setattr(pack_transport, 'initialize_generation_workers', initialize)
    pack_transport.install_modern_recall_transport(tmp_path, directory, driver)
    receipt, = [json.loads(path.read_text())
                for path in (directory / 'recall_transport_overrides').glob('*.json')]
    reuse = pack_transport.live_retrieval_cache()
    assert receipt['runtime_ref'] == tmp_path.name
    assert receipt['recall_reuse_sha256'] == file_digest(reuse.__file__)
    assert receipt['archive_driver_sha256'] == file_digest(paths[2])
    assert receipt['capacity'] == reuse.CAPACITY
    assert receipt['approval_policy'] == 'full_once_per_frozen_pool_direct_source_checks_v1'
    assert receipt['training_history_policy'] == 'shared_approved_archive_pool_per_generation_batch_v1'
    assert receipt['worker_dependencies'] == 'generation_and_judge_dependencies_initialized_before_threads_v3'
    assert receipt['max_bytes'] == reuse.MAX_BYTES
    assert receipt['learned_source_check_override'] is False
    assert receipt['evidence_watch_policy'] == 'full_provenance_at_entry_direct_inputs_at_effect_boundaries_v4'
    source_reader = pack_transport.live_disk_source_reads()
    assert receipt['history_source_reads'] == source_reader.MODE
    assert receipt['history_source_reads_sha256'] == file_digest(source_reader.__file__)
    assert receipt['history_feature_cache'] == pack_transport.HISTORY_FEATURE_CACHE_MODE
    assert receipt['history_source_storage'] == 'authenticated_source_offsets_build_or_reuse_v2'
    assert receipt['archived_learned_selection_sha256'] == file_digest(paths[3])
    assert Path(reuse.__file__).name == 'recall_cache.py'
    with pytest.raises(ValueError, match='restore'):
        with driver.fewshot_profile_instrument(DummyProfile(), fewshot):
            assert initialized == [True]
            assert shared_history.PinnedRetriever.retrieve is not original_retrieve
            assert fewshot.RecallSession.retrieve is not original_session
            assert fewshot.PreparedPool.is_approved is not original_approval
            assert disk_history.BoundedReader.query is not original_query
            assert disk_history.Chat.__getitem__ is not original_getitem
            assert history_sources.HistorySources.__init__ is not original_sources
            raise ValueError('restore')
    assert shared_history.PinnedRetriever.retrieve is original_retrieve
    assert fewshot.RecallSession.retrieve is original_session
    assert fewshot.PreparedPool.is_approved is original_approval
    assert disk_history.BoundedReader.query is original_query
    assert disk_history.Chat.__getitem__ is original_getitem
    assert history_sources.HistorySources.__init__ is original_sources
    assert all(path.read_bytes() == content for path, content in archive_bytes.items())


def test_evidence_watch_hashes_unchanged_sources_once_across_threads(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from src.data.history import sources
    from src.infrastructure.config import sha256_file
    from src.iteration.materials import seals

    path = tmp_path / 'source.json'
    path.write_text('original source')
    reads = []

    def read(path):
        reads.append(path)
        return sha256_file(path)

    monkeypatch.setattr(runtime, 'sha256_file', read)
    expected = sha256_file(path)
    with pack_transport.evidence_watch_transport(runtime, sources, seals):
        with ThreadPoolExecutor(max_workers=6) as pool:
            assert list(pool.map(runtime.sha256_file, [path] * 12)) == [expected] * 12
        assert reads == [path]
        path.write_text('modified source')
        assert runtime.sha256_file(path) == sha256_file(path) != expected
        assert reads == [path, path]
    assert runtime.sha256_file is read


def test_evidence_watch_hashes_distinct_sources_in_parallel(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from src.data.history import sources
    from src.infrastructure.config import sha256_file
    from src.iteration.materials import seals

    paths = [tmp_path / f'source-{index}.json' for index in range(6)]
    for index, path in enumerate(paths):
        path.write_text(f'original source {index}')
    expected = [sha256_file(path) for path in paths]
    barrier = Barrier(len(paths))

    def read(path):
        barrier.wait(timeout=5)
        return sha256_file(path)

    monkeypatch.setattr(runtime, 'sha256_file', read)
    with pack_transport.evidence_watch_transport(runtime, sources, seals):
        with ThreadPoolExecutor(max_workers=len(paths)) as pool:
            assert list(pool.map(runtime.sha256_file, paths)) == expected


def test_evidence_watch_rejects_sources_changed_during_hash(tmp_path, monkeypatch):
    from src.data.history import sources
    from src.infrastructure.config import sha256_file
    from src.iteration.materials import seals

    path = tmp_path / 'source.json'
    path.write_text('original source')
    calls = []

    def read(path):
        value = sha256_file(path)
        if not calls:
            path.write_text('modified source')
        calls.append(path)
        return value

    monkeypatch.setattr(runtime, 'sha256_file', read)
    with pack_transport.evidence_watch_transport(runtime, sources, seals):
        with pytest.raises(ConfigError, match='摘要读取期间变化'):
            runtime.sha256_file(path)
        assert runtime.sha256_file(path) == sha256_file(path)
        assert calls == [path, path]


@pytest.mark.parametrize('failure', ['hash', 'post_stamp'])
def test_evidence_watch_failed_reads_release_lock_and_are_not_cached(tmp_path, monkeypatch, failure):
    from src.data.history import sources
    from src.infrastructure.config import sha256_file
    from src.iteration.materials import seals

    path = tmp_path / 'source.json'
    path.write_text('original source')
    original_stamp = sources.stamp
    reads, stamps = [], []

    def read(path):
        reads.append(path)
        if failure == 'hash' and len(reads) == 1:
            raise OSError('failed hash')
        return sha256_file(path)

    def stamp(path):
        stamps.append(path)
        if failure == 'post_stamp' and len(stamps) == 2:
            raise sources.HistoryError('failed stamp')
        return original_stamp(path)

    monkeypatch.setattr(runtime, 'sha256_file', read)
    monkeypatch.setattr(sources, 'stamp', stamp)
    with pack_transport.evidence_watch_transport(runtime, sources, seals):
        with pytest.raises((OSError, sources.HistoryError), match='failed'):
            runtime.sha256_file(path)
        assert runtime.sha256_file(path) == sha256_file(path)
        assert reads == [path, path]


def test_evidence_watch_cached_digest_does_not_hide_replacement_or_symlink(tmp_path):
    from src.data.history import sources
    from src.infrastructure.config import sha256_file
    from src.iteration.materials import seals

    path = tmp_path / 'source.json'
    path.write_text('original source')
    expected = sha256_file(path)
    with pack_transport.evidence_watch_transport(runtime, sources, seals):
        assert runtime.evidence_path(str(path), expected) == path
        replacement = tmp_path / 'replacement.json'
        replacement.write_text('modified source')
        replacement.replace(path)
        with pytest.raises(ConfigError, match='frozen input changed'):
            runtime.evidence_path(str(path), expected)
        path.rename(replacement)
        path.symlink_to(replacement)
        with pytest.raises(sources.HistoryError, match='符号链接'):
            runtime.sha256_file(path)


def test_evidence_watch_scans_are_fresh_reentrant_and_restored(tmp_path):
    from src.data.history import sources
    from src.iteration.materials import seals

    source = tmp_path / 'source.json'
    source.write_text('original source')
    expected = sources.stamp(source)
    calls = []

    class Material:
        def check(self):
            calls.append('material')
            if sources.stamp(source) != expected:
                raise ConfigError('changed source')

    class Run:
        def check(self):
            calls.append('run')
            Material().check()

    owners = SimpleNamespace(MaterialSeal=Material, RunSeal=Run)
    original_run, original_material, original_hash = Run.check, Material.check, runtime.sha256_file
    profile = DummyProfile()
    with pytest.raises(ConfigError, match='changed source'):
        with pack_transport.evidence_watch_transport(runtime, sources, owners, profile=profile):
            Run().check()
            source.write_text('modified source')
            Run().check()
    assert calls == ['run', 'material', 'run', 'material']
    assert profile.spans.count('source_watch_scan') == 2
    assert Run.check is original_run
    assert Material.check is original_material
    assert runtime.sha256_file is original_hash


def test_evidence_watch_deduplicates_only_within_each_request_boundary(tmp_path, monkeypatch):
    from src.data.history import sources

    source = tmp_path / 'source.json'
    source.write_text('original source')
    original_stamp = sources.stamp
    expected = original_stamp(source)
    reads = []

    def stamp(path):
        reads.append(path)
        return original_stamp(path)

    monkeypatch.setattr(sources, 'stamp', stamp)

    class Material:
        def check(self):
            if sources.stamp(source) != expected:
                raise ConfigError('changed source')

    class Run:
        def check(self):
            Material().check()
            Material().check()

    class Generator:
        def _check_sources(self):
            Run().check()
            Material().check()

        def _check_request_sources(self, constraints):
            self._check_sources()
            constraints.check()

    owners = SimpleNamespace(MaterialSeal=Material, RunSeal=Run)
    original_sources = Generator._check_sources
    original_request = Generator._check_request_sources
    with pack_transport.evidence_watch_transport(runtime, sources, owners, request_owner=Generator):
        Generator()._check_request_sources(Material())
        assert reads == [source]
        Generator()._check_request_sources(Material())
        assert reads == [source, source]
        source.write_text('modified source')
        with pytest.raises(ConfigError, match='changed source'):
            Generator()._check_request_sources(Material())
        assert reads == [source] * 3
    assert sources.stamp is stamp
    assert Generator._check_sources is original_sources
    assert Generator._check_request_sources is original_request


def test_evidence_watch_digest_checks_are_not_hidden_by_boundary_stamp_cache(tmp_path, monkeypatch):
    from src.data.history import sources

    source = tmp_path / 'source.json'
    source.write_text('original source')
    expected = sources.stamp(source)

    def changed_hash(path):
        path.write_text('modified while hashing')
        return 'invalid digest'

    monkeypatch.setattr(runtime, 'sha256_file', changed_hash)

    class Material:
        def check(self):
            assert sources.stamp(source) == expected
            runtime.sha256_file(source)

    owners = SimpleNamespace(MaterialSeal=Material, RunSeal=Material)
    with pack_transport.evidence_watch_transport(runtime, sources, owners):
        with pytest.raises(ConfigError, match='摘要读取期间变化'):
            Material().check()


def test_evidence_watch_individual_materials_keep_conflicting_expected_stamps(tmp_path):
    from src.data.history import sources

    source = tmp_path / 'source.json'
    source.write_text('original source')
    expected = sources.stamp(source)
    source.write_text('modified source')

    class Material:
        def __init__(self, saved):
            self.saved = saved

        def check(self):
            if sources.stamp(source) != self.saved:
                raise ConfigError('changed source')

    class Run:
        def check(self):
            Material(sources.stamp(source)).check()
            Material(expected).check()

    owners = SimpleNamespace(MaterialSeal=Material, RunSeal=Run)
    with pack_transport.evidence_watch_transport(runtime, sources, owners):
        with pytest.raises(ConfigError, match='changed source'):
            Run().check()


def test_evidence_watch_source_scans_are_thread_local_and_parallel(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, Lock
    from src.data.history import sources

    active, peaks = [], []
    lock = Lock()
    barrier = Barrier(6)
    source = tmp_path / 'source.json'
    source.write_text('unchanged source')
    original_stamp = sources.stamp
    expected = original_stamp(source)
    reads = []

    def stamp(path):
        with lock:
            reads.append(path)
        return original_stamp(path)

    monkeypatch.setattr(sources, 'stamp', stamp)

    class Material:
        def check(self):
            with lock:
                active.append(self)
                peaks.append(len(active))
            try:
                barrier.wait(timeout=5)
                assert sources.stamp(source) == expected
                assert sources.stamp(source) == expected
            finally:
                with lock:
                    active.remove(self)

    class Run:
        def check(self):
            Material().check()

    owners = SimpleNamespace(MaterialSeal=Material, RunSeal=Run)
    with pack_transport.evidence_watch_transport(runtime, sources, owners):
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(lambda index: Run().check(), range(12)))
    assert max(peaks) == 6
    assert reads == [source] * 12


@pytest.fixture
def source_watch_operation(tmp_path, monkeypatch):
    from src.data.history import sources

    source = tmp_path / 'source.json'
    source.write_text('original source')
    original_stamp = sources.stamp
    expected = original_stamp(source)
    reads, checks, requests = [], [], []

    def stamp(path):
        reads.append(path)
        return original_stamp(path)

    monkeypatch.setattr(sources, 'stamp', stamp)

    class Material:
        def check(self):
            checks.append('material')
            if sources.stamp(source) != expected:
                raise ConfigError('changed source')

    class Run:
        def check(self):
            Material().check()
            Material().check()

    class Generator:
        def __init__(self, action=lambda: None):
            self.action = action

        def _check_sources(self):
            Run().check()
            Material().check()

        def _check_request_sources(self, constraints):
            self._check_sources()
            if constraints is not None:
                constraints.check()

        def build_prompt(self, case, *, constraints=None):
            self._check_request_sources(constraints)
            self.action()
            self._check_request_sources(constraints)
            return ['unchanged prompt']

        def generate(self, case, *, constraints=None):
            prompt = self.build_prompt(case, constraints=constraints)
            self._check_request_sources(constraints)
            return prompt

    class Judge:
        def __init__(self, action=lambda: None):
            self.action = action

        def _check_sources(self):
            Run().check()
            Material().check()

        def is_ai(self, case, replies):
            self._check_sources()
            self.action()
            self._check_sources()
            return False

    @contextmanager
    def step(kind, request):
        requests.append(kind)
        yield request

    return SimpleNamespace(source=source, reads=reads, checks=checks, requests=requests,
        sources=sources, Generator=Generator, Judge=Judge,
        owners=SimpleNamespace(MaterialSeal=Material, RunSeal=Run),
        tracing=SimpleNamespace(step=step), stamp=stamp, expected=expected)


@contextmanager
def source_watch_scope(value, profile=None):
    with pack_transport.evidence_watch_transport(runtime, value.sources, value.owners,
            request_owner=value.Generator, judge_owner=value.Judge,
            tracing=value.tracing, profile=profile):
        yield


@pytest.mark.parametrize('owner,method,args', [
    ('Generator', 'generate', ({},)),
    ('Generator', 'build_prompt', ({},)),
    ('Judge', 'is_ai', ({}, [])),
])
def test_evidence_watch_reuses_local_checks_but_refreshes_each_operation(
        source_watch_operation, owner, method, args):
    value = source_watch_operation
    original = getattr(getattr(value, owner), method)
    original_step = value.tracing.step
    component = getattr(value, owner)()
    profile = DummyProfile()
    with source_watch_scope(value, profile):
        first = getattr(component, method)(*args)
        assert value.reads == [value.source] * 2
        assert getattr(component, method)(*args) == first
        assert value.reads == [value.source] * 4
        assert len(value.checks) > len(value.reads)
        assert any(name == 'source_watch_local_boundary_reused' for name, _ in profile.records)
    assert getattr(getattr(value, owner), method) is original
    assert value.tracing.step is original_step
    assert value.sources.stamp is value.stamp


def test_evidence_watch_refreshes_before_and_after_every_model_request(source_watch_operation):
    value = source_watch_operation

    def requests():
        assert len(value.reads) == 1
        with value.tracing.step('local', {}):
            assert len(value.reads) == 1
        for request_index, kind in enumerate(('llm', 'codex')):
            with value.tracing.step(kind, {}) as request:
                assert request == {}
                assert len(value.reads) == 2 + request_index * 2
            assert len(value.reads) == 3 + request_index * 2

    with source_watch_scope(value):
        assert value.Generator(requests).generate({}) == ['unchanged prompt']
        assert value.reads == [value.source] * 6
        assert value.requests == ['local', 'llm', 'codex']


@pytest.mark.parametrize('owner,method,args', [
    ('Generator', 'generate', ({},)),
    ('Judge', 'is_ai', ({}, [])),
])
@pytest.mark.parametrize('boundary', ['before_request', 'during_request', 'cached_return'])
def test_evidence_watch_rejects_changes_at_effect_boundaries(
        source_watch_operation, owner, method, args, boundary):
    value = source_watch_operation

    def action():
        if boundary == 'during_request':
            with value.tracing.step('codex', {}):
                value.source.write_text('changed during model request')
        else:
            value.source.write_text('changed during local computation')
            if boundary == 'before_request':
                with value.tracing.step('llm', {}):
                    pytest.fail('changed source must stop the request')

    component = getattr(value, owner)(action)
    with source_watch_scope(value):
        with pytest.raises(ConfigError, match='changed source'):
            getattr(component, method)(*args)
    assert len(value.reads) == (3 if boundary == 'during_request' else 2)
    assert value.requests == (['codex'] if boundary == 'during_request' else [])


@pytest.mark.parametrize('model_request', [False, True])
def test_evidence_watch_failure_clears_operation_state_and_restores_wrappers(
        source_watch_operation, model_request):
    value = source_watch_operation
    original_generate = value.Generator.generate
    original_step = value.tracing.step

    def action():
        if model_request:
            with value.tracing.step('llm', {}):
                raise RuntimeError('model failure')
        raise RuntimeError('local failure')

    with source_watch_scope(value):
        with pytest.raises(RuntimeError, match='failure'):
            value.Generator(action).generate({})
        count = len(value.reads)
        assert count == (3 if model_request else 1)
        assert value.Generator().generate({}) == ['unchanged prompt']
        assert len(value.reads) == count + 2
    assert value.Generator.generate is original_generate
    assert value.tracing.step is original_step


def test_evidence_watch_operations_keep_individual_expected_stamps(source_watch_operation):
    value = source_watch_operation

    class ConflictingMaterial:
        def check(self):
            if value.sources.stamp(value.source) != ('conflicting stamp',):
                raise ConfigError('conflicting expected source')

    with source_watch_scope(value):
        with pytest.raises(ConfigError, match='conflicting expected source'):
            value.Generator().generate({}, constraints=ConflictingMaterial())
        assert value.reads == [value.source]


def test_evidence_watch_operations_are_thread_local_and_do_not_lock_requests(source_watch_operation):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    value = source_watch_operation
    concurrent_requests = Barrier(2)

    def action():
        with value.tracing.step('llm', {}):
            concurrent_requests.wait(timeout=5)

    with source_watch_scope(value):
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda index: value.Generator(action).generate({}), range(2)))
        assert results == [['unchanged prompt']] * 2
        assert value.reads == [value.source] * 8
        assert value.requests == ['llm', 'llm']


def test_evidence_watch_nested_components_do_not_reuse_parent_stamps(source_watch_operation):
    value = source_watch_operation

    def action():
        assert value.Judge().is_ai({}, []) is False
        assert len(value.reads) == 3

    with source_watch_scope(value):
        assert value.Generator(action).generate({}) == ['unchanged prompt']
        assert value.reads == [value.source] * 5


@pytest.mark.parametrize('module_name', ['fewshot', 'shared_history', 'learned_selection'])
def test_modern_recall_transport_rejects_modules_outside_archive(tmp_path, monkeypatch, module_name):
    from src.generator import fewshot
    from src.generator.fewshot import learned_selection, shared_history
    for name, module in [('fewshot', fewshot), ('shared_history', shared_history),
                         ('learned_selection', learned_selection)]:
        path = tmp_path / ('outside' if name == module_name else 'snapshot') / (name + '.py')
        monkeypatch.setattr(module, '__file__', str(path))
    directory = tmp_path / 'job'
    with pytest.raises(ConfigError, match='authenticated archive modules'):
        pack_transport.install_modern_recall_transport(tmp_path / 'snapshot', directory, SimpleNamespace())
    assert not directory.exists()


@pytest.fixture
def source_scan_snapshot(tmp_path):
    from src.infrastructure.config import sha256_file

    # Frozen HEAD source, independent of live selector changes.
    source = Path(__file__).resolve().parents[1] / '_reference_learned_selection.py'
    path = tmp_path / 'learned_selection.py'
    path.write_bytes(source.read_bytes())
    assert sha256_file(path) == pack_transport.LEARNED_SOURCE_SCAN_RUNTIME
    return pack_transport.load_external_module('_test_frozen_source_scans', path)


def test_learned_source_override_rebinds_only_selection_and_restores(source_scan_snapshot):
    module = source_scan_snapshot
    original = module.LearnedSelector.select
    saved = Path(module.__file__).read_bytes()
    replacement, evidence = pack_transport.learned_source_check_override(module)
    assert replacement is not None
    assert evidence == dict(archived_learned_selection_sha256=pack_transport.LEARNED_SOURCE_SCAN_RUNTIME,
                            learned_selection_sha256=pack_transport.LEARNED_SOURCE_SCAN_REPLACEMENT)
    assert replacement.__globals__ is original.__globals__
    assert replacement.__globals__['feature_rows'] is module.feature_rows
    with pytest.raises(ValueError, match='restore'):
        with pack_transport.learned_source_check_transport(module, replacement):
            assert module.LearnedSelector.select is replacement
            raise ValueError('restore')
    assert module.LearnedSelector.select is original
    assert Path(module.__file__).read_bytes() == saved


def test_learned_source_override_does_not_patch_unknown_archives(source_scan_snapshot):
    module = source_scan_snapshot
    with Path(module.__file__).open('a') as stream:
        stream.write('\nunknown_runtime = True\n')
    replacement, evidence = pack_transport.learned_source_check_override(module)
    assert replacement is None
    assert evidence['learned_selection_sha256'] is None


@pytest.mark.parametrize('old,new', [
    ("POLICY = 'pairwise_xgb_v1'", "POLICY = 'changed'"),
    ('return choose(rows, scores, retriever', 'return choose(rows, scores[::-1], retriever'),
    ('        check()\n        return choose', '        return choose'),
])
def test_learned_source_override_rejects_unreviewed_code(source_scan_snapshot, monkeypatch, old, new):
    from src.infrastructure.config import sha256_file

    path = Path(source_scan_snapshot.__file__)
    source = path.read_text()
    assert old in source
    path.write_text(source.replace(old, new))
    # Even if another archive is admitted, its transformed code must still match
    # the reviewed replacement; changing only the input pin is insufficient.
    monkeypatch.setattr(pack_transport, 'LEARNED_SOURCE_SCAN_RUNTIME', sha256_file(path))
    with pytest.raises(ConfigError, match='reviewed selection bytes'):
        pack_transport.learned_source_check_override(source_scan_snapshot)


def test_learned_source_override_compiles_and_records_the_same_read(source_scan_snapshot, tmp_path, monkeypatch):
    path = Path(source_scan_snapshot.__file__)
    source = path.read_bytes()
    expected, _ = pack_transport.learned_source_check_override(source_scan_snapshot)
    # No live selector file exists here: the adapter only needs archived bytes.
    monkeypatch.setattr(pack_transport, '__file__', str(tmp_path / 'src/iteration/pack_transport.py'))
    original_read = Path.read_bytes
    reads = []

    def read_and_change(target):
        content = original_read(target)
        if target == path:
            reads.append(content)
            target.write_bytes(content.replace(b'choose(rows, scores, retriever',
                                              b'choose(rows, scores[::-1], retriever'))
        return content

    monkeypatch.setattr(Path, 'read_bytes', read_and_change)
    replacement, evidence = pack_transport.learned_source_check_override(source_scan_snapshot)
    assert reads == [source]
    assert replacement.__code__.co_code == expected.__code__.co_code
    assert replacement.__code__.co_consts == expected.__code__.co_consts
    assert evidence['learned_selection_sha256'] == pack_transport.LEARNED_SOURCE_SCAN_REPLACEMENT
    assert evidence['archived_learned_selection_sha256'] == pack_transport.LEARNED_SOURCE_SCAN_RUNTIME


def test_launch_modern_snapshot_runs_authenticated_bootstrap(tmp_path, monkeypatch):
    snapshot = write_manifest(tmp_path / 'snap', MODERN_MANIFEST)
    # 真实路径结构：冻结入口位于归档 src/iteration/pack_transport.py（同 a5118947 布局）。
    (snapshot / 'src' / 'iteration').mkdir(parents=True)
    (snapshot / 'src/iteration/pack_transport.py').write_text('# frozen transport\n')
    monkeypatch.setattr(runtime, 'verify', lambda path: snapshot)
    calls = []
    monkeypatch.setattr(pack_transport.subprocess, 'call',
                        lambda argv, **kwargs: calls.append((argv, kwargs)) or 0)
    assert pack_transport.launch(tmp_path / 'job', instance='example-agent', job='synthetic',
                                 workers=2, seconds=180) == 0
    argv, kwargs = calls[0]
    assert argv[argv.index('--snapshot') + 1] == str(snapshot)
    assert Path(argv[3]).resolve() == Path(pack_transport.__file__).resolve()
    assert kwargs['cwd'] == snapshot
    assert kwargs['env']['DH_SETTINGS_FILE'] == str(snapshot / 'settings.snapshot.yaml')


def test_launch_modern_snapshot_rejects_missing_snapshot_transport(tmp_path, monkeypatch):
    snapshot = write_manifest(tmp_path / 'snap', MODERN_MANIFEST)
    monkeypatch.setattr(runtime, 'verify', lambda path: snapshot)
    monkeypatch.setattr(pack_transport.subprocess, 'call',
                        lambda *args, **kwargs: pytest.fail('must not launch'))
    with pytest.raises(ConfigError, match='missing src/iteration/pack_transport.py'):
        pack_transport.launch(tmp_path / 'job', instance='example-agent', job='synthetic',
                              workers=2, seconds=180)


def test_launch_real_legacy_archive_uses_live_transport(tmp_path, monkeypatch):
    """真实 a5118947 归档：判定为旧代（含 few_shot.py），入口用活树 transport。"""
    from _reference_few_shot import archive_root
    archive = archive_root()
    if not (archive / 'manifest.json').is_file():
        pytest.skip('本机认证归档不存在（干净 checkout / CI）')
    assert (archive / 'src' / 'generator' / 'few_shot.py').is_file()
    assert pack_transport.snapshot_generation(archive, runtime) == 'few_shot'
    monkeypatch.setattr(runtime, 'verify', lambda path: archive)
    calls = []
    monkeypatch.setattr(pack_transport.subprocess, 'call',
                        lambda argv, **kwargs: calls.append((argv, kwargs)) or 0)
    assert pack_transport.launch(tmp_path / 'job', instance='example-agent', job='synthetic',
                                 workers=2, seconds=180) == 0
    argv, kwargs = calls[0]
    assert Path(argv[3]).resolve() == Path(pack_transport.__file__).resolve()
    assert kwargs['cwd'] == archive


def test_launch_modern_micro_snapshot_resolves_archived_transport(tmp_path, monkeypatch):
    """手工构造含 fewshot 包 + src/iteration/pack_transport.py 的 manifest 结构，
    验证新代入口解析到归档自身路径（真实目录布局）。"""
    manifest = {'files': {'src/generator/fewshot/__init__.py': 'cd' * 32,
                          'src/iteration/pack_transport.py': 'ef' * 32}}
    snapshot = write_manifest(tmp_path / 'snap', manifest)
    (snapshot / 'src' / 'generator' / 'fewshot').mkdir(parents=True)
    (snapshot / 'src' / 'iteration').mkdir(parents=True)
    (snapshot / 'src' / 'generator' / 'fewshot' / '__init__.py').write_text('')
    (snapshot / 'src' / 'iteration' / 'pack_transport.py').write_text('# frozen transport\n')
    monkeypatch.setattr(runtime, 'verify', lambda path: snapshot)
    calls = []
    monkeypatch.setattr(pack_transport.subprocess, 'call',
                        lambda argv, **kwargs: calls.append((argv, kwargs)) or 0)
    assert pack_transport.launch(tmp_path / 'job', instance='example-agent', job='synthetic',
                                 workers=2, seconds=180) == 0
    argv, kwargs = calls[0]
    assert Path(argv[3]).resolve() == Path(pack_transport.__file__).resolve()
    assert kwargs['cwd'] == snapshot


def test_launch_rejects_ambiguous_manifest(tmp_path, monkeypatch):
    snapshot = write_manifest(tmp_path / 'snap',
                              {'files': {'src/generator/few_shot.py': 'ab' * 32,
                                         'src/generator/fewshot/__init__.py': 'cd' * 32}})
    monkeypatch.setattr(runtime, 'verify', lambda path: snapshot)
    monkeypatch.setattr(pack_transport.subprocess, 'call',
                        lambda *args, **kwargs: pytest.fail('must not launch'))
    with pytest.raises(ConfigError, match='cannot classify snapshot generation'):
        pack_transport.launch(tmp_path / 'job', instance='example-agent', job='synthetic',
                              workers=2, seconds=180)


def test_bulk_index_build_preserves_tables_duplicate_ids_and_queries(tmp_path):
    from collections import Counter
    from src.generator import disk_history
    from src.generator.fewshot import recall_engines
    from src.iteration.index_build_transport import index_builds

    rows = [dict(id=identity, context=[text], context_message_ids=[str(position)],
                 reply_message_ids=[str(position + 10)],
                 source_span=dict(chat_id='chat', end_timestamp=position, end=position))
            for position, (identity, text) in enumerate((('same', '旧词'), ('other', '新词 新词'),
                                                        ('same', '新词 空白'), ('empty', '')))]
    source = tmp_path / 'pool.jsonl'
    source.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
    pool = SimpleNamespace(path=source, rows=rows, recall_context=False,
                           _latest_situations_by_id={row['id']: set() for row in rows},
                           _latest_profiles_by_id={row['id']: {} for row in rows},
                           _latest_turn_forms_by_id={row['id']: '' for row in rows},
                           _group_participant_profiles_by_id={row['id']: {} for row in rows},
                           _terms_by_id={row['id']: Counter(row['context'][0].split()) for row in rows})
    for name in disk_history.BUCKETS:
        setattr(pool, name, {('chat', 'tag'): rows})
    original = recall_engines._build_examples
    with sqlite3.connect(tmp_path / 'reference.sqlite3') as reference, \
            sqlite3.connect(tmp_path / 'bulk.sqlite3') as bulk:
        original(reference, pool)
        profile = SimpleNamespace(span=lambda name: nullcontext())
        with index_builds(recall_engines, profile=profile):
            recall_engines._build_examples(bulk, pool)
        assert recall_engines._build_examples is original
        for table in ('examples', 'example_messages', 'terms'):
            assert bulk.execute(f'SELECT * FROM {table} ORDER BY 1,2').fetchall() == \
                reference.execute(f'SELECT * FROM {table} ORDER BY 1,2').fetchall()
        assert bulk.execute('SELECT name,sql FROM sqlite_master ORDER BY name').fetchall() == \
            reference.execute('SELECT name,sql FROM sqlite_master ORDER BY name').fetchall()
        assert bulk.execute('SELECT * FROM sqlite_temp_master').fetchall() == []
        statement = 'SELECT id,SUM(count) FROM terms WHERE term=? GROUP BY id'
        assert bulk.execute(statement, ('新词',)).fetchall() == reference.execute(statement, ('新词',)).fetchall()


def test_bulk_index_build_restores_archive_hook_on_error():
    from src.iteration.index_build_transport import index_builds

    def fail(connection, pool):
        raise ValueError('source changed')

    module = SimpleNamespace(_build_examples=fail)
    with pytest.raises(ValueError, match='source changed'), index_builds(module):
        module._build_examples(None, None)
    assert module._build_examples is fail


def test_worker_forwards_independent_request_intervals(env, tmp_path, monkeypatch):
    snapshot = write_manifest(tmp_path / 'snap', MODERN_MANIFEST)
    argv = main_argv(snapshot, env.root.name)
    directory = prepare_main(monkeypatch, env, tmp_path, snapshot, argv)
    monkeypatch.setenv('DH_WORKER_MIN_REQUEST_INTERVAL_SECONDS', '12.5')
    monkeypatch.setenv('DH_WORKER_LLM_MIN_REQUEST_INTERVAL_SECONDS', '3')
    from src.iteration import worker_budget
    monkeypatch.setattr(pack_transport, 'load_external_module', lambda name, path: worker_budget)
    monkeypatch.setattr(pack_transport, 'dispatch_worker', lambda *args: None)
    pack_transport.main()
    budget = json.loads(next((directory / 'worker_budgets').glob('*.json')).read_text())
    assert budget['min_interval_seconds'] == 12.5
    assert budget['llm_min_interval_seconds'] == 3
