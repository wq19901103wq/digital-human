"""Frozen evidence checks stay isolated, authenticated and request-free."""
import hashlib
import json
import os
from pathlib import Path
import py_compile

import pytest

from src.infrastructure.cache import digest
from src.infrastructure.config import ConfigError
from src.iteration import evidence_audit


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture(params=['legacy', 'current'])
def frozen(tmp_path, request, monkeypatch):
    connection = tmp_path / 'connection.env'
    connection.write_text('AUDIT_CONNECTION_URL=https://example.invalid\n'
        'AUDIT_CONNECTION_KEY=test-key\nDH_SETTINGS_FILE=untrusted-settings.yaml\n')
    monkeypatch.setenv('DH_ENV_FILE', str(connection))
    private = tmp_path / 'instances' / 'demo'
    directory = private / 'experiments' / 'development-example'
    metrics = dict(pairs=1000, wins_confirmed=77, losses_confirmed=110, net_win_confirmed=-33)
    write(directory / 'spec.json', dict(kind='judge_eval', dataset='development', data_ref='d-0001',
        baseline_ref='j-0001', candidate_ref='j-0002', pack_ref='pack-example', protocol={}))
    write(directory / 'state.json', dict(status='finished', metrics=metrics))
    write(directory / 'cases.jsonl', {})
    write(private / 'versions.json', {'production_judge': 'j-0001'})
    proposal = dict(kind='identity_feature_gbdt_v2', source_study='source', source_arm='luna', change='selected')
    write(private / 'judge_training' / 'trained' / 'proposal.json', proposal)
    selected = tmp_path / 'selected.json'
    write(selected, proposal)
    for ref in ('j-0001', 'j-0002'):
        model = private / 'judges' / ref / 'gbdt.json'
        write(model, dict(dimensions=385, predictions=[0.0, 0.0]))
        write(model.parent / 'config.json', dict(feature_channel='identity_joint_v2',
            decision_policy='gbdt_only', scorer_file=model.name,
            assets={model.name: hashlib.sha256(model.read_bytes()).hexdigest()}))
    sources = {
        'src/__init__.py': '', 'src/infrastructure/__init__.py': '',
        'src/iteration/__init__.py': '', 'src/iteration/materials/__init__.py': '',
        'src/judge/__init__.py': '', 'src/history/__init__.py': '', 'src/generator/__init__.py': '',
        'src/history/sources.py': '''from functools import lru_cache
from pathlib import Path
class HistorySources:
    def __init__(self, directory): raise AssertionError('in-memory source loader used')
    def check(self):
        assert self.directory.is_dir()
        assert not self._disk_reader.closed
@lru_cache(maxsize=2)
def _load(directory): return HistorySources(directory)
''',
        'src/generator/disk_history.py': '''from pathlib import Path
class Chat:
    def __iter__(self): return iter(())
    def __getitem__(self, index): raise IndexError(index)
class Reader:
    closed = False
    def close(self): self.closed = True
def database(source, binding, build): raise AssertionError('unused fixture index builder')
def load_sources(subject, directory, module):
    subject.directory = Path(directory)
    subject._disk_reader = Reader()
    subject.check()
''',
        'src/infrastructure/config.py': '''import hashlib
class ConfigError(RuntimeError): pass
def sha256_file(path): return hashlib.sha256(path.read_bytes()).hexdigest()
''',
        'src/llm.py': '''import os
class ChatClient:
    def __init__(self):
        self.endpoint = os.environ['AUDIT_CONNECTION_URL']
        self.key = os.environ['AUDIT_CONNECTION_KEY']
    def cache_identity(self): return self.endpoint
    def chat(self): raise AssertionError('live request')
    def _send(self): raise AssertionError('live request')
''',
        'src/judge/corrected.py': '''class CodexJudgeClient:
    def run(self): raise AssertionError('live request')
''',
        'src/iteration/versions.py': '''import json
import os
from pathlib import Path
PRIVATE = Path(os.environ['DH_INSTANCES_ROOT']) / os.environ['DH_INSTANCE']
POINTERS_PATH = PRIVATE / 'versions.json'
def switch_instance(name):
    assert name == PRIVATE.name
def judge_dir(ref):
    directory = PRIVATE / 'judges' / ref
    return {'dir': directory, 'config': json.loads((directory / 'config.json').read_text())}
''',
        'src/iteration/runtime.py': "def environment(): return {'pinned': True}\n",
        'src/iteration/experiment.py': '''import json
def state_of(directory): return json.loads((directory / 'state.json').read_text())
def spec_of(directory): return json.loads((directory / 'spec.json').read_text())
''',
        'src/iteration/protocol.py': '''def decide(metrics, dataset, protocol):
    return {'verdict': 'reject', 'reason': 'negative net win'}
''',
        'src/iteration/record_contract.py': '''def validate_completion(directory, metrics):
    assert (directory / 'cases.jsonl').is_file()
    assert metrics['pairs'] == 1000
''',
        'src/iteration/materials/seals.py': '''class RunSeal:
    def __init__(self, directories=(), files=()):
        paths = [*files, *(path for directory in directories for path in directory.rglob('*') if path.is_file())]
        self.files = {path: path.read_bytes() for path in paths}
    def check(self):
        if any(path.read_bytes() != value for path, value in self.files.items()):
            raise RuntimeError('frozen inputs changed')
''',
        'src/iteration/materials/validation.py': '''from contextlib import contextmanager
reuse_active = False
@contextmanager
def verified_materials():
    global reuse_active
    assert not reuse_active
    reuse_active = True
    try:
        yield
    finally:
        reuse_active = False
''',
        'src/iteration/identity_training_evidence.py': '''from . import versions
def candidate_study(directory): return versions.PRIVATE / 'judge_training' / 'trained'
def verify_candidate(*args): raise AssertionError('source reconstruction started')
''',
        'src/iteration/training_evidence.py': '''from src.infrastructure.config import sha256_file
def lines(path): raise AssertionError('unrequested pool read')
def verify(*args):
    raise AssertionError('source reconstruction started')
''',
        'src/iteration/gbdt_evidence.py': '''def verify(*args):
    raise AssertionError('model fitting started')
''',
        'src/judge/gbdt.py': '''class GBDTScorer:
    def __init__(self, document):
        self.document = document
        self.dimensions = document['dimensions']
    def score(self, values):
        assert values.shape == (2, self.dimensions)
        if self.document.get('request'):
            from src.llm import ChatClient
            ChatClient().chat()
        if self.document.get('mutate'):
            from pathlib import Path
            Path(self.document['mutate']).write_text('{}')
        return self.document['predictions']
''',
        'src/iteration/gates.py': '''import json
import os
from pathlib import Path
from . import versions
from src.infrastructure.config import ConfigError, sha256_file
def evidence(directory):
    from src.iteration.materials import validation
    assert validation.reuse_active
    assert sha256_file(directory / 'spec.json') == sha256_file(directory / 'spec.json')
    from src.iteration import training_evidence
    assert training_evidence.sha256_file is sha256_file
    spec = json.loads((directory / 'spec.json').read_text())
    if spec.get('indexed_sources'):
        from src.history.sources import _load
        _load(directory).check()
    if spec.get('invalid_evidence'):
        raise ConfigError('frozen provenance rejected')
    if spec.get('connection_identity'):
        from src.llm import ChatClient
        client = ChatClient()
        if client.cache_identity() != spec['connection_identity']:
            raise ConfigError('connection identity differs')
        if Path(os.environ['DH_SETTINGS_FILE']).read_text() != 'frozen: true\\n':
            raise ConfigError('live settings replaced frozen settings')
    request = spec.get('request')
    if request == 'codex':
        from src.judge.corrected import CodexJudgeClient
        CodexJudgeClient().run()
    elif request:
        from src.llm import ChatClient
        getattr(ChatClient(), request)()
    if spec.get('change_pointers'):
        versions.POINTERS_PATH.write_text('{}')
    return spec, json.loads((directory / 'state.json').read_text())['metrics']
def fixed_entry(kind, data_ref, baseline_ref, candidate_ref, proto, *, judge_ref,
                development_pack, evidence_id):
    directory = versions.PRIVATE / 'experiments' / evidence_id
    spec, metrics = evidence(directory)
    assert (kind, data_ref, baseline_ref, candidate_ref, proto, development_pack) == tuple(
        spec[k] for k in ('kind', 'data_ref', 'baseline_ref', 'candidate_ref', 'protocol', 'pack_ref'))
    assert judge_ref is None
    if json.loads(versions.POINTERS_PATH.read_text())['production_judge'] != baseline_ref:
        raise ConfigError('production baseline changed')
    return dict(eligible=metrics['net_win_confirmed'] >= 9, required_net_win=9,
        net_win_confirmed=metrics['net_win_confirmed'], pairs=metrics['pairs'], experiment_id=evidence_id)
''',
    }
    if request.param == 'legacy':
        sources['src/config.py'] = sources.pop('src/infrastructure/config.py')
        sources.pop('src/infrastructure/__init__.py')
        sources['src/iteration/gates.py'] = sources['src/iteration/gates.py'].replace(
            'src.infrastructure.config', 'src.config')
        sources['src/iteration/training_evidence.py'] = sources['src/iteration/training_evidence.py'].replace(
            'src.infrastructure.config', 'src.config')
    staging = tmp_path / 'staging'
    for name, text in sources.items():
        path = staging / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    (staging / 'settings.snapshot.yaml').write_text('frozen: true\n')
    manifest = dict(schema=1, files={name: hashlib.sha256((staging / name).read_bytes()).hexdigest()
        for name in sources}, environment={'pinned': True},
        settings_sha256=hashlib.sha256((staging / 'settings.snapshot.yaml').read_bytes()).hexdigest())
    archive = private / 'runtimes' / digest(manifest)
    archive.parent.mkdir(parents=True)
    staging.rename(archive)
    write(archive / 'manifest.json', manifest)
    write(directory / 'runtime.json', dict(schema=1, ref=archive.name,
        manifest_sha256=hashlib.sha256((archive / 'manifest.json').read_bytes()).hexdigest()))
    return directory, archive, selected


def test_negative_evidence_passes_without_promotion_or_mutation(frozen):
    directory, archive, selected = frozen
    before = {path: path.read_bytes() for path in directory.rglob('*') if path.is_file()}
    pointers = directory.parent.parent / 'versions.json'
    pointer_bytes = pointers.read_bytes()
    value = evidence_audit.audit(directory, selected_proposal=selected)
    assert value['evidence_passed'] is True
    assert value['development_decision']['verdict'] == 'reject'
    assert value['metrics']['net_win_confirmed'] == -33
    assert value['selection']['selected_proposal_matches'] is True
    assert value['selection']['feature_channel'] == 'identity_joint_v2'
    assert value['runtime']['ref'] == archive.name
    assert value['environment_verified'] and value['model_requests_prohibited']
    assert value['evaluation_started'] is False
    assert pointers.read_bytes() == pointer_bytes
    assert before == {path: path.read_bytes() for path in directory.rglob('*') if path.is_file()}


def test_frozen_audit_uses_only_its_authenticated_source_offset_loader(frozen):
    directory, _, selected = frozen
    spec = json.loads((directory / 'spec.json').read_text())
    write(directory / 'spec.json', {**spec, 'indexed_sources': True})
    value = evidence_audit.audit(directory, selected_proposal=selected)
    assert value['evidence_passed'] is True
    assert value['history_source_storage'] == dict(indexed_directories=[str(directory)],
        indexed_pools=[], executor='authenticated_frozen_runtime', source_guards_unchanged=True,
        message_fields='deferred_offset_reads', message_window_rows=64, message_window_capacity=4)


@pytest.mark.parametrize('override', [False, True])
def test_connection_environment_preserves_endpoint_and_frozen_settings(frozen, monkeypatch, override):
    directory, _, _ = frozen
    endpoint = 'https://override.invalid' if override else 'https://example.invalid'
    if override:
        monkeypatch.setenv('AUDIT_CONNECTION_URL', endpoint)
    else:
        monkeypatch.delenv('AUDIT_CONNECTION_URL', raising=False)
    monkeypatch.delenv('AUDIT_CONNECTION_KEY', raising=False)
    spec = json.loads((directory / 'spec.json').read_text())
    write(directory / 'spec.json', {**spec, 'connection_identity': endpoint})
    before = dict(os.environ)
    assert evidence_audit.audit(directory)['evidence_passed']
    assert dict(os.environ) == before


@pytest.mark.parametrize('change', ['source', 'inventory', 'manifest', 'settings', 'descriptor'])
def test_archive_authentication_fails_closed_before_import(frozen, change):
    directory, archive, _ = frozen
    if change == 'source':
        with (archive / 'src/iteration/gates.py').open('a') as stream:
            stream.write("\nraise AssertionError('unverified code executed')\n")
    elif change == 'inventory':
        (archive / 'src/extra.py').write_text("raise AssertionError('unverified code executed')\n")
    elif change == 'settings':
        (archive / 'settings.snapshot.yaml').write_text('changed: true\n')
    elif change == 'manifest':
        write(archive / 'manifest.json', {})
    else:
        write(directory / 'runtime.json', {'schema': 1, 'ref': '../escape', 'manifest_sha256': ''})
    with pytest.raises(ConfigError, match='runtime|settings') as failure:
        evidence_audit.audit(directory)
    assert 'unverified code executed' not in str(failure.value)


@pytest.mark.parametrize('entrypoint', ['codex', 'chat', '_send'])
def test_frozen_worker_prohibits_all_model_entrypoints(frozen, entrypoint):
    directory, _, _ = frozen
    spec = json.loads((directory / 'spec.json').read_text())
    write(directory / 'spec.json', {**spec, 'request': entrypoint})
    with pytest.raises(ConfigError, match='禁止模型请求'):
        evidence_audit.audit(directory)


@pytest.mark.parametrize('invalid', ['invalid_evidence', 'change_pointers'])
def test_original_provenance_and_pointer_guards_are_not_bypassed(frozen, invalid):
    directory, _, _ = frozen
    spec = json.loads((directory / 'spec.json').read_text())
    write(directory / 'spec.json', {**spec, invalid: True})
    with pytest.raises(ConfigError, match='frozen provenance rejected|frozen inputs changed'):
        evidence_audit.audit(directory)


def test_mismatched_selected_proposal_rejected(frozen):
    directory, _, selected = frozen
    write(selected, {'kind': 'different'})
    with pytest.raises(ConfigError, match='不属于所选特征方案'):
        evidence_audit.audit(directory, selected_proposal=selected)


def test_environment_mismatch_rejected(frozen):
    directory, archive, _ = frozen
    manifest = json.loads((archive / 'manifest.json').read_text())
    manifest['environment'] = {'pinned': False}
    renamed = archive.with_name(digest(manifest))
    archive.rename(renamed)
    write(renamed / 'manifest.json', manifest)
    write(directory / 'runtime.json', dict(schema=1, ref=renamed.name,
        manifest_sha256=hashlib.sha256((renamed / 'manifest.json').read_bytes()).hexdigest()))
    with pytest.raises(ConfigError, match='dependency versions changed'):
        evidence_audit.audit(directory)


def test_stale_bytecode_cannot_replace_authenticated_source(frozen):
    directory, archive, _ = frozen
    path = archive / 'src/iteration/gates.py'
    original = path.read_bytes()
    path.write_text("raise AssertionError('stale bytecode executed')\n")
    py_compile.compile(str(path))
    path.write_bytes(original)
    assert evidence_audit.audit(directory)['evidence_passed']


def test_worker_cannot_run_in_live_import_context(frozen):
    with pytest.raises(RuntimeError, match='isolated worker'):
        evidence_audit._worker(frozen[0])


@pytest.mark.parametrize('net', [5, 9])
def test_fixed_entry_returns_original_gate_decision_without_mutation(frozen, net):
    directory, archive, _ = frozen
    state = json.loads((directory / 'state.json').read_text())
    state['metrics']['net_win_confirmed'] = net
    write(directory / 'state.json', state)
    private = directory.parent.parent
    before = {path: path.read_bytes() for path in private.rglob('*') if path.is_file()}
    value = evidence_audit.audit(directory, fixed_entry=True)
    assert value['evidence_passed'] is True
    assert value['fixed_entry'] == dict(eligible=net >= 9, required_net_win=9,
        net_win_confirmed=net, pairs=1000, experiment_id=directory.name)
    assert value['runtime']['ref'] == archive.name
    assert before == {path: path.read_bytes() for path in private.rglob('*') if path.is_file()}


@pytest.mark.parametrize('failure', ['evidence', 'pointers', 'completion'])
def test_fixed_entry_cannot_turn_invalid_evidence_into_rejection(frozen, failure):
    directory, _, _ = frozen
    if failure == 'evidence':
        spec = json.loads((directory / 'spec.json').read_text())
        write(directory / 'spec.json', {**spec, 'invalid_evidence': True})
    elif failure == 'pointers':
        write(directory.parent.parent / 'versions.json', {'production_judge': 'j-0003'})
    else:
        (directory / 'cases.jsonl').unlink()
    with pytest.raises(ConfigError, match='归档证据核验失败'):
        evidence_audit.audit(directory, fixed_entry=True)


def test_native_preflight_cannot_claim_fixed_entry(frozen):
    with pytest.raises(ConfigError, match='请单独执行正式证据核验'):
        evidence_audit.audit(frozen[0], native_preflight=True, fixed_entry=True)
    with pytest.raises(SystemExit):
        evidence_audit.main(['--worker', str(frozen[0]), '--native-preflight', '--fixed-entry'])


@pytest.mark.parametrize('returncode,stderr,detail', [
    (-9, '', '子进程未返回错误详情'),
    (1, 'frozen evidence: original evidence gate\nfailed', 'original evidence gate'),
])
def test_worker_exit_details_are_preserved(frozen, monkeypatch, returncode, stderr, detail):
    directory, _, _ = frozen
    result = evidence_audit.subprocess.CompletedProcess([], returncode, stdout='', stderr=stderr)
    monkeypatch.setattr(evidence_audit.subprocess, 'run', lambda *args, **kwargs: result)
    with pytest.raises(ConfigError, match=f'exit={returncode}') as failure:
        evidence_audit.audit(directory)
    assert detail in str(failure.value)


@pytest.mark.parametrize('stderr', ['', 'frozen evidence: original evidence gate',
    b'frozen evidence: original evidence gate'])
def test_worker_timeout_preserves_diagnostics_without_evaluation(frozen, monkeypatch, stderr):
    def timeout(*args, **kwargs):
        assert args[0][1:4] == ['-B', '-X', 'faulthandler']
        raise evidence_audit.subprocess.TimeoutExpired(args[0], kwargs['timeout'], stderr=stderr)
    monkeypatch.setattr(evidence_audit.subprocess, 'run', timeout)
    with pytest.raises(ConfigError, match='不重跑评测') as failure:
        evidence_audit.audit(frozen[0], timeout_seconds=1)
    if stderr:
        assert 'frozen evidence: original evidence gate' in str(failure.value)


@pytest.mark.parametrize('failure', [False, True])
def test_worker_main_cancels_periodic_diagnostics(monkeypatch, capsys, failure):
    calls = []
    monkeypatch.setattr(evidence_audit.faulthandler, 'enable', lambda: calls.append('enable'))
    monkeypatch.setattr(evidence_audit.faulthandler, 'dump_traceback_later',
        lambda seconds, *, repeat: calls.append((seconds, repeat)))
    monkeypatch.setattr(evidence_audit.faulthandler, 'cancel_dump_traceback_later',
        lambda: calls.append('cancel'))
    def worker(*args):
        if failure:
            raise RuntimeError('diagnostic failure')
        return {'evidence_passed': True}
    monkeypatch.setattr(evidence_audit, '_worker', worker)
    assert evidence_audit.main(['--worker', 'example']) == int(failure)
    assert calls == ['enable', (30, True), 'cancel']
    captured = capsys.readouterr()
    if failure:
        assert not captured.out and 'diagnostic failure' in captured.err
    else:
        assert json.loads(captured.out)['evidence_passed']


def test_native_preflight_is_not_an_evidence_or_development_decision(frozen):
    directory, archive, _ = frozen
    spec = json.loads((directory / 'spec.json').read_text())
    write(directory / 'spec.json', {**spec, 'invalid_evidence': True})
    (directory / 'cases.jsonl').unlink()
    private = directory.parent.parent
    before = {path: path.read_bytes() for path in private.rglob('*') if path.is_file()}
    value = evidence_audit.audit(directory, native_preflight=True)
    assert value['native_preflight_passed'] is True
    assert value['evidence_passed'] is False
    assert value['source_provenance_verified'] is False
    assert value['training_started'] is False and value['evaluation_started'] is False
    assert value['model_requests_prohibited'] and value['environment_verified']
    assert value['runtime']['ref'] == archive.name
    assert 'metrics' not in value and 'development_decision' not in value
    assert [(model['side'], model['ref'], model['predictions']) for model in value['models']] == [
        ('baseline', 'j-0001', 2), ('candidate', 'j-0002', 2)]
    assert before == {path: path.read_bytes() for path in private.rglob('*') if path.is_file()}
    with pytest.raises(ConfigError, match='frozen provenance rejected'):
        evidence_audit.audit(directory)


@pytest.mark.parametrize('side', ['j-0001', 'j-0002'])
@pytest.mark.parametrize('change', ['asset', 'filename', 'policy', 'shape', 'nonfinite', 'request', 'mutation'])
def test_native_preflight_fails_closed(frozen, side, change):
    directory, _, _ = frozen
    model = directory.parent.parent / 'judges' / side / 'gbdt.json'
    config_path = model.parent / 'config.json'
    config = json.loads(config_path.read_text())
    document = json.loads(model.read_text())
    expected = 'scorer asset changed'
    if change == 'filename':
        config['scorer_file'] = '../gbdt.json'
        expected = '冻结的 GBDT 资产'
    elif change == 'policy':
        config['decision_policy'] = 'different'
        expected = '冻结的 GBDT 资产'
    else:
        if change == 'shape':
            document['predictions'] = [0.0]
            expected = '无效预测'
        elif change == 'nonfinite':
            document['predictions'] = [float('nan'), 0.0]
            expected = '无效预测'
        elif change == 'request':
            document['request'] = True
            expected = '禁止模型请求'
        elif change == 'mutation':
            document['mutate'] = str(model)
            expected = 'frozen inputs changed'
        else:
            document['extra'] = True
        write(model, document)
        if change != 'asset':
            config['assets'][model.name] = hashlib.sha256(model.read_bytes()).hexdigest()
    write(config_path, config)
    with pytest.raises(ConfigError, match=expected):
        evidence_audit.audit(directory, native_preflight=True)


def test_native_preflight_rejects_selected_proposal(frozen):
    directory, _, selected = frozen
    with pytest.raises(ConfigError, match='不核验所选方案来源'):
        evidence_audit.audit(directory, native_preflight=True, selected_proposal=selected)
    with pytest.raises(SystemExit):
        evidence_audit.main(['--worker', str(directory), '--native-preflight', '--selected-proposal', str(selected)])


@pytest.mark.parametrize('extra', [dict(evidence_passed=True), dict(source_provenance_verified=True),
    dict(training_started=True), dict(evaluation_started=True), dict(metrics={}), dict(development_decision={})])
def test_native_preflight_cannot_accept_an_evidence_claim(frozen, monkeypatch, extra):
    value = dict(native_preflight_passed=True, evidence_passed=False, source_provenance_verified=False,
        training_started=False, evaluation_started=False)
    value.update(extra)
    result = evidence_audit.subprocess.CompletedProcess([], 0, stdout=json.dumps(value), stderr='')
    monkeypatch.setattr(evidence_audit.subprocess, 'run', lambda *args, **kwargs: result)
    with pytest.raises(ConfigError, match='没有返回有效诊断结果'):
        evidence_audit.audit(frozen[0], native_preflight=True)
