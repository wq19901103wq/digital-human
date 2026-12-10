import copy
import json
from contextlib import nullcontext
from threading import Barrier, Event
from types import SimpleNamespace

import numpy as np
import pytest

from src.infrastructure.cache import Store
from src.infrastructure.cache import digest
from src.infrastructure.config import ConfigError
from src.iteration import identity_training as training, identity_training_evidence as proof
from src.iteration import training_evidence as audit, training_operations as operations, versions
from src.iteration import training_checkpoint
from src.iteration.materials import validation
from src.iteration.materials.seals import RunSeal
from src.infrastructure.storage import read_json as read
from src.infrastructure.storage import write_json as save
from src.judge.features import identity_features as joint
from src.judge.features import identity_refined_features as refined
from test_identity_features import bundle, case, layout, observations, pair
from test_identity_refined_features import observations as refined_observations

pytest.importorskip('xgboost')


@pytest.fixture
def study(tmp_path, monkeypatch, pair, layout):
    monkeypatch.setattr(versions, 'PRIVATE', tmp_path)
    monkeypatch.setattr(versions, 'JUDGE_ROOT', tmp_path / 'judges')
    Store(tmp_path / '.cache')
    directory = tmp_path / 'judge_training' / 'joint'
    directory.mkdir(parents=True)
    blind, metadata = pair
    rows = [dict(case_id=str(index), human_option='A' if index % 2 else 'B',
                 blind=blind, metadata=metadata) for index in range(4)]
    value = dict(kind=proof.KIND, source_study='parent', source_arm='luna', change='identity features')
    spec = dict(kind=proof.KIND, proposal=value, data_ref='d-0001', information_end=1,
        training_sha256=digest(rows), feature_channel=joint.CHANNEL,
        channel=joint.channel_document(layout), feature_config={'provider': 'codex_cli', 'model': 'test'})
    entries = {row['case_id']: dict(status='ok', input_sha256=digest(row),
        features=observations(blind), features_sha256=digest(observations(blind)),
        trace_ref=f'{index:032x}', previous_traces=[], attempts=1) for index, row in enumerate(rows)}
    for name, value in (('proposal.json', value), ('spec.json', spec), ('training.json', {'rows': rows}),
                        ('base_layout.json', layout), ('feature_channel.json', spec['channel'])):
        save(directory / name, value)
    rows = read(directory / 'training.json')['rows']
    checkpoint = audit.checkpoint(directory, spec, rows)
    save(directory / 'features.json', {**checkpoint, 'entries': entries})
    for entry in entries.values():
        save(directory / 'traces' / (entry['trace_ref'] + '.json'), {'status': 'ok'})
    return directory, spec, rows, entries, layout


def stub_reconstruction(monkeypatch, study):
    directory, spec, rows, entries, layout = study
    def reconstruct(target, value, evidence, *, complete=False):
        files = [target / name for name in ('spec.json', 'training.json', 'base_layout.json', 'feature_channel.json')]
        if complete:
            files.extend([target / 'features.json', *target.joinpath('traces').glob('*.json')])
        return spec, rows, layout, RunSeal(files=files)
    monkeypatch.setattr(proof, 'reconstruct', reconstruct)


def test_joint_matrices_fit_are_367_and_reproducible(study):
    directory, spec, rows, entries, layout = study
    left, right, labels = proof.matrices(rows, entries, layout)
    assert left.shape == right.shape == (4, 367)
    assert np.array_equal(labels, [0, 1, 0, 1])
    fitted = proof._refit(proof.RECIPE, left, right, labels)
    assert fitted['dimensions'] == 367
    assert fitted == proof._refit(proof.RECIPE, left, right, labels)


@pytest.fixture
def refined_study(study):
    directory, spec, rows, entries, layout = study
    spec = copy.deepcopy(spec)
    spec.update(kind='identity_feature_gbdt_v2', feature_channel=refined.CHANNEL,
                channel=refined.channel_document(layout))
    spec['proposal']['kind'] = spec['kind']
    entries = copy.deepcopy(entries)
    for row in rows:
        features = refined_observations(row['blind'])
        entries[row['case_id']].update(features=features, features_sha256=digest(features))
    for name, value in (('proposal.json', spec['proposal']), ('spec.json', spec),
                        ('feature_channel.json', spec['channel'])):
        save(directory / name, value)
    (directory / 'features.json').unlink()
    save(directory / 'features.json', {**audit.checkpoint(directory, spec, rows), 'entries': entries})
    return directory, spec, rows, entries, layout


def test_refined_matrices_fixed_fit_are_385_without_v1_fallback(refined_study):
    directory, spec, rows, entries, layout = refined_study
    left, right, labels = proof.matrices(rows, entries, layout, spec['feature_channel'])
    assert left.shape == right.shape == (4, 385)
    scorer = proof._refit(proof.RECIPE, left, right, labels)
    assert scorer['dimensions'] == 385
    assert scorer == proof._refit(proof.RECIPE, left, right, labels)
    with pytest.raises(ValueError):
        proof.matrices(rows, entries, layout, joint.CHANNEL)
    with pytest.raises(ConfigError, match='unsupported'):
        proof.matrices(rows, entries, layout, 'identity_joint_v99')


def test_refined_run_keeps_single_scorer_and_production_unchanged(monkeypatch, refined_study):
    stub_run(monkeypatch, refined_study)
    directory, spec, rows, entries, layout = refined_study
    pointers = versions.PRIVATE / 'pointers.json'
    save(pointers, {'production_judge': 'j-0018'})
    before = pointers.read_bytes()
    ref = training.run(directory, 1)
    target = versions.judge_dir(ref)
    assert target['config']['feature_channel'] == refined.CHANNEL
    assert target['config']['decision_policy'] == 'gbdt_only'
    assert read(target['dir'] / 'scorer.json')['dimensions'] == 385
    assert read(target['dir'] / 'source_judge.json')['origin'] == spec['kind']
    assert (target['dir'] / 'prompt.md').read_text() == refined.prompt_template()
    assert training.run(directory, 1) == ref
    assert pointers.read_bytes() == before


def test_refined_resume_only_extracts_missing_rows(monkeypatch, refined_study):
    directory, spec, rows, entries, layout = refined_study
    value = read(directory / 'features.json')
    value['entries'].pop(rows[-1]['case_id'])
    save(directory / 'features.json', value)
    monkeypatch.setattr(validation, 'verify_training', lambda *args, **kwargs: RunSeal())
    monkeypatch.setattr(operations, 'CodexJudgeClient', lambda cfg: object())
    monkeypatch.setattr(joint, 'extract', lambda *args: pytest.fail('v1 fallback forbidden'))
    calls = []
    def extract(client, blind, guard):
        calls.append(blind)
        return refined_observations(blind)
    monkeypatch.setattr(refined, 'extract', extract)
    assert operations.train_features(directory, spec, rows, 1, 0)
    assert operations.train_features(directory, spec, rows, 1, 0)
    assert len(calls) == 1
    assert read(directory / 'features.json')['entries'][rows[0]['case_id']] == entries[rows[0]['case_id']]


def test_refined_verification_uses_frozen_channel(monkeypatch, refined_study):
    stub_reconstruction(monkeypatch, refined_study)
    directory, spec, rows, entries, layout = refined_study
    calls = []
    monkeypatch.setattr(validation, 'verify_features', lambda *args, **kwargs: calls.append(kwargs))
    validation.verify_training(directory, spec, rows, entries, complete=True).check()
    assert calls == [dict(complete=True, channel=refined.CHANNEL)]
    changed = copy.deepcopy(spec)
    changed['feature_channel'] = joint.CHANNEL
    with pytest.raises(ConfigError, match='类型与通道不符'):
        proof.candidate_config(changed, {'prompt.md': 'hash'})


def test_refined_feature_request_has_actual_independent_evidence(refined_study):
    directory, spec, rows, entries, layout = refined_study
    row = rows[0]
    features = entries[row['case_id']]['features']
    operation = dict(round=0, events=[dict(kind='codex', status='ok',
        request=dict(prompt=refined.prompt_for(row['blind']), schema=refined.response_schema(row['blind']),
                     config=spec['feature_config']), response=dict(text=json.dumps(features)))])
    evidence = audit.Evidence()
    try:
        evidence.feature_request(operation, row['case_id'], row['blind'], features,
                                 spec['feature_config'], channel=refined.CHANNEL)
        operation['events'][0]['request']['prompt'] = joint.prompt_for(row['blind'])
        with pytest.raises(ConfigError, match='actual feature'):
            evidence.feature_request(operation, row['case_id'], row['blind'], features,
                                     spec['feature_config'], channel=refined.CHANNEL)
    finally:
        evidence.store.db.close()


def test_reconstruction_matches_real_training_rows_json(monkeypatch, study, case):
    directory, spec, rows, entries, layout = study
    parent = versions.PRIVATE / 'judge_training' / 'parent'
    parent.mkdir()
    data, generator = versions.PRIVATE / 'data', versions.PRIVATE / 'generator'
    data.mkdir()
    generator.mkdir()
    source_spec = dict(data_ref='d-0001', generator_ref='g-0001', information_end=1,
        training_total=1, inputs={}, feature_configs={'luna': spec['feature_config']})
    save(parent / 'spec.json', source_spec)
    save(parent / 'source_audit.json', {'training_information_end': 1})
    generated = {case['case_id']: dict(status='ok', replies=['九点'])}
    original = audit.training_rows([case], {'entries': generated})
    assert isinstance(original[0]['metadata']['recent_speakers'], tuple)
    assert isinstance(original[0]['metadata']['_frozen_schema_keys'], tuple)
    monkeypatch.setattr(proof, 'source', lambda value: (parent, source_spec))
    monkeypatch.setattr(versions, 'data_version_dir', lambda ref: data)
    monkeypatch.setattr(versions, 'generator_dir', lambda ref: generator)
    monkeypatch.setattr(audit, 'verified_input_paths', lambda value: [])
    monkeypatch.setattr(audit, 'sources', lambda *args: {'train': [case]})
    monkeypatch.setattr(audit, 'lines', lambda path: [])
    monkeypatch.setattr(audit, 'generation_cache', lambda *args: nullcontext())
    monkeypatch.setattr(audit, 'generations', lambda *args: generated)
    monkeypatch.setattr(proof, 'base_layout', lambda target: layout)
    evidence = audit.Evidence()
    try:
        expected, reconstructed, _, _ = proof.reconstruct(directory, spec['proposal'], evidence)
    finally:
        evidence.store.db.close()
    save(directory / 'spec.json', expected)
    save(directory / 'training.json', {'rows': reconstructed})
    (directory / 'features.json').unlink()
    persisted = read(directory / 'training.json')['rows']
    assert reconstructed == persisted
    assert digest(original) == digest(persisted)
    proof.verify_training(directory, expected, persisted).check()


@pytest.mark.parametrize('origin', [dict(origin='other', study='joint'),
    dict(origin=proof.KIND, study='../joint'), dict(origin=proof.KIND, study='joint', extra=True)])
def test_dependencies_reject_wrong_origin_before_loading(study, origin):
    directory = study[0]
    save(directory / 'source_judge.json', origin)
    with pytest.raises(ConfigError, match='来源无效'):
        proof.dependencies(directory)


@pytest.mark.parametrize('part', ['model', 'channel', 'rows', 'layout'])
def test_joint_verifier_rejects_frozen_input_changes(monkeypatch, study, part):
    stub_reconstruction(monkeypatch, study)
    directory, spec, rows, entries, layout = study
    changed = copy.deepcopy(spec)
    changed_rows = copy.deepcopy(rows)
    if part == 'model':
        changed['feature_config']['model'] = 'other'
    elif part == 'channel':
        changed['channel']['schema'] = 'other'
    elif part == 'rows':
        changed_rows[0]['human_option'] = 'A'
    else:
        save(directory / 'base_layout.json', {})
    with pytest.raises(ConfigError):
        proof.verify_training(directory, changed, changed_rows, entries, complete=True)


def test_complete_verifier_cannot_skip_features(monkeypatch, study):
    stub_reconstruction(monkeypatch, study)
    directory, spec, rows, entries, layout = study
    with pytest.raises(ConfigError, match='不能跳过'):
        proof.verify_training(directory, spec, rows, complete=True)


def test_complete_verifier_seals_checkpoint_during_verification(monkeypatch, study):
    stub_reconstruction(monkeypatch, study)
    directory, spec, rows, entries, layout = study
    def changed(*args, **kwargs):
        save(directory / 'features.json', {})
    monkeypatch.setattr(validation, 'verify_features', changed)
    with pytest.raises(ConfigError, match='冻结输入变化'):
        proof.verify_training(directory, spec, rows, entries, complete=True)


def test_prepare_reuses_archived_inputs(monkeypatch, study):
    stub_reconstruction(monkeypatch, study)
    directory, spec, rows, entries, layout = study
    (directory / 'spec.json').unlink()
    monkeypatch.setattr(training.runtime, 'archive_inputs', lambda value: pytest.fail('must reuse archive'))
    monkeypatch.setattr(proof, 'reconstruct', lambda *args, **kwargs: (spec, rows, layout, RunSeal()))
    assert training.prepare(directory) == spec


def stub_run(monkeypatch, study):
    directory, spec, rows, entries, layout = study
    monkeypatch.setattr(operations, 'train_features', lambda *args: True)
    monkeypatch.setattr(proof, 'verify_training', lambda *args, **kwargs: RunSeal())
    monkeypatch.setattr(proof, 'proof_files', lambda *args: {})
    monkeypatch.setattr(validation, 'require_materials', lambda *args: None)


def test_run_creates_only_joint_scorer_and_resumes_without_pointer_change(monkeypatch, study):
    stub_run(monkeypatch, study)
    directory, spec, rows, entries, layout = study
    pointers = versions.PRIVATE / 'pointers.json'
    save(pointers, {'production_judge': 'j-0018'})
    before = pointers.read_bytes()
    ref = training.run(directory, 1)
    target = versions.judge_dir(ref)
    assert target['config']['feature_channel'] == joint.CHANNEL
    assert target['config']['decision_policy'] == 'gbdt_only'
    assert set(target['config']['assets']) == {'base_layout.json', 'feature_channel.json',
        'scorer.json', 'source_judge.json', 'learning.json'}
    assert training.run(directory, 1) == ref
    assert pointers.read_bytes() == before
    assert read(directory / 'fit_receipt.json')['evaluation_used_for_fit'] is False


def test_run_rejects_changed_scorer_before_candidate_creation(monkeypatch, study):
    stub_run(monkeypatch, study)
    directory = study[0]
    save(directory / 'scorer.json', {'forged': True})
    with pytest.raises(ConfigError, match='scorer.json'):
        training.run(directory, 1)
    assert not (directory / 'candidate.json').exists()


@pytest.mark.parametrize('change', ['hash', 'study'])
def test_run_rejects_forged_candidate_checkpoint(monkeypatch, study, change):
    stub_run(monkeypatch, study)
    directory = study[0]
    ref = training.run(directory, 1)
    if change == 'hash':
        save(directory / 'candidate.json', {'judge_ref': ref, 'artifact_sha256': 'wrong'})
    else:
        target = versions.judge_dir(ref)['dir'] / 'source_judge.json'
        target.parent.chmod(0o700)
        target.chmod(0o600)
        save(target, {'origin': proof.KIND, 'study': 'other'})
    with pytest.raises(ConfigError, match='断点'):
        training.run(directory, 1)


def test_feature_resume_only_requests_missing_rows(monkeypatch, study):
    directory, spec, rows, entries, layout = study
    value = read(directory / 'features.json')
    value['entries'].pop(rows[-1]['case_id'])
    save(directory / 'features.json', value)
    monkeypatch.setattr(validation, 'verify_training', lambda *args, **kwargs: RunSeal())
    monkeypatch.setattr(operations, 'CodexJudgeClient', lambda cfg: object())
    calls = []
    def extract(client, blind, guard):
        calls.append(blind)
        return observations(blind)
    monkeypatch.setattr(joint, 'extract', extract)
    assert operations.train_features(directory, spec, rows, 1, 0)
    assert len(calls) == 1
    assert operations.train_features(directory, spec, rows, 1, 0)
    assert len(calls) == 1
    saved = read(directory / 'features.json')['entries'][rows[-1]['case_id']]
    trace = read(directory / 'traces' / (saved['trace_ref'] + '.json'))
    assert len(trace['operations']) == 1
    assert trace['operations'][0]['kind'] == 'feature_extraction'
    assert trace['operations'][0]['branch'] == 'training'


def test_feature_entry_allows_active_outputs_without_repeating_requests(monkeypatch, study):
    directory, spec, rows, entries, layout = study
    def verify(*args, **kwargs):
        save(directory / 'transport_profiles' / 'active.json', {'elapsed': 1})
        save(directory / 'state.json', {'phase': 'extracting'})
        return RunSeal()
    monkeypatch.setattr(validation, 'verify_training', verify)
    monkeypatch.setattr(operations, 'CodexJudgeClient', lambda cfg: pytest.fail('must reuse'))
    assert operations.train_features(directory, spec, rows, 1, 0)
    assert read(directory / 'features.json')['entries'] == entries


@pytest.mark.parametrize('target', ['features', 'trace', 'created_checkpoint'])
def test_feature_entry_rejects_reused_input_changes(monkeypatch, study, target):
    directory, spec, rows, entries, layout = study
    if target == 'created_checkpoint':
        (directory / 'features.json').unlink()
    def verify(*args, **kwargs):
        path = (directory / 'traces' / (entries[rows[0]['case_id']]['trace_ref'] + '.json')
                if target == 'trace' else directory / 'features.json')
        save(path, {'changed': True})
        return RunSeal()
    monkeypatch.setattr(validation, 'verify_training', verify)
    monkeypatch.setattr(operations, 'CodexJudgeClient', lambda cfg: pytest.fail('must reject first'))
    with pytest.raises(ConfigError, match='变化'):
        operations.train_features(directory, spec, rows, 1, 0)


@pytest.fixture
def archived_checkpoint(tmp_path):
    snapshot = tmp_path / 'snapshot'
    path = snapshot / 'src/iteration/training_operations.py'
    path.parent.mkdir(parents=True)
    path.write_text('''def train_features(directory):
    from src.iteration.materials.seals import RunSeal
    from src.infrastructure.storage import write_json
    previous = RunSeal([directory])
    write_json(directory / 'transport_profiles' / 'active.json', {'elapsed': 2})
    previous.check()
    return 'reused'
''')
    from src.infrastructure.config import sha256_file
    save(snapshot / 'manifest.json', {'files': {
        'src/iteration/training_operations.py': sha256_file(path)}})
    namespace = {}
    exec(compile(path.read_text(), str(path), 'exec'), namespace)
    archived = SimpleNamespace(__file__=str(path), train_features=namespace['train_features'])
    directory = tmp_path / 'study'
    directory.mkdir()
    save(directory / 'features.json', {'entries': {}})
    return snapshot, directory, archived


def test_checkpoint_transport_adapts_only_guard_and_restores_archive(archived_checkpoint):
    snapshot, directory, archived = archived_checkpoint
    original = archived.train_features
    before = (snapshot / 'src/iteration/training_operations.py').read_bytes()
    with pytest.raises(RuntimeError, match='interrupted'):
        with training_checkpoint.install(snapshot, archived, directory):
            assert archived.train_features(directory) == 'reused'
            raise RuntimeError('interrupted')
    assert archived.train_features is original
    assert (snapshot / 'src/iteration/training_operations.py').read_bytes() == before
    receipt, = (directory / 'checkpoint_transports').glob('*.json')
    assert read(receipt)['request_identity'] == 'unchanged'


@pytest.mark.parametrize('kind', ['wiki_search_gbdt_v1', 'wiki_search_supplement_gbdt_v1', 'identity_feature_gbdt_v1'])
@pytest.mark.parametrize('rejected', [False, True])
def test_checkpoint_transport_restores_before_parsing_once(archived_checkpoint, monkeypatch, kind, rejected):
    snapshot, directory, archived = archived_checkpoint
    path = snapshot / 'src/iteration/training_operations.py'
    path.write_text('''def train_features(directory, spec, rows):
    from src.iteration.materials import validation
    from src.iteration.materials.seals import RunSeal
    previous = RunSeal([directory])
    try:
        value = checkpoint(directory, spec, rows)
    except (KeyError, ValueError, TypeError):
        raise
    seal = validation.verify_training(directory, spec, rows, value['entries'])
    previous.check()
    return value
''')
    from src.infrastructure.config import sha256_file
    save(snapshot / 'manifest.json', {'files': {
        'src/iteration/training_operations.py': sha256_file(path)}})
    calls = []
    wiki = kind.startswith('wiki_search')

    def checkpoint(*args):
        if wiki:
            assert calls == ['verify']
        calls.append('parse')
        return {'entries': {}}

    def verify(*args):
        calls.append('verify')
        if rejected:
            raise ConfigError('source changed')
        return RunSeal()

    namespace = {'checkpoint': checkpoint}
    exec(compile(path.read_text(), str(path), 'exec'), namespace)
    archived.train_features = namespace['train_features']
    archived.checkpoint = checkpoint
    original = archived.train_features
    monkeypatch.setattr(validation, 'verify_training', verify)
    with training_checkpoint.install(snapshot, archived, directory):
        if rejected:
            with pytest.raises(ConfigError, match='source changed'):
                archived.train_features(directory, {'kind': kind}, [])
        else:
            assert archived.train_features(directory, {'kind': kind}, []) == {'entries': {}}
    expected = ['verify'] if wiki and rejected else ['verify', 'parse'] if wiki else ['parse', 'verify']
    assert calls == expected
    assert archived.train_features is original


@pytest.mark.parametrize('damage', ['foreign_module', 'changed_archive'])
def test_checkpoint_transport_rejects_unauthenticated_source(archived_checkpoint, damage):
    snapshot, directory, archived = archived_checkpoint
    original = archived.train_features
    if damage == 'foreign_module':
        archived.__file__ = __file__
    else:
        (snapshot / 'src/iteration/training_operations.py').write_text('changed')
    with pytest.raises(ConfigError, match='authenticated archive'):
        with training_checkpoint.install(snapshot, archived, directory):
            pytest.fail('unauthenticated source entered')
    assert archived.train_features is original
    assert not (directory / 'checkpoint_transports').exists()


@pytest.mark.parametrize('changed', ['outputs', 'features.json', 'scorer.json', 'trace.json'])
def test_candidate_dependencies_seal_proofs_not_active_outputs(monkeypatch, study, changed):
    directory, spec, rows, entries, layout = study
    spec['generator_ref'] = 'g-0001'
    save(directory / 'spec.json', spec)
    target = directory.parent / 'candidate'
    save(target / 'source_judge.json', {'origin': proof.KIND, 'study': directory.name})
    parent, data, generator = (directory.parent / name for name in ('parent', 'data', 'generator'))
    for path in (parent, data, generator):
        path.mkdir()
    frozen = [directory / name for name in ('features.json', 'scorer.json', 'trace.json')]
    for path in frozen[1:]:
        save(path, {'original': True})
    monkeypatch.setattr(proof, 'source', lambda value: (parent, {}))
    monkeypatch.setattr(proof, 'proof_files', lambda *args: {str(path): 'hash' for path in frozen})
    monkeypatch.setattr(audit, 'verified_input_paths', lambda value: [])
    monkeypatch.setattr(versions, 'data_version_dir', lambda ref: data)
    monkeypatch.setattr(versions, 'generator_dir', lambda ref: generator)
    directories, files, packages = proof.dependencies(target)
    assert directory not in directories
    assert set(frozen) <= set(files)
    seal = RunSeal(directories, files)
    if changed == 'outputs':
        save(directory / 'state.json', {'phase': 'finished'})
        save(directory / 'transport_profiles' / 'active.json', {'elapsed': 2})
        seal.check()
    else:
        save(directory / changed, {'changed': True})
        with pytest.raises(ConfigError, match='冻结输入变化'):
            seal.check()


@pytest.mark.parametrize('damage', [None, 'foreign_module', 'changed_archive'])
def test_candidate_dependency_transport_authenticates_and_restores(tmp_path, damage):
    from src.infrastructure.config import sha256_file
    snapshot = tmp_path / 'snapshot'
    archived = snapshot / 'src/iteration/identity_training_evidence.py'
    archived.parent.mkdir(parents=True)
    archived.write_text('authenticated archive evidence')
    save(snapshot / 'manifest.json', {'files': {
        'src/iteration/identity_training_evidence.py': sha256_file(archived)}})
    directory = tmp_path / 'study'
    save(directory / 'spec.json', {})
    frozen = directory / 'features.json'
    save(frozen, {'entries': {}})
    original = lambda target: ([directory], [], ['numpy'])
    evidence = SimpleNamespace(__file__=str(archived), dependencies=original,
        candidate_study=lambda target: directory, read=read,
        proof_files=lambda *args: {str(frozen): sha256_file(frozen)})
    before = archived.read_bytes()
    if damage == 'foreign_module':
        evidence.__file__ = __file__
    elif damage == 'changed_archive':
        archived.write_text('changed')
    if damage:
        with pytest.raises(ConfigError, match='authenticated archive'):
            with training_checkpoint.candidate_dependencies(snapshot, directory, evidence):
                pytest.fail('unauthenticated source entered')
        assert evidence.dependencies is original
        return
    with pytest.raises(RuntimeError, match='interrupted'):
        with training_checkpoint.candidate_dependencies(snapshot, directory, evidence):
            directories, files, packages = evidence.dependencies(tmp_path / 'candidate')
            assert directories == [] and files == [frozen] and packages == ['numpy']
            seal = RunSeal(directories, files)
            save(directory / 'transport_profiles' / 'active.json', {'elapsed': 2})
            seal.check()
            save(frozen, {'changed': True})
            with pytest.raises(ConfigError, match='冻结输入变化'):
                seal.check()
            raise RuntimeError('interrupted')
    assert evidence.dependencies is original
    assert archived.read_bytes() == before


ENVIRONMENT_ERROR = ('Codex Judge 执行失败（exit 1）：Error: failed to initialize '
                     'in-process app-server client: Operation not permitted (os error 1)')


@pytest.mark.parametrize('error', [PermissionError('cannot start codex'),
    RuntimeError('Codex configuration preflight exited during initialize'),
    RuntimeError('Codex configuration preflight exited during config/read'),
    RuntimeError(ENVIRONMENT_ERROR), RuntimeError(ENVIRONMENT_ERROR.replace('Operation not permitted', 'Permission denied'))])
def test_feature_environment_errors_are_task_failures(error):
    assert operations._feature_environment_unavailable(error)


@pytest.mark.parametrize('error', [ValueError(ENVIRONMENT_ERROR), RuntimeError('request timeout'),
    RuntimeError('Codex Judge 执行失败（exit 1）：could not create PATH aliases: Operation not permitted'),
    RuntimeError('failed to initialize in-process app-server client: Operation not permitted'),
    RuntimeError(ENVIRONMENT_ERROR.replace('Operation not permitted', 'connection refused'))])
def test_model_or_warning_errors_are_not_permission_failures(error):
    assert not operations._feature_environment_unavailable(error)


def incomplete_features(monkeypatch, study):
    directory, spec, rows, entries, layout = study
    value = read(directory / 'features.json')
    value['entries'] = {rows[0]['case_id']: entries[rows[0]['case_id']],
                        rows[1]['case_id']: {**entries[rows[1]['case_id']], 'status': 'failed'}}
    save(directory / 'features.json', value)
    monkeypatch.setattr(validation, 'verify_training', lambda *args, **kwargs: RunSeal())
    monkeypatch.setattr(operations, 'CodexJudgeClient', lambda cfg: object())
    return value


def test_permission_failure_stops_queue_preserves_history_and_resumes_only_gaps(monkeypatch, study):
    directory, spec, rows, entries, layout = study
    before = incomplete_features(monkeypatch, study)
    calls = []
    def fail(client, blind, guard):
        calls.append(blind)
        raise RuntimeError(ENVIRONMENT_ERROR)
    monkeypatch.setattr(joint, 'extract', fail)
    with pytest.raises(operations.FeatureEnvironmentUnavailable, match='修复权限后续跑原任务'):
        operations.train_features(directory, spec, rows, 1, 0)
    failed = read(directory / 'features.json')['entries']
    assert len(calls) == 1
    assert set(failed) == {rows[0]['case_id'], rows[1]['case_id']}
    assert failed[rows[0]['case_id']] == before['entries'][rows[0]['case_id']]
    entry = failed[rows[1]['case_id']]
    assert entry['attempts'] == 2
    assert entry['previous_traces'] == [entries[rows[1]['case_id']]['trace_ref']]
    assert entry['error_kind'] == 'feature_environment_unavailable'
    trace = read(directory / 'traces' / (entry['trace_ref'] + '.json'))
    assert trace['status'] == trace['operations'][0]['status'] == 'failed'
    assert trace['operations'][0]['error']['message'] == ENVIRONMENT_ERROR
    def recover(client, blind, guard):
        calls.append(blind)
        return observations(blind)
    monkeypatch.setattr(joint, 'extract', recover)
    assert operations.train_features(directory, spec, rows, 1, 0)
    resumed = read(directory / 'features.json')['entries']
    assert len(calls) == 4
    assert resumed[rows[0]['case_id']] == before['entries'][rows[0]['case_id']]
    assert resumed[rows[1]['case_id']]['previous_traces'] == [*entry['previous_traces'], entry['trace_ref']]
    assert all(value['status'] == 'ok' for value in resumed.values())


def test_environment_failure_drains_and_checkpoints_inflight_success(monkeypatch, study):
    directory, spec, rows, entries, layout = study
    incomplete_features(monkeypatch, study)
    started, failure_saved = Barrier(2), Event()
    calls = []
    def extract(client, blind, guard):
        slot = len(calls)
        calls.append(blind)
        started.wait(timeout=5)
        if slot == 0:
            raise RuntimeError(ENVIRONMENT_ERROR)
        assert failure_saved.wait(timeout=5)
        return observations(blind)
    monkeypatch.setattr(joint, 'extract', extract)
    def checkpoint(path, value):
        save(path, value)
        if any(entry.get('error_kind') == 'feature_environment_unavailable' for entry in value['entries'].values()):
            failure_saved.set()
    monkeypatch.setattr(operations, 'write_json', checkpoint)
    with pytest.raises(operations.FeatureEnvironmentUnavailable):
        operations.train_features(directory, spec, rows, 2, 0)
    saved = read(directory / 'features.json')['entries']
    assert len(calls) == 2
    assert len(saved) == 3
    assert sum(entry['status'] == 'ok' for entry in saved.values()) == 2
    assert rows[-1]['case_id'] not in saved


@pytest.mark.parametrize('error', [ValueError('身份特征状态或题内证据非法'), RuntimeError('request timeout')])
def test_non_environment_failure_keeps_bounded_case_retries(monkeypatch, study, error):
    directory, spec, rows, entries, layout = study
    value = read(directory / 'features.json')
    value['entries'].pop(rows[-1]['case_id'])
    save(directory / 'features.json', value)
    monkeypatch.setattr(validation, 'verify_training', lambda *args, **kwargs: RunSeal())
    monkeypatch.setattr(operations, 'CodexJudgeClient', lambda cfg: object())
    calls = []
    def fail(client, blind, guard):
        calls.append(blind)
        raise error
    monkeypatch.setattr(joint, 'extract', fail)
    assert not operations.train_features(directory, spec, rows, 1, 0)
    assert len(calls) == 3
    entry = read(directory / 'features.json')['entries'][rows[-1]['case_id']]
    assert entry['status'] == 'failed'
    assert entry['attempts'] == 3
    assert len(entry['previous_traces']) == 2
    assert 'error_kind' not in entry


def test_training_environment_failure_requires_attention_without_pointer_change(monkeypatch, study):
    from src.iteration import training as pipeline
    directory = study[0]
    pointers = versions.PRIVATE / 'pointers.json'
    save(pointers, {'production_judge': 'j-0018'})
    before = pointers.read_bytes()
    monkeypatch.setattr(pipeline.runtime, 'require_current', lambda target: None)
    def fail(target, workers, *, preflight_only=False):
        raise operations.FeatureEnvironmentUnavailable(ENVIRONMENT_ERROR)
    monkeypatch.setattr(training, 'run', fail)
    with pytest.raises(operations.FeatureEnvironmentUnavailable):
        pipeline.run(directory.name, 1)
    state = read(directory / 'state.json')
    assert state['status'] == 'needs_attention'
    assert state['reason'] == 'feature_environment_unavailable'
    assert directory.name not in {job['id'] for job in pipeline.pending()}
    assert pointers.read_bytes() == before
