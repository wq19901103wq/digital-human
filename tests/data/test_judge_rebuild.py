from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from leakage_support import historical
from src.data import history_build, judge_isolation, judge_rebuild
from src.data.history.sources import load, stamp
from src.infrastructure.config import ConfigError, sha256_file
from src.infrastructure.storage import read_json, write_json
from src.iteration import material_compatibility as materials, versions
from src.iteration.materials.seals import InputSeal


@pytest.fixture
def population(tmp_path, monkeypatch):
    root = tmp_path / 'instance'
    for key, value in dict(PRIVATE=root, DATA_ROOT=root / 'data',
                           GEN_ROOT=root / 'generators', POINTERS_PATH=root / 'pointers.json').items():
        monkeypatch.setattr(versions, key, value)
    source = historical(root / 'data' / 'd-0001')
    purpose = read_json(source.directory / 'purposes.json')
    source.roles['judge_training'] = source.cases[1:2]
    training_path = source.directory / purpose['roles']['judge_training']['file']
    history_build.write_rows(training_path, source.roles['judge_training'])
    purpose['roles']['judge_training']['sha256'] = sha256_file(training_path)
    purpose['protocol'].update(seed=42, learning_chat_cap=10, evaluation_chat_cap=10)
    write_json(source.directory / 'purposes.json', purpose)
    generator = root / 'generators' / 'g-0001'
    generator.mkdir(parents=True)
    write_json(generator / 'config.json', {})
    write_json(generator / 'learning.json', dict(information_end=999999))
    learning = [materials._row(source.roles['judge_training'][0], True)]

    def bound_sources(directory, bindings, *, detailed=False):
        assert directory == generator
        assert detailed
        path = generator / 'learning.json'
        bindings[str(path.resolve())] = sha256_file(path)
        return dict(ranker_targets=learning), 'd-0001'

    monkeypatch.setattr(judge_rebuild, 'ranker_sources', bound_sources)
    monkeypatch.setattr(materials, 'ranker_sources', bound_sources)
    return source, generator, learning


def test_rebuild_preserves_population_quotas_and_fixed_bytes(population):
    source, generator, _ = population
    before = {name: (source.directory / name).read_bytes()
              for name in judge_rebuild.preserved_files(load(source.directory).purpose)}
    result = judge_rebuild.rebuild('d-0001', generator.name, build=True)
    directory = versions.data_version_dir(result['data_ref'])
    assert result['totals'] == dict(judge_training=1, judge_development=2)
    assert result['replaced'] == dict(judge_training=1, judge_development=0)
    assert result['adopted'] is False and result['model_requests'] == 0
    assert all((directory / name).read_bytes() == content for name, content in before.items())
    assert judge_isolation.certify(directory, generator)['passed']
    assert not versions.POINTERS_PATH.exists()


def test_selection_allows_later_training_without_shrinking(population):
    source, _, learning = population
    late = source.cases[5]
    selected, retained = judge_rebuild.select([late],
        {role: source.roles[role] for role in judge_rebuild.ROLES}, source.roles['fixed_test'],
        learning, load(source.directory).protocol, 42)
    assert selected['judge_training'] == [late]
    assert retained == dict(judge_training=0, judge_development=2)
    assert late['source_span']['end_timestamp'] > load(source.directory).protocol['development_start']


def test_population_rejects_omitted_source_even_with_refrozen_proof(population):
    _, generator, _ = population
    result = judge_rebuild.rebuild('d-0001', generator.name, build=True)
    directory = versions.data_version_dir(result['data_ref'])
    path = directory / 'judge_population.json'
    proof = read_json(path)
    del proof['inputs'][str((generator / 'learning.json').resolve())]
    directory.chmod(0o755)
    path.chmod(0o644)
    write_json(path, proof)
    purpose_path = directory / 'purposes.json'
    purpose = read_json(purpose_path)
    purpose['judge_isolation']['population_sha256'] = sha256_file(path)
    purpose_path.chmod(0o644)
    write_json(purpose_path, purpose)
    with pytest.raises(ConfigError, match='完整绑定'):
        judge_rebuild.verify_population(directory)


@pytest.mark.parametrize('changed_file', ['spec.json', 'isolation.json'])
@pytest.mark.parametrize('policy', [judge_isolation.POLICY, judge_isolation.SOURCE_POLICY])
def test_study_issues_bound_permits_and_rejects_changed_inputs(population, monkeypatch, changed_file, policy):
    source, generator, _ = population
    before = {path: path.read_bytes() for path in source.directory.iterdir() if path.is_file()}
    if policy == judge_isolation.POLICY:
        result = judge_rebuild.rebuild('d-0001', generator.name, build=True)
        data = versions.data_version_dir(result['data_ref'])
    else:
        data = source.directory
    directory = versions.PRIVATE / 'judge_training' / 'synthetic-isolation'
    directory.mkdir(parents=True)
    proof_path = directory / 'isolation.json'
    write_json(proof_path, judge_isolation.certify(data, generator, policy=policy))
    role_path = data / read_json(data / 'purposes.json')['roles']['judge_training']['file']
    inputs = [*load(data).files, role_path, proof_path,
              generator / 'config.json', generator / 'learning.json']
    if policy == judge_isolation.POLICY:
        inputs.append(data / 'judge_population.json')
    else:
        inputs.extend(map(Path, read_json(proof_path)['bindings']))
    spec = dict(id=directory.name, kind='history_gbdt_training', dataset='training',
        data_ref=data.name, generator_ref=generator.name, isolation_policy=policy,
        inputs={str(path.resolve()): sha256_file(path) for path in inputs})
    write_json(directory / 'spec.json', spec)
    seal = InputSeal({path.resolve(): stamp(path) for path in inputs})
    case = load(data).role('judge_training')[0]
    with pytest.raises(ConfigError, match='不属于冻结角色'):
        judge_isolation.generation_permits(spec, load(data).role('judge_development')[:1], seal)
    with pytest.raises(ConfigError, match='直接输入封印'):
        judge_isolation.generation_permits(spec, [case], InputSeal({}))
    from src.iteration import pack_transport
    from src.iteration.materials import seals

    permits = judge_isolation.generation_permits(spec, [case], seal)
    archive = pack_transport.load_external_module('_test_judge_archive_seals', Path(seals.__file__))
    archived_seal = archive.InputSeal(seal.files)
    archived_seal.generation_permits = permits
    validation = SimpleNamespace(execution_seal=lambda: archived_seal,
                                 verify_generation=lambda: archived_seal)
    with pack_transport.runtime_inputs_transport(validation, seals.runtime_inputs):
        watch = validation.verify_generation()
        assert isinstance(watch, InputSeal)
        assert watch.generation_permits is permits
        permit = watch.generation_permits[case['case_id']]
    monkeypatch.setattr(judge_isolation, 'certify', lambda *args: pytest.fail('逐题重扫来源'))
    permit.check(case, data, generator)
    changed = deepcopy(case)
    changed['context'][0]['text'] += '篡改'
    for sample, data_path, gen_path in ((changed, data, generator),
            (case, data.parent / 'd-other', generator), (case, data, generator.parent / 'g-other')):
        with pytest.raises(ConfigError, match='不能跨题'):
            permit.check(sample, data_path, gen_path)
    write_json(directory / changed_file, {})
    with pytest.raises(ConfigError, match='冻结输入变化'):
        permit.check(case, data, generator)
    assert all(path.read_bytes() == content for path, content in before.items())


def test_source_policy_requires_explicit_study_and_authenticates_original_generator_data(population, monkeypatch):
    source, generator, _ = population
    from src.iteration.materials import validation
    spec = dict(kind='history_gbdt_training', data_ref=source.directory.name, generator_ref=generator.name)
    assert judge_isolation.study_mode(spec) is None
    spec['isolation_policy'] = judge_isolation.SOURCE_POLICY
    assert judge_isolation.study_mode(spec)['policy'] == judge_isolation.SOURCE_POLICY
    (generator / 'ranker').mkdir()
    proof = generator / 'ranker/provenance.json'
    write_json(proof, dict(data_ref='d-original'))
    write_json(generator / 'learning.json', dict(asset_files={'ranker/provenance.json': sha256_file(proof)}))
    calls = []
    monkeypatch.setattr(validation, 'require_materials', lambda *args: calls.append(args))
    judge_isolation.require_generator(spec)
    assert calls == [('d-original', [generator])]
    write_json(proof, dict(data_ref='d-forged'))
    with pytest.raises(ConfigError, match='原始学习来源'):
        judge_isolation.require_generator(spec)
    with pytest.raises(ConfigError, match='只适用于'):
        judge_isolation.study_mode({**spec, 'kind': 'judge_eval'})


def test_policy_is_explicit_and_unknown_modes_fail_closed():
    assert judge_isolation.configuration({}) is None
    for value in ({}, {'policy': 'ignore_time'}, {'policy': judge_isolation.POLICY}):
        with pytest.raises(ConfigError, match='未知或不完整'):
            judge_isolation.configuration(dict(judge_isolation=value))


def test_certification_reuses_only_unchanged_bound_inputs(population, monkeypatch):
    source, generator, _ = population
    original = materials.training_isolation
    calls = []
    def counted(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)
    monkeypatch.setattr(materials, 'training_isolation', counted)
    result = judge_isolation.certify(source.directory, generator, policy=judge_isolation.SOURCE_POLICY)
    result['passed'] = False
    assert judge_isolation.certify(source.directory, generator, policy=judge_isolation.SOURCE_POLICY)['passed']
    assert len(calls) == 1
    write_json(generator / 'learning.json', {})
    with pytest.raises(ConfigError, match='冻结输入变化'):
        judge_isolation.certify(source.directory, generator, policy=judge_isolation.SOURCE_POLICY)


def test_identity_index_rejects_both_answer_directions_but_not_shared_context():
    first = dict(question_sha256='first', message_ids=['context', 'answer'], answer_ids=['answer'])
    index = judge_isolation.IdentityIndex([first])
    for row in (dict(question_sha256='first', message_ids=['other'], answer_ids=['new']),
                dict(question_sha256='second', message_ids=['answer', 'new'], answer_ids=['new']),
                dict(question_sha256='second', message_ids=['context'], answer_ids=['context'])):
        assert index.conflicts(row)
    assert not index.conflicts(dict(question_sha256='second', message_ids=['context', 'new'], answer_ids=['new']))
