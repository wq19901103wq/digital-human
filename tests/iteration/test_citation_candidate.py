from contextlib import nullcontext
from copy import deepcopy

import numpy as np
import pytest

from src.infrastructure.config import ConfigError, sha256_file
from src.infrastructure.storage import read_json as read, write_json as save
from src.iteration import citation_candidate as candidate, citation_training as training, versions
from src.iteration import citation_recipe as recipe
from src.iteration.materials import validation
from src.iteration.materials.seals import RunSeal
from src.judge.features import citation_features as channel, utterance_attribution_features as utterance
from src.judge.scoring import citation_runtime as runtime
from src.judge.scoring.identity_channels import runtime_class
from test_citation_supplement import (supplemented, prepared_utterance, no_requests, additive_study,
    case, inherited_study, offline_clients, study, bundle, layout, pair, background_pair, sealed_failure)


def test_serving_vectors_and_probability_equal_certified_training(supplemented):
    fixture, directory, spec, rows, entries = supplemented
    document, _ = training.fit(directory, spec, rows, entries)
    judge = runtime.CitationSupplementJudge.__new__(runtime.CitationSupplementJudge)
    judge.model = channel.load_layout(fixture.layout)
    judge.scorer = runtime.GBDTScorer(document)
    left, right, _ = training.vectors(rows, entries, fixture.layout)
    expected = judge.scorer.probability_a(left, right)
    for index, row in enumerate(rows):
        features = entries[row['case_id']]['features']
        actual = channel.option_vectors(judge.model, features, row['blind'], row['metadata'])
        np.testing.assert_array_equal(actual[0], left[index])
        np.testing.assert_array_equal(actual[1], right[index])
        assert judge.probability_a(features, row['blind'], row['metadata']) == expected[index]
    assert channel.extract is utterance.extract and channel.request_parts is utterance.request_parts
    assert runtime_class(channel.CHANNEL) is runtime.CitationSupplementJudge


@pytest.fixture
def publishable(supplemented, monkeypatch):
    fixture, directory, spec, rows, entries = supplemented
    save(directory / 'base_layout.json', fixture.layout)
    document, receipt = training.fit(directory, spec, rows, entries)
    save(directory / 'scorer.json', document)
    save(directory / 'fit_receipt.json', receipt)
    monkeypatch.setattr(training, 'verify_training', lambda *a, **kw: RunSeal())
    monkeypatch.setattr(candidate, 'proof_files', lambda study, spec: {
        str((study / name).resolve()): sha256_file(study / name)
        for name in ('scorer.json', 'fit_receipt.json', 'features.json', 'spec.json')})
    def require_materials(data_ref, directories):
        for target in directories:
            candidate.verify_candidate(data_ref, target, read(target / 'learning.json'))
    monkeypatch.setattr(validation, 'require_materials', require_materials)
    monkeypatch.setattr(validation, 'verified_materials', nullcontext)
    return fixture, directory, spec


def test_publish_resume_preserves_model_and_pointers(publishable):
    fixture, directory, spec = publishable
    pointer = versions.PRIVATE / 'pointers.json'
    save(pointer, dict(production_judge='j-0041', iteration_judge='j-0041'))
    before = pointer.read_bytes()
    scorer = (directory / 'scorer.json').read_bytes()
    ref = candidate.create(directory.name, spec['data_ref'])
    assert candidate.create(directory.name, spec['data_ref']) == ref
    target = versions.judge_dir(ref)['dir']
    assert (target / 'scorer.json').read_bytes() == scorer
    assert pointer.read_bytes() == before
    cfg = read(target / 'config.json')
    assert cfg['feature_channel'] == channel.CHANNEL and cfg['decision_policy'] == 'gbdt_only'
    assert not any(key.startswith('ownership_') for key in cfg)
    assert 'llm' not in cfg


def test_candidate_authentication_reuses_reviewed_channel_transition(publishable, monkeypatch):
    from src.infrastructure.cache import digest
    from src.judge.scoring import identity_bindings

    _, directory, spec = publishable
    ref = candidate.create(directory.name, spec['data_ref'])
    target = versions.judge_dir(ref)['dir']
    record = read(target / 'learning.json')
    before = {path: path.read_bytes() for path in target.iterdir() if path.is_file()}
    frozen = read(target / 'feature_channel.json')
    current = deepcopy(frozen)
    current['code']['judge/codex_transport.py'] = 'reviewed-service-handling'
    monkeypatch.setattr(identity_bindings, 'DOCUMENT_TRANSITIONS', frozenset({
        (digest(frozen), digest(current))}))
    monkeypatch.setattr(channel, 'channel_document', lambda layout: current)

    candidate.verify_candidate(spec['data_ref'], target, record)
    assert all(path.read_bytes() == payload for path, payload in before.items())

    # The same candidate must still reject any document outside the exact pair.
    current['prompt_template'] += '\nchanged extraction'
    with pytest.raises(ConfigError, match='未认证的代码或评分条件变化'):
        candidate.verify_candidate(spec['data_ref'], target, record)


def test_dependencies_capture_same_proofs_without_rehashing_parent(publishable, monkeypatch):
    _, directory, spec = publishable
    ref = candidate.create(directory.name, spec['data_ref'])
    target = versions.judge_dir(ref)['dir']
    parent_file = directory / 'inherited-proof.json'
    save(parent_file, {'frozen': True})
    spec = {**spec, 'inputs': {}}
    save(directory / 'spec.json', spec)
    monkeypatch.setattr(candidate, 'parent_directory', lambda *args: target)
    monkeypatch.setattr(candidate.joint, 'dependencies',
                        lambda parent: ([], [parent_file], ['numpy']))
    own = candidate.proof_paths(directory, spec)
    def forbidden(*args):
        pytest.fail('Dependency discovery must not recompute full proof hashes')
    monkeypatch.setattr(candidate, 'proof_files', forbidden)
    monkeypatch.setattr(candidate, 'sha256_file', forbidden)
    directories, files, packages = candidate.dependencies(target)
    assert directories == [] and packages == ['numpy']
    assert set(files) == {parent_file, *own}
    watched = directory / 'fit_receipt.json'
    seal = RunSeal(files=[path for path in files if path.is_file()])
    save(watched, {'changed': True})
    with pytest.raises(ConfigError, match='冻结输入变化'):
        seal.check()


def test_depth_candidate_refits_all_rows_and_resumes_without_changing_source(publishable, monkeypatch):
    _, directory, spec = publishable
    save(directory / 'runtime.json', {'runtime': 'certified-fixture'})
    pointer = versions.PRIVATE / 'pointers.json'
    save(pointer, dict(production_judge='j-0041', iteration_judge='j-0041'))
    before = {path: path.read_bytes() for path in (pointer, directory / 'scorer.json')}
    original = training.joint._refit
    calls = []
    def refit(config, left, right, labels):
        calls.append((dict(config), left.copy(), right.copy(), labels.copy()))
        return original(config, left, right, labels)
    monkeypatch.setattr(training.joint, '_refit', refit)
    ref = candidate.create(directory.name, spec['data_ref'], recipe_study='depth3', candidate_max_depth=3)
    assert candidate.create(directory.name, spec['data_ref'], recipe_study='depth3', candidate_max_depth=3) == ref
    plan = read(recipe.directory('depth3') / 'plan.json')
    assert plan['recipe'] == {**spec['recipe'], 'max_depth': 3}
    assert plan['training_pairs'] == read(directory / 'fit_receipt.json')['training_pairs']
    baseline = next(row for row in calls if row[0] == spec['recipe'])
    for row in calls:
        for actual, expected in zip(row[1:], baseline[1:]):
            np.testing.assert_array_equal(actual, expected)
    assert any(row[0]['max_depth'] == 3 for row in calls)
    target = versions.judge_dir(ref)['dir']
    assert read(target / 'source_judge.json')['recipe_study'] == 'depth3'
    assert read(target / 'config.json')['decision_policy'] == 'gbdt_only'
    assert all(path.read_bytes() == data for path, data in before.items())
    assert not (directory / 'candidate.json').exists()
    with pytest.raises(ConfigError, match='续跑深度'):
        candidate.create(directory.name, spec['data_ref'], recipe_study='depth3', candidate_max_depth=4)


@pytest.mark.parametrize('file,key', [('plan.json', 'training_pairs'),
    ('scorer.json', 'dimensions'), ('fit_receipt.json', 'training_pairs')])
def test_depth_proof_rejects_tampering(publishable, file, key):
    _, directory, _ = publishable
    save(directory / 'runtime.json', {'runtime': 'certified-fixture'})
    recipe.fitted(directory, 'depth3', 3, prepare=True)
    path = recipe.directory('depth3') / file
    changed = read(path)
    changed[key] = -1
    save(path, changed)
    with pytest.raises(ConfigError, match='变化|不能复现'):
        recipe.verified_fit(directory, 'depth3')


def test_depth_fit_rejects_source_changes_before_writing_model(publishable, monkeypatch):
    _, directory, spec = publishable
    save(directory / 'runtime.json', {'runtime': 'certified-fixture'})
    original = training.joint._refit
    def refit(config, *matrices):
        result = original(config, *matrices)
        if config['max_depth'] != spec['recipe']['max_depth']:
            save(directory / 'runtime.json', {'runtime': 'changed'})
        return result
    monkeypatch.setattr(training.joint, '_refit', refit)
    with pytest.raises(ConfigError, match='冻结输入变化'):
        recipe.fitted(directory, 'depth3', 3, prepare=True)
    assert not (recipe.directory('depth3') / 'scorer.json').exists()


def test_published_candidate_builds_via_real_factory(publishable, monkeypatch):
    from src.judge import judge as factory, codex_transport
    from src.share import versions as shares
    _, directory, spec = publishable
    ref = candidate.create(directory.name, spec['data_ref'])
    info = versions.judge_dir(ref)
    checked = []
    monkeypatch.setattr(shares, 'validate_binding',
                        lambda config: checked.append(config) or {'id': config['share_ref']})
    monkeypatch.setattr(runtime, 'MaterialSeal', lambda directory: RunSeal())
    monkeypatch.setattr(runtime, 'Background', lambda config: RunSeal())
    monkeypatch.setattr(runtime, 'CodexJudgeClient', lambda config: object())
    monkeypatch.setattr(codex_transport, 'install', lambda: None)
    judge = factory.build_judge({}, info)
    assert isinstance(judge, runtime.CitationSupplementJudge)
    assert judge.config == info['config']
    assert judge.scorer.dimensions == len(judge.channel['feature_names'])
    assert checked and all(config == info['config'] for config in checked)
    monkeypatch.setattr(shares, 'validate_binding', lambda config: None)
    with pytest.raises(ConfigError, match='必须绑定'):
        factory.build_judge({}, info)


@pytest.mark.parametrize('field', ['ownership_semantics', 'ownership_correction', 'llm', 'fusion_file'])
def test_serving_rejects_additional_decision_paths(publishable, field):
    _, directory, spec = publishable
    cfg = candidate.candidate_config(spec, {'prompt.md': 'prompt-hash'})
    cfg[field] = 'forbidden'
    with pytest.raises(ConfigError):
        channel.require_policy(cfg)


@pytest.mark.parametrize('damage', ['asset', 'proof', 'config'])
def test_published_candidate_rejects_changed_assets_proof_or_policy(publishable, damage):
    _, directory, spec = publishable
    ref = candidate.create(directory.name, spec['data_ref'])
    target = versions.judge_dir(ref)['dir']
    record = read(target / 'learning.json')
    if damage == 'proof':
        record['evidence_files'] = {}
    else:
        path = target / ('scorer.json' if damage == 'asset' else 'config.json')
        target.chmod(0o755)
        path.chmod(0o644)
        value = read(path)
        value['dimensions' if damage == 'asset' else 'ownership_correction'] = 'changed'
        save(path, value)
    with pytest.raises(ConfigError):
        candidate.verify_candidate(spec['data_ref'], target, record)
