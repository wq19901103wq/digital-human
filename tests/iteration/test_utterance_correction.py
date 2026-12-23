import copy
from contextlib import nullcontext

import pytest

from src.infrastructure.config import ConfigError, sha256_file
from src.infrastructure.storage import read_json as read, write_json as save
from src.iteration import identity_training as training, utterance_correction as correction, versions
from src.iteration import material_compatibility as compatibility
from src.iteration.materials import validation
from src.judge.features import response_role_features as role
from src.judge.features import utterance_correction_features as channel
from tests.iteration.test_identity_training import study, stub_run
from tests.iteration.test_response_role_training import inherited_study, offline_clients
from tests.iteration.test_utterance_attribution_training import additive_study
from tests.judge.test_identity_features import bundle, case, layout, pair
from tests.judge.test_identity_background_features import background_pair


@pytest.fixture
def parents(monkeypatch, additive_study):
    directory, spec, rows, entries, layout, parent_spec = additive_study
    stub_run(monkeypatch, additive_study[:5])
    trained_ref = training.run(directory, 1)
    baseline_ref = spec['proposal']['background_judge']
    monkeypatch.setattr(validation, 'verified_materials', nullcontext)
    monkeypatch.setattr(training, 'run', lambda *args, **kwargs: pytest.fail('registration must not train'))
    return baseline_ref, trained_ref, spec


def test_registration_reuses_weights_preserves_baseline_and_is_idempotent(parents, monkeypatch):
    baseline_ref, trained_ref, spec = parents
    baseline, trained = [versions.judge_dir(ref) for ref in (baseline_ref, trained_ref)]
    pointers = versions.PRIVATE / 'pointers.json'
    save(pointers, dict(production_judge=baseline_ref, iteration_judge=baseline_ref))
    before = pointers.read_bytes()
    checks = []
    monkeypatch.setattr(validation, 'require_materials', lambda data, directories:
        checks.append((data, directories)))
    reference = correction.create(baseline_ref, trained_ref, spec['data_ref'], '只增加言论归属特征')
    assert correction.create(baseline_ref, trained_ref, spec['data_ref'], '同一候选不重复创建') == reference
    target = versions.judge_dir(reference)
    config = target['config']
    assert {key: value for key, value in config.items() if key not in ('assets', 'feature_channel')} == {
        key: value for key, value in baseline['config'].items() if key not in ('assets', 'feature_channel')}
    assert config['feature_channel'] == channel.CHANNEL
    assert all(config[name] == value for name, value in role.OWNERSHIP.items())
    for name in ('prompt.md', *baseline['config']['assets']):
        if name in ('learning.json', 'source_judge.json'):
            inherited_name = 'baseline_' + name
        elif name in ('scorer.json', 'feature_channel.json'):
            continue
        else:
            inherited_name = name
        assert (target['dir'] / inherited_name).read_bytes() == (baseline['dir'] / name).read_bytes()
    assert (target['dir'] / 'scorer.json').read_bytes() == (trained['dir'] / 'scorer.json').read_bytes()
    record = read(target['dir'] / 'learning.json')
    for parent in (baseline, trained):
        for name in ('config.json', 'learning.json', *read(parent['dir'] / 'learning.json')['asset_files']):
            assert record['evidence_files'][str((parent['dir'] / name).resolve())] == sha256_file(parent['dir'] / name)
    validation._reconstructed_judge(spec['data_ref'], target['dir'], record)
    assert validation.judge_dependencies(target['dir']) == ([baseline['dir'], trained['dir']], [], [])
    assert checks == [(spec['data_ref'], [baseline['dir'], trained['dir']])] * 3
    assert pointers.read_bytes() == before


@pytest.mark.parametrize('change', ['data', 'inherited_config', 'inherited_hash', 'asset', 'source'])
def test_registration_rejects_changed_parent_conditions(parents, change):
    baseline_ref, trained_ref, spec = parents
    data_ref = spec['data_ref']
    if change == 'data':
        data_ref = 'd-9999'
    elif change in ('inherited_config', 'inherited_hash'):
        altered = copy.deepcopy(spec)
        if change == 'inherited_config':
            altered['inherited']['config']['threshold'] = .99
        else:
            altered['inherited']['config_sha256'] = '0' * 64
        study = read(versions.judge_dir(trained_ref)['dir'] / 'source_judge.json')['study']
        save(versions.PRIVATE / 'judge_training' / study / 'spec.json', altered)
    else:
        target = versions.judge_dir(baseline_ref if change == 'asset' else trained_ref)['dir']
        target.chmod(0o755)
        path = target / ('prompt.md' if change == 'asset' else 'source_judge.json')
        path.chmod(0o644)
        if change == 'asset':
            path.write_text('改变原始提示')
        else:
            save(path, dict(origin='foreign', study='utterance'))
    with pytest.raises(ConfigError):
        correction.create(baseline_ref, trained_ref, data_ref, '不应放行改变条件的组合')


def test_reconstruction_rejects_removed_original_correction(parents):
    baseline_ref, trained_ref, spec = parents
    reference = correction.create(baseline_ref, trained_ref, spec['data_ref'], '只增加言论归属特征')
    target = versions.judge_dir(reference)['dir']
    target.chmod(0o755)
    path = target / 'config.json'
    path.chmod(0o644)
    altered = read(path)
    altered.pop('ownership_correction')
    save(path, altered)
    with pytest.raises(ConfigError):
        validation._reconstructed_judge(spec['data_ref'], target, read(target / 'learning.json'))


@pytest.mark.parametrize('change', [None, 'missing_binding', 'cutoff', 'different_sources'])
def test_source_coverage_follows_both_bound_parents(tmp_path, monkeypatch, change):
    monkeypatch.setattr(versions, 'JUDGE_ROOT', tmp_path / 'judges')
    source = tmp_path / 'sources'
    save(source / 'sources.json', {'train': [dict(source_span=dict(chat_id='chat', end_timestamp=1),
        context_message_ids=['question'], reply_message_ids=['answer'])]})
    save(source / 'source_audit.json', dict(data_ref='d-0001', training_information_end=1,
        reference_spans=[dict(chat_id='reference', information_end=1, message_ids=['ref'])]))
    save(source / 'reference.json', dict(facts=[], examples=[]))
    evidence = {str(path.resolve()): sha256_file(path) for path in source.iterdir()}
    parents = [versions.JUDGE_ROOT / ref for ref in ('j-0001', 'j-0002')]
    bindings = {}
    for parent in parents:
        save(parent / 'config.json', {})
        save(parent / 'source_judge.json', {'origin': 'synthetic'})
        save(parent / 'learning.json', dict(schema=2, verified=True, information_end=1,
            asset_files={'source_judge.json': sha256_file(parent / 'source_judge.json')},
            evidence_files=evidence))
    expected = compatibility.judge_sources(parents[0], {})
    if change == 'cutoff':
        marker = read(parents[1] / 'learning.json')
        save(parents[1] / 'learning.json', {**marker, 'information_end': 2})
    elif change == 'different_sources':
        other = tmp_path / 'other'
        for path in source.iterdir():
            save(other / path.name, read(path))
        changed = read(other / 'sources.json')
        changed['train'][0]['reply_message_ids'] = ['foreign-answer']
        save(other / 'sources.json', changed)
        marker = read(parents[1] / 'learning.json')
        save(parents[1] / 'learning.json', {**marker, 'evidence_files': {
            str(path.resolve()): sha256_file(path) for path in other.iterdir()}})
    parent_bindings = {str((parent / name).resolve()): sha256_file(parent / name)
                       for parent in parents for name in ('config.json', 'learning.json', 'source_judge.json')}
    if change == 'missing_binding':
        parent_bindings.pop(str((parents[1] / 'config.json').resolve()))
    target = versions.JUDGE_ROOT / 'j-0003'
    save(target / 'source_judge.json', dict(origin=correction.ORIGIN, baseline='j-0001', trained='j-0002'))
    save(target / 'learning.json', dict(schema=2, verified=True, information_end=1,
        asset_files={'source_judge.json': sha256_file(target / 'source_judge.json')},
        evidence_files=parent_bindings))
    if change is None:
        assert compatibility.judge_sources(target, bindings) == expected
        assert parent_bindings.items() <= bindings.items()
    else:
        with pytest.raises(ConfigError):
            compatibility.judge_sources(target, bindings)
