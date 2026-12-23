"""Saved generation reuse binds inputs, never selects by Judge outcome."""
from copy import deepcopy
import json

import pytest

from src.infrastructure.config import ConfigError
from src.infrastructure.config import sha256_file
from src.iteration import acceptance, generation_reuse as reuse


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.setattr(reuse.versions, 'PRIVATE', tmp_path)
    # Historical executor authentication is independently covered by runtime tests.
    monkeypatch.setattr(reuse.runtime, 'verify_historical_implementation', lambda *a: None)
    snapshot = dict(data_ref='d-1', sources={'messages': 'hash'}, purposes={'dev': 'hash'},
                    materials={'g-1': {'config': 'hash'}}, guard_code={'code': 'hash'})
    recipe = dict(dataset='development', data_ref='d-1', generator_ref='g-1',
                  learning_snapshot=deepcopy(snapshot))
    spec = dict(kind='gen_ab', dataset='development', data_ref='d-1',
                baseline_ref='g-0', candidate_ref='g-1', judge_ref='j-1',
                protocol={'force_reply': True}, learning_snapshot=deepcopy(snapshot))
    case = dict(case_id='case-1', context=['history'], human_reply=['answer'])
    directory = tmp_path/'experiments'/'source'
    save(directory/'spec.json', spec)
    save(directory/'runtime.json', {'frozen': True})
    trace = dict(case_id='case-1', case=case, trace_ref='first', started_at=1,
        status='failed', versions={k: spec[k] for k in
            ('kind', 'dataset', 'data_ref', 'baseline_ref', 'candidate_ref', 'judge_ref')},
        operations=[dict(kind='generation', branch='candidate', round=0, status='ok',
            input={'forced_reply': True}, result={'replies': ['generated']}),
            dict(kind='judge', status='failed')])
    save(directory/'traces/first.json', trace)
    later = deepcopy(trace)
    later.update(trace_ref='later', started_at=2, status='ok')
    later['operations'][0]['result']['replies'] = ['later generation']
    save(directory/'traces/later.json', later)
    return recipe, case, spec, trace, directory


def test_earliest_generation_reused_even_if_judge_failed(source):
    recipe, case, _, _, _ = source
    missing = {**case, 'case_id': 'missing'}
    recipe['generation_reuse'] = reuse.prepare(recipe, [case, missing], 'source')
    rows, _ = reuse.load(recipe, [case, missing])
    assert list(rows) == ['case-1']
    assert rows['case-1']['result']['replies'] == ['generated']
    reuse.verify_rows(recipe, [case, missing], [{**case, 'ai_replies': ['generated']}])
    with pytest.raises(ConfigError, match='复用回复被替换'):
        reuse.verify_rows(recipe, [case, missing], [{**case, 'ai_replies': ['altered']}])


@pytest.mark.parametrize('damage', ['case', 'version', 'branch', 'round', 'forced'])
def test_exact_generation_conditions_required(source, damage):
    _, case, spec, trace, _ = source
    trace = deepcopy(trace)
    if damage == 'case':
        trace['case']['context'] = ['different']
    elif damage == 'version':
        trace['versions']['candidate_ref'] = 'g-other'
    else:
        op = trace['operations'][0]
        if damage == 'forced':
            op['input']['forced_reply'] = False
        else:
            op[damage] = 'baseline' if damage == 'branch' else 1
    with pytest.raises(ConfigError):
        reuse.operation(trace, spec, 'candidate', case)


@pytest.mark.parametrize('name', ['spec.json', 'runtime.json', 'traces/first.json'])
def test_pinned_source_cannot_change(source, name):
    recipe, case, _, _, directory = source
    recipe['generation_reuse'] = reuse.prepare(recipe, [case], 'source')
    path = directory/name
    path.write_text(path.read_text() + ' ')
    with pytest.raises(ConfigError):
        reuse.load(recipe, [case])


def test_changed_data_or_materials_not_reusable(source):
    recipe, case, _, _, _ = source
    recipe['learning_snapshot']['materials']['g-1']['config'] = 'changed'
    with pytest.raises(ConfigError):
        reuse.prepare(recipe, [case], 'source')


@pytest.fixture
def projected_source(source, tmp_path, monkeypatch):
    recipe, case, spec, trace, directory = source
    generator = tmp_path / 'generators' / 'g-1'
    monkeypatch.setattr(reuse.versions, 'generator_dir', lambda ref: generator)
    materials = {str(generator.resolve()): {
        'config.json': 'config-hash', 'persona.md': 'persona-hash',
        'scenarios/group.md': 'scenario-hash', 'ranker/model.json': 'ranker-hash',
        'learning.json': 'learning-hash'}}
    snapshot = spec['learning_snapshot']
    snapshot.update(schema=1, role='development', materials=deepcopy(materials))
    snapshot['materials'][str(tmp_path / 'generators' / 'g-0')] = {'config.json': 'baseline-hash'}
    snapshot['materials'][str(tmp_path / 'judges' / 'j-1')] = {'config.json': 'judge-hash'}
    recipe.update(kind='judge_pack', purpose='judge_development')
    recipe['learning_snapshot'] = {**deepcopy(snapshot), 'role': 'judge_development',
                                   'materials': deepcopy(materials),
                                   'guard_code': {'current': 'current-code-hash'}}
    save(directory / 'spec.json', spec)
    return recipe, case, spec, trace, directory


@pytest.fixture
def fixed_source(projected_source, tmp_path, monkeypatch):
    recipe, case, spec, trace, directory = projected_source
    monkeypatch.setattr(reuse.versions, 'DATA_ROOT', tmp_path / 'data')
    data = tmp_path / 'data/d-1'
    data.mkdir(parents=True)
    (data / 'fixed_test.jsonl').write_text(json.dumps(case) + '\n')
    entry = {'file': 'fixed_test.jsonl', 'total': 1,
             'sha256': sha256_file(data / 'fixed_test.jsonl')}
    save(data / 'purposes.json', {'data_ref': 'd-1', 'roles': {'fixed_test': entry}})
    save(data / 'manifest.json', {'id': 'd-1', 'testsets': {'fixed_test': entry},
                                 'purposes_sha256': sha256_file(data / 'purposes.json')})
    spec['dataset'] = recipe['dataset'] = recipe['purpose'] = 'fixed_test'
    spec['learning_snapshot']['role'] = recipe['learning_snapshot']['role'] = 'fixed_test'
    for path in (directory / 'traces').glob('*.json'):
        saved = json.loads(path.read_text())
        saved['versions']['dataset'] = 'fixed_test'
        save(path, saved)
    save(directory / 'spec.json', spec)
    acceptance.seal('d-1', 1, reuse_original=True)
    recipe['acceptance'] = acceptance.claim({'id': 'fixed-judge', 'kind': 'judge_eval',
        'data_ref': 'd-1', 'generator_ref': 'g-1', 'baseline_ref': 'j-1',
        'candidate_ref': 'j-2', 'judge_ref': 'j-1', 'protocol': {'flip_extra_rounds': 0}})
    return recipe, case, spec, trace, directory


def test_fixed_generation_reuses_earliest_output_without_judge_selection(fixed_source):
    recipe, case, _, _, directory = fixed_source
    original = (directory / 'spec.json').read_bytes()
    recipe['generation_reuse'] = reuse.prepare(recipe, [case], 'source')
    rows, _ = reuse.load(recipe, [case])
    assert rows['case-1']['result']['replies'] == ['generated']
    assert rows['case-1']['source']['ref'] == 'first'
    assert (directory / 'spec.json').read_bytes() == original


@pytest.mark.parametrize('damage', ['receipt', 'generator', 'data', 'kind', 'purpose', 'subset',
                                   'order', 'source_dataset', 'target_dataset', 'material'])
def test_fixed_generation_requires_exact_receipted_conditions(fixed_source, damage):
    recipe, case, spec, _, directory = fixed_source
    cases = [case]
    if damage == 'receipt':
        recipe.pop('acceptance')
    elif damage in ('generator', 'data', 'kind'):
        key = {'generator': 'generator_ref', 'data': 'data_ref', 'kind': 'kind'}[damage]
        recipe['acceptance']['binding'][key] = 'different'
    elif damage == 'purpose':
        recipe['purpose'] = 'judge_development'
    elif damage == 'subset':
        cases = []
    elif damage == 'order':
        cases = [case, {**case, 'case_id': 'extra'}]
    elif damage == 'source_dataset':
        spec['dataset'] = 'development'
    elif damage == 'target_dataset':
        recipe['dataset'] = 'development'
    else:
        next(iter(recipe['learning_snapshot']['materials'].values()))['persona.md'] = 'changed'
    save(directory / 'spec.json', spec)
    with pytest.raises(ConfigError):
        reuse.prepare(recipe, cases, 'source')


@pytest.mark.parametrize('name', ['spec.json', 'runtime.json', 'traces/first.json'])
def test_fixed_generation_pins_source_evidence(fixed_source, name):
    recipe, case, _, _, directory = fixed_source
    recipe['generation_reuse'] = reuse.prepare(recipe, [case], 'source')
    path = directory / name
    path.write_text(path.read_text() + ' ')
    with pytest.raises(ConfigError):
        reuse.load(recipe, [case])


@pytest.mark.parametrize('role', [None, 'development', 'judge_development'])
def test_strict_snapshot_match_preserves_legacy_and_same_role(source, monkeypatch, role):
    recipe, case, spec, _, directory = source
    if role is not None:
        spec['learning_snapshot'].update(schema=1, role=role)
        recipe['learning_snapshot'].update(schema=1, role=role)
        save(directory / 'spec.json', spec)
    monkeypatch.setattr(reuse.versions, 'generator_dir', lambda ref: pytest.fail('strict match projected'))
    assert reuse.prepare(recipe, [case], 'source')['branch'] == 'candidate'


def test_development_generation_projects_only_target_generator(projected_source, monkeypatch):
    recipe, case, spec, _, directory = projected_source
    original_recipe = deepcopy(recipe)
    original_spec = (directory / 'spec.json').read_text()
    authenticated = []
    monkeypatch.setattr(reuse.runtime, 'verify_historical_implementation',
                        lambda path, binding: authenticated.append((path, deepcopy(binding))))
    proof = reuse.prepare(recipe, [case], 'source')
    assert recipe == original_recipe
    assert (directory / 'spec.json').read_text() == original_spec
    assert authenticated == [(directory, spec['learning_snapshot']['guard_code'])]
    recipe['generation_reuse'] = proof
    rows, _ = reuse.load(recipe, [case])
    assert rows['case-1']['result']['replies'] == ['generated']
    reuse.verify_rows(recipe, [case], [{**case, 'ai_replies': ['generated']}])
    with pytest.raises(ConfigError, match='复用回复被替换'):
        reuse.verify_rows(recipe, [case], [{**case, 'ai_replies': ['altered']}])


@pytest.mark.parametrize(('location', 'key', 'value'), [
    ('recipe', 'kind', 'judge_eval'),
    ('recipe', 'dataset', 'fixed_test'),
    ('recipe', 'purpose', 'judge_training'),
    ('recipe', 'purpose', None),
    ('saved', 'role', 'judge_development'),
    ('saved', 'role', None),
    ('current', 'role', 'development'),
    ('current', 'role', 'judge_training'),
    ('current', 'role', None),
])
def test_projection_is_limited_to_judge_development(projected_source, location, key, value):
    recipe, case, spec, _, directory = projected_source
    target = {'recipe': recipe, 'saved': spec['learning_snapshot'],
              'current': recipe['learning_snapshot']}[location]
    target[key] = value
    save(directory / 'spec.json', spec)
    with pytest.raises(ConfigError):
        reuse.prepare(recipe, [case], 'source')


@pytest.mark.parametrize('damage', ['target_extra', 'target_missing', 'source_missing',
                                   'noncanonical', 'asset_missing', 'asset_added', 'asset_changed'])
def test_projection_preserves_complete_generator_binding(projected_source, damage):
    recipe, case, spec, _, directory = projected_source
    saved = spec['learning_snapshot']['materials']
    current = recipe['learning_snapshot']['materials']
    generator = next(iter(current))
    if damage == 'target_extra':
        current['other'] = {'config.json': 'other'}
    elif damage == 'target_missing':
        current.pop(generator)
    elif damage == 'source_missing':
        saved.pop(generator)
    elif damage == 'noncanonical':
        saved['g-1'] = saved.pop(generator)
        current['g-1'] = current.pop(generator)
    elif damage == 'asset_missing':
        current[generator].pop('persona.md')
    elif damage == 'asset_added':
        current[generator]['extra.md'] = 'extra-hash'
    else:
        current[generator]['persona.md'] = 'changed-hash'
    save(directory / 'spec.json', spec)
    with pytest.raises(ConfigError, match='原始数据、用途清单或冻结生成器材料变化'):
        reuse.prepare(recipe, [case], 'source')


@pytest.mark.parametrize(('key', 'value'), [
    ('schema', 2), ('data_ref', 'd-other'), ('sources', {'messages': 'changed'}),
    ('purposes', {'dev': 'changed'}), ('unknown_identity', 'unexpected'),
])
@pytest.mark.parametrize('side', ['saved', 'current'])
def test_projection_preserves_all_other_snapshot_identity(projected_source, key, value, side):
    recipe, case, spec, _, directory = projected_source
    target = spec['learning_snapshot'] if side == 'saved' else recipe['learning_snapshot']
    target[key] = value
    save(directory / 'spec.json', spec)
    error = '快照数据版本与配方不符' if key == 'data_ref' else '原始数据、用途清单或冻结生成器材料变化'
    with pytest.raises(ConfigError, match=error):
        reuse.prepare(recipe, [case], 'source')


def test_projection_still_authenticates_original_executor(projected_source, monkeypatch):
    recipe, case, spec, _, directory = projected_source
    def reject(path, binding):
        assert path == directory
        assert binding == spec['learning_snapshot']['guard_code']
        raise ConfigError('historical executor changed')
    monkeypatch.setattr(reuse.runtime, 'verify_historical_implementation', reject)
    with pytest.raises(ConfigError, match='historical executor changed'):
        reuse.prepare(recipe, [case], 'source')


@pytest.mark.parametrize('name', ['spec.json', 'runtime.json', 'traces/first.json'])
def test_projected_source_remains_pinned(projected_source, name):
    recipe, case, _, _, directory = projected_source
    recipe['generation_reuse'] = reuse.prepare(recipe, [case], 'source')
    path = directory / name
    path.write_text(path.read_text() + ' ')
    with pytest.raises(ConfigError):
        reuse.load(recipe, [case])
