"""Fixed reply reuse exercises real provenance guards without provider requests."""
from copy import deepcopy

import pytest

from src import llm
from src.data import acceptance_repair, history_build as history
from src.infrastructure import tracing
from src.infrastructure.config import ConfigError, settings_path
from src.infrastructure.config import sha256_file
from src.iteration import acceptance, branch_packs, datasets, generation_reuse, runtime, versions
from src.iteration.materials import validation
from src.infrastructure.storage import read_json
from src.infrastructure.storage import write_json
from tests.test_leakage_guards import env
from tests.leakage_support import historical


@pytest.fixture
def fixed(env, monkeypatch, request):
    # Freeze and resume against one explicit configuration, independent of .env.
    monkeypatch.setenv('DH_SETTINGS_FILE', str(settings_path()))
    if getattr(request, 'param', None) == 'repair':
        data = env.source.directory
        data.chmod(0o755)
        env.source = historical(data, self_account='human')
        purpose = read_json(data / 'purposes.json')
        purpose['protocol'].update(evaluation_chat_cap=25)
        write_json(data / 'purposes.json', purpose)
        history.write_rows(data / datasets.ROLES['fixed_test'][1], env.source.roles['fixed_test'])
    data = env.source.directory
    purposes = read_json(data / 'purposes.json')
    purposes['data_ref'] = data.name
    entry = purposes['roles']['fixed_test']
    entry['total'] = len(env.source.roles['fixed_test'])
    write_json(data / 'purposes.json', purposes)
    write_json(data / 'manifest.json', {'id': data.name,
        'testsets': {'fixed_test': entry}, 'purposes_sha256': sha256_file(data / 'purposes.json')})
    spec = {'kind': 'gen_ab', 'dataset': 'fixed_test', 'data_ref': data.name,
        'baseline_ref': 'g-0000', 'candidate_ref': 'g-0001', 'judge_ref': 'j-0001',
        'protocol': {'force_reply': True, 'flip_extra_rounds': 2},
        'learning_snapshot': validation.snapshot(data.name, [env.gdir, env.jdir], 'fixed_test')}
    directory = env.root / 'experiments/old-fixed'
    write_json(directory / 'spec.json', spec)
    runtime.freeze(directory)
    cases = env.source.roles['fixed_test']
    for case in cases:
        trace = tracing.CaseTrace(directory, case, spec)
        with trace.operation('generation', 'candidate', 0, {'forced_reply': True}) as operation:
            operation['result'] = {'replies': ['frozen-' + str(case['case_id'])]}
        trace.finish('failed')
    acceptance.seal(data.name, len(cases), reuse_original=True)
    receipt = acceptance.claim({'id': 'fixed-judge', 'kind': 'judge_eval', 'data_ref': data.name,
        'generator_ref': 'g-0001', 'baseline_ref': 'j-0001', 'candidate_ref': 'j-0001',
        'judge_ref': 'j-0001', 'protocol': {'flip_extra_rounds': 0}})
    monkeypatch.setattr(branch_packs, 'build_clients', llm.build_clients)
    return env, cases, directory, receipt


@pytest.mark.parametrize('missing', [False, True])
def test_fixed_builder_reuses_valid_results_and_only_generates_missing(fixed, missing):
    env, cases, source, receipt = fixed
    if missing:
        trace_paths = sorted((source / 'traces').glob('*.json'))
        trace_paths[-1].unlink()
    pointers = (env.root / 'pointers.json').read_bytes()
    source_spec = (source / 'spec.json').read_bytes()
    ref = branch_packs.prepare_batch(receipt, versions.load_pointers(), 'old-fixed')
    directory = env.root / 'judge_eval' / ref
    recipe = (directory / 'recipe.json').read_bytes()
    assert branch_packs.prepare_batch(receipt, versions.load_pointers()) == ref
    assert (directory / 'recipe.json').read_bytes() == recipe
    branch_packs.build(ref, workers=1)
    pack = read_json(directory / 'pack.json')
    assert [row['case_id'] for row in pack['rows']] == [case['case_id'] for case in cases]
    assert len(env.calls) == int(missing)
    validation.verify_pack(pack, 'fixed_test')
    completed = (directory / 'pack.json').read_bytes()
    branch_packs.build(ref, workers=1)
    assert len(env.calls) == int(missing)
    assert (directory / 'pack.json').read_bytes() == completed
    assert (source / 'spec.json').read_bytes() == source_spec
    assert (env.root / 'pointers.json').read_bytes() == pointers


def test_legacy_fixed_recipe_resumes_without_resigning(fixed):
    env, _, _, receipt = fixed
    ref = branch_packs.prepare_batch(receipt, versions.load_pointers())
    directory = env.root / 'judge_eval' / ref
    recipe = read_json(directory / 'recipe.json')
    recipe.pop('kind')
    recipe.pop('purpose')
    write_json(directory / 'recipe.json', recipe)
    before = (directory / 'recipe.json').read_bytes()
    executor = (directory / 'runtime.json').read_bytes()
    assert branch_packs.prepare_batch(receipt, versions.load_pointers()) == ref
    assert (directory / 'recipe.json').read_bytes() == before
    assert (directory / 'runtime.json').read_bytes() == executor
    assert not env.calls


@pytest.mark.parametrize('damage', ['trace', 'runtime', 'receipt'])
def test_fixed_builder_rejects_changed_evidence_before_requests(fixed, damage):
    env, _, source, receipt = fixed
    ref = branch_packs.prepare_batch(receipt, versions.load_pointers(), 'old-fixed')
    directory = env.root / 'judge_eval' / ref
    if damage == 'receipt':
        recipe = read_json(directory / 'recipe.json')
        recipe['acceptance']['binding'] = deepcopy(receipt['binding'])
        recipe['acceptance']['binding']['candidate_ref'] = 'j-other'
        write_json(directory / 'recipe.json', recipe)
    else:
        path = next((source / 'traces').glob('*.json')) if damage == 'trace' else source / 'runtime.json'
        path.write_text(path.read_text() + ' ')
    with pytest.raises(ConfigError):
        branch_packs.build(ref)
    assert not env.calls and not (directory / 'pack.json').exists()


@pytest.fixture
def inventory_source(fixed):
    env, cases, directory, receipt = fixed
    spec = read_json(directory / 'spec.json')
    spec['id'] = directory.name
    spec['acceptance'] = acceptance.claim(spec)
    write_json(directory / 'spec.json', spec)
    reference = env.root / 'judge_eval' / 'original-fixed'
    write_json(reference / 'recipe.json', {'dataset': 'fixed_test', 'data_ref': env.source.directory.name,
        'generator_ref': 'g-0001', 'acceptance': receipt})
    return env, cases, directory, reference


@pytest.mark.parametrize('missing', [False, True])
def test_fixed_generation_inventory_is_read_only_and_independent_of_judge(inventory_source, monkeypatch, missing):
    env, cases, directory, reference = inventory_source
    if missing:
        sorted((directory / 'traces').glob('*.json'))[-1].unlink()
    paths = [env.root / 'pointers.json', directory / 'spec.json', reference / 'recipe.json']
    before = {path: path.read_bytes() for path in paths}
    monkeypatch.setattr(acceptance, 'claim', lambda *args: pytest.fail('must not claim target acceptance'))
    value = generation_reuse.inventory(env.source.directory.name, 'g-0001', directory.name, reference.name)
    assert value['total'] == len(cases)
    assert value['reusable'] == len(cases) - int(missing)
    assert len(value['missing_case_ids']) == value['additional_generation_requests'] == int(missing)
    assert value['scope'] == 'source_generation_only'
    assert value['target_acceptance_created'] is value['formal_entry_checked'] is value['judge_results_reused'] is False
    assert value['branch'] == 'candidate'
    assert len(value['selected_traces_sha256']) == 64
    assert {path: path.read_bytes() for path in paths} == before
    assert not env.calls
    assert not (reference / 'pack.json').exists()


@pytest.mark.parametrize('damage', ['reference', 'receipt', 'data', 'generator', 'materials', 'trace', 'runtime'])
def test_fixed_generation_inventory_rejects_changed_conditions(inventory_source, damage):
    env, _, directory, reference = inventory_source
    spec = read_json(directory / 'spec.json')
    if damage == 'reference':
        recipe = read_json(reference / 'recipe.json')
        recipe['generator_ref'] = 'g-other'
        write_json(reference / 'recipe.json', recipe)
    elif damage == 'receipt':
        spec['acceptance']['rows_sha256'] = 'changed'
    elif damage in ('data', 'generator'):
        spec['data_ref' if damage == 'data' else 'candidate_ref'] = 'other'
    elif damage == 'materials':
        spec['learning_snapshot']['materials'][str(env.gdir.resolve())]['config.json'] = 'changed'
    elif damage == 'trace':
        path = next((directory / 'traces').glob('*.json'))
        trace = read_json(path)
        trace['operations'][0]['input']['forced_reply'] = False
        write_json(path, trace)
    else:
        binding = read_json(directory / 'runtime.json')
        binding['manifest_sha256'] = 'changed'
        write_json(directory / 'runtime.json', binding)
    write_json(directory / 'spec.json', spec)
    with pytest.raises(ConfigError):
        generation_reuse.inventory(env.source.directory.name, 'g-0001', directory.name, reference.name)
    assert not env.calls


def test_inventory_does_not_relax_formal_target_receipt_requirement(inventory_source):
    env, cases, directory, _ = inventory_source
    recipe = {'kind': 'judge_pack', 'dataset': 'fixed_test', 'purpose': 'fixed_test',
        'data_ref': env.source.directory.name, 'generator_ref': 'g-0001',
        'learning_snapshot': validation.snapshot(env.source.directory.name, [env.gdir], 'fixed_test')}
    with pytest.raises(ConfigError, match='目标验收 receipt'):
        generation_reuse.prepare(recipe, cases, directory.name)
    assert not env.calls


@pytest.mark.parametrize('fixed', ['repair'], indirect=True)
@pytest.mark.parametrize('damage', [None, 'material', 'snapshot_sources', 'snapshot_data', 'unrelated_child'])
def test_only_certified_fixed_repair_can_reuse_preserved_generations(fixed, monkeypatch, damage):
    env, cases, source, _ = fixed
    original = env.source.directory
    bot = historical(env.root / 'bot-source', self_account='bot')
    removed = bot.roles['fixed_test'][-1]
    source_cases = cases[:-1] + [removed]
    purpose = read_json(original / 'purposes.json')
    history.write_rows(original / 'fixed_test.jsonl', source_cases)
    purpose['roles']['fixed_test']['sha256'] = sha256_file(original / 'fixed_test.jsonl')
    write_json(original / 'purposes.json', purpose)
    metadata = read_json(original / 'manifest.json')
    metadata['purposes_sha256'] = sha256_file(original / 'purposes.json')
    metadata['testsets']['fixed_test'] = purpose['roles']['fixed_test']
    write_json(original / 'manifest.json', metadata)
    spec = read_json(source / 'spec.json')
    spec['learning_snapshot']['sources']['purposes.json'] = sha256_file(original / 'purposes.json')
    spec['learning_snapshot']['purposes'] = datasets.snapshot(original)
    write_json(source / 'spec.json', spec)
    for path in (source / 'traces').glob('*.json'):
        if read_json(path)['case_id'] == str(cases[-1]['case_id']):
            path.unlink()
    trace = tracing.CaseTrace(source, removed, spec)
    with trace.operation('generation', 'candidate', 0, {'forced_reply': True}) as operation:
        operation['result'] = {'replies': ['frozen-' + str(removed['case_id'])]}
    trace.finish('failed')
    monkeypatch.setattr('src.data.data_quality.audit', lambda directory: {'passed': True})
    monkeypatch.setattr('src.data.data_quality.require_passed', lambda quality: None)
    child_ref = acceptance_repair.repair(original.name, human_accounts=['human'], seed=43,
                                        minimize_chat_cap=True, build=True)['data_ref']
    child = versions.data_version_dir(child_ref)
    child_cases = list(acceptance_repair._rows(child / 'fixed_test.jsonl'))
    assert len(child_cases) == len(cases)
    recipe = {'kind': 'judge_pack', 'dataset': 'fixed_test', 'purpose': 'fixed_test',
              'data_ref': child_ref, 'generator_ref': 'g-0001',
              'learning_snapshot': validation.snapshot(child_ref, [env.gdir], 'fixed_test')}
    acceptance.seal(child_ref, len(child_cases), reuse_original=True)
    recipe['acceptance'] = acceptance.claim({'id': 'repaired-judge', 'kind': 'judge_eval',
        'data_ref': child_ref, 'generator_ref': 'g-0001', 'baseline_ref': 'j-0001', 'candidate_ref': 'j-0001',
        'judge_ref': 'j-0001', 'protocol': {'flip_extra_rounds': 0}})
    if damage == 'material':
        path = child / 'fewshot_pool.jsonl'
        path.chmod(0o644)
        path.write_text(path.read_text() + '\n')
    elif damage in ('snapshot_sources', 'snapshot_data'):
        if damage == 'snapshot_sources':
            spec['learning_snapshot']['sources']['messages.jsonl'] = 'forged'
        else:
            spec['learning_snapshot']['data_ref'] = child_ref
        write_json(source / 'spec.json', spec)
    elif damage == 'unrelated_child':
        child.chmod(0o755)
        path = child / 'purposes.json'
        path.chmod(0o644)
        purpose = read_json(path)
        purpose.pop('acceptance_repair')
        write_json(path, purpose)
    if damage:
        with pytest.raises(ConfigError):
            generation_reuse.prepare(recipe, child_cases, source.name)
    else:
        proof = generation_reuse.prepare(recipe, child_cases, source.name)
        assert set(proof['traces']) == {str(case['case_id']) for case in cases[:-1]}
        recipe['generation_reuse'] = proof
        reused, _ = generation_reuse.load(recipe, child_cases)
        assert len(reused) == len(cases) - 1
    assert not env.calls
