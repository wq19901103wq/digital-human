"""Original fixed questions keep their authenticated order and comparison binding."""
from copy import deepcopy

import pytest

from src.infrastructure.config import ConfigError
from src.infrastructure.config import sha256_file
from src.iteration import acceptance, branch_packs, experiment, versions
from src.infrastructure.storage import read_json
from src.infrastructure.storage import write_json
from tests.iteration.test_branches import tree, isolated_legacy_provenance


pytestmark = pytest.mark.usefixtures('isolated_legacy_provenance')


@pytest.fixture
def original(tree):
    (tree / 'judge_eval/pack-validation-test/pack.json').unlink()
    data = tree / 'data/d-0001'
    entry = {'file': 'fixed_test.jsonl', 'total': 6,
             'sha256': sha256_file(data / 'fixed_test.jsonl')}
    write_json(data / 'purposes.json', {'data_ref': 'd-0001', 'roles': {'fixed_test': entry}})
    write_json(data / 'manifest.json', {'id': 'd-0001', 'testsets': {'fixed_test': entry},
               'purposes_sha256': sha256_file(data / 'purposes.json')})
    return tree


def comparison(identity='fixed-a', **changes):
    return {'id': identity, 'kind': 'judge_eval', 'data_ref': 'd-0001',
            'baseline_ref': 'j-0001', 'candidate_ref': 'j-0002',
            'judge_ref': 'j-0001', 'generator_ref': 'g-0001',
            'protocol': {'flip_extra_rounds': 0, 'formal_min_net_win_rate': .011}, **changes}


def test_original_full_set_reuses_order_across_candidates(original):
    write_json(original / 'experiments/old-gen/spec.json',
               {'kind': 'gen_ab', 'data_ref': 'd-0001', 'dataset': 'fixed_test'})
    with pytest.raises(ConfigError, match='exposed'):
        acceptance.seal('d-0001', 6)
    assert acceptance.seal('d-0001', 6, reuse_original=True) == {'batches': 1, 'cases_per_batch': 6}
    first = acceptance.claim(comparison())
    second = acceptance.claim(comparison('fixed-b', candidate_ref='j-0003'))
    assert acceptance.claim(comparison()) == first
    assert first['batch_id'] == second['batch_id']
    assert [row['case_id'] for row in acceptance.rows(first)] == [str(index) for index in range(6)]
    assert acceptance.rows(first) == acceptance.rows(second)
    assert acceptance.original_batch_size('d-0001') == 6


@pytest.mark.parametrize('name', ['pack.json', 'recipe.json'])
@pytest.mark.parametrize('directory', ['pack-validation-old', 'unusual-fixed-name'])
def test_unreceipted_fixed_judge_artifact_is_never_rebound(original, name, directory):
    path = original / 'judge_eval' / directory / name
    write_json(path, {'data_ref': 'd-0001', 'dataset': 'fixed_test'})
    before = path.read_bytes()
    with pytest.raises(ConfigError, match='pack or recipe'):
        acceptance.seal('d-0001', 6, reuse_original=True)
    assert path.read_bytes() == before
    assert not acceptance.exists('d-0001')


@pytest.mark.parametrize('name', ['manifest.json', 'ledger.json'])
def test_registration_residue_is_not_overwritten(original, name):
    path = original / 'acceptance/d-0001' / name
    write_json(path, {'residue': True})
    before = path.read_bytes()
    with pytest.raises(ConfigError, match='already sealed'):
        acceptance.seal('d-0001', 6, reuse_original=True)
    assert path.read_bytes() == before


@pytest.mark.parametrize('damage', ['manifest_hash', 'data_ref', 'total', 'fixed_hash', 'missing'])
def test_original_source_requires_real_matching_declarations(original, damage):
    data = original / 'data/d-0001'
    path = data / 'manifest.json'
    metadata = read_json(path)
    if damage == 'manifest_hash':
        metadata['purposes_sha256'] = 'changed'
    elif damage == 'data_ref':
        metadata['id'] = 'd-other'
    elif damage == 'total':
        metadata['testsets']['fixed_test']['total'] = 5
    elif damage == 'fixed_hash':
        metadata['testsets']['fixed_test']['sha256'] = 'changed'
    else:
        metadata.pop('purposes_sha256')
    write_json(path, metadata)
    with pytest.raises(ConfigError):
        acceptance.seal('d-0001', 6, reuse_original=True)
    assert not acceptance.exists('d-0001')


def test_original_registration_prevents_repartition_or_reauthentication(original):
    with pytest.raises(ConfigError, match='complete ordered batch'):
        acceptance.seal('d-0001', 3, reuse_original=True)
    acceptance.seal('d-0001', 6, reuse_original=True)
    receipt = acceptance.claim(comparison())
    ledger = original / 'acceptance/d-0001/ledger.json'
    before = ledger.read_bytes()
    with pytest.raises(ConfigError, match='already sealed'):
        acceptance.seal('d-0001', 6, reuse_original=True)
    assert ledger.read_bytes() == before
    metadata_path = original / 'data/d-0001/manifest.json'
    metadata = read_json(metadata_path)
    write_json(metadata_path, {**metadata, 'unrelated_new_field': True})
    with pytest.raises(ConfigError, match='declarations changed'):
        acceptance.rows(receipt)


@pytest.mark.parametrize('key', ['baseline_ref', 'candidate_ref', 'protocol'])
def test_existing_comparison_binding_cannot_change(original, key):
    acceptance.seal('d-0001', 6, reuse_original=True)
    spec = comparison()
    acceptance.claim(spec)
    changed = deepcopy(spec)
    changed[key] = {'flip_extra_rounds': 2} if key == 'protocol' else 'other'
    ledger = original / 'acceptance/d-0001/ledger.json'
    before = ledger.read_bytes()
    with pytest.raises(ConfigError, match='cannot change'):
        acceptance.claim(changed)
    assert ledger.read_bytes() == before


@pytest.mark.parametrize('explicit', [False, True])
def test_explicit_fixed_entry_binds_complete_protocol_without_changing_pointers(original, monkeypatch, explicit):
    acceptance.seal('d-0001', 6, reuse_original=True)
    before = versions.load_pointers()
    candidate = versions.create_judge_version(
        {'mode': 'pairwise_llm', 'llm': {'model': 'candidate'}}, {}) if explicit else before['iteration_judge']
    settings = experiment.load_settings()
    settings['evaluation']['flip_verification']['extra_rounds_per_version'] = 0
    settings['evaluation']['adoption']['formal_min_net_win_rate'] = .011
    monkeypatch.setattr(branch_packs, 'load_settings', lambda: settings)
    protocol = experiment._protocol_snapshot(settings)
    admissions, prepared = [], []
    monkeypatch.setattr(branch_packs.gates, 'require_fixed_entry', lambda *args: admissions.append(args))
    monkeypatch.setattr(branch_packs, 'prepare_batch',
                        lambda receipt, current, reuse, *, cache_only=False:
                        prepared.append((receipt, current, reuse)) or 'fixed-pack')
    assert branch_packs.prepare_initial('validation', 6, 'old-gen', reuse_original_fixed=True,
        candidate_ref=candidate if explicit else None) == 'fixed-pack'
    receipt, current, source = prepared[0]
    assert current == before and source == 'old-gen'
    assert admissions == [('judge_eval', before['data'], before['production_judge'],
                           candidate, protocol)]
    assert receipt['binding'] == {key: value for key, value in comparison(
        baseline_ref=before['production_judge'], candidate_ref=candidate,
        judge_ref=before['production_judge'], generator_ref=before['production_gen'],
        protocol=protocol).items() if key != 'id'}
    assert protocol['flip_extra_rounds'] == 0
    assert len(acceptance.rows(receipt)) == 6
    assert versions.load_pointers() == before


@pytest.mark.parametrize('mode', ['default', 'sample', 'admission'])
def test_fixed_entry_rejection_never_claims_questions(original, monkeypatch, mode):
    acceptance.seal('d-0001', 6, reuse_original=True)
    ledger = original / 'acceptance/d-0001/ledger.json'
    before = ledger.read_bytes()
    def admit(*args):
        if mode == 'admission':
            raise ConfigError('not admitted')
    monkeypatch.setattr(branch_packs.gates, 'require_fixed_entry', admit)
    with pytest.raises(ConfigError):
        branch_packs.prepare_initial('validation', 3 if mode == 'sample' else 6,
                                     reuse_original_fixed=mode != 'default')
    assert ledger.read_bytes() == before


def test_explicit_candidate_is_not_a_calibration_pack_option(original):
    with pytest.raises(ConfigError, match='validation'):
        branch_packs.prepare_initial('calibration', candidate_ref='j-0001')
