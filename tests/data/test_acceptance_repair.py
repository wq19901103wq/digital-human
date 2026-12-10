"""Fixed answer eligibility repair preserves valid cases and frozen conditions."""
import json
from collections import Counter

import pytest

from src.data import acceptance_repair, history_build as history
from src.infrastructure.config import ConfigError, sha256_file
from src.infrastructure.storage import read_json, write_json
from src.iteration import datasets, experiment, gates, versions
from gate_support import finish_with_cases
from test_acceptance_refresh import tree, isolated_legacy_provenance
from test_data_boundaries import timeline

pytestmark = pytest.mark.usefixtures('isolated_legacy_provenance')


@pytest.fixture
def parent(tree):
    messages = timeline(chats=100, sessions=20)
    for message in messages:
        number = int(message['chat_id'].split('-')[-1])
        account = 'bot' if number < 15 else 'human'
        message['chat_id'] = f"{message['chat_type']}:{account}:{number}"
    rows = history.examples(messages)
    roles, protocol = history.plan(rows, total=40, train_total=10, group_weight=.5)
    return history.publish(messages, rows, roles, protocol, {})


def test_repair_preserves_valid_rows_and_other_materials(parent):
    before = versions.load_pointers()
    cases, proof = acceptance_repair.plan(parent, human_accounts=['human'], seed=43)
    assert proof['removed_case_ids']
    original = [json.loads(line) for line in datasets.case_path(
        versions.data_version_dir(parent), 'fixed_test').read_text().splitlines()]
    assert all(old == new for old, new in zip(original, cases) if acceptance_repair.account(old) == 'human')
    assert all(acceptance_repair.account(row) == 'human' for row in cases)
    result = acceptance_repair.repair(parent, human_accounts=['human'], seed=43, build=True)
    child = versions.data_version_dir(result['data_ref'])
    assert result['total'] == 40 and result['adopted'] is False
    assert versions.load_pointers() == before
    assert datasets.fixed_refresh_compatible(parent, child.name)
    for name, digest in proof['preserved_files'].items():
        assert sha256_file(child / name) == digest
    assert datasets.manifest(child)['protocol'] == datasets.manifest(versions.data_version_dir(parent))['protocol']


def test_inadequate_capacity_does_not_create_data(parent):
    before = set(versions.DATA_ROOT.iterdir())
    with pytest.raises(ConfigError, match='容量不足'):
        acceptance_repair.repair(parent, human_accounts=['absent'], seed=43, build=True)
    assert set(versions.DATA_ROOT.iterdir()) == before


def test_material_copy_is_independent_of_readonly_parent(tmp_path):
    source = tmp_path / 'source.jsonl'
    destination = tmp_path / 'destination.jsonl'
    source.write_bytes(b'original\n')
    source.chmod(0o444)
    acceptance_repair._copy_material(source, destination)
    assert destination.read_bytes() == source.read_bytes()
    assert destination.stat().st_ino != source.stat().st_ino
    destination.chmod(0o644)
    destination.write_bytes(b'changed\n')
    assert source.read_bytes() == b'original\n'


def test_capacity_accounts_for_retained_chat_slots():
    assert acceptance_repair.capacity_report(Counter(a=10, b=4, c=8), Counter(a=25, b=23), 25) == dict(
        cases=22, chats=3, capacity=10)


def test_minimum_cap_only_increases_as_far_as_required():
    candidates = {('familiar', 'group'): Counter(a=100, b=10),
                  ('unseen_holdout', 'private'): Counter(c=5)}
    retained = Counter(a=25, b=24, c=25)
    required = {('familiar', 'group'): 8, ('unseen_holdout', 'private'): 3}
    assert acceptance_repair.minimum_chat_cap(required, candidates, retained, 25) == 29
    assert acceptance_repair.minimum_chat_cap(required, candidates, retained, 30) == 30
    required[('unseen_holdout', 'private')] = 6
    assert acceptance_repair.minimum_chat_cap(required, candidates, retained, 25) is None


def test_minimum_cap_is_bound_without_changing_original_protocol(parent):
    result = acceptance_repair.repair(parent, human_accounts=['human'], seed=43,
                                      minimize_chat_cap=True, build=True)
    original = datasets.manifest(versions.data_version_dir(parent))
    child = datasets.manifest(versions.data_version_dir(result['data_ref']))
    assert child['protocol'] == original['protocol']
    assert result['fixed_sampling'] == dict(mode='minimum_increase_v1', previous_chat_cap=25, chat_cap=25)
    assert child['roles']['fixed_test']['chat_cap'] == 25
    assert datasets.fixed_refresh_compatible(parent, result['data_ref'])


def test_repair_proof_tampering_fails(parent):
    ref = acceptance_repair.repair(parent, human_accounts=['human'], seed=43, build=True)['data_ref']
    directory = versions.data_version_dir(ref)
    path = directory / 'purposes.json'
    purpose = read_json(path)
    purpose['acceptance_repair']['removed_case_ids'] = []
    directory.chmod(0o755)
    path.chmod(0o644)
    write_json(path, purpose)
    metadata = directory / 'manifest.json'
    value = read_json(metadata)
    value['purposes_sha256'] = sha256_file(path)
    metadata.chmod(0o644)
    write_json(metadata, value)
    with pytest.raises(ConfigError, match='修复'):
        datasets.fixed_refresh_compatible(parent, ref, required=True)


def test_judge_fixed_entry_carries_unchanged_development_across_fixed_repair(parent, monkeypatch):
    root = versions.PRIVATE
    versions.save_pointers({**versions.load_pointers(), 'data': parent})
    monkeypatch.setattr(datasets, 'static_sources', lambda *args: {'promotion_eligible': True})
    pack_path = root / 'judge_eval/pack-calibration-test/pack.json'
    pack = read_json(pack_path)
    pack.update(data_ref=parent, rows=[{**row, 'ai_replies': ['AI']} for row in acceptance_repair._rows(
        datasets.case_path(versions.data_version_dir(parent), 'judge_development'))])
    write_json(pack_path, pack)
    settings = experiment.load_settings()
    settings['evaluation']['development'].update(total=len(pack['rows']), group_ratio=.5)
    directory = experiment.create_judge_eval_experiment('development', 'pack-calibration-test',
        {'llm': {'model': 'jA'}}, 'single change')
    finish_with_cases(directory)
    spec = experiment.spec_of(directory)
    original = {path.name: path.read_bytes() for path in directory.iterdir() if path.is_file()}
    child = acceptance_repair.repair(parent, human_accounts=['human'], seed=43,
        minimize_chat_cap=True, build=True)['data_ref']
    versions.save_pointers({**versions.load_pointers(), 'data': child})
    receipt = gates.require_fixed_entry('judge_eval', child, spec['baseline_ref'],
        spec['candidate_ref'], spec['protocol'])
    assert receipt['development_data_ref'] == parent
    assert receipt['experiment_id'] == directory.name
    assert receipt['development_pack'] == spec['pack_ref']
    fixed_spec = {**spec, 'data_ref': child, 'fixed_entry': receipt}
    gates.verify_fixed_receipt(fixed_spec)
    versions.save_pointers({**versions.load_pointers(), 'production_judge': spec['candidate_ref']})
    with pytest.raises(ConfigError, match='生产基线已前进'):
        gates.verify_fixed_receipt(fixed_spec)
    assert {path.name: path.read_bytes() for path in directory.iterdir() if path.is_file()} == original
