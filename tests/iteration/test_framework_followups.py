"""Recovery, source-preserving derivation, migration and live workflow contracts."""
import json
import os
import shutil
from collections import Counter
from datetime import datetime, timezone

import pytest

from leakage_support import historical
from test_leakage_guards import env as _env_fixture

from src.data import history_build as history
from src.infrastructure.config import ConfigError
from src.infrastructure.config import sha256_file
from src.data.history.sources import load
from src.iteration import baseline, branches, datasets, journal, protocol, task_state, training_evidence, versions
from src.iteration.materials import validation
from src.infrastructure.storage import write_json

env = _env_fixture


def test_branch_derivation_keeps_verifiable_learning_assets(env):
    proposal = branches._snapshot('gen', 'g-0001')
    proposal['config']['max_shots_per_case'] = 2
    ref = branches._create_version('gen', proposal, 'd-test')
    target = versions.generator_dir(ref)
    assert (target / 'learning.json').read_bytes() == (env.gdir / 'learning.json').read_bytes()
    assert validation.require_materials('d-test', [target])['promotion_eligible']
    assert target.name != env.gdir.name


@pytest.mark.parametrize('ending', [b'{"case_id":', b'{"case_id":"next', b'{"case_id":"\xe4\xb8'])
def test_recovery_preserves_completed_records_and_exact_failed_tail(tmp_path, ending):
    path = tmp_path / 'cases.jsonl'
    original = b'{"case_id":"done","status":"ok"}\n' + ending
    path.write_bytes(original)
    assert set(protocol.summarize_final_records(path)[0]) == {'done'}
    archive = journal.recover(path)
    assert archive.read_bytes() == original
    with path.open('ab') as stream:
        stream.write(b'{"case_id":"next","status":"ok"}\n')
    assert set(protocol.summarize_final_records(path)[0]) == {'done', 'next'}
    assert journal.recover(path) is None


def test_corrupt_middle_is_never_recovered(tmp_path):
    path = tmp_path / 'cases.jsonl'
    blob = b'{"case_id":\n{"case_id":"last"}\n'
    path.write_bytes(blob)
    with pytest.raises(ConfigError):
        journal.recover(path)
    assert path.read_bytes() == blob
    assert not list(tmp_path.glob('*.bak'))


def test_valid_last_row_without_newline_is_not_concatenated_on_resume(tmp_path):
    path = tmp_path / 'cases.jsonl'
    path.write_bytes(b'{"case_id":"last"}')
    archive = journal.recover(path)
    assert archive.read_bytes() == b'{"case_id":"last"}'
    assert path.read_bytes().endswith(b'\n')


def test_pid_reuse_and_exit_change_visible_status(monkeypatch):
    state = {'status': 'running', 'phase': 'extracting', 'pid': os.getpid() + 1000000, 'process_start': 'old'}
    monkeypatch.setattr(task_state.os, 'kill', lambda pid, signal: None)
    monkeypatch.setattr(task_state, 'process_start', lambda pid: 'new')
    assert task_state.resolve(state)['status'] == 'interrupted'
    assert state['status'] == 'running'  # Reading does not rewrite a producer checkpoint.


def test_resumed_task_clears_obsolete_error_and_records_identity(tmp_path):
    write_json(tmp_path / 'state.json', {'status': 'stopped', 'error': 'old attempt failed'})
    state = task_state.update(tmp_path, 'extracting')
    assert 'error' not in state and state['process_start']
    assert task_state.read(tmp_path)['producer_alive']


@pytest.mark.parametrize('updated, stamp', [
    (1789402806.0, 1789402806.0), ('1789402806.0', 1789402806.0),
    ('2026-09-14T17:40:06Z', datetime(2026, 9, 14, 17, 40, 6, tzinfo=timezone.utc).timestamp()),
    ('2026-09-15 01:40:06', datetime(2026, 9, 15, 1, 40, 6).timestamp()),
    (None, None), ('broken', None), (float('nan'), None)])
def test_live_status_accepts_legacy_timestamps_without_mutating_records(updated, stamp):
    state = {'status': 'running', 'phase': 'extracting', 'pid': os.getpid(), 'updated_at': updated}
    now = (stamp or 1789402806.0) + 100
    result = task_state.resolve(state, now=now)
    assert result['producer_alive'] and result['status'] == 'running'
    if stamp is None:
        assert result['heartbeat_age_seconds'] is None
    else:
        assert result['heartbeat_age_seconds'] == 100
    assert state['updated_at'] is updated


@pytest.mark.parametrize('kind', ['judge', 'gen'])
def test_rollback_restores_only_previously_active_production(env, kind):
    from scripts import promote
    key = 'production_' + kind
    before = versions.load_pointers()
    target = before[key]
    new = kind[0] + '-new'
    shutil.copytree(env.gdir, env.gdir.parent / 'g-new')
    shutil.copytree(env.jdir, env.jdir.parent / 'j-new')
    active = dict(before, production_judge='j-new', production_gen='g-new',
                  iteration_judge='j-experiment', iteration_gen='g-experiment')
    versions.save_pointers(active)
    with pytest.raises(ConfigError, match='生产记录'):
        baseline.rollback_production(kind, active['iteration_' + kind])
    assert versions.load_pointers() == active
    promote.main(['rollback', kind, '--to', target])
    assert versions.load_pointers() == {**active, key: target}
    assert baseline.rollback_production(kind, target) == {**active, key: target}
    assert baseline.rollback_production(kind, new) == active
    versions.save_pointers({**active, 'data': 'another'})
    with pytest.raises(ConfigError, match='生产记录'):
        baseline.rollback_production(kind, target)
    assert not env.calls


def test_rollback_recognizes_pre_history_migration(env):
    from src.infrastructure.cache import digest
    before = versions.load_pointers()
    after = dict(before, production_gen='g-new')
    receipt = dict(before=before, after=after, id='a' * 32)
    receipt['sha256'] = digest(receipt)
    write_json(versions.PRIVATE / 'baseline_migrations' / (receipt['id'] + '.json'), receipt)
    active = dict(after, production_judge='j-other', baseline_migration=receipt['id'])
    write_json(versions.POINTERS_PATH, active)
    assert baseline.rollback_production('gen', before['production_gen']) == {
        **active, 'production_gen': before['production_gen']}


def test_migration_is_explicit_atomic_and_not_a_performance_promotion(env):
    previous = versions.load_pointers()
    old = {**previous, 'data': 'd-legacy'}
    versions.save_pointers(old)
    receipt = baseline.prepare('d-test', 'g-0001', 'j-0001', reason='建立有来源证明的起点')
    assert versions.load_pointers() == old
    assert json.loads(receipt.read_text())['before'] == old
    assert json.loads(receipt.read_text())['performance_claim'] is False
    adopted = baseline.apply(receipt.stem)
    assert adopted['data'] == 'd-test'
    assert baseline.apply(receipt.stem) == adopted


def test_migration_proof_reuses_disk_sources_without_changing_evidence(env, monkeypatch):
    from src.generator import history_sources

    dirs = [env.gdir, versions.judge_dir('j-0001')['dir']]
    expected = validation.snapshot('d-test', dirs, 'development')
    history_sources._load.cache_clear()
    readers = []
    original_role = history_sources.HistorySources.role

    def no_full_memory_load(*args, **kwargs):
        pytest.fail('migration must not load all raw messages into memory')

    def role(source, *args, **kwargs):
        readers.append(source._disk_reader)
        return original_role(source, *args, **kwargs)

    monkeypatch.setattr(history_sources.HistorySources, '__init__', no_full_memory_load)
    monkeypatch.setattr(history_sources.HistorySources, 'role', role)
    proof, seal = baseline._proof(versions.load_pointers())
    assert proof == expected
    assert readers and all(reader.closed for reader in readers)
    assert history_sources._load.cache_info().currsize == 0
    assert history_sources.HistorySources.__init__ is no_full_memory_load
    seal.check()
    assert not env.calls


@pytest.mark.parametrize('change', ['pointer', 'material'])
def test_migration_rechecks_receipt_before_switch(env, change):
    receipt = baseline.prepare('d-test', 'g-0001', 'j-0001', reason='核验迁移')
    if change == 'pointer':
        versions.save_pointers({**versions.load_pointers(), 'iteration_gen': 'g-newer'})
    else:
        (env.gdir / 'persona.md').write_text('unproven future fact')
    before = versions.load_pointers()
    with pytest.raises(ConfigError):
        baseline.apply(receipt.stem)
    assert versions.load_pointers() == before


def test_judge_migration_keeps_generator_and_branch_state_and_rolls_back(env):
    shutil.copytree(versions.JUDGE_ROOT / 'j-0001', versions.JUDGE_ROOT / 'j-0002')
    before = dict(versions.load_pointers(), iteration_gen='g-development',
                  baseline_migration='previous', branch_promotions={'previous': 'g-0001'})
    versions.save_pointers(before)
    path = baseline.prepare_judge('j-0002', reason='选择 Judge 起点')
    receipt = json.loads(path.read_text())
    assert receipt['kind'] == 'judge_baseline_migration' and receipt['performance_claim'] is False
    assert versions.load_pointers() == before
    expected = dict(before, production_judge='j-0002', iteration_judge='j-0002',
                    baseline_migration=path.stem)
    assert baseline.apply(path.stem) == baseline.apply(path.stem) == expected
    assert baseline.rollback(path.stem, reason='恢复') == before
    assert not env.calls


def test_judge_migration_requires_reason_and_rejects_stale_receipts(env):
    with pytest.raises(ConfigError, match='必须说明原因'):
        baseline.prepare_judge('j-0001', reason=' ')
    path = baseline.prepare_judge('j-0001', reason='选择 Judge 起点')
    other = dict(versions.load_pointers(), iteration_judge='j-newer')
    versions.save_pointers(other)
    with pytest.raises(ConfigError, match='当前基线已前进'):
        baseline.apply(path.stem)
    assert versions.load_pointers() == other


@pytest.mark.parametrize('role', [None, 'iteration'])
def test_generator_migration_preserves_other_pointers_and_supports_rollback(env, role):
    shutil.copytree(env.gdir, versions.GEN_ROOT / 'g-0002')
    before = {**versions.load_pointers(), 'iteration_judge': 'j-development',
              'baseline_migration': 'previous-migration',
              'branch_promotions': {'previous': 'g-0001'}}
    versions.save_pointers(before)
    options = {} if role is None else {'role': role}
    path = baseline.prepare_generator('g-0002', reason='用户明确选择生成器起点', **options)
    original = path.read_bytes()
    receipt = json.loads(original)
    assert versions.load_pointers() == before
    assert receipt['kind'] == 'generator_baseline_migration'
    assert receipt['performance_claim'] is False
    assert receipt['before'] == before
    expected = {key: value for key, value in before.items() if key != 'baseline_migration'}
    expected['iteration_gen'] = 'g-0002'
    if role is None:
        expected['production_gen'] = 'g-0002'
        assert 'generator_role' not in receipt  # Existing receipts remain supported.
    else:
        assert receipt['generator_role'] == 'iteration'
    assert receipt['after'] == expected
    adopted = baseline.apply(path.stem)
    assert adopted == {**expected, 'baseline_migration': path.stem}
    assert baseline.apply(path.stem) == adopted
    assert baseline.rollback(path.stem, reason='撤销') == before
    assert baseline.rollback(path.stem, reason='恢复') == before
    assert path.read_bytes() == original
    assert not env.calls


@pytest.mark.parametrize('role', ['both', 'iteration'])
@pytest.mark.parametrize('change', ['iteration_judge', 'metadata', 'config', 'material'])
def test_generator_migration_rejects_stale_pointers_or_target_materials(env, change, role):
    target = versions.GEN_ROOT / 'g-0002'
    shutil.copytree(env.gdir, target)
    path = baseline.prepare_generator('g-0002', reason='核验生成器迁移', role=role)
    original = path.read_bytes()
    if change == 'iteration_judge':
        versions.save_pointers({**versions.load_pointers(), 'iteration_judge': 'j-newer'})
    elif change == 'metadata':
        versions.save_pointers({**versions.load_pointers(), 'branch_promotions': {'new': 'g-0001'}})
    elif change == 'config':
        config = json.loads((target / 'config.json').read_text())
        config['llm']['model'] = 'fake-newer'
        write_json(target / 'config.json', config)
    else:
        (target / 'persona.md').write_text('unproven future fact')
    before = versions.load_pointers()
    with pytest.raises(ConfigError):
        baseline.apply(path.stem)
    assert versions.load_pointers() == before
    assert path.read_bytes() == original


def test_generator_migration_requires_reason(env):
    with pytest.raises(ConfigError, match='必须说明原因'):
        baseline.prepare_generator('g-0001', reason=' ')
    assert not (versions.PRIVATE / 'baseline_migrations').exists()


def test_rollback_restores_exact_pointer_tuple_and_preserves_migration(env):
    before = {**versions.load_pointers(), 'iteration_judge': 'j-development',
              'branch_promotions': {'previous': 'g-0001'}}
    versions.save_pointers(before)
    path = baseline.prepare('d-test', 'g-0001', 'j-0001', reason='迁移')
    original = path.read_bytes()
    baseline.apply(path.stem)
    assert baseline.rollback(path.stem, reason='用户撤销迁移') == before
    assert baseline.rollback(path.stem, reason='恢复中断任务') == before
    assert path.read_bytes() == original
    audit = json.loads((versions.PRIVATE / 'baseline_rollbacks' / path.name).read_text())
    assert audit['after'] == before and audit['performance_claim'] is False


@pytest.mark.parametrize('change', ['pointer', 'receipt'])
def test_rollback_refuses_changed_pointers_or_receipt(env, change):
    path = baseline.prepare('d-test', 'g-0001', 'j-0001', reason='迁移')
    baseline.apply(path.stem)
    if change == 'pointer':
        versions.save_pointers({**versions.load_pointers(), 'iteration_gen': 'g-newer'})
    else:
        receipt = json.loads(path.read_text())
        receipt['before']['data'] = 'd-forged'
        write_json(path, receipt)
    before = versions.load_pointers()
    with pytest.raises(ConfigError):
        baseline.rollback(path.stem, reason='撤销')
    assert versions.load_pointers() == before


def test_declaring_future_rows_as_training_cannot_bypass_time_guard(tmp_path):
    data = historical(tmp_path / 'data')
    path = data.directory / 'judge_training.jsonl'
    history.write_rows(path, data.roles['development'])
    purpose = json.loads((data.directory / 'purposes.json').read_text())
    purpose['roles']['judge_training']['sha256'] = sha256_file(path)
    write_json(data.directory / 'purposes.json', purpose)
    with pytest.raises(ConfigError, match='未来'):
        load(data.directory).role('judge_training')


def test_fixed_evaluation_does_not_expand_static_learning_window(env):
    record = json.loads((env.gdir / 'learning.json').read_text())
    record['information_end'] = 140000
    write_json(env.gdir / 'learning.json', record)
    assert not datasets.static_sources(env.source.directory, [env.gdir], 'fixed_test')['promotion_eligible']


def test_generic_source_audit_uses_instance_roles_not_experiment_name_or_counts(env, tmp_path):
    directory = tmp_path / 'another-study'
    train, dev = env.source.roles['judge_training'], env.source.roles['judge_development']
    write_json(directory / 'sources.json', {'train': train, 'development': dev})
    write_json(directory / 'source_audit.json', {'reference_spans': []})
    write_json(directory / 'reference.json', {'facts': [], 'examples': []})
    write_json(directory / 'model_template.json', {'feature_system': {'context_schema':
        {'known_group_names': [], 'known_group_members': []}}, 'final_model': {'coefficients': [0]}})
    class Evidence:
        counts = Counter()
        def document(self, path):
            return json.loads(path.read_text())
    spec = {'kind': 'history_lr_training', 'inputs': {}, 'data_ref': 'd-test', 'generator_ref': 'g-0001',
            'training_total': len(train), 'evaluation_total': len(dev),
            'purpose_snapshot': datasets.snapshot(env.source.directory)}
    assert training_evidence.sources(directory, spec, Evidence())['train'] == train
    # Adding arbitrary facts cannot be certified by a source flag.
    write_json(directory / 'reference.json', {'facts': ['future answer'], 'examples': []})
    with pytest.raises(ConfigError):
        training_evidence.sources(directory, spec, Evidence())
