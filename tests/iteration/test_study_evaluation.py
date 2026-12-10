"""Conditional continuation reuses owner gates and never moves model pointers."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.infrastructure.config import ConfigError, sha256_file
from src.infrastructure.storage import read_json, write_json
from src.iteration import study_evaluation as completion, versions, experiment


@pytest.fixture
def arranged(tmp_path, monkeypatch):
    monkeypatch.setattr(versions, 'PRIVATE', tmp_path)
    output = tmp_path / 'analysis' / 'completion'
    output.mkdir(parents=True)
    plan = dict(kind='study_original_benchmark_completion_v1', study='sol', baseline_study='luna',
        candidate='j-0050', pack='pack-dev', conditions=dict(data='d-0018', production_gen='g-0077',
        production_judge='j-0045'), protocol={'gate': 9}, experiments=dict(development='dev', fixed_test='fixed'),
        workers=1, timeout_seconds=360, preflight_cases=4, preflight_seconds=3600, service_retry_seconds=300)
    path = output / 'continuation-plan.json'
    write_json(path, plan)
    report = output / 'internal-holdout' / 'report.json'
    write_json(report, {'outcome': 'ready_for_formal_candidate'})
    write_json(output / 'screening.json', dict(outcome='ready_for_formal_candidate',
                                              report_sha256=sha256_file(report)))
    monkeypatch.setattr(completion, 'require_conditions', lambda p: dict(plan['conditions']))
    monkeypatch.setattr(completion, 'load_settings', lambda: {})
    monkeypatch.setattr(experiment, '_protocol_snapshot', lambda s: plan['protocol'])
    return path, plan


def test_screening_rejection_stops_before_formal_requests(arranged, monkeypatch):
    from src.iteration import training_report, study_transport
    path, plan = arranged
    (path.parent / 'screening.json').unlink()
    monkeypatch.setattr(training_report, 'load_or_run_model_report',
                        lambda *a: {'outcome': 'does_not_meet_prefrozen_criteria'})
    def forbidden(*a, **kw):
        pytest.fail('screening rejection must not launch formal work')
    monkeypatch.setattr(study_transport, 'launch', forbidden)
    assert completion.complete(path) == 0
    assert read_json(path.parent / 'completion.json')['status'] == 'screening_rejected'


def test_screening_success_dispatches_frozen_plan_without_overrides(arranged, monkeypatch):
    from src.iteration import training_report, study_transport
    path, plan = arranged
    plan['settings_file'] = '/frozen/settings.yaml'
    write_json(path, plan)
    monkeypatch.setattr(training_report, 'load_or_run_model_report',
                        lambda *a: {'outcome': 'ready_for_formal_candidate'})
    calls = []
    monkeypatch.setattr(study_transport, 'launch', lambda *a: calls.append(a) or 75)
    assert completion.complete(path) == 75
    assert calls == [('sol', 'complete-study', dict(plan=str(path), candidate='j-0050',
                                                   settings_file='/frozen/settings.yaml'))]


def test_parts_screening_reuses_selected_report(arranged, monkeypatch):
    from src.iteration import ownership_parts_evidence, training_report, study_transport
    path, plan = arranged
    plan['settings_file'] = '/frozen/settings.yaml'
    write_json(path, plan)
    (path.parent / 'screening.json').unlink()
    study = versions.PRIVATE / 'judge_training' / plan['study']
    write_json(study / 'spec.json', dict(kind=ownership_parts_evidence.KIND))
    calls = []

    def screen(*args):
        calls.append(args)
        return {'outcome': 'ready_for_formal_candidate'}

    monkeypatch.setattr(ownership_parts_evidence, 'complete_screen', screen)
    monkeypatch.setattr(training_report, 'load_or_run_model_report',
                        lambda *a: pytest.fail('mixed report must not refit or extract'))
    monkeypatch.setattr(study_transport, 'launch', lambda *a: 0)
    assert completion.complete(path) == 0
    assert calls == [(study, versions.PRIVATE / 'judge_training' / 'luna', path.parent / 'internal-holdout')]


@pytest.mark.parametrize('dev_verdict,eligible,expected', [
    ('reject', True, 'development_rejected'),
    ('merge_to_iteration_baseline', False, 'fixed_entry_rejected'),
    ('merge_to_iteration_baseline', True, 'finished')])
def test_formal_uses_existing_verdict_and_gate_and_is_resumable(arranged, monkeypatch,
                                                             dev_verdict, eligible, expected):
    from src.iteration import acceptance, branch_packs, gates
    path, plan = arranged
    calls, claims = [], []
    for name, verdict in [('dev', dev_verdict), ('fixed', 'adopt')]:
        directory = versions.PRIVATE / 'experiments' / name
        write_json(directory / 'spec.json', dict(dataset='development' if name == 'dev' else 'fixed_test',
            pack_ref='pack-dev' if name == 'dev' else 'pack-fixed', candidate_ref='j-0050',
            baseline_ref='j-0045', data_ref='d-0018', protocol=plan['protocol']))
        write_json(directory / 'state.json', dict(status='finished', verdict=verdict, metrics={'pairs': 1000}))
    monkeypatch.setattr(experiment, 'create_judge_eval_experiment',
                        lambda *a, **k: pytest.fail('existing experiments must be resumed'))
    monkeypatch.setattr(gates, 'fixed_entry', lambda *a, **kw: dict(eligible=eligible, required_net_win=9))
    monkeypatch.setattr(acceptance, 'original_batch_size', lambda ref: 1000)
    def claim(spec):
        assert spec['id'] == 'fixed' and spec['candidate_ref'] == 'j-0050'
        claims.append(spec)
        return {'experiment_id': 'fixed'}
    monkeypatch.setattr(acceptance, 'claim', claim)
    monkeypatch.setattr(branch_packs, 'prepare_batch', lambda r, c: 'pack-fixed')
    write_json(versions.PRIVATE / 'judge_eval' / 'pack-fixed' / 'pack.json', {})
    scheduler = SimpleNamespace(wait_for_service=lambda *a, **k: calls.append(a[0]) or 0)
    transport = SimpleNamespace(launch=lambda *a, **k: pytest.fail('completed work needs no requests'))
    for _ in range(2):
        assert completion.run_formal(path, scheduler=scheduler, transport=transport) == 0
    result = read_json(path.parent / 'completion.json')
    assert result['status'] == expected and result['adoption_changed'] is False
    if expected == 'finished':
        assert result['verdict'] == 'adopt' and result['adoption_eligible'] is True
        assert {item['id'] for item in claims} == {'fixed'}
        assert calls == ['dev', 'fixed', 'dev', 'fixed']
    else:
        assert not claims and calls == ['dev', 'dev']


def test_existing_experiment_cannot_change_candidate(arranged):
    path, plan = arranged
    directory = versions.PRIVATE / 'experiments' / 'dev'
    write_json(directory / 'spec.json', dict(candidate_ref='j-other'))
    with pytest.raises(ConfigError, match='不一致'):
        completion._experiment(plan, 'development', 'pack-dev')


def test_formal_rejects_report_drift_before_requests(arranged):
    path, plan = arranged
    write_json(path.parent / 'internal-holdout' / 'report.json', {'outcome': 'changed'})
    with pytest.raises(ConfigError, match='筛选通过'):
        completion.run_formal(path, scheduler=None, transport=None)


def test_production_condition_drift_is_not_silently_rebased(arranged, monkeypatch):
    path, plan = arranged
    monkeypatch.undo()
    monkeypatch.setattr(versions, 'load_pointers', lambda: dict(plan['conditions'], production_judge='j-next'))
    with pytest.raises(ConfigError, match='条件已改变'):
        completion.require_conditions(plan)


def test_preflight_includes_initialization_and_is_saved_once(arranged):
    path, plan = arranged
    directory = versions.PRIVATE / 'experiments' / 'dev'
    write_json(directory / 'state.json', dict(status='running'))
    calls = []
    def launch(*a, **kw):
        calls.append(kw)
        write_json(directory / 'transport_profiles' / 'probe.json',
                   dict(preflight_cases=4, elapsed_seconds=10,
                        slices=[dict(success=4, lazy_preparation_seconds=2)]))
        write_json(directory / 'state.json', dict(status='running', reason='time_slice_complete'))
        return 0
    scheduler = SimpleNamespace(wait_for_service=launch)
    assert completion._preflight(plan, directory, path.parent, scheduler) == 0
    assert completion._preflight(plan, directory, path.parent, scheduler) == 0
    result = read_json(path.parent / 'preflight.json')
    assert len(calls) == 1 and calls[0]['preflight_cases'] == 4
    assert result['successful_pairs'] == 4 and result['initialization_seconds'] == 2
    assert result['estimated_1000_seconds'] == 2002
    assert result['relaxed_time_limit'] is True


@pytest.mark.parametrize('successes,code', [(0, 0), (3, 0), (4, 75)])
def test_failed_or_insufficient_preflight_never_admits_full_run(arranged, successes, code):
    path, plan = arranged
    directory = versions.PRIVATE / 'experiments' / 'dev'
    write_json(directory / 'spec.json', dict(dataset='development', pack_ref='pack-dev',
        candidate_ref='j-0050', baseline_ref='j-0045', data_ref='d-0018', protocol=plan['protocol']))
    write_json(directory / 'state.json', dict(status='running'))
    calls = []
    def wait(*a, **kw):
        calls.append(kw)
        write_json(directory / 'transport_profiles' / 'probe.json',
                   dict(preflight_cases=4, elapsed_seconds=10, slices=[dict(success=successes)]))
        return code
    scheduler = SimpleNamespace(wait_for_service=wait)
    assert completion.run_formal(path, scheduler=scheduler, transport=None) == 75
    assert len(calls) == 1 and calls[0]['preflight_cases'] == 4
    assert not (path.parent / 'preflight.json').exists()


def test_formal_pack_service_pause_stops_before_fixed_judging(arranged, monkeypatch):
    from src.iteration import acceptance, branch_packs, gates
    path, plan = arranged
    directory = versions.PRIVATE / 'experiments' / 'dev'
    write_json(directory / 'spec.json', dict(dataset='development', pack_ref='pack-dev',
        candidate_ref='j-0050', baseline_ref='j-0045', data_ref='d-0018', protocol=plan['protocol']))
    write_json(directory / 'state.json', dict(status='finished', verdict='merge_to_iteration_baseline'))
    monkeypatch.setattr(gates, 'fixed_entry', lambda *a, **k: dict(eligible=True))
    monkeypatch.setattr(acceptance, 'original_batch_size', lambda ref: 1000)
    monkeypatch.setattr(acceptance, 'claim', lambda spec: {'experiment_id': 'fixed'})
    monkeypatch.setattr(branch_packs, 'prepare_batch', lambda *a: 'pack-fixed')
    calls = []
    def wait(job, **options):
        calls.append((job, options))
        return 75 if options.get('kind') == 'pack' else 0
    assert completion.run_formal(path, scheduler=SimpleNamespace(wait_for_service=wait), transport=None) == 75
    assert [job for job, _ in calls] == ['dev', 'pack-fixed']
    assert calls[-1][1]['kind'] == 'pack'
    assert not (versions.PRIVATE / 'experiments' / 'fixed' / 'spec.json').exists()
