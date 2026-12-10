"""Unified checks preserve failures, provenance and request-free operation."""
import copy
import json

import pytest

from scripts import check, evaluate_judge
from src.infrastructure.config import ConfigError
from src.iteration import experiment, runner, versions
from src.iteration.materials import validation as learning_guard
from src.infrastructure.storage import write_json
from src.judge.corrected import CodexJudgeClient
from src.llm import ChatClient
from test_draw_replay import saved
from test_iteration import priv, _use_small_settings
from test_leakage_guards import env
from test_result_cache import codex
from test_corrected_judge import bundle, case
from leakage_support import isolated_legacy_provenance


def test_failed_check_does_not_hide_other_failures(monkeypatch, capsys, tmp_path):
    calls = []
    def command(argv):
        calls.append(argv)
        if 'check_rules.py' in argv[0] or 'pytest' in argv:
            raise RuntimeError('injected failure')
        return 'ok'
    monkeypatch.setattr(check, 'command', command)
    path = tmp_path / 'report.json'
    assert check.main(['--output', str(path), 'code', '--public', '--tests', 'tests/test_check.py']) == 1
    report = json.loads(capsys.readouterr().out)
    assert [r['status'] for r in report['checks']] == ['failed', 'passed', 'passed', 'failed']
    assert len(calls) == 4 and json.loads(path.read_text()) == report
    before = path.read_bytes()
    with pytest.raises(SystemExit):
        check.main(['--output', str(path), 'code'])
    assert path.read_bytes() == before and len(calls) == 4


def test_code_default_does_not_run_public_regression_or_demo(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(check, 'command', lambda argv: calls.append(argv))
    assert check.main(['code', '--staged']) == 0
    assert calls == [['scripts/check_rules.py', '--staged'], ['scripts/check_docs.py']]


@pytest.mark.parametrize('flags,public_flags', [
    (['--public'], []),
    (['--public', '--staged'], ['--staged']),
    (['--history'], ['--history']),
    (['--public', '--history'], ['--history']),
])
def test_public_checks_are_explicit(monkeypatch, capsys, flags, public_flags):
    calls = []
    monkeypatch.setattr(check, 'command', lambda argv: calls.append(argv))
    assert check.main(['code', *flags]) == 0
    assert len(calls) == 3
    assert calls[-1] == ['scripts/check_public.py', *public_flags]


def test_offline_check_forbids_each_model_entrypoint():
    with check.offline():
        for method in (CodexJudgeClient.run, ChatClient.chat, ChatClient._send):
            with pytest.raises(RuntimeError, match='禁止请求'):
                method(None)


def test_pack_check_keeps_both_guards_and_does_not_request(saved, monkeypatch, capsys):
    from src.iteration import datasets
    write_json(saved.root / 'judge_eval/pack/pack.json', saved.pack)
    monkeypatch.setattr(versions, 'switch_instance', lambda name: saved.root)
    calls = []
    def sources(data, pack, purpose):
        calls.append(purpose)
        raise ConfigError('source mismatch')
    monkeypatch.setattr(datasets, 'assert_pack', sources)
    monkeypatch.setattr(learning_guard, 'verify_pack', lambda pack, dataset: calls.append(dataset))
    before = versions.POINTERS_PATH.read_bytes()
    assert check.main(['judge-pack', '--instance', 'demo', '--pack', 'pack']) == 1
    result = json.loads(capsys.readouterr().out)
    assert [item['status'] for item in result['checks']] == ['failed', 'passed', 'passed']
    assert calls == ['judge_development', 'development']
    assert result['model_requests_prohibited'] is True
    assert result['evaluation_started'] is False
    assert versions.POINTERS_PATH.read_bytes() == before


def test_saved_observations_use_same_evidence_without_requests(saved):
    before = versions.POINTERS_PATH.read_bytes()
    count = len(saved.calls)
    with check.offline():
        result = check.check_replay(saved.path, saved.pack, saved.baseline, saved.candidate)
    assert result['saved_draws'] == 18
    assert versions.POINTERS_PATH.read_bytes() == before and len(saved.calls) == count


@pytest.mark.parametrize('change', ['case', 'source'])
def test_changed_observations_rejected(saved, change):
    pack = copy.deepcopy(saved.pack)
    if change == 'case':
        pack['rows'][0]['human_reply'] = ['changed']
    else:
        log = next(iter(saved.logs.values()))
        log.path.write_text(log.path.read_text() + ' ')
    with check.offline(), pytest.raises(ConfigError):
        check.check_replay(saved.path, pack, saved.baseline, saved.candidate)


def test_judge_aggregates_data_and_source_failures(saved, monkeypatch, capsys):
    write_json(saved.root / 'judge_eval/pack/pack.json', saved.pack)
    monkeypatch.setattr(versions, 'switch_instance', lambda name: saved.root)
    from src.iteration import datasets
    def changed(*args):
        raise ConfigError('dataset changed')
    def leaked(*args):
        raise ConfigError('learning answer overlap')
    monkeypatch.setattr(datasets, 'assert_pack', changed)
    monkeypatch.setattr(learning_guard, 'snapshot', leaked)
    before, count = versions.POINTERS_PATH.read_bytes(), len(saved.calls)
    assert check.main(['judge', '--instance', 'demo', '--pack', 'pack',
        '--candidate', saved.candidate['id'], '--saved-draw-manifest', str(saved.path)]) == 1
    report = json.loads(capsys.readouterr().out)
    statuses = {c['name']: c['status'] for c in report['checks']}
    assert statuses['development_pack'] == statuses['learning_sources'] == 'failed'
    assert statuses['saved_observations'] == statuses['unchanged_pointers'] == 'passed'
    assert versions.POINTERS_PATH.read_bytes() == before and len(saved.calls) == count


def test_legal_pack_passes_development_pack_check(env, monkeypatch, capsys):
    """合法回复包（带生成证明）经统一 judge 入口时 development_pack 必须通过：
    verify_pack 指向 materials.validation 正式实现（历史上误指 materials.seals，
    该模块无此函数，合法包也 AttributeError）。"""
    from src.infrastructure.config import sha256_file
    from src.data.history.sources import load
    from src.iteration.materials import validation as materials_validation

    monkeypatch.setattr(versions, 'switch_instance', lambda name: env.root)
    source = load(env.source.directory)
    cases = source.role('judge_development')
    recipe = {'kind': 'judge_pack', 'dataset': 'development',
              'data_ref': 'd-test', 'generator_ref': 'g-0001',
              'inputs': {str(path.resolve()): sha256_file(path) for path in source.files}}
    rows = [{**case, 'ai_replies': ['模拟回复']} for case in cases]
    pack = {'data_ref': 'd-test', 'c0_gen_version': 'g-0001', 'rows': rows,
            'generation_proof': materials_validation.pack_proof(recipe, rows)}
    write_json(env.root / 'judge_eval/pack/pack.json', pack)
    assert check.main(['judge', '--instance', 'demo', '--pack', 'pack',
                       '--candidate', 'j-0001']) == 0
    report = json.loads(capsys.readouterr().out)
    assert report['status'] == 'passed'
    development_pack = next(c for c in report['checks'] if c['name'] == 'development_pack')
    assert development_pack['status'] == 'passed'
    assert development_pack['detail'] == {'cases': len(rows)}


def test_setup_failure_is_machine_readable(priv, monkeypatch, capsys):
    monkeypatch.setattr(versions, 'switch_instance', lambda name: priv)
    assert check.main(['judge', '--instance', 'demo', '--pack', 'missing', '--candidate', 'j-0001']) == 1
    result = json.loads(capsys.readouterr().out)
    assert result['status'] == 'failed'
    assert result['checks'][0]['name'] == 'validation_setup'


def test_changed_pointers_are_reported(priv, monkeypatch, capsys):
    monkeypatch.setattr(versions, 'switch_instance', lambda name: priv)
    def concurrent_update(args, report):
        value = versions.load_pointers()
        write_json(versions.POINTERS_PATH, {**value, 'iteration_judge': 'j-0002'})
    monkeypatch.setattr(check, 'check_experiment', concurrent_update)
    assert check.main(['experiment', '--instance', 'demo']) == 1
    result = json.loads(capsys.readouterr().out)
    assert result['checks'][-1]['name'] == 'unchanged_pointers'
    assert result['checks'][-1]['status'] == 'failed'


def test_experiment_missing_independent_votes_rejected(saved, monkeypatch, capsys, isolated_legacy_provenance):
    _use_small_settings(monkeypatch)
    monkeypatch.setattr(versions, 'switch_instance', lambda name: saved.root)
    write_json(saved.root / 'judge_eval/pack/pack.json', saved.pack)
    directory = experiment.create_judge_eval_experiment('development', 'pack', {}, 'replay',
        candidate_ref=saved.candidate['id'], saved_draw_manifest=str(saved.path))
    runner.run_judge_experiment(directory)
    capsys.readouterr()
    count = len(saved.calls)
    args = ['experiment', '--instance', 'demo', '--exp', directory.name]
    assert check.main(args) == 0
    capsys.readouterr()
    path = directory / 'cases.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        row['baseline_votes'] = [False]
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    assert check.main(args) == 1
    report = json.loads(capsys.readouterr().out)
    assert report['status'] == 'failed' and len(saved.calls) == count


def test_compare_cli_forwards_frozen_candidate_and_replay(monkeypatch, tmp_path):
    calls = []
    def create(*args, **kwargs):
        calls.append((args, kwargs))
        return tmp_path / 'exp'
    monkeypatch.setattr(experiment, 'create_judge_eval_experiment', create)
    monkeypatch.setattr(experiment, 'state_of', lambda _: {'status': 'finished'})
    monkeypatch.setattr(evaluate_judge.sys, 'argv', ['evaluate_judge.py', 'compare',
        '--pack', 'pack', '--candidate', 'j-0002', '--saved-draw-manifest', 'draws.json'])
    evaluate_judge.main()
    assert calls[0][1]['candidate_ref'] == 'j-0002'
    assert calls[0][1]['saved_draw_manifest'] == 'draws.json'


def test_compare_cli_forwards_frozen_control(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(experiment, 'create_judge_eval_experiment',
                        lambda *args, **kwargs: calls.append((args, kwargs)) or tmp_path / 'exp')
    monkeypatch.setattr(experiment, 'state_of', lambda _: {'status': 'finished'})
    monkeypatch.setattr(evaluate_judge.report, 'publish_safely', lambda _: None)
    monkeypatch.setattr(evaluate_judge.sys, 'argv', ['evaluate_judge.py', 'compare',
        '--pack', 'pack', '--baseline', 'j-0002', '--override', 'llm.model=m3'])
    evaluate_judge.main()
    assert calls[0][1]['baseline_ref'] == 'j-0002'
    assert calls[0][0][2] == {'llm': {'model': 'm3'}}


def test_compare_cli_forwards_shared_control(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(experiment, 'create_judge_eval_experiment',
                        lambda *args, **kwargs: calls.append((args, kwargs)) or tmp_path / 'exp')
    monkeypatch.setattr(experiment, 'state_of', lambda _: {'status': 'finished'})
    monkeypatch.setattr(evaluate_judge.report, 'publish_safely', lambda _: None)
    monkeypatch.setattr(evaluate_judge.sys, 'argv', ['evaluate_judge.py', 'compare',
        '--pack', 'pack', '--shared-override', 'ownership_output=compact_reasons_v1',
        '--override', 'background.self_name=Example'])
    evaluate_judge.main()
    assert calls[0][1]['shared_judge_overrides'] == {'ownership_output': 'compact_reasons_v1'}
    assert calls[0][0][2] == {'background': {'self_name': 'Example'}}


@pytest.mark.parametrize('finished', [False, True])
def test_compare_cli_bounds_preflight_and_reuses_finished(monkeypatch, tmp_path, finished):
    calls = []
    directory = tmp_path / 'exp'
    monkeypatch.setattr(experiment, 'create_judge_eval_experiment', lambda *args, **kwargs: directory)
    monkeypatch.setattr(experiment, 'state_of', lambda _: {'status': 'finished' if finished else 'running'})
    monkeypatch.setattr(evaluate_judge.report, 'publish_safely', lambda _: None)
    monkeypatch.setattr(evaluate_judge.pack_transport, 'launch',
                        lambda *args, **kwargs: calls.append((args, kwargs)) or 0)
    monkeypatch.setattr(runner, 'run_judge_experiment',
                        lambda *args, **kwargs: pytest.fail('preflight must not launch an unbounded run'))
    monkeypatch.setattr(evaluate_judge.sys, 'argv', ['evaluate_judge.py', 'compare', '--pack', 'pack',
        '--candidate', 'j-0002', '--against-production', '--workers', '4', '--timeout-seconds', '180',
        '--time-slice-seconds', '600', '--preflight-cases', '24'])
    evaluate_judge.main()
    if finished:
        assert not calls
    else:
        assert calls == [((directory,), dict(instance=versions.PRIVATE.name, job='exp', workers=4,
            seconds=180, kind='experiment', time_slice_seconds=600, preflight_cases=24))]


@pytest.mark.parametrize('options', [
    ['--preflight-cases', '24'],
    ['--time-slice-seconds', '600', '--preflight-cases', '24'],
    ['--timeout-seconds', '180', '--preflight-cases', '24'],
    ['--timeout-seconds', '180', '--time-slice-seconds', '600', '--preflight-cases', '3'],
])
def test_compare_cli_rejects_invalid_preflight_before_creation(monkeypatch, options):
    monkeypatch.setattr(experiment, 'create_judge_eval_experiment',
                        lambda *args, **kwargs: pytest.fail('invalid preflight must not create an experiment'))
    monkeypatch.setattr(evaluate_judge.sys, 'argv',
                        ['evaluate_judge.py', 'compare', '--pack', 'pack', *options])
    with pytest.raises(SystemExit):
        evaluate_judge.main()


def test_compare_cli_propagates_transport_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(experiment, 'create_judge_eval_experiment', lambda *args, **kwargs: tmp_path / 'exp')
    monkeypatch.setattr(experiment, 'state_of', lambda _: {'status': 'running'})
    monkeypatch.setattr(evaluate_judge.pack_transport, 'launch', lambda *args, **kwargs: 7)
    monkeypatch.setattr(evaluate_judge.report, 'publish_safely',
                        lambda _: pytest.fail('failed transport must not publish a conclusion'))
    monkeypatch.setattr(evaluate_judge.sys, 'argv', ['evaluate_judge.py', 'compare', '--pack', 'pack',
        '--timeout-seconds', '180', '--time-slice-seconds', '600', '--preflight-cases', '24'])
    with pytest.raises(SystemExit) as failure:
        evaluate_judge.main()
    assert failure.value.code == 7


@pytest.mark.parametrize('failed', [False, True])
def test_compare_creation_reuses_guarded_digests_and_restores(monkeypatch, tmp_path, failed):
    from contextlib import contextmanager
    from types import SimpleNamespace

    events = []
    reads = []
    path = tmp_path / 'input.json'
    path.write_text('original')
    original = learning_guard.sha256_file

    def read_input(input_path):
        reads.append(input_path)
        return original(input_path)

    @contextmanager
    def materials(**kwargs):
        events.append('enter')
        try:
            yield
        finally:
            events.append('exit')

    def create(*args, **kwargs):
        assert events == ['enter']
        first = learning_guard.sha256_file(path)
        assert learning_guard.sha256_file(path) == first
        path.write_text('changed input')
        assert learning_guard.sha256_file(path) != first
        if failed:
            raise ConfigError('rejected creation')
        return tmp_path / 'exp'

    monkeypatch.setattr(versions, 'PRIVATE', tmp_path)
    monkeypatch.setattr(learning_guard, 'sha256_file', read_input)
    monkeypatch.setattr(learning_guard, 'verified_materials', materials)
    monkeypatch.setattr(experiment, 'create_judge_eval_experiment', create)
    monkeypatch.setattr(experiment, 'state_of', lambda _: {'status': 'finished'})
    monkeypatch.setattr(evaluate_judge.report, 'publish_safely', lambda _: None)
    args = SimpleNamespace(override=[], pack='pack', change='one change',
                           against_production=False, workers=4)
    if failed:
        with pytest.raises(ConfigError, match='rejected creation'):
            evaluate_judge.cmd_compare(args)
    else:
        evaluate_judge.cmd_compare(args)
    assert events == ['enter', 'exit']
    assert learning_guard.sha256_file is read_input
    assert reads == [path, path]
    profiles = list((tmp_path / 'comparison_profiles').glob('*.json'))
    assert len(profiles) == 1
    profile = json.loads(profiles[0].read_text())
    assert profile['status'] == ('failed' if failed else 'ok')
    assert profile['metrics']['evidence_digest_full']['count'] == 2
    assert profile['metrics']['evidence_digest_reused']['count'] == 1


@pytest.mark.parametrize('changed', [False, True])
def test_judge_build_reuses_material_audit_and_rejects_changes(env, monkeypatch, changed):
    from types import SimpleNamespace

    original = learning_guard.require_materials
    full_calls = []

    def full(*args, **kwargs):
        full_calls.append(args)
        return original(*args, **kwargs)

    def audit():
        return learning_guard.require_materials('d-test', [env.gdir], 'judge_development')

    def prepare(*args, **kwargs):
        assert audit() == audit()
        return 'pack'

    def build(ref, workers):
        assert (ref, workers) == ('pack', 8)
        if changed:
            (env.gdir / 'persona.md').write_text('unverified changed material')
        audit()

    monkeypatch.setattr(learning_guard, 'require_materials', full)
    monkeypatch.setattr(evaluate_judge.branch_packs, 'prepare_initial', prepare)
    monkeypatch.setattr(evaluate_judge.branch_packs, 'build', build)
    args = SimpleNamespace(kind='calibration', sample=None, reuse_generations='saved', workers=8)
    if changed:
        with pytest.raises(ConfigError):
            evaluate_judge.cmd_build(args)
    else:
        evaluate_judge.cmd_build(args)
    assert len(full_calls) == 1
    assert learning_guard.require_materials is full


def test_real_material_guard_rejects_forged_assets(env, monkeypatch, capsys):
    monkeypatch.setattr(versions, 'switch_instance', lambda name: env.root)
    pack = dict(data_ref='d-test', c0_gen_version='g-0001',
                rows=[{**r, 'ai_replies': ['synthetic']} for r in env.source.roles['judge_development']])
    write_json(env.root / 'judge_eval/pack/pack.json', pack)
    args = ['judge', '--instance', 'demo', '--pack', 'pack', '--candidate', 'j-0001']
    # This source fixture has real history and reviewed mechanical assets. No
    # guard is patched. The hand-made pack intentionally lacks generation proof.
    assert check.main(args) == 1
    report = json.loads(capsys.readouterr().out)
    assert next(c for c in report['checks'] if c['name'] == 'learning_sources')['status'] == 'passed'
    (env.jdir / 'persona.md').write_text('unproven future information')
    assert check.main(args) == 1
    report = json.loads(capsys.readouterr().out)
    assert next(c for c in report['checks'] if c['name'] == 'learning_sources')['status'] == 'failed'
    assert env.calls == []


def test_fixed_entry_requires_experiment():
    with pytest.raises(SystemExit):
        check.main(['experiment', '--instance', 'demo', '--gate', 'fixed-entry'])


@pytest.mark.parametrize('net', [5, 9])
def test_fixed_entry_records_receipt_separately_from_evidence(priv, monkeypatch, capsys, tmp_path, net):
    from src.iteration import evidence_audit, gates
    directory = priv / 'experiments' / 'development-example'
    monkeypatch.setattr(versions, 'switch_instance', lambda _: priv)
    monkeypatch.setattr(experiment, 'load_experiment', lambda _: directory)
    monkeypatch.setattr(gates, 'evidence', lambda _: pytest.fail('in-process provenance walk'))
    calls = []
    receipt = dict(eligible=net >= 9, net_win_confirmed=net, pairs=1000, required_net_win=9)
    def audit(path, **options):
        calls.append((path, options))
        return dict(evidence_passed=True, fixed_entry=receipt,
            metrics={'net_win_confirmed': net}, development_decision={'verdict': 'merge_to_iteration_baseline'})
    monkeypatch.setattr(evidence_audit, 'audit', audit)
    output = tmp_path / 'gate.json'
    before = versions.POINTERS_PATH.read_bytes()
    assert check.main(['--output', str(output), 'experiment', '--instance', 'demo',
        '--exp', directory.name, '--gate', 'fixed-entry', '--evidence-timeout-seconds', '120']) == int(net < 9)
    value = json.loads(capsys.readouterr().out)
    assert json.loads(output.read_text()) == value
    assert value['fixed_entry'] == receipt
    assert calls == [(directory, dict(selected_proposal=None, fixed_entry=True, timeout_seconds=120))]
    assert [(c['name'], c['status']) for c in value['checks']] == [
        ('frozen_development_evidence', 'passed'), ('fixed-entry', 'failed' if net < 9 else 'passed'),
        ('unchanged_pointers', 'passed')]
    assert value['evaluation_started'] is False and value['model_requests_prohibited']
    assert versions.POINTERS_PATH.read_bytes() == before


def test_fixed_entry_worker_crash_is_not_reported_as_non_adoption(priv, monkeypatch, capsys):
    from src.iteration import evidence_audit
    monkeypatch.setattr(versions, 'switch_instance', lambda _: priv)
    monkeypatch.setattr(experiment, 'load_experiment', lambda _: priv / 'experiments' / 'example')
    def crash(*args, **kwargs):
        raise ConfigError('归档证据核验失败（exit=-11）')
    monkeypatch.setattr(evidence_audit, 'audit', crash)
    assert check.main(['experiment', '--instance', 'demo', '--exp', 'example', '--gate', 'fixed-entry']) == 1
    value = json.loads(capsys.readouterr().out)
    assert 'fixed_entry' not in value and 'development_decision' not in value
    assert not any(c['name'] == 'fixed-entry' for c in value['checks'])


def test_evidence_gate_reports_negative_decision_separately(priv, monkeypatch, capsys, tmp_path):
    from src.iteration import evidence_audit
    directory = priv / 'experiments' / 'development-example'
    monkeypatch.setattr(versions, 'switch_instance', lambda _: priv)
    selected = tmp_path / 'proposal.json'
    calls = []
    monkeypatch.setattr(experiment, 'load_experiment', lambda _: directory)
    def audit(path, *, selected_proposal):
        calls.append((path, selected_proposal))
        return dict(evidence_passed=True, metrics={'net_win_confirmed': -33},
            development_decision={'verdict': 'reject'})
    monkeypatch.setattr(evidence_audit, 'audit', audit)
    monkeypatch.setattr(check, 'command', lambda _: pytest.fail('must not start evaluation'))
    before = versions.POINTERS_PATH.read_bytes()
    assert check.main(['experiment', '--instance', 'demo', '--exp', directory.name,
        '--gate', 'evidence', '--selected-proposal', str(selected)]) == 0
    value = json.loads(capsys.readouterr().out)
    assert value['status'] == 'passed' and value['development_decision']['verdict'] == 'reject'
    assert value['metrics']['net_win_confirmed'] == -33
    assert calls == [(directory, selected)]
    assert value['evaluation_started'] is False and value['model_requests_prohibited']
    assert versions.POINTERS_PATH.read_bytes() == before


def test_evidence_gate_forwards_bounded_timeout(priv, monkeypatch, capsys):
    from src.iteration import evidence_audit
    directory = priv / 'experiments' / 'development-example'
    monkeypatch.setattr(versions, 'switch_instance', lambda _: priv)
    monkeypatch.setattr(experiment, 'load_experiment', lambda _: directory)
    calls = []
    def audit(path, **options):
        calls.append((path, options))
        raise RuntimeError('bounded diagnostic timeout')
    monkeypatch.setattr(evidence_audit, 'audit', audit)
    assert check.main(['experiment', '--instance', 'demo', '--exp', directory.name,
        '--gate', 'evidence', '--evidence-timeout-seconds', '120']) == 1
    value = json.loads(capsys.readouterr().out)
    assert calls == [(directory, dict(selected_proposal=None, timeout_seconds=120))]
    assert value['status'] == 'failed'
    assert value.get('metrics') is None and value.get('development_decision') is None


@pytest.mark.parametrize('arguments', [
    ['--gate', 'evidence'],
    ['--exp', 'example', '--selected-proposal', 'proposal.json'],
    ['--exp', 'example', '--gate', 'evidence', '--reply-model-report'],
    ['--exp', 'example', '--evidence-timeout-seconds', '120'],
    ['--exp', 'example', '--gate', 'evidence', '--evidence-timeout-seconds', '0'],
    ['--exp', 'example', '--gate', 'evidence', '--evidence-timeout-seconds', '-1'],
])
def test_evidence_gate_rejects_ambiguous_options(arguments):
    with pytest.raises(SystemExit):
        check.main(['experiment', '--instance', 'demo', *arguments])


def test_native_preflight_does_not_report_metrics_or_rejection(priv, monkeypatch, capsys):
    from src.iteration import evidence_audit
    directory = priv / 'experiments' / 'development-example'
    monkeypatch.setattr(versions, 'switch_instance', lambda _: priv)
    monkeypatch.setattr(experiment, 'load_experiment', lambda _: directory)
    calls = []
    def audit(path, **options):
        calls.append((path, options))
        return dict(native_preflight_passed=True, evidence_passed=False,
            source_provenance_verified=False, training_started=False, evaluation_started=False)
    monkeypatch.setattr(evidence_audit, 'audit', audit)
    monkeypatch.setattr(check, 'command', lambda _: pytest.fail('must not start evaluation'))
    assert check.main(['experiment', '--instance', 'demo', '--exp', directory.name,
        '--gate', 'evidence', '--native-preflight']) == 0
    value = json.loads(capsys.readouterr().out)
    assert value['status'] == 'passed'
    assert 'metrics' not in value and 'development_decision' not in value
    assert next(item for item in value['checks'] if item['name'] == 'frozen_native_preflight')['detail'][
        'evidence_passed'] is False
    assert calls == [(directory, dict(selected_proposal=None, native_preflight=True, timeout_seconds=60))]


@pytest.mark.parametrize('arguments', [[], ['--gate', 'complete'],
    ['--gate', 'evidence', '--selected-proposal', 'proposal.json'],
    ['--gate', 'evidence', '--metrics-report'], ['--gate', 'evidence', '--reply-model-report']])
def test_native_preflight_rejects_ambiguous_options(arguments):
    with pytest.raises(SystemExit):
        check.main(['experiment', '--instance', 'demo', '--exp', 'example', '--native-preflight', *arguments])


def test_material_diagnostic_separates_chat_exposure_from_answers_and_time():
    from src.iteration.material_compatibility import summarize
    cases = [dict(case_id=str(i), source_span=dict(chat_id=chat),
                  input_cutoff=dict(timestamp=100), reply_message_ids=['answer-' + str(i)])
             for i, chat in enumerate(['unseen-a', 'unseen-a', 'unseen-b', 'familiar'])]
    old = dict(chat_id='unseen-a', information_end=20, message_ids=['old-message'])
    result = summarize(cases, ['unseen-a', 'unseen-b'], dict(judge=[old], ranker=[old]))
    assert result['unseen_cases'] == 3 and result['unseen_cases_exposed'] == 2
    assert result['unseen_cases_unexposed'] == 1
    assert result['answer_id_overlap_cases'] == result['time_conflict_cases'] == 0
    assert result['source_conflicts'] is False
    # Answer/time conflicts also matter for familiar cases, independently of exposure.
    bad = dict(chat_id='familiar', information_end=100, message_ids=['answer-3'])
    result = summarize(cases, ['unseen-a', 'unseen-b'], dict(judge=[old], ranker=[bad]))
    assert result['answer_id_overlap_cases'] == 1 and result['time_conflict_cases'] == 4
    assert result['unseen_cases_exposed'] == 2
    assert result['source_conflicts'] is True


def test_material_sources_are_bound_and_use_full_source_chat_id(tmp_path):
    from src.infrastructure.config import sha256_file
    from src.iteration import material_compatibility as materials
    directory = tmp_path / 'generator'
    inventory = tmp_path / 'inventory'
    model = tmp_path / 'architecture' / 'model'
    row = dict(source_span=dict(chat_id='actual-chat', end_timestamp=20),
               chat_id='wrong-chat', context_message_ids=['context'], reply_message_ids=['reply'])
    paths = {
        model.parent / 'manifest.json': dict(source=str(tmp_path / 'training')),
        tmp_path / 'training/manifest.json': dict(inventory=str(inventory)),
        inventory / 'labeling/manifest.json': dict(data='old', targets=[dict(target_id='target')]),
        inventory / 'targets/target.json': dict(target_id='target', target=row,
            candidates=[dict(example=dict(row, id='example'))]),
    }
    for path, value in paths.items():
        write_json(path, value)
    evidence = {str(p): sha256_file(p) for p in paths}
    proof = dict(evidence_files=evidence, model_directory=str(model), data_ref='old',
                 samples=dict(contexts=1, unique_examples=1), information_end=20)
    proof_path = directory / 'ranker/provenance.json'
    write_json(proof_path, proof)
    write_json(directory / 'learning.json', dict(verified=True, evidence_files=evidence,
        information_end=20, asset_files={'ranker/provenance.json': sha256_file(proof_path)}))
    with check.offline():
        rows, data = materials.ranker_sources(directory, {})
        assert data == 'old'
        assert rows['ranker_targets'][0]['chat_id'] == rows['ranker_examples'][0]['chat_id'] == 'actual-chat'
        target = inventory / 'targets/target.json'
        target.write_text(target.read_text() + ' ')
        with pytest.raises(ConfigError, match='来源内容变化'):
            materials.ranker_sources(directory, {})


@pytest.mark.parametrize('answer_overlap', [0, 1])
def test_material_conflicts_are_reported_without_changing_pointers(priv, monkeypatch, capsys, answer_overlap):
    from src.iteration import material_compatibility
    monkeypatch.setattr(versions, 'switch_instance', lambda name: priv)
    monkeypatch.setattr(versions, 'generator_dir', lambda ref: priv / ref)
    monkeypatch.setattr(versions, 'judge_dir', lambda ref: dict(dir=priv / ref))
    monkeypatch.setattr(versions, 'data_version_dir', lambda ref: priv / ref)
    monkeypatch.setattr(material_compatibility, 'inspect', lambda *args:
        dict(source_conflicts=bool(answer_overlap), evaluation_authorized=False,
             summary=dict(unseen_cases_exposed=2, answer_id_overlap_cases=answer_overlap)))
    before = versions.POINTERS_PATH.read_bytes()
    assert check.main(['materials', '--instance', 'demo', '--data', 'new',
                       '--judge', 'judge', '--generator', 'gen']) == int(bool(answer_overlap))
    report = json.loads(capsys.readouterr().out)
    assert report['material_compatibility']['summary']['unseen_cases_exposed'] == 2
    assert report['status'] == ('failed' if answer_overlap else 'passed')
    assert report['model_requests_prohibited']
    assert report['checks'][-1]['status'] == 'passed'
    assert versions.POINTERS_PATH.read_bytes() == before


@pytest.mark.parametrize('conflict', ['none', 'answer', 'future', 'changed_source'])
def test_changed_data_allows_familiar_history_but_rejects_leaks(tmp_path, monkeypatch, conflict):
    from src.infrastructure.config import sha256_file
    from src.iteration import material_compatibility as materials
    case = dict(case_id='target', source_span=dict(chat_id='familiar'),
                input_cutoff=dict(timestamp=100), reply_message_ids=['answer'])
    path = tmp_path / 'development.jsonl'
    path.write_text(json.dumps(case) + '\n')
    source = tmp_path / 'source.json'
    write_json(source, dict(chat_id='familiar', information_end=100 if conflict == 'future' else 20,
                           message_ids=['answer' if conflict == 'answer' else 'earlier-message']))
    monkeypatch.setattr(versions, 'data_version_dir', lambda ref: tmp_path)
    monkeypatch.setattr(materials.datasets, 'case_path', lambda data, role: path)
    def load(directory, bindings):
        bindings[str(source)] = sha256_file(source)
        row = json.loads(source.read_text())
        if conflict == 'changed_source':
            source.write_text(source.read_text() + ' ')
        return dict(training=[row]), 'original-data'
    with check.offline():
        if conflict == 'none':
            assert materials.require_current('new-data', tmp_path, load)['source_conflicts'] is False
        else:
            with pytest.raises(ConfigError, match='来源发生变化' if conflict == 'changed_source' else '答案或未来'):
                materials.require_current('new-data', tmp_path, load)


def test_retrieval_subcommand_fails_on_inequivalence(monkeypatch, capsys, tmp_path):
    """I8：三方对比 equivalent=False 时，retrieval 子命令整体失败并记录差异。"""
    from src.iteration import retrieval_compare
    monkeypatch.setattr(versions, 'switch_instance', lambda name: tmp_path)
    monkeypatch.setattr(versions, 'POINTERS_PATH', tmp_path / 'pointers.json')
    write_json(tmp_path / 'pointers.json', {})

    def inequivalent(*args, **kwargs):
        return dict(schema=1, kind='retrieval_three_way_compare_v1', equivalent=False,
                    mismatches=[dict(case_id='case-0', route='recent3',
                                     subject='current_indexed', fields=['ids'])],
                    model_calls=0, experiment_results_written=False)

    monkeypatch.setattr(retrieval_compare, 'compare', inequivalent)
    assert check.main(['retrieval', '--instance', 'demo', '--exp', 'frozen']) == 1
    report = json.loads(capsys.readouterr().out)
    assert report['status'] == 'failed'
    failure = next(c for c in report['checks'] if c['name'] == 'retrieval_equivalence')
    assert failure['status'] == 'failed' and 'case-0' in failure['error']
    assert not any(c['name'] == 'frozen_retrieval_profile' for c in report['checks'])


@pytest.mark.parametrize('missing', [False, True])
def test_material_reconstruction_uses_formal_adapter_without_requests(priv, monkeypatch, capsys, missing):
    from contextlib import contextmanager
    from src.iteration import gbdt_evidence, material_compatibility, pack_transport, runtime
    monkeypatch.setattr(versions, 'switch_instance', lambda name: priv)
    monkeypatch.setattr(versions, 'generator_dir', lambda ref: priv / ref)
    monkeypatch.setattr(versions, 'judge_dir', lambda ref: dict(dir=priv / ref))
    monkeypatch.setattr(versions, 'data_version_dir', lambda ref: priv / ref)
    monkeypatch.setattr(material_compatibility, 'inspect', lambda *args: dict(source_conflicts=False))
    calls = []
    @contextmanager
    def adapter(module, resolver):
        assert module is gbdt_evidence and resolver is runtime
        calls.append('enter')
        yield
        calls.append('exit')
    def reconstruct(data, directories):
        assert calls == ['enter'] and data == 'data'
        assert directories == [priv / 'judge', priv / 'gen']
        calls.append('guard')
        if missing:
            raise ConfigError('frozen input missing')
        return {'verified': True}
    monkeypatch.setattr(pack_transport, 'archived_gbdt_paths', adapter)
    monkeypatch.setattr(learning_guard, 'require_materials', reconstruct)
    before = versions.POINTERS_PATH.read_bytes()
    assert check.main(['materials', '--instance', 'demo', '--data', 'data',
        '--judge', 'judge', '--generator', 'gen', '--reconstruct']) == int(missing)
    report = json.loads(capsys.readouterr().out)
    result = next(row for row in report['checks'] if row['name'] == 'material_reconstruction')
    assert result['status'] == ('failed' if missing else 'passed')
    assert calls == ['enter', 'guard'] + ([] if missing else ['exit'])
    assert report['model_requests_prohibited'] and versions.POINTERS_PATH.read_bytes() == before


def test_material_generation_inventory_uses_existing_offline_entry(priv, monkeypatch, capsys):
    from src.iteration import generation_reuse
    monkeypatch.setattr(versions, 'switch_instance', lambda name: priv)
    calls = []
    def inventory(*args):
        calls.append(args)
        return {'total': 1000, 'reusable': 999, 'additional_generation_requests': 1,
                'target_acceptance_created': False, 'formal_entry_checked': False}
    monkeypatch.setattr(generation_reuse, 'inventory', inventory)
    before = versions.POINTERS_PATH.read_bytes()
    assert check.main(['materials', '--instance', 'demo', '--data', 'data', '--generator', 'gen',
        '--generation-source', 'source-fixed', '--reference-pack', 'original-fixed']) == 0
    value = json.loads(capsys.readouterr().out)
    assert calls == [('data', 'gen', 'source-fixed', 'original-fixed')]
    assert value['generation_inventory']['additional_generation_requests'] == 1
    assert value['model_requests_prohibited'] and not value['evaluation_started']
    assert [row['name'] for row in value['checks']] == ['fixed_generation_inventory', 'unchanged_pointers']
    assert versions.POINTERS_PATH.read_bytes() == before


@pytest.mark.parametrize('arguments', [[], ['--generation-source', 'source'],
    ['--reference-pack', 'reference'],
    ['--generation-source', 'source', '--reference-pack', 'reference', '--judge', 'judge'],
    ['--generation-source', 'source', '--reference-pack', 'reference', '--reconstruct']])
def test_material_generation_inventory_rejects_ambiguous_modes(arguments):
    with pytest.raises(SystemExit):
        check.main(['materials', '--instance', 'demo', '--data', 'data', '--generator', 'gen', *arguments])


@pytest.mark.parametrize('arguments', [['--judge', 'judge'], ['--reconstruct'],
    ['--generation-source', 'source', '--reference-pack', 'reference']])
def test_question_answer_isolation_rejects_ambiguous_modes(arguments):
    with pytest.raises(SystemExit):
        check.main(['materials', '--instance', 'demo', '--data', 'data', '--generator', 'gen',
                    '--question-answer-isolation', *arguments])


@pytest.mark.parametrize('policy', ['question_answer_disjoint_v1', 'source_question_answer_disjoint_v1'])
def test_question_answer_isolation_uses_bound_sources(priv, monkeypatch, capsys, policy):
    from src.iteration import material_compatibility
    monkeypatch.setattr(versions, 'switch_instance', lambda name: priv)
    monkeypatch.setattr(versions, 'data_version_dir', lambda ref: priv / 'data' / ref)
    monkeypatch.setattr(versions, 'generator_dir', lambda ref: priv / 'generators' / ref)
    calls = []
    def isolation(*args, **kwargs):
        calls.append((args, kwargs))
        return {'policy': kwargs['policy'], 'passed': True}
    monkeypatch.setattr(material_compatibility, 'training_isolation', isolation)
    assert check.main(['materials', '--instance', 'demo', '--data', 'data', '--generator', 'gen',
                       '--question-answer-isolation', '--isolation-policy', policy]) == 0
    value = json.loads(capsys.readouterr().out)
    assert calls == [((versions.data_version_dir('data'), versions.generator_dir('gen')), {'policy': policy})]
    assert value['question_answer_isolation']['policy'] == policy
    assert value['question_answer_isolation']['passed']
    assert value['model_requests_prohibited'] and not value['evaluation_started']
