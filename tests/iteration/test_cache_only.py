import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from src import llm
from src.infrastructure import cache
from src.infrastructure.config import ConfigError
from src.iteration import cache_only, control, experiment, pack_transport, progress, record_contract, runner, runtime, versions


@pytest.fixture
def cached_comparison(tmp_path, monkeypatch):
    root = tmp_path / 'instance'
    directory = root / 'experiments' / 'comparison'
    directory.mkdir(parents=True)
    spec = dict(id=directory.name, kind=experiment.KIND_JUDGE_EVAL, dataset='development',
                data_ref='d-0001', pack_ref='pack-calibration-test', pack_sha256='frozen',
                baseline_ref='j-0001', candidate_ref='j-0002')
    rows = [dict(case_id=str(index), ai_replies=['frozen reply']) for index in range(6)]
    (directory / 'spec.json').write_text(json.dumps(spec))
    pack_directory = root / 'judge_eval' / spec['pack_ref']
    pack_directory.mkdir(parents=True)
    (pack_directory / 'pack.json').write_text(json.dumps(dict(rows=rows)))
    monkeypatch.setattr(versions, 'PRIVATE', root)
    monkeypatch.setattr(control, 'check', lambda: None)
    monkeypatch.setattr(runner, 'build_judge', lambda settings, info: SimpleNamespace(ref=info['dir'].name))
    finished, calls = [], []

    def scoped(case, branch='baseline', round=0, policy=None, dataset=None, experiment_id=None):
        trace = dict(case_id=case['case_id'], trace_ref='test', versions={
            'data_ref': spec['data_ref'], 'dataset': dataset or spec['dataset']})
        target = directory if experiment_id is None else directory.with_name(experiment_id)
        return cache.scope(target, trace, dict(branch=branch, round=round), 0, policy=policy)

    def identity(case, ref):
        return dict(model=ref, prompt=case['case_id'])

    def judge(current, scorer, case, replies, branch, round=0):
        calls.append((case['case_id'], branch, round))
        with scoped(case, branch, round):
            return cache.memo('llm_request', identity(case, scorer.ref),
                              lambda: pytest.fail('a model producer must never run'),
                              valid=lambda value: type(value) is bool)

    for kind in (progress.RunProgress, progress.ParallelCaseProgress):
        monkeypatch.setattr(kind, 'judge', judge)
        monkeypatch.setattr(kind, 'finish_case', lambda current, record: finished.append(record))

    def warm(case, branch, value=True, **options):
        ref = spec['baseline_ref'] if branch == 'baseline' else spec['candidate_ref']
        with scoped(case, branch, **options):
            cache.memo('llm_request', identity(case, ref), lambda: value)

    def evaluate(item, kind=progress.ParallelCaseProgress):
        case = item[1]
        current = object.__new__(kind)
        baseline = runner.build_judge({}, dict(dir=Path(spec['baseline_ref'])))
        candidate = runner.build_judge({}, dict(dir=Path(spec['candidate_ref'])))
        baseline_correct = current.judge(baseline, case, case['ai_replies'], 'baseline')
        candidate_correct = current.judge(candidate, case, case['ai_replies'], 'candidate')
        return dict(case_id=case['case_id'], status='ok', baseline_correct=baseline_correct,
                    candidate_correct=candidate_correct)

    def report():
        return json.loads(next((directory / 'cache_only_runs').glob('*.json')).read_text())

    return SimpleNamespace(directory=directory, spec=spec, rows=rows, scoped=scoped, identity=identity,
                           warm=warm, evaluate=evaluate, report=report, finished=finished, calls=calls)


@pytest.mark.parametrize('workers', [1, 4])
def test_missing_pairs_probe_candidate_preserve_completed_records_and_do_not_finish(cached_comparison, workers):
    study = cached_comparison
    saved = dict(case_id='0', status='ok', baseline_correct=True, candidate_correct=True)
    with record_contract.writer(study.directory) as append:
        append(saved)
    prefix = (study.directory / 'cases.jsonl').read_bytes()
    for case in study.rows[1:]:
        study.warm(case, 'candidate', False)
        if case['case_id'] in ('2', '4'):
            study.warm(case, 'baseline')
    with pytest.raises(control.StopRequested, match='cache_only_incomplete'):
        with cache_only.comparison(study.directory), record_contract.writer(study.directory) as append:
            for record in runner.completed_map(study.evaluate, enumerate(study.rows[1:]), workers):
                append(record)
        pytest.fail('an incomplete comparison must not reach finish')
    content = (study.directory / 'cases.jsonl').read_bytes()
    assert content.startswith(prefix)
    records = [json.loads(line) for line in content.splitlines()]
    assert {record['case_id'] for record in records} == {'0', '2', '4'}
    assert all(record['status'] == 'ok' for record in records)
    assert records[0] == saved
    report = study.report()
    assert report['real_requests'] == 0
    assert report['status'] == 'cache_only_incomplete'
    assert len(report['cases']) == 5
    assert all(observation['sides']['candidate']['status'] == 'completed_without_requests'
               for observation in report['cases'])
    assert {observation['case_id'] for observation in report['cases']
            if observation['status'] == 'pending'} == {'1', '3', '5'}
    assert len(study.finished) == 3
    assert all(record == dict(status='cache_missing') for record in study.finished)


@pytest.mark.parametrize('kind', [progress.RunProgress, progress.ParallelCaseProgress])
def test_all_cached_pairs_use_real_outcomes_and_complete(cached_comparison, kind):
    study = cached_comparison
    for case in study.rows:
        study.warm(case, 'baseline', False)
        study.warm(case, 'candidate', True)
    with cache_only.comparison(study.directory):
        records = list(runner.completed_map(lambda item: study.evaluate(item, kind), enumerate(study.rows), 4))
    assert len(records) == 6
    assert all(not record['baseline_correct'] and record['candidate_correct'] for record in records)
    assert study.report()['status'] == 'completed'
    assert study.report()['real_requests'] == 0


@pytest.mark.parametrize('workers', [1, 4])
@pytest.mark.parametrize('blocked_branch', ['baseline', 'candidate'])
@pytest.mark.parametrize('baseline_cached', [False, True])
def test_configuration_errors_are_reported_without_losing_other_cases(
        cached_comparison, monkeypatch, workers, blocked_branch, baseline_cached):
    study = cached_comparison
    original = progress.ParallelCaseProgress.judge

    def judge(current, scorer, case, replies, branch, round=0):
        if branch == blocked_branch and case['case_id'] in ('0', '3'):
            raise ConfigError('source account does not match configured self')
        return original(current, scorer, case, replies, branch, round)

    monkeypatch.setattr(progress.ParallelCaseProgress, 'judge', judge)
    for case in study.rows:
        study.warm(case, 'candidate')
        if baseline_cached or case['case_id'] == '5':
            study.warm(case, 'baseline')
    with pytest.raises(control.StopRequested, match='cache_only_configuration_error'):
        with cache_only.comparison(study.directory), record_contract.writer(study.directory) as append:
            for record in runner.completed_map(study.evaluate, enumerate(study.rows), workers):
                append(record)
    report = study.report()
    assert report['real_requests'] == 0
    assert report['status'] == 'cache_only_blocked'
    assert len(report['cases']) == len(study.rows)
    blocked = [case for case in report['cases'] if case['status'] == 'blocked']
    assert {case['case_id'] for case in blocked} == {'0', '3'}
    assert all(case['sides'][blocked_branch]['error'] == dict(
        type='ConfigError', message='source account does not match configured self') for case in blocked)
    assert all('candidate' in case['sides'] for case in report['cases'])
    records = [json.loads(line) for line in (study.directory / 'cases.jsonl').read_text().splitlines()]
    assert {record['case_id'] for record in records} == ({'1', '2', '4', '5'} if baseline_cached else {'5'})
    assert all(record['status'] == 'ok' for record in records)


def test_configuration_error_outside_judging_is_not_treated_as_missing_cache(cached_comparison):
    def evaluate(item):
        raise ConfigError('unrelated configuration failure')

    with pytest.raises(ConfigError, match='unrelated configuration failure'):
        with cache_only.comparison(cached_comparison.directory):
            list(runner.completed_map(evaluate, enumerate(cached_comparison.rows), 1))
    assert cached_comparison.report()['status'] == 'interrupted'


@pytest.mark.parametrize('condition', ['missing', 'invalid', 'unscoped', 'disabled', 'identity',
                                       'fixed_partition', 'round', 'sample_epoch', 'epoch'])
def test_unavailable_exact_request_never_executes_producer(cached_comparison, monkeypatch, condition):
    study = cached_comparison
    case = study.rows[0]
    study.warm(case, 'baseline', 'invalid' if condition == 'invalid' else True)
    options = {}
    if condition == 'disabled':
        options['policy'] = dict(enabled=False)
    elif condition == 'fixed_partition':
        options.update(dataset='fixed_test', experiment_id='other')
    elif condition == 'round':
        options['round'] = 1
    elif condition == 'sample_epoch':
        options['policy'] = dict(sample_epoch='changed')
    elif condition == 'epoch':
        monkeypatch.setenv('DH_CACHE_EPOCH', 'changed')
    identity = study.identity(case, study.spec['baseline_ref'])
    if condition in ('identity', 'missing'):
        identity['prompt'] = 'changed'
    with cache_only.comparison(study.directory):
        with study.scoped(case, **options):
            if condition == 'unscoped':
                token = cache._scope.set(None)
            try:
                with pytest.raises(BaseException, match='cached request unavailable') as missing:
                    cache.memo('llm_request', identity, lambda: pytest.fail('producer escaped the guard'),
                               valid=lambda value: type(value) is bool)
                assert not isinstance(missing.value, Exception)
            finally:
                if condition == 'unscoped':
                    cache._scope.reset(token)


def test_both_model_request_entrypoints_are_blocked_and_restored(cached_comparison):
    original = (cache.memo, control.request, llm.request, runner.build_judge, runner.completed_map,
                progress.RunProgress.judge, progress.ParallelCaseProgress.judge)
    with pytest.raises(RuntimeError, match='unrelated'):
        with cache_only.comparison(cached_comparison.directory):
            for request in (control.request, llm.request):
                with pytest.raises(BaseException, match='cached request unavailable'):
                    with request():
                        pytest.fail('request was permitted')
            raise RuntimeError('unrelated error')
    assert original == (cache.memo, control.request, llm.request, runner.build_judge, runner.completed_map,
                        progress.RunProgress.judge, progress.ParallelCaseProgress.judge)
    assert cached_comparison.report()['status'] == 'interrupted'


@pytest.mark.parametrize('special', ['comparison', 'saved_draw_replay', 'lr_retrain'])
def test_special_comparisons_are_rejected_without_hooks(cached_comparison, monkeypatch, special):
    spec = dict(cached_comparison.spec, **{special: True})
    monkeypatch.setattr(experiment, 'spec_of', lambda directory: spec)
    original = cache.memo
    with pytest.raises(control.StopRequested, match='ordinary_judge_comparison'):
        with cache_only.comparison(cached_comparison.directory):
            pytest.fail('unsupported comparison permitted')
    assert cache.memo is original


@pytest.mark.parametrize('options', [dict(kind='pack'), dict(kind='experiment', time_slice_seconds=60),
                                    dict(kind='experiment', preflight_cases=4)])
def test_cache_only_launch_rejects_other_operations_before_validation(monkeypatch, options):
    monkeypatch.setattr(runtime, 'verify', lambda path: pytest.fail('invalid launch reached verification'))
    with pytest.raises(ValueError, match='exclusive experiment resume'):
        pack_transport.launch(Path('unused'), instance='test', job='test', workers=4,
                              seconds=0, cache_only=True, **options)


def test_cache_only_launch_passes_guard_to_authenticated_worker(tmp_path, monkeypatch):
    snapshot = tmp_path / 'snapshot'
    transport = snapshot / 'src/iteration/pack_transport.py'
    transport.parent.mkdir(parents=True)
    transport.write_text('archived = True\n')
    monkeypatch.setattr(runtime, 'verify', lambda path: snapshot)
    monkeypatch.setattr(pack_transport, 'snapshot_generation', lambda *args: 'fewshot')
    calls = []
    monkeypatch.setattr(pack_transport.subprocess, 'call', lambda command, **options: calls.append(command) or 75)
    assert pack_transport.launch(tmp_path, instance='test', job='test', workers=4,
                                 seconds=0, kind='experiment', cache_only=True) == 75
    assert '--cache-only' in calls[0]
    assert '--timeout-seconds' not in calls[0]


def test_authenticated_archived_dispatch_keeps_cache_only_guard(cached_comparison, monkeypatch):
    study = cached_comparison
    for case in study.rows:
        study.warm(case, 'candidate')
    original_completed = runner.completed_map

    def run(args, snapshot, directory):
        assert not args.cache_only
        list(runner.completed_map(study.evaluate, enumerate(study.rows), args.workers))
        pytest.fail('missing pairs must stop archived completion')

    driver = SimpleNamespace(_run_modern=run)
    monkeypatch.setattr(pack_transport, 'load_external_module',
                        lambda name, path: cache_only if name == '_digital_human_cache_only' else driver)
    for name in ('install_judge_transport', 'install_modern_judge_input_transport'):
        monkeypatch.setattr(pack_transport, name, lambda *args: None)
    monkeypatch.setattr(pack_transport, 'blind_order_transport', lambda *args: nullcontext())
    monkeypatch.setattr(pack_transport, 'needs_history_memory', lambda *args: False)
    args = SimpleNamespace(kind='experiment', cache_only=True, time_slice_seconds=None,
                           preflight_cases=None, timeout_seconds=0, workers=4)
    with pytest.raises(SystemExit) as exit_result:
        pack_transport.dispatch_worker(args, Path('snapshot'), study.directory, 'fewshot')
    assert exit_result.value.code == 75
    assert args.cache_only
    assert runner.completed_map is original_completed
    assert len(study.report()['cases']) == 6


def test_resume_cli_uses_existing_experiment_and_accepts_incomplete(tmp_path, monkeypatch):
    from scripts import evaluate_judge
    monkeypatch.setattr(versions, 'PRIVATE', tmp_path / 'instance')
    calls = []
    monkeypatch.setattr(pack_transport, 'launch', lambda directory, **options: calls.append((directory, options)) or 75)
    monkeypatch.setattr(experiment, 'state_of', lambda directory: dict(status='paused'))
    evaluate_judge.cmd_resume(SimpleNamespace(experiment='existing', workers=4, cache_only=True))
    assert calls == [(tmp_path / 'instance/experiments/existing', dict(instance='instance', job='existing',
                                                                   workers=4, seconds=0, kind='experiment', cache_only=True))]


@pytest.mark.parametrize('exit_code', [0, 75, 7])
def test_compare_cli_cache_only_uses_guarded_transport(tmp_path, monkeypatch, exit_code):
    from scripts import evaluate_judge
    root = tmp_path / 'instance'
    directory = root / 'experiments/comparison'
    monkeypatch.setattr(versions, 'PRIVATE', root)
    creations, launches, published = [], [], []
    monkeypatch.setattr(experiment, 'create_judge_eval_experiment',
        lambda *args, **options: creations.append((args, options)) or directory)
    monkeypatch.setattr(experiment, 'state_of', lambda path: dict(status='paused'))
    monkeypatch.setattr(pack_transport, 'launch',
        lambda path, **options: launches.append((path, options)) or exit_code)
    monkeypatch.setattr(runner, 'run_judge_experiment', lambda *args, **options: pytest.fail('unguarded runner'))
    monkeypatch.setattr(evaluate_judge.report, 'publish_safely', lambda path: published.append(path))
    monkeypatch.setattr(evaluate_judge.sys, 'argv', ['evaluate_judge.py', 'compare', '--pack', 'pack',
        '--candidate', 'j-0002', '--against-production', '--workers', '4', '--cache-only'])
    if exit_code not in (0, 75):
        with pytest.raises(SystemExit) as failure:
            evaluate_judge.main()
        assert failure.value.code == exit_code
        assert not published
    else:
        evaluate_judge.main()
        assert published == [directory]
    assert creations[0][1]['candidate_ref'] == 'j-0002'
    assert creations[0][1]['against_production']
    assert launches == [(directory, dict(instance='instance', job='comparison', workers=4,
                                        seconds=0, kind='experiment', cache_only=True))]


@pytest.mark.parametrize('options', [['--timeout-seconds', '180'], ['--time-slice-seconds', '600'],
    ['--preflight-cases', '4'], ['--saved-draw-manifest', 'saved.json']])
def test_compare_cli_cache_only_rejects_request_options_before_creation(monkeypatch, options):
    from scripts import evaluate_judge
    monkeypatch.setattr(experiment, 'create_judge_eval_experiment',
        lambda *args, **kwargs: pytest.fail('invalid cache-only request reached creation'))
    monkeypatch.setattr(evaluate_judge.sys, 'argv',
        ['evaluate_judge.py', 'compare', '--pack', 'pack', '--cache-only', *options])
    with pytest.raises(SystemExit, match='仅缓存比较'):
        evaluate_judge.main()
