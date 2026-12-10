"""Durable study screening and original-benchmark continuation, without promotion.

The live entry owns offline reporting. Formal work runs inside the candidate's
authenticated study archive and delegates admission, records and recovery to the
existing experiment owners.
"""
from __future__ import annotations

from pathlib import Path

import yaml

from src.infrastructure.cache import digest
from src.infrastructure.config import ConfigError, sha256_file, valid_name, load_settings
from src.infrastructure.storage import read_json, write_json, write_once_json, file_lock
from . import versions, experiment
from .identity_ablation import analysis_output


def prepare(*, study, baseline_study, candidate, pack, settings_file, output,
            relaxed_time_limit=False):
    """Freeze conditions without training, model requests or acceptance claims."""
    from .study_transport import require_candidate_study
    if not relaxed_time_limit:
        raise ConfigError('必须明确绑定本次已放宽的评估时限')
    for name in (study, baseline_study, candidate, pack):
        valid_name(name)
    require_candidate_study(study, 'complete-study', dict(candidate=candidate))
    output = analysis_output(output)
    settings_file = Path(settings_file).resolve()
    pointers = versions.load_pointers()
    pack_path = versions.PRIVATE / 'judge_eval' / pack / 'pack.json'
    settings = yaml.safe_load(settings_file.read_text())
    if (settings['evaluation']['development']['total'] != 1000
            or settings['evaluation']['fixed_test']['total'] != 1000):
        raise ConfigError('续跑必须沿用原1000题开发与固定对照')
    plan = dict(schema=1, kind='study_original_benchmark_completion_v1',
        study=study, baseline_study=baseline_study, candidate=candidate, pack=pack,
        conditions={key: pointers[key] for key in ('data', 'production_gen', 'production_judge')},
        settings_file=str(settings_file), settings_sha256=sha256_file(settings_file),
        protocol=experiment._protocol_snapshot(settings), pack_sha256=sha256_file(pack_path),
        study_runtime=read_json(versions.PRIVATE / 'judge_training' / study / 'runtime.json'),
        candidate_scorer_sha256=sha256_file(versions.judge_dir(candidate)['dir'] / 'scorer.json'),
        workers=1, timeout_seconds=360, preflight_cases=4, preflight_seconds=3600,
        service_retry_seconds=300, relaxed_time_limit=True)
    token = digest(plan)[:16]
    plan['experiments'] = dict(development='judge-study-dev-' + token, fixed_test='judge-study-fixed-' + token)
    with file_lock(output / '.completion.lock', blocking=False):
        write_once_json(output / 'continuation-plan.json', plan)
    return output / 'continuation-plan.json'


def load_plan(path):
    path = Path(path).resolve()
    analysis_output(path.parent)
    plan = read_json(path)
    if plan.get('kind') != 'study_original_benchmark_completion_v1':
        raise ConfigError('不是已冻结的模型整体评估安排')
    return plan


def require_conditions(plan):
    """Entry-only binding checks; per-question protection stays with runners."""
    pointers = versions.load_pointers()
    if any(pointers.get(key) != value for key, value in plan['conditions'].items()):
        raise ConfigError('生产或数据条件已改变，停止本次冻结对照')
    paths = [(Path(plan['settings_file']), plan['settings_sha256']),
        (versions.PRIVATE / 'judge_eval' / plan['pack'] / 'pack.json', plan['pack_sha256']),
        (versions.judge_dir(plan['candidate'])['dir'] / 'scorer.json', plan['candidate_scorer_sha256'])]
    if any(sha256_file(path) != expected for path, expected in paths):
        raise ConfigError('已冻结的设置、开发包或候选发生改变')
    runtime = read_json(versions.PRIVATE / 'judge_training' / plan['study'] / 'runtime.json')
    if runtime != plan['study_runtime']:
        raise ConfigError('所选训练归档绑定已改变')
    return pointers


def complete(path):
    """Live offline screen, then dispatch formal work to the study archive."""
    from . import study_transport, training_report
    path = Path(path).resolve()
    plan = load_plan(path)
    with file_lock(path.parent / '.completion.lock', blocking=False):
        require_conditions(plan)
        study = versions.PRIVATE / 'judge_training' / plan['study']
        spec_path = study / 'spec.json'
        from .ownership_parts_evidence import KIND, complete_screen
        screen = (complete_screen if spec_path.exists() and read_json(spec_path).get('kind') == KIND
                  else training_report.load_or_run_model_report)
        report = screen(study, versions.PRIVATE / 'judge_training' / plan['baseline_study'],
                        path.parent / 'internal-holdout')
        screening = dict(outcome=report['outcome'],
            report_sha256=sha256_file(path.parent / 'internal-holdout' / 'report.json'))
        write_once_json(path.parent / 'screening.json', screening)
        if report['outcome'] != 'ready_for_formal_candidate':
            write_json(path.parent / 'completion.json', dict(status='screening_rejected',
                screening=screening, adoption_changed=False))
            return 0
        return study_transport.launch(plan['study'], 'complete-study', dict(
            plan=str(path), candidate=plan['candidate'], settings_file=plan['settings_file']))


def _experiment(plan, dataset, pack):
    ref = plan['experiments'][dataset]
    directory = versions.PRIVATE / 'experiments' / ref
    if not (directory / 'spec.json').exists():
        directory = experiment.create_judge_eval_experiment(dataset, pack, {},
            '已冻结抽取模型候选的原1000题整体收益对照', exp_id=ref,
            candidate_ref=plan['candidate'], against_production=dataset == 'development')
    spec = experiment.spec_of(directory)
    expected = dict(dataset=dataset, pack_ref=pack, candidate_ref=plan['candidate'],
        baseline_ref=plan['conditions']['production_judge'], data_ref=plan['conditions']['data'],
        protocol=plan['protocol'])
    if any(spec.get(key) != value for key, value in expected.items()):
        raise ConfigError('续跑实验与冻结安排不一致')
    return directory


def _preflight(plan, directory, output, scheduler):
    """Keep representative preflight records and full initialization timing."""
    profile_path = output / 'preflight.json'
    if profile_path.exists():
        if read_json(profile_path).get('successful_pairs', 0) < plan['preflight_cases']:
            raise ConfigError('测速记录缺少足够成功样本')
        return 0
    if experiment.state_of(directory).get('status') == 'finished':
        return 0
    code = scheduler.wait_for_service(directory.name,
        workers=plan['workers'], seconds=plan['timeout_seconds'],
        retry_seconds=plan['service_retry_seconds'],
        preflight_cases=plan['preflight_cases'], time_slice_seconds=plan['preflight_seconds'])
    if code:
        return code
    # Include earlier interrupted probes, but never mix full-run timing into preflight.
    profiles = {path: read_json(path) for path in sorted((directory / 'transport_profiles').glob('*.json'))}
    profiles = {path: value for path, value in profiles.items()
                if value.get('preflight_cases') == plan['preflight_cases']}
    slices = [item for value in profiles.values() for item in value.get('slices', [])]
    successful = sum(item.get('success', 0) for item in slices)
    if successful < plan['preflight_cases']:
        print('测速成功样本不足，保留已完成题目并停止全量评测', flush=True)
        return 75
    elapsed = sum(value['elapsed_seconds'] for value in profiles.values())
    initialization = sum(item.get('lazy_preparation_seconds', 0) for item in slices)
    write_json(profile_path, dict(elapsed_seconds=elapsed, initialization_seconds=initialization,
        successful_pairs=successful, profiles={str(p): sha256_file(p) for p in profiles},
        estimated_1000_seconds=initialization + max(0, elapsed-initialization) * 1000 / successful,
        relaxed_time_limit=True,
        limitation='实测含初始化；缓存命中与后续新请求耗时可能不同，估计不作为效果证据'))
    return 0


def run_formal(path, *, scheduler, transport):
    """Called only by authenticated study_transport, never by the live CLI."""
    from . import acceptance, branch_packs, gates
    path = Path(path).resolve()
    plan = load_plan(path)
    output = path.parent
    with file_lock(output / '.formal.lock', blocking=False):
        current = require_conditions(plan)
        if experiment._protocol_snapshot(load_settings()) != plan['protocol']:
            raise ConfigError('归档正式评估未使用冻结协议')
        screening = read_json(output / 'screening.json')
        report_path = output / 'internal-holdout' / 'report.json'
        if (screening['outcome'] != 'ready_for_formal_candidate'
                or screening['report_sha256'] != sha256_file(report_path)):
            raise ConfigError('正式对照需要已认证的内部筛选通过结果')
        dev = _experiment(plan, 'development', plan['pack'])
        write_json(output / 'progress.json', dict(stage='development', experiment=dev.name))
        code = _preflight(plan, dev, output, scheduler)
        if code:
            return code
        code = scheduler.wait_for_service(dev.name, workers=plan['workers'],
            seconds=plan['timeout_seconds'], retry_seconds=plan['service_retry_seconds'])
        if code:
            return code
        state = experiment.state_of(dev)
        # Rejected development results are still final overall evidence.
        if state.get('verdict') != 'merge_to_iteration_baseline':
            write_json(output / 'completion.json', dict(status='development_rejected',
                experiment=dev.name, verdict=state.get('verdict'), metrics=state.get('metrics'),
                adoption_changed=False))
            return 0
        entry = gates.fixed_entry(experiment.KIND_JUDGE_EVAL, current['data'],
            current['production_judge'], plan['candidate'], plan['protocol'],
            development_pack=plan['pack'], evidence_id=dev.name)
        if not entry['eligible']:
            write_json(output / 'completion.json', dict(status='fixed_entry_rejected',
                experiment=dev.name, gate=entry, adoption_changed=False))
            return 0
        if acceptance.original_batch_size(current['data']) != 1000:
            raise ConfigError('固定对照必须沿用原1000题')
        receipt = acceptance.claim(dict(id=plan['experiments']['fixed_test'], kind=experiment.KIND_JUDGE_EVAL,
            data_ref=current['data'], baseline_ref=current['production_judge'],
            candidate_ref=plan['candidate'], judge_ref=current['production_judge'],
            generator_ref=current['production_gen'], protocol=plan['protocol']))
        fixed_pack = branch_packs.prepare_batch(receipt, current)
        pack_dir = versions.PRIVATE / 'judge_eval' / fixed_pack
        write_json(output / 'progress.json', dict(stage='fixed_pack', pack=fixed_pack))
        if not (pack_dir / 'pack.json').exists():
            code = scheduler.wait_for_service(fixed_pack, kind='pack', workers=plan['workers'],
                seconds=plan['timeout_seconds'], retry_seconds=plan['service_retry_seconds'])
            if code:
                return code
        fixed = _experiment(plan, 'fixed_test', fixed_pack)
        write_json(output / 'progress.json', dict(stage='fixed_test', experiment=fixed.name))
        code = scheduler.wait_for_service(fixed.name, workers=plan['workers'],
            seconds=plan['timeout_seconds'], retry_seconds=plan['service_retry_seconds'])
        if code:
            return code
        state = experiment.state_of(fixed)
        write_json(output / 'completion.json', dict(status='finished', experiment=fixed.name,
            development=dev.name, gate=entry, verdict=state.get('verdict'), metrics=state.get('metrics'),
            adoption_eligible=state.get('verdict') == 'adopt', adoption_changed=False))
        return 0
