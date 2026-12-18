#!/usr/bin/env python3
"""Judge 评估包管理（SOP §7）。

用法：
  python scripts/evaluate_judge.py build --workers 2
      # 冻结评估包：当前生产基线生成 AI 回复（需 LLM）
  python scripts/evaluate_judge.py compare --pack <pack_id> --change "换 judge 模型" \
      --override llm.model=<新模型>
      # 候选 = 新 Judge 版本，同 pack 与现用比较识别率；通过则 promote.py judge --exp <id>
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
import uuid

os.environ.setdefault('OMP_NUM_THREADS', '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.infrastructure.config import parse_overrides# noqa: E402
from src.dashboard import report  # noqa: E402
from src.iteration import branch_packs, experiment, pack_transport, runner, versions  # noqa: E402
from src.iteration.materials import seals, validation  # noqa: E402
from src.iteration.transport_profile import TransportProfile  # noqa: E402
from src.data.history import sources  # noqa: E402


def cmd_build(args: argparse.Namespace) -> None:
    options = {'cache_only': True} if getattr(args, 'cache_only', False) else {}
    with validation.verified_materials():
        ref = branch_packs.prepare_initial(args.kind, args.sample, args.reuse_generations,
                                          reuse_original_fixed=getattr(args, 'reuse_original_fixed', False),
                                          candidate_ref=getattr(args, 'candidate', None),
                                          reuse_pack=getattr(args, 'reuse_pack', None), **options)
        print(f"回复包已创建: {ref}；可用 iterate_branches.py worker --kind pack --job {ref} 恢复", flush=True)
        branch_packs.build(ref, getattr(args, 'workers', 1))
    print(f"评估包已冻结: {versions.PRIVATE / 'judge_eval' / ref / 'pack.json'}")


def cmd_compare(args: argparse.Namespace) -> None:
    """Judge 校准：候选 = 新 Judge 版本（--override 改模型/提示词），同一冻结 pack
    上与现用版本比较识别率（SOP §4.3）。通过后 promote.py judge --exp 转正。"""
    time_slice_seconds = getattr(args, 'time_slice_seconds', None)
    preflight_cases = getattr(args, 'preflight_cases', None)
    timeout_seconds = getattr(args, 'timeout_seconds', None)
    cache_only = getattr(args, 'cache_only', False)
    if cache_only and any(value is not None for value in
                          (timeout_seconds, time_slice_seconds, preflight_cases,
                           getattr(args, 'saved_draw_manifest', None))):
        raise SystemExit('仅缓存比较不能叠加请求等待、时间片、测速或观察重放')
    if time_slice_seconds is not None or preflight_cases is not None:
        if timeout_seconds is None or time_slice_seconds is None:
            raise SystemExit('时间片及测速需要显式 --timeout-seconds 和 --time-slice-seconds')
        if preflight_cases is not None and preflight_cases < 4:
            raise SystemExit('测速题数至少为四题')
    overrides = parse_overrides(args.override)
    shared_overrides = parse_overrides(getattr(args, 'shared_override', []))
    dataset = "fixed_test" if "validation" in args.pack else "development"
    if dataset == "fixed_test" and (overrides or shared_overrides):
        raise SystemExit("固定轮禁止 override：候选 = 开发 Judge 基线锁定快照")
    profile_path = versions.PRIVATE / 'comparison_profiles' / (uuid.uuid4().hex + '.json')
    profile = TransportProfile(profile_path, dict(kind='judge_compare_creation', pack=args.pack,
        baseline=getattr(args, 'baseline', None), candidate=getattr(args, 'candidate', None)))
    print(f'创建阶段计时: {profile_path}', flush=True)
    with profile, validation.verified_materials(profile=profile), \
            pack_transport.evidence_watch_transport(validation, sources, seals, profile=profile), \
            profile.span('judge_compare_creation'):
        exp_dir = experiment.create_judge_eval_experiment(dataset, args.pack, overrides,
                                                           change=args.change or str(overrides),
                                                           against_production=args.against_production,
                                                           candidate_ref=getattr(args, 'candidate', None),
                                                           saved_draw_manifest=getattr(args, 'saved_draw_manifest', None),
                                                           supplement_missing=getattr(args, 'supplement_missing_rounds', None),
                                                           shared_judge_overrides=shared_overrides,
                                                           baseline_ref=getattr(args, 'baseline', None))
    print(f"校准实验已创建: {exp_dir}")
    if experiment.state_of(exp_dir).get('status') != 'finished':
        if cache_only:
            exit_code = pack_transport.launch(exp_dir, instance=versions.PRIVATE.name,
                job=exp_dir.name, workers=args.workers, seconds=0,
                kind='experiment', cache_only=True)
            if exit_code not in (0, 75):
                raise SystemExit(exit_code)
        elif timeout_seconds is not None:
            exit_code = pack_transport.launch(exp_dir, instance=versions.PRIVATE.name,
                job=exp_dir.name, workers=args.workers, seconds=timeout_seconds,
                kind='experiment', time_slice_seconds=time_slice_seconds,
                preflight_cases=preflight_cases)
            if exit_code:
                raise SystemExit(exit_code)
        else:
            runner.run_judge_experiment(exp_dir, workers=args.workers)
    report.publish_safely(exp_dir)
    state = experiment.state_of(exp_dir)
    if state.get('status') != 'finished':
        print(f"实验尚未完成；已有结果保留供续跑，未形成整轮结论: {exp_dir.name}")
        return
    print(f"结论: {state.get('verdict')} — {state.get('reason')}")
    if state.get("verdict") == "adopt":
        print(f"下一步: python scripts/promote.py judge --exp {exp_dir.name}")


def cmd_fuse(args: argparse.Namespace) -> None:
    from src.iteration.fusion import create
    print(create(args.gbdt, args.lr, args.data, args.change))


def cmd_utterance_correction(args: argparse.Namespace) -> None:
    from src.iteration.utterance_correction import create
    print(create(args.baseline, args.trained, args.data, args.change))


def cmd_citation_candidate(args: argparse.Namespace) -> None:
    from src.iteration.citation_candidate import create
    print(create(args.study, args.data))


def cmd_depth_candidate(args: argparse.Namespace) -> None:
    from src.iteration.citation_candidate import create
    print(create(args.study, args.data, recipe_study=args.name,
                 candidate_max_depth=args.candidate_max_depth))


def cmd_resume(args: argparse.Namespace) -> None:
    from src.infrastructure.config import valid_name
    directory = versions.PRIVATE / 'experiments' / valid_name(args.experiment)
    exit_code = pack_transport.launch(directory, instance=versions.PRIVATE.name,
        job=directory.name, workers=args.workers, seconds=0, kind='experiment', cache_only=True)
    if exit_code not in (0, 75):
        raise SystemExit(exit_code)
    state = experiment.state_of(directory)
    if state.get('status') == 'finished':
        print(f"结论: {state.get('verdict')} — {state.get('reason')}")
    else:
        print('仅缓存续跑已结束；缺失请求保持待完成，不形成整轮结论，不修改版本指针。')


def cmd_embedding(args: argparse.Namespace) -> None:
    from src.iteration.embedding_adoption import create
    print(create(args.study, args.change))


def cmd_features(args: argparse.Namespace) -> None:
    from src.judge.diagnostics.feature_inspection import inspect
    inspect(Path(args.experiment), args.case, args.share, args.judge, Path(args.output),
            branch=args.branch, round_index=args.round, conditions=args.condition,
            memory_index=args.memory_index, memory_model=args.memory_model,
            reasoning_effort=args.reasoning_effort, extraction_mode=args.extraction_mode)
    print(f'特征诊断完成（不计入正式识别率）: {Path(args.output) / "report.json"}')


def cmd_ownership_report(args: argparse.Namespace) -> None:
    import json
    from src.judge.diagnostics.ownership_report import build_report
    directory = versions.PRIVATE / 'experiments' / args.experiment
    family = args.feature_family
    report = build_report(directory, family + '_features')
    path = directory / (family + '_report.json')
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items()
                      if k != 'flagged_or_overridden_cases'}, ensure_ascii=False, indent=2))
    print(f'纠正统计（仅读已保存实录）: {path}')


def cmd_contribution(args: argparse.Namespace) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from src.judge.diagnostics.feature_inspection import inspect_contribution
    def one(case_id):
        output = Path(args.output) / case_id
        inspect_contribution(Path(args.experiment), case_id, args.judge, output,
                             branch=args.branch, round_index=args.round)
        print(f'特征诊断完成（不计入正式识别率）: {output / "report.json"}', flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(one, dict.fromkeys(args.case)))


def cmd_direct_api(args: argparse.Namespace) -> None:
    from src.judge.diagnostics.direct_api import probe
    result = probe(args.experiment, args.judge, args.output, branch=args.branch,
        sample=args.sample, model=args.model, workers=args.workers, attempts=args.attempts,
        timeout_seconds=args.timeout_seconds, max_tokens=args.max_tokens,
        thinking=None if args.thinking == 'default' else args.thinking, effort=args.effort)
    import json
    print(json.dumps({key: result[key] for key in ('status', 'completed', 'paired',
        'real_requests', 'format_failures', 'projected_1000_wall_hours', 'recommendation')},
        ensure_ascii=False, indent=2))
    print(f'诊断报告（不计入正式采用）: {args.output / "report.json"}')


def cmd_identity_features(args: argparse.Namespace) -> None:
    import json
    from src.judge.diagnostics.identity_inspection import inspect_cases
    report = inspect_cases(args.experiment, args.case, args.judge, args.output,
                           channel=args.channel, branch=args.branch, round_index=args.round,
                           workers=args.workers, attempts=args.attempts, materials=args.materials,
                           feature_examples=args.feature_examples, reasoning_effort=args.reasoning_effort,
                           model=args.model)
    print(json.dumps(report['summary'], ensure_ascii=False, indent=2))
    if 'material_summary' in report:
        print(json.dumps(report['material_summary'], ensure_ascii=False, indent=2))
    print(f'身份特征诊断（不判定、不训练、不计入正式识别率）: {Path(args.output) / "report.md"}')
    if report['status'] != 'complete':
        raise SystemExit('抽取仍有未完成项；已保存成功结果和重试损耗')


def cmd_identity_report(args: argparse.Namespace) -> None:
    import json
    from src.judge.diagnostics.identity_report import build_report, write_report
    from src.infrastructure.storage import read_json
    if Path(args.experiment).name != args.experiment or args.experiment in ('', '.', '..'):
        raise SystemExit('需指定当前实例中的实验 ID，而非路径')
    directory = versions.PRIVATE / 'experiments' / args.experiment
    output = Path(args.output).resolve()
    if any(output.is_relative_to((versions.PRIVATE / name).resolve())
           for name in ('experiments', 'judges')):
        raise SystemExit('离线报告不得写入源实验或冻结 Judge')
    spec = read_json(directory / 'spec.json')
    reference = spec.get('candidate_ref')
    if args.attribution and (not isinstance(reference, str) or Path(reference).name != reference
                             or reference in ('', '.', '..')):
        raise SystemExit('实验中的候选 Judge ID 非法')
    judge = versions.PRIVATE / 'judges' / spec['candidate_ref'] if args.attribution else None
    report = build_report(directory, judge_directory=judge)
    write_report(report, output)
    print(json.dumps({name: report[name] for name in ('paired', 'coverage', 'evidence_gaps')},
                     ensure_ascii=False, indent=2))
    print(f'已有实录离线分析（零模型请求，不改变实验与采用）: {output / "report.md"}')


def cmd_identity_ablation(args: argparse.Namespace) -> None:
    import json
    from src.infrastructure.config import valid_name
    from src.iteration.identity_ablation import run
    directory = versions.PRIVATE / 'experiments' / valid_name(args.experiment)
    result = run(directory, args.output, control=getattr(args, 'control', 'predecessor'))
    print(json.dumps(result['paired'], ensure_ascii=False, indent=2))
    print(f'离线角色特征消融（零模型请求，不创建或采用版本）: {Path(args.output) / "report.md"}')


def cmd_citation_ablation(args: argparse.Namespace) -> None:
    import json
    from src.infrastructure.config import valid_name
    from src.iteration.citation_ablation import run
    supplement = getattr(args, 'supplement', None)
    result = run(versions.PRIVATE / 'experiments' / valid_name(args.experiment), args.output,
        supplement=versions.PRIVATE / 'judge_training' / valid_name(supplement) if supplement else None)
    print(json.dumps(result['paired'], ensure_ascii=False, indent=2))
    print(f'离线引用特征诊断（零模型请求，不创建或采用版本）: {Path(args.output) / "report.md"}')


def cmd_training_report(args: argparse.Namespace) -> None:
    import json
    from src.infrastructure.config import valid_name
    from src.iteration.training_report import run
    kwargs = {name: True for name in ('contribution_holdout', 'ownership_holdout', 'ownership_text_holdout',
                                    'implicit_attribution_holdout', 'unsupported_holdout', 'continuation_holdout',
                                    'clarification_holdout', 'repetition_holdout', 'self_continuation_holdout')
              if getattr(args, name, False)}
    if getattr(args, 'self_continuation_targets', None) is not None:
        kwargs['self_continuation_targets'] = args.self_continuation_targets
    if getattr(args, 'candidate_max_depth', None) is not None:
        kwargs['candidate_max_depth'] = args.candidate_max_depth
    if getattr(args, 'baseline_study', None):
        kwargs['baseline_study'] = versions.PRIVATE / 'judge_training' / valid_name(args.baseline_study)
    if getattr(args, 'ownership_only', False):
        kwargs['ownership_only'] = True
    result = run(versions.PRIVATE / 'judge_training' / valid_name(args.study), args.output, **kwargs)
    print(json.dumps({key: value['all'] for key, value in result['training'].items()},
                     ensure_ascii=False, indent=2))
    if kwargs:
        print(json.dumps(result['validation']['strata']['all'], ensure_ascii=False, indent=2))
    label = '训练及内部留出指标' if kwargs else '离线训练指标（独立验证未评估）'
    print(f'{label}: {Path(args.output) / "report.md"}')


def cmd_complete_study(args: argparse.Namespace) -> None:
    from src.iteration import study_evaluation
    if args.plan:
        if args.prepare_only or any((args.study, args.baseline_study, args.candidate,
                                     args.pack, args.settings_file, args.output, args.relaxed_time_limit)):
            raise SystemExit('--plan 续跑不接受条件覆盖')
        path = args.plan
    else:
        if not all((args.study, args.baseline_study, args.candidate, args.pack, args.settings_file, args.output)):
            raise SystemExit('新建安排须提供训练两侧、候选、开发包、配置及输出目录')
        path = study_evaluation.prepare(study=args.study, baseline_study=args.baseline_study,
            candidate=args.candidate, pack=args.pack, settings_file=args.settings_file,
            output=args.output, relaxed_time_limit=args.relaxed_time_limit)
    print(f'模型整体评估安排: {path}', flush=True)
    if not args.prepare_only:
        raise SystemExit(study_evaluation.complete(path))


def cmd_saved_comparison(args: argparse.Namespace) -> None:
    import json
    from src.infrastructure.config import valid_name
    from src.judge.diagnostics.saved_comparison import build_probe_report, build_report, write_report
    baseline = versions.PRIVATE / 'experiments' / valid_name(args.baseline_experiment)
    output = Path(args.output).resolve()
    if any(output.is_relative_to((versions.PRIVATE / name).resolve())
           for name in ('experiments', 'judges')):
        raise SystemExit('离线报告不得写入源实验或冻结 Judge')
    if getattr(args, 'probe', None):
        from src.iteration.identity_ablation import analysis_output
        output = analysis_output(output)
        if (output / 'report.json').exists():
            raise SystemExit('已有直接比较，请复用，不覆盖')
        result = build_probe_report(baseline, args.probe)
    else:
        candidate = versions.PRIVATE / 'experiments' / valid_name(args.experiment)
        result = build_report(baseline, candidate)
    write_report(result, output)
    print(json.dumps({name: result[name] for name in ('sources', 'population', 'paired', 'evidence_gaps')},
                     ensure_ascii=False, indent=2))
    print(f'已有实录直接比较（零模型请求，非固定验收、不采用）: {output / "report.md"}')


def cmd_feature_drift(args: argparse.Namespace) -> None:
    import json
    from src.infrastructure.config import valid_name
    from src.iteration.feature_drift import run
    directory = versions.PRIVATE / 'experiments' / valid_name(args.experiment)
    result = run(directory, args.ablation, args.output)
    print(json.dumps(result['populations'], ensure_ascii=False, indent=2))
    print(f'离线基础特征交叉打分（不训练、零模型请求）: {Path(args.output) / "report.md"}')


def cmd_wiki_pairs(args: argparse.Namespace) -> None:
    import json
    from src.iteration.wiki_pairs import run
    result = run(args.name, args.data, args.share, args.baseline,
                 limit=args.limit, workers=args.workers, preflight=args.preflight,
                 selection_from=args.selection_from, claims_from=args.claims_from,
                 diagnose_only=args.diagnose_only)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Judge 评估包")
    parser.add_argument("--instance", default=None, help="数字人实例名（默认 env DH_INSTANCE 或 default）")
    sub = parser.add_subparsers(dest="cmd", required=True)
    completion = sub.add_parser('complete-study', help='恢复内部筛选、原1000题对照与既定采用判断；不改生产指针')
    completion.add_argument('--plan', type=Path, help='续跑已冻结安排，禁止覆盖条件')
    completion.add_argument('--study')
    completion.add_argument('--baseline-study')
    completion.add_argument('--candidate')
    completion.add_argument('--pack')
    completion.add_argument('--settings-file', type=Path)
    completion.add_argument('--output', type=Path)
    completion.add_argument('--prepare-only', action='store_true', help='仅保存安排，零模型请求')
    completion.add_argument('--relaxed-time-limit', action='store_true', help='绑定用户已放宽本次评估时限')
    completion.set_defaults(func=cmd_complete_study)
    wp = sub.add_parser('wiki-pairs', help='构建可核对的 Wiki 冲突材料；不训练或采用')
    wp.add_argument('--name', required=True)
    wp.add_argument('--data', required=True)
    wp.add_argument('--share', required=True)
    wp.add_argument('--baseline', required=True)
    wp.add_argument('--limit', type=int, default=120)
    wp.add_argument('--workers', type=int, default=4)
    wp.add_argument('--preflight', type=int, default=0, help='仅处理开头若干题；原任务可续跑')
    wp.add_argument('--selection-from', help='复用同条件选样；断言按原请求/响应复用，重查事实，不复用提案')
    wp.add_argument('--claims-from', action='append', default=[],
                    help='仅复用同条件断言，不沿用旧选样；可重复，按来源顺序取首次完全匹配')
    wp.add_argument('--diagnose-only', action='store_true',
                    help='仅离线诊断已复用断言的检索阶段；缺失断言跳过，零模型请求，不生成提案')
    wp.set_defaults(func=cmd_wiki_pairs)
    b = sub.add_parser("build", help="构建冻结评估包（需 LLM）")
    b.add_argument("--kind", choices=["calibration", "validation"], default="calibration",
                   help="calibration=完整开发包；固定包由分支绑定验收批次后构建")
    b.add_argument("--sample", type=int, default=None,
                   help="可选的规模断言；省略时使用完整冻结清单，不重新抽样")
    b.add_argument("--workers", type=int, default=1)
    b.add_argument('--cache-only', action='store_true',
                   help='仅从指定的同条件实录或回复包建包，缺项记缺失，禁止请求生成')
    b.add_argument('--reuse-generations', help='复用同数据同用途同生成器的已有生成实录，只生成缺项')
    b.add_argument('--reuse-pack', help='认证并复用完整开发回复包，允许仅固定集更新的数据子版本')
    b.add_argument('--reuse-original-fixed', action='store_true', help='准入后绑定已注册的原固定全集')
    b.add_argument('--candidate', help='固定验收的已冻结 Judge 候选；仍须通过直接开发准入，不改指针')
    b.add_argument('--frozen-study', help='使用候选训练的认证归档与冻结设置')
    b.set_defaults(func=cmd_build)
    from src.iteration import offline_judge
    offline_judge.register(sub, compatibility=True)
    c = sub.add_parser("compare", help="现用 vs 候选（新 Judge 版本）同包校准")
    c.add_argument("--pack", required=True)
    c.add_argument('--candidate', help='已冻结 Judge 版本；固定轮须与回复包绑定一致，不能叠加 override')
    c.add_argument('--frozen-study', help='使用候选训练的认证归档与冻结设置')
    c.add_argument('--baseline', help='已冻结开发对照，不改指针；结果禁止晋级或固定准入')
    c.add_argument('--saved-draw-manifest', help='复用已核验的开发观察；仍核验独立轮次，禁止实时请求回退')
    c.add_argument('--supplement-missing-rounds', action='store_true',
                   help='显式允许为两个纯特征判别器共享补齐缺失的 r1/r2；已有观察不重抽')
    c.add_argument('--workers', type=int, default=1)
    c.add_argument('--timeout-seconds', type=pack_transport.timeout_value,
                   help='使用认证归档通路，只提高请求等待上限，保留冻结条件')
    c.add_argument('--time-slice-seconds', type=pack_transport.time_slice_value,
                   help='实验工作预算；准备另计，到期排空在途结果后安全停止')
    c.add_argument('--preflight-cases', type=int,
                   help='时间片内分层测速题数上限，覆盖长上下文，至少四题')
    c.add_argument('--against-production', action='store_true',
                   help='在原开发包比较锁定开发 Judge 与生产 Judge，复用完整直接比较')
    c.add_argument('--cache-only', action='store_true',
                   help='只复用精确请求缓存；缺项保留断点，禁止真实请求')
    c.add_argument("--change", default=None, help="校准说明（改了什么）")
    c.add_argument("--override", action="append", default=[], help="候选 Judge 配置改动，如 llm.model=xxx")
    c.add_argument('--shared-override', action='append', default=[],
                   help='两侧共同开发改动；冻结独立对照，不改指针，结果不能用于晋级或固定准入')
    c.set_defaults(func=cmd_compare)
    c.add_argument('--settings-file', type=Path,
                   help='归档命令创建新比较时显式绑定的配置，不修改历史实验')
    resume_parser = sub.add_parser('resume', help='在认证归档通路续跑已有 Judge 比较，不创建实验')
    resume_parser.add_argument('--experiment', required=True)
    resume_parser.add_argument('--cache-only', action='store_true', required=True,
                   help='只复用精确请求缓存；缺项不请求、不写失败判决')
    resume_parser.add_argument('--workers', type=int, choices=range(1, 17), default=1)
    resume_parser.set_defaults(func=cmd_resume)
    f = sub.add_parser('fuse', help='冻结 80%% GBDT + 20%% LR 融合候选；仅使用训练特征确定尺度')
    f.add_argument('--gbdt', required=True)
    f.add_argument('--lr', required=True)
    f.add_argument('--data', required=True)
    f.add_argument('--change', required=True)
    f.set_defaults(func=cmd_fuse)
    correction = sub.add_parser('prepare-utterance-correction',
        help='复用认证言论归属权重并完整保留基线纠偏；不训练、评测或采用')
    correction.add_argument('--baseline', required=True)
    correction.add_argument('--trained', required=True)
    correction.add_argument('--data', required=True)
    correction.add_argument('--change', required=True)
    correction.set_defaults(func=cmd_utterance_correction)
    citation = sub.add_parser('prepare-citation-supplement', aliases=['prepare-wiki-supplement'],
        help='认证并发布已完成引用或 Wiki 补样权重；不重新抽取、调参或采用')
    citation.add_argument('--study', required=True)
    citation.add_argument('--data', required=True)
    citation.add_argument('--frozen-study', help='使用本次训练的认证归档发布，不更改特征通道')
    citation.set_defaults(func=cmd_citation_candidate)
    depth = sub.add_parser('prepare-depth-candidate',
        help='在认证训练的全部原矩阵上仅改变深度；不抽取、搜索参数或采用')
    depth.add_argument('--study', required=True)
    depth.add_argument('--name', required=True)
    depth.add_argument('--data', required=True)
    depth.add_argument('--candidate-max-depth', type=int, required=True)
    depth.add_argument('--frozen-study', help='使用源训练认证归档的原特征矩阵')
    depth.set_defaults(func=cmd_depth_candidate)
    e = sub.add_parser('embedding', help='冻结训练内部已选定的主候选；不重新搜索超参')
    e.add_argument('--study', required=True)
    e.add_argument('--change', required=True)
    e.set_defaults(func=cmd_embedding)
    f = sub.add_parser('features', help='复用已有 case，诊断有无 Wiki 的背景/逻辑特征（仅诊断）')
    f.add_argument('--experiment', required=True)
    f.add_argument('--case', required=True)
    f.add_argument('--share', help='背景诊断的已冻结共享资料版本；context_only 不需要')
    f.add_argument('--judge', required=True, help='沿用该版本的特征抽取模型配置')
    f.add_argument('--reasoning-effort', choices=['low', 'medium', 'high'],
                   help='仅覆盖此次诊断的思考深度，记录到结果与请求缓存；不修改冻结 Judge')
    f.add_argument('--extraction-mode', choices=['joint', 'separate_context'], default='joint',
                   help='separate_context 先独立缓存纯上文归属，再只读检查回复；默认沿用一步抽取')
    f.add_argument('--branch', choices=['baseline', 'candidate'], default='candidate')
    f.add_argument('--round', type=int, default=0)
    f.add_argument('--output', required=True, help='可续跑的诊断输出目录')
    f.add_argument('--memory-index', help='可信本地 RPA 消息 BGE pickle 索引；也可用 WECHAT_HISTORY_INDEX_PATH')
    f.add_argument('--memory-model', help='本地 BGE ONNX 模型目录；也可用 WECHAT_BGE_MODEL_PATH')
    f.add_argument('--condition', action='append', choices=['context_only', 'with_wiki', 'with_background', 'with_memory'],
                   help='默认对比 context_only/with_wiki：按账号和已确认别名直接读取 Wiki；其余为旧诊断路径')
    f.set_defaults(func=cmd_features)
    o = sub.add_parser('ownership-report', help='从已有正式实录汇总归属纠正与真人误伤；不请求模型')
    o.add_argument('--experiment', required=True, help='Judge 实验 ID')
    o.add_argument('--feature-family', choices=['ownership', 'contribution'], default='ownership')
    o.set_defaults(func=cmd_ownership_report)
    o = sub.add_parser('identity-report', help='离线分析联合细化特征的配对退步；不抽取、不重跑、不训练')
    o.add_argument('--experiment', required=True, help='已完成的单票 Judge 比较实验 ID')
    o.add_argument('--output', required=True, type=Path, help='源实验和冻结 Judge 之外的报告目录')
    o.add_argument('--attribution', action='store_true', help='只读冻结 GBDT 的 TreeSHAP，并核对已存概率')
    o.set_defaults(func=cmd_identity_report)
    o = sub.add_parser('saved-comparison', help='跨实验复用同批已存单票，直接比较候选与 base；零模型请求')
    o.add_argument('--baseline-experiment', required=True, help='复用此实验的 baseline 侧，不互换侧')
    source = o.add_mutually_exclusive_group(required=True)
    source.add_argument('--experiment', help='复用此实验的 candidate 侧，不互换侧')
    source.add_argument('--probe', type=Path, help='复用已完成身份／引用诊断的候选分数，与其原 baseline 直接比较')
    o.add_argument('--output', required=True, type=Path, help='源实验和冻结 Judge 之外的报告目录')
    o.set_defaults(func=cmd_saved_comparison)
    o = sub.add_parser('identity-ablation', help='固定已有联合抽取，原训练集仅移除身份维度重拟合；零模型请求')
    o.add_argument('--experiment', required=True, help='已完成的单票开发比较实验 ID')
    o.add_argument('--output', required=True, type=Path, help='当前实例 analysis 内的诊断产物子目录')
    o.add_argument('--control', choices=['predecessor', 'candidate-training'], default='predecessor',
                   help='默认要求旧维训练与前驱完全一致；candidate-training 显式固定候选训练抽取并报告前驱差异')
    o.set_defaults(func=cmd_identity_ablation)
    o = sub.add_parser('citation-ablation', help='固定认证训练和开发抽取，仅增加引用形式特征；零模型请求')
    o.add_argument('--experiment', required=True, help='已完成的单票言论归属开发比较实验 ID')
    o.add_argument('--supplement', help='已完成的认证引用补样训练任务名；与原同维模型及现用判官比较')
    o.add_argument('--output', required=True, type=Path, help='当前实例 analysis 内的诊断产物子目录')
    o.set_defaults(func=cmd_citation_ablation)
    o = sub.add_parser('training-report', help='认证补样 GBDT 的离线训练正确率、AUC、损失；零模型请求')
    o.add_argument('--study', required=True, help='已完成的引用／Wiki 补样训练任务名')
    o.add_argument('--frozen-study', help='使用本次训练的认证归档核验与评分，保留冻结通道')
    holdout = o.add_mutually_exclusive_group()
    holdout.add_argument('--baseline-study', help='同条件归属增量训练；仅对照抽取模型，复用预冻结聊天留出')
    o.add_argument('--ownership-only', action='store_true',
                   help='与 --baseline-study 合用；基础列沿用基线，仅替换归属列，零模型请求')
    holdout.add_argument('--contribution-holdout', action='store_true',
                   help='按完整来源聊天留出；两侧重拟合，候选只增加缓存信息增量交叉特征')
    holdout.add_argument('--ownership-holdout', action='store_true',
                   help='同一聊天留出与配方，候选只增加缓存角色错置和事实风险交叉特征')
    holdout.add_argument('--ownership-text-holdout', action='store_true',
                   help='同一聊天留出与配方，候选只增加缓存主体命题的固定字符哈希输入')
    holdout.add_argument('--candidate-max-depth', type=int,
                   help='同一认证特征和聊天留出，候选仅改变树深度；内部配方诊断')
    holdout.add_argument('--implicit-attribution-holdout', action='store_true',
                   help='同一聊天留出与配方，候选只增加无显式引用的来源与归属角色组合')
    holdout.add_argument('--unsupported-holdout', action='store_true',
                   help='同一聊天留出与配方，候选只增加无支持细节与具体程度、贴题自然度的交叉输入')
    holdout.add_argument('--continuation-holdout', action='store_true',
                   help='同一聊天留出与配方，候选只增加本人前文引用路径及shifted交叉输入')
    holdout.add_argument('--clarification-holdout', action='store_true',
                   help='同一聊天留出与配方，候选只增加前后主体文本覆盖率及shifted交叉输入')
    holdout.add_argument('--repetition-holdout', action='store_true',
                   help='同一聊天留出与配方，候选只增加原文的本人重复、他人跟读和多人跟读占比')
    holdout.add_argument('--self-continuation-holdout', action='store_true',
                   help='同一聊天留出与配方，候选只增加群聊本人话题延续特征')
    holdout.add_argument('--self-continuation-targets', type=Path, metavar='LEDGER',
                   help='复用已存回复对象抽取账本；候选只增加群聊本人话题承接对象一列')
    o.add_argument('--output', required=True, type=Path, help='当前实例 analysis 内单独的报告子目录')
    o.set_defaults(func=cmd_training_report)
    o = sub.add_parser('feature-drift', help='复用已有消融，交叉旧／新基础抽取与权重；不训练、不请求模型')
    o.add_argument('--experiment', required=True, help='已完成的单票开发比较实验 ID')
    o.add_argument('--ablation', required=True, type=Path, help='该实验已完成的 identity-ablation 输出目录')
    o.add_argument('--output', required=True, type=Path, help='独立的当前实例 analysis 报告子目录')
    o.set_defaults(func=cmd_feature_drift)
    f = sub.add_parser('contribution-features', help='复用已存盲测回复诊断信息贡献，不重新生成')
    f.add_argument('--experiment', required=True)
    f.add_argument('--case', action='append', required=True)
    f.add_argument('--judge', required=True)
    f.add_argument('--output', required=True)
    f.add_argument('--branch', choices=['baseline', 'candidate'], default='candidate')
    f.add_argument('--round', type=int, default=0)
    f.add_argument('--workers', type=int, choices=range(1, 9), default=2)
    f.set_defaults(func=cmd_contribution)
    f = sub.add_parser('identity-features', help='先在已有错例盲回复上诊断联合身份特征；不生成、不判定、不训练')
    source = f.add_mutually_exclusive_group(required=True)
    source.add_argument('--experiment', type=Path)
    source.add_argument('--materials', type=Path, help='已有归属审阅材料；仅抽取训练内语义，不重贴来源标签')
    f.add_argument('--case', action='append')
    f.add_argument('--judge', required=True)
    f.add_argument('--channel', choices=['identity_joint_v1', 'identity_joint_v2',
                   'ownership_semantics_v1', 'ownership_semantics_v2', 'ownership_semantics_fewshot_v1',
                   'ownership_semantics_factors_v1'])
    f.add_argument('--feature-examples', type=Path, help='训练内审阅材料及预期特征；仅用于 few-shot 抽取诊断')
    f.add_argument('--model', help='仅覆盖诊断抽取模型，冻结到诊断条件和请求缓存；不改 Judge 配置')
    f.add_argument('--reasoning-effort', choices=['low', 'medium', 'high'],
                   help='仅覆盖诊断抽取的思考深度，冻结到诊断条件和请求缓存；不改 Judge 配置')
    f.add_argument('--output', required=True, type=Path)
    f.add_argument('--branch', choices=['baseline', 'candidate'], default='candidate')
    f.add_argument('--round', type=int, default=0)
    f.add_argument('--workers', type=int, choices=range(1, 9), default=2)
    f.add_argument('--attempts', type=int, choices=range(1, 4), default=3)
    f.set_defaults(func=cmd_identity_features)
    f = sub.add_parser('direct-api', help='已有开发回复上直连 API 提取特征，固定原评分器；不采用')
    f.add_argument('--experiment', required=True, type=Path)
    f.add_argument('--judge', required=True)
    f.add_argument('--branch', choices=['baseline', 'candidate'], default='baseline')
    f.add_argument('--sample', type=int, default=24, help='四的倍数，群私 3:1，不按判分选样')
    f.add_argument('--model', default='deepseek-v4-flash')
    f.add_argument('--workers', type=int, choices=range(1, 9), default=2)
    f.add_argument('--attempts', type=int, choices=[1, 2], default=2)
    f.add_argument('--timeout-seconds', type=float, default=90)
    f.add_argument('--max-tokens', type=int, default=6000)
    f.add_argument('--thinking', choices=['default', 'disabled', 'adaptive'], default='default',
                   help='改变思考模式须使用独立输出目录，不能混用已有结果')
    f.add_argument('--effort', choices=['low', 'high', 'max'],
                   help='仅配合 --thinking adaptive；接口是否支持由诊断实测确认')
    f.add_argument('--output', required=True, type=Path)
    f.set_defaults(func=cmd_direct_api)
    args = parser.parse_args()
    if args.cmd == 'build' and args.cache_only and args.frozen_study:
        parser.error('历史执行器不支持仅缓存建包')
    if args.cmd == 'identity-features':
        if args.materials:
            if args.case or args.branch != 'candidate' or args.round != 0:
                parser.error('--materials 不接受实验题目、分支或轮次参数')
            if args.channel not in (None, 'ownership_semantics_v1', 'ownership_semantics_v2',
                                     'ownership_semantics_fewshot_v1', 'ownership_semantics_factors_v1'):
                parser.error('--materials 仅支持归属语义通道')
            args.channel = args.channel or 'ownership_semantics_v1'
        else:
            if not args.case or args.channel in ('ownership_semantics_v1', 'ownership_semantics_v2',
                                                'ownership_semantics_fewshot_v1', 'ownership_semantics_factors_v1'):
                parser.error('实验诊断需要 --case 及联合身份通道')
            args.channel = args.channel or 'identity_joint_v2'
        if bool(args.feature_examples) != (args.channel in (
                'ownership_semantics_fewshot_v1', 'ownership_semantics_factors_v1')):
            parser.error('--feature-examples 必须与 fewshot 或 factors 归属通道一起使用')
    if getattr(args, "instance", None):
        versions.switch_instance(args.instance)
        print(f"实例: {args.instance}")
    if getattr(args, 'ownership_only', False) and not args.baseline_study:
        parser.error('--ownership-only 必须与 --baseline-study 合用')
    if getattr(args, 'frozen_study', None):
        from src.iteration.study_transport import launch
        if args.cmd == 'training-report':
            if args.baseline_study:
                parser.error('--baseline-study 使用当前双训练认证入口，不能与 --frozen-study 合用')
            if args.study != args.frozen_study:
                parser.error('报告任务必须与 --frozen-study 一致')
            action, options = 'training-report', dict(output=str(args.output.resolve()))
            for name in ('contribution_holdout', 'ownership_holdout', 'ownership_text_holdout',
                         'implicit_attribution_holdout', 'unsupported_holdout', 'continuation_holdout',
                         'clarification_holdout', 'repetition_holdout', 'self_continuation_holdout'):
                if getattr(args, name):
                    options[name] = True
            if args.self_continuation_targets is not None:
                options['self_continuation_targets'] = str(args.self_continuation_targets.resolve())
            if args.candidate_max_depth is not None:
                options['candidate_max_depth'] = args.candidate_max_depth
        elif args.cmd == 'prepare-depth-candidate':
            if args.study != args.frozen_study:
                parser.error('配方派生必须与 --frozen-study 一致')
            action, options = 'publish-depth', dict(data=args.data, name=args.name,
                candidate_max_depth=args.candidate_max_depth)
        elif args.cmd in {'prepare-citation-supplement', 'prepare-wiki-supplement'}:
            if args.study != args.frozen_study:
                parser.error('发布任务必须与 --frozen-study 一致')
            action, options = 'publish', dict(data=args.data)
        elif args.cmd == 'compare':
            if (not args.candidate or args.timeout_seconds is None or args.baseline or args.override
                    or args.shared_override or args.saved_draw_manifest or args.supplement_missing_rounds
                    or args.against_production or args.cache_only):
                parser.error('归档对照只支持已冻结候选的默认直接比较，必须指定请求等待上限')
            action = 'compare'
            options = {key: getattr(args, key) for key in ('pack', 'candidate', 'workers',
                'timeout_seconds', 'time_slice_seconds', 'preflight_cases', 'change')}
            if args.settings_file is not None:
                options['settings_file'] = str(args.settings_file.resolve())
        else:
            if (args.kind != 'validation' or not args.reuse_original_fixed or not args.candidate
                    or args.sample is not None or args.reuse_generations or args.reuse_pack):
                parser.error('归档构包只支持合格候选复用原固定全集')
            action, options = 'build', dict(candidate=args.candidate, workers=args.workers)
        raise SystemExit(launch(args.frozen_study, action, options))
    if getattr(args, 'settings_file', None) is not None and args.cmd != 'complete-study':
        parser.error('--settings-file 仅支持 --frozen-study 创建比较')
    args.func(args)


if __name__ == "__main__":
    main()
