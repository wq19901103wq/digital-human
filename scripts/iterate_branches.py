#!/usr/bin/env python3
"""多分支迭代：提交提案，执行已授权阶段并保存结果。"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dashboard import report  # noqa: E402
from src.iteration import branches, experiment, runner, scheduler, versions, jobs  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", default=None)
    sub = parser.add_subparsers(dest="command", required=True)
    from src.iteration import offline_judge
    offline_judge.register(sub)
    freeze = sub.add_parser('freeze-gen', help='从指定版本冻结配置变更；不启动实验或修改指针')
    freeze.add_argument('--base', required=True)
    changes = freeze.add_mutually_exclusive_group(required=True)
    changes.add_argument('--overrides', help='生成器行为配置 JSON 对象')
    changes.add_argument('--with-codex-writer', metavar='MODEL', help='只用指定模型写首稿，保留信息核对和单稿审核')
    changes.add_argument('--with-reviewed-fallback', action='store_true',
                         help='为分步交接版增加异常监控，辅助步骤失败后已有草稿仍须送审')
    changes.add_argument('--with-distilled-materials', action='store_true',
                         help='分离搜索结束、证据筛选和接话提示，低分改稿检查有用信息是否保留')
    changes.add_argument('--with-aligned-materials', action='store_true',
                         help='从单话题版冻结本地预查、资料交接、示例适配和改稿依据保留')
    changes.add_argument('--with-adaptive-materials', action='store_true',
                         help='沿用逻辑 JEV 示例排序，按单话题逐轮补证，首稿达标即停')
    changes.add_argument('--with-logic-examples', type=argparse.FileType('r', encoding='utf-8'),
                         help='从联网生成器冻结单话题资料获取、上文向量与逻辑 JEV 示例排序')
    changes.add_argument('--with-material-agent', action='store_true',
                         help='从已有联网版本冻结群私共用的资料获取策略，不改指针')
    changes.add_argument('--with-kimi-search', metavar='PROMPTS', type=argparse.FileType('r', encoding='utf-8'),
                         help='从 JSON 文件或标准输入 - 读取群私资料提示，冻结 Kimi 检索版，不改指针')
    changes.add_argument('--from-instance-pipeline', action='store_true',
                         help='一次性导入当前策略、审核和提示配置到新 Gen，不改生产指针')
    submit = sub.add_parser("submit", help="新分支或已有分支的新提案；只冻结，不启动任务")
    submit.add_argument("--name", required=True)
    submit.add_argument("--kind", choices=["gen", "judge"], required=True)
    submit.add_argument("--change", required=True)
    candidate = submit.add_mutually_exclusive_group(required=True)
    candidate.add_argument("--overrides", help="JSON 对象，如 '{\"llm\":{\"model\":\"m2\"}}'")
    candidate.add_argument("--candidate", help="已有不可变候选版本 ID")
    candidate.add_argument("--prompt-recipe", choices=['mechanical', 'conversation',
                                                      'conversation_partner', 'conversation_rhythm',
                                                      'conversation_rhythm_partner',
                                                      'conversation_rhythm_banter',
                                                      'conversation_rhythm_group_plain',
                                                      'conversation_rhythm_group_interaction',
                                                      'conversation_rhythm_group_stance',
                                                      'conversation_rhythm_group_feedback_scoped',
                                                      'conversation_rhythm_group_inquiry',
                                                      'conversation_rhythm_group_inquiry_intent',
                                                      'conversation_rhythm_group_inquiry_reply',
                                                      'conversation_rhythm_group_bot_followup',
                                                      'conversation_rhythm_current_content',
                                                      'conversation_rhythm_group_grounded_turn',
                                                      'conversation_rhythm_group_reply',
                                                      'conversation_rhythm_group_turn',
                                                      'conversation_rhythm_group_participation',
                                                      'conversation_rhythm_private_intent',
                                                      'conversation_rhythm_private_banter',
                                                      'conversation_rhythm_private_style_source',
                                                      'conversation_rhythm_action_roles',
                                                      'conversation_rhythm_emotion_scale',
                                                      'conversation_rhythm_emotion_patience',
                                                      'conversation_rhythm_unsettled'],
                           help="使用已审阅的通用生成指令，保留分支当前开发版配置")
    submit.add_argument("--development-pack")
    submit.add_argument("--validation-pack")
    submit.add_argument("--saved-draw-manifest", help="复用已核验的开发观察；缺失轮次不请求模型")
    submit.add_argument("--revalidate", action="store_true",
                        help="重跑固定验收：仅限已通过开发晋级且候选未变（执行器演进后以当前代码验收）")
    submit.add_argument('--reuse-development', help='生成器开发换 Judge 或重放原改动到新生产基线时，继承指定开发实验的成功配对，只补缺题')
    submit.add_argument('--reuse-fixed', help='配合 --revalidate 沿用原固定验收全部成功配对，仅补缺题')
    submit.add_argument("--from-branch", help="继承同条件下已通过的分支开发版作为对照和改动起点")
    run = sub.add_parser("run", help="调度分支已启用的阶段")
    run.add_argument("--max-experiments", type=int, default=2)
    run.add_argument("--workers", type=int, default=4)
    run.add_argument("--max-attempts", type=int, default=3)
    run.add_argument('--timeout-seconds', type=float, help='提高 ChatClient 等待下限，保留冻结请求与断点')
    run.add_argument('--branch', action='append', help='只推进指定的已有分支；可重复指定')
    run.add_argument('--time-slice-seconds', type=float, help='每轮到时停止提交新题，落盘全部在途题后轮换')
    run.add_argument("--once", action="store_true", help="只推进/调度一次，已启动的子进程继续运行")
    run.add_argument('--wait', action='store_true', help='配合 --once 等待本轮子进程落盘并回收，不启动下一轮')
    sub.add_parser("status", help="只读查看各分支及任务状态")
    limit = sub.add_parser('limit', help='修改当前提案的阶段、冒烟和自动采用开关')
    limit.add_argument('--name', required=True)
    for command in (submit, limit):
        command.add_argument('--stage', choices=['development', 'fixed_test'], help='允许推进到的评测阶段')
        command.add_argument('--smoke', action=argparse.BooleanOptionalAction, help='启用开发前冒烟')
        command.add_argument('--auto-adopt', action=argparse.BooleanOptionalAction,
                             help='允许采用达到门槛的开发版及已授权的固定验收通过版')
    for command in ("pause", "resume"):
        sub.add_parser(command).add_argument("--name", required=True)
    retry = sub.add_parser("retry", help="重置耗尽的调度重试次数，逐题断点保留")
    retry.add_argument("--kind", choices=list(jobs.FOLDERS), required=True)
    retry.add_argument("--job", required=True)
    recovery = sub.add_parser("recover-pack", help="从冻结实录恢复未落盘的终止格式失败；不覆盖成功结果")
    recovery.add_argument("--job", required=True)
    worker = sub.add_parser("worker", help="调度器的独立进程入口")
    worker.add_argument("--kind", choices=list(jobs.FOLDERS), required=True)
    worker.add_argument("--job", required=True)
    worker.add_argument("--workers", type=int, default=4)
    worker.add_argument("--timeout-seconds", type=float, help="仅提高请求等待上限，保留冻结代码与已有结果")
    worker.add_argument("--time-slice-seconds", type=float, help="实验运行预算；到期排空在途结果后安全停止")
    worker.add_argument("--preflight-cases", type=int, help="时间片内分层测速题数上限，至少四题")
    worker.add_argument('--training-preflight-only', action='store_true', help='仅完成冻结训练预检，不拟合或生成开发材料')
    worker.add_argument("--resume", action="store_true", help="显式解除该实验取消标记，保留冻结条件与断点")
    worker.add_argument('--service-retry-seconds', type=float,
                        help='仅续接本实验；服务限流后按此间隔退避，持久保留最多三次恢复重试')
    cancel = sub.add_parser("cancel", help="取消指定任务并保留历史结果；固定题仍可复用")
    cancel.add_argument("--kind", choices=list(jobs.FOLDERS), required=True)
    cancel.add_argument("--job", required=True)
    train = sub.add_parser("train", help="提交人工配置的训练流程 JSON")
    train.add_argument("--name", required=True)
    train.add_argument("--plan", required=True)
    train.add_argument('--frozen-study', help='在所绑定父训练的认证归档中提交补样，保留冻结通道')
    selection = sub.add_parser('accept-training-failures', help='显式批准使用已有成功配对训练，保留原清单和失败记录')
    selection.add_argument('--job', required=True)
    selection.add_argument('--case-id', action='append', required=True)
    selection.add_argument('--reason', required=True)
    sealed = sub.add_parser("seal", help="在任何固定验收前封存批次")
    sealed.add_argument("--data", required=True)
    sealed.add_argument("--batch-size", type=int, required=True)
    sealed.add_argument('--reuse-original', action='store_true', help='绑定认证的原固定全集，保留原题和原顺序')
    args = parser.parse_args()
    if args.command == 'worker':
        if args.service_retry_seconds is not None:
            if (args.kind != 'experiment' or args.timeout_seconds is None
                    or args.time_slice_seconds is not None or args.preflight_cases is not None
                    or args.training_preflight_only):
                parser.error('服务等待仅用于带 --timeout-seconds 的独立 experiment worker')
            from src.iteration.pack_transport import time_slice_value, timeout_value
            try:
                time_slice_value(args.service_retry_seconds)
                timeout_value(args.timeout_seconds)
            except ValueError as exc:
                parser.error(str(exc))
        if args.training_preflight_only and (args.kind != 'training' or args.time_slice_seconds is not None
                                            or args.preflight_cases is not None or args.resume):
            parser.error('训练预检仅用于 training worker，不兼容实验测速或恢复标记')
        if (args.time_slice_seconds is not None or args.preflight_cases is not None or args.resume) and args.kind != 'experiment':
            parser.error('时间片、测速及显式恢复仅用于 experiment worker')
        if args.time_slice_seconds is not None or args.preflight_cases is not None:
            if args.timeout_seconds is None:
                parser.error('时间片及测速需要显式 --timeout-seconds')
            from src.iteration.pack_transport import time_slice_value, timeout_value
            try:
                timeout_value(args.timeout_seconds)
                time_slice_value(args.time_slice_seconds)
                if args.preflight_cases is not None and args.preflight_cases < 4:
                    raise ValueError('测速题数至少为四题')
                if args.workers < 1:
                    raise ValueError('workers 必须为正整数')
            except (TypeError, ValueError) as exc:
                parser.error(str(exc))
        elif args.resume and args.timeout_seconds is not None:
            from src.iteration.pack_transport import timeout_value
            try:
                timeout_value(args.timeout_seconds)
            except ValueError as exc:
                parser.error(str(exc))
    if args.instance:
        branches._name(args.instance)
        versions.switch_instance(args.instance)
    if args.command == 'offline-judge':
        return args.func(args)
    if args.command == 'freeze-gen':
        overrides = json.loads(args.overrides or '{}')
        if not isinstance(overrides, dict):
            parser.error('--overrides 必须是 JSON 对象')
        if set(overrides) & {'data_version', 'persona_sha256', 'behavior_sha256', 'assets',
                             'baseline_id', 'adopted_from_run', 'adopted_via'}:
            parser.error('--overrides 只能修改行为配置')
        base = versions.load_generator(args.base)
        config = {key: value for key, value in base['config'].items()
                  if key not in {'data_version', 'persona_sha256', 'behavior_sha256', 'assets',
                                 'baseline_id', 'adopted_from_run', 'adopted_via'}}
        if args.with_codex_writer:
            from src.generator.codex_writer import profile
            from src.generator.reply_policy import resolve
            from src.infrastructure.config import load_settings
            resolve(config, load_settings())
            policy = dict(config['reply_pipeline'], first_draft=profile(args.with_codex_writer))
            policy.pop('runtime_sha256')
            config['reply_pipeline'] = policy
        if args.from_instance_pipeline:
            from src.generator.reply_policy import from_instance
            overrides = {'reply_pipeline': from_instance(base)}
        if (args.with_material_agent or args.with_logic_examples or args.with_adaptive_materials
                or args.with_aligned_materials or args.with_distilled_materials or args.with_reviewed_fallback):
            from src.generator.reply_policy import resolve
            from src.infrastructure.config import load_settings
            resolve(config, load_settings())
            policy = dict(config['reply_pipeline'], material_agent='focused-v1')
            if args.with_adaptive_materials:
                from src.generator.material_agent import REVISE
                policy['material_agent'] = 'adaptive-v1'
                for kind in ('private', 'group'):
                    prompts = dict(policy[kind]['prompts'], writer=REVISE)
                    policy[kind] = dict(policy[kind], prompts=prompts)
            if args.with_reviewed_fallback:
                if config['reply_pipeline'].get('material_agent') != 'adaptive-v3':
                    parser.error('需要已冻结的分步交接版')
                policy['material_agent'] = 'adaptive-v4'
            if args.with_distilled_materials:
                if config['reply_pipeline'].get('material_agent') != 'adaptive-v2':
                    parser.error('需要已冻结的本地预查和示例适配版')
                policy['material_agent'] = 'adaptive-v3'
            if args.with_aligned_materials:
                if config['reply_pipeline'].get('material_agent') != 'adaptive-v1':
                    parser.error('需要已冻结的单话题多轮资料版')
                policy['material_agent'] = 'adaptive-v2'
            if args.with_logic_examples:
                policy['material_agent'] = 'focused-v2'
                config['retriever'] = dict(enabled=True, context_logic=json.load(args.with_logic_examples),
                                           example_instruction='group_reply_wording_v1')
            policy.pop('runtime_sha256')
            config['reply_pipeline'] = policy
        if args.with_kimi_search:
            from src.generator.context.kimi_web import PROVIDER
            from src.generator.reply_policy import resolve
            from src.infrastructure.config import load_settings
            if 'reply_pipeline' not in config:
                parser.error('必须指定已有回复流水线的版本')
            resolve(config, load_settings())
            policy = dict(config['reply_pipeline'], retrieval_provider=PROVIDER)
            policy.pop('runtime_sha256')
            prompts = json.load(args.with_kimi_search)
            for kind in ('group', 'private'):
                if 'prompts' in policy.get(kind, {}):
                    updated = dict(policy[kind]['prompts'])
                    updated.pop('review', None)
                    for key in ('first', 'wide', 'next', 'query_suffix'):
                        updated[key] = prompts[kind][key]
                    policy[kind] = dict(policy[kind], prompts=updated)
            config['reply_pipeline'] = policy
        ref = versions.create_generator_version(experiment._merge(config, overrides),
            base['config']['data_version'], source_dir=base['dir'])
        if args.with_codex_writer:
            from src.infrastructure.storage import read_json, write_once_json
            live = versions.PRIVATE / 'live-review'
            profile_path = live / (base['id'] + '.json')
            if profile_path.is_file():
                write_once_json(live / (ref + '.json'), read_json(profile_path))
        print(json.dumps(dict(base=args.base, generator=ref), ensure_ascii=False))
    elif args.command == "submit":
        overrides = json.loads(args.overrides) if args.overrides else None
        if overrides is not None and not isinstance(overrides, dict):
            parser.error("--overrides 必须是 JSON 对象")
        result = branches.submit(args.name, args.kind, args.change, overrides=overrides,
                                 candidate_ref=args.candidate, development_pack=args.development_pack,
                                 validation_pack=args.validation_pack,
                                 saved_draw_manifest=args.saved_draw_manifest, reuse_development=args.reuse_development,
                                 prompt_recipe=args.prompt_recipe, from_branch=args.from_branch,
                                 revalidate=args.revalidate, stage=args.stage, reuse_fixed=args.reuse_fixed,
                                 smoke=bool(args.smoke), auto_adopt=bool(args.auto_adopt))
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "run":
        scheduler.Scheduler(max_experiments=args.max_experiments, workers=args.workers,
                            max_attempts=args.max_attempts, timeout_seconds=args.timeout_seconds,
                            branch_names=args.branch, time_slice_seconds=args.time_slice_seconds).run(once=args.once, wait=args.wait)
    elif args.command == 'limit':
        branches.set_stage_limit(args.name, args.stage, smoke=args.smoke, auto_adopt=args.auto_adopt)
    elif args.command == "status":
        print(json.dumps({"production": branches.basis(), "branches": branches.status(),
                          "jobs": scheduler.jobs_status()}, ensure_ascii=False, indent=2))
    elif args.command in {"pause", "resume"}:
        branches.set_paused(args.name, args.command == "pause")
    elif args.command == "retry":
        scheduler.retry(args.kind, args.job)
    elif args.command == 'recover-pack':
        from src.iteration.branch_packs import recover_terminal_failures
        print(json.dumps(recover_terminal_failures(args.job), ensure_ascii=False))
    elif args.command == 'cancel':
        from src.iteration import control
        branches._name(args.job)
        control.cancel(jobs.directory({'kind': args.kind, 'id': args.job}))
    elif args.command == 'train':
        if args.frozen_study:
            from src.iteration.study_transport import launch
            raise SystemExit(launch(args.frozen_study, 'train',
                dict(name=args.name, plan=str(Path(args.plan).resolve()))))
        from src.iteration import training
        print(training.submit(args.name, json.loads(Path(args.plan).read_text())))
    elif args.command == 'accept-training-failures':
        from src.iteration.training_selection import accept
        value = accept(args.job, args.case_id, args.reason)
        print(json.dumps(dict(planned=value['planned_cases'], actual=len(value['training_case_ids']),
                             excluded=list(value['excluded'])), ensure_ascii=False))
    elif args.command == 'seal':
        from src.iteration import acceptance
        print(json.dumps(acceptance.seal(args.data, args.batch_size, reuse_original=args.reuse_original)))
    else:
        from src.iteration import control, runtime
        branches._name(args.job)
        directory = jobs.directory({'kind': args.kind, 'id': args.job})
        if args.service_retry_seconds is not None:
            raise SystemExit(scheduler.wait_for_service(args.job, workers=args.workers,
                seconds=args.timeout_seconds, retry_seconds=args.service_retry_seconds, resume=args.resume))
        if args.resume:
            control.resume(directory)
        if args.timeout_seconds is not None:
            from src.iteration.pack_transport import launch
            raise SystemExit(launch(directory, instance=versions.PRIVATE.name, job=args.job,
                                    workers=args.workers, seconds=args.timeout_seconds, kind=args.kind,
                                    time_slice_seconds=args.time_slice_seconds, preflight_cases=args.preflight_cases,
                                    training_preflight_only=args.training_preflight_only))
        runtime.require_current(directory)
        with control.job(directory):
            work(args)


def work(args):
    if args.kind == 'training':
        from src.iteration import training
        training.run(args.job, args.workers, preflight_only=args.training_preflight_only)
    elif args.kind == "pack":
        from src.iteration.branch_packs import build
        build(args.job, args.workers)
    else:
        branches._name(args.job)
        directory = experiment.load_experiment(args.job)
        if experiment.spec_of(directory)["kind"] == experiment.KIND_JUDGE_EVAL:
            runner.run_judge_experiment(directory, workers=args.workers)
        else:
            runner.run_gen_experiment(directory, workers=args.workers)
        report.publish_safely(directory)


if __name__ == "__main__":
    main()
