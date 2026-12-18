#!/usr/bin/env python3
"""晋升：校验实验结论 → 候选版本转正 → 切指针（SOP §6/§7）。

用法：
  python scripts/promote.py gen --exp <实验id>     # 开发/固定生成器实验
  python scripts/promote.py judge --exp <实验id>   # Judge 评估实验（首验或比较晋升）

含 runtime.json 的冻结实验默认在冻结 runtime 内沿用原采用门槛晋升（与该实验的
冻结协议一致，全程 write_once 收据留痕）；门槛 bug 等异常场景用 --current-gates
强制按当前代码门槛复核证据后晋升。
独立 Judge 候选已通过正式验收但尚未切开发指针时，使用 --select-from 与
--selection-reason 显式选择；沿用冻结证据和门槛，保存选择收据后同步两个 Judge 指针。
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@contextmanager
def snapshot_imports(snapshot):
    path = ROOT / 'src/iteration/pack_transport.py'
    spec = importlib.util.spec_from_file_location('_promotion_transport', path)
    transport = importlib.util.module_from_spec(spec)
    exec(compile(path.read_bytes(), str(path), 'exec'), transport.__dict__)
    with transport.authenticated_snapshot_imports(snapshot), transport.promotion_materials(snapshot):
        yield


def review_policy(*, thresholds=True):
    """Use the revised policy with the experiment's verified evidence executor."""
    from src import iteration
    for name in (('protocol', 'promote') if thresholds else ('promote',)):
        qualified = f'src.iteration.{name}'
        source = ROOT / 'src/iteration' / f'{name}.py'
        spec = importlib.util.spec_from_file_location(qualified, source)
        module = importlib.util.module_from_spec(spec)
        sys.modules[qualified] = module
        setattr(iteration, name, module)
        spec.loader.exec_module(module)
    return iteration.promote


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="晋升（唯一入口）")
    parser.add_argument("--instance", default=None, help="数字人实例名（默认 env DH_INSTANCE 或 default）")
    sub = parser.add_subparsers(dest="kind", required=True)
    rollback = sub.add_parser('rollback', help='仅切回同一数据下用过的生产版本，保留开发指针')
    rollback.add_argument('component', choices=('gen', 'judge'))
    rollback.add_argument('--to', required=True, help='曾采用的版本 ID')
    g = sub.add_parser("gen", help="生成器实验晋升")
    g.add_argument("--exp", required=True)
    j = sub.add_parser("judge", help="Judge 评估实验转正（establish/compare 之后）")
    j.add_argument("--exp", required=True)
    j.add_argument('--select-from', help='显式选择已通过独立固定验收的候选；必须匹配当前开发 Judge')
    j.add_argument('--selection-reason', help='记录用户选择该候选的决定；不修订采用门槛')
    j.add_argument('--archive-profile', help='使用本机同题同稿对照做新的明确采用决定')
    for command in (g, j):
        command.add_argument('--threshold-reason', default=None,
            help='明确修订门槛时：按当前配置复核已有固定成绩并采用，记录用户决定，保留原结论')
        command.add_argument('--current-gates', action='store_true',
            help='冻结实验默认沿用原采用门槛；此标志强制按当前代码门槛复核证据后晋升（门槛 bug 等异常场景）')
        command.add_argument('--evidence-runtime', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.kind == 'rollback':
        from src.iteration import baseline, versions
        if args.instance:
            versions.switch_instance(args.instance)
        pointers = baseline.rollback_production(args.component, args.to)
        key = 'production_' + args.component
        print(key, pointers[key])
        return
    selecting = getattr(args, 'select_from', None) is not None or getattr(args, 'selection_reason', None) is not None
    if selecting and (not args.select_from or not args.selection_reason or not args.selection_reason.strip()):
        parser.error('--select-from 与 --selection-reason 必须同时提供且非空')
    if selecting and (args.threshold_reason is not None or args.current_gates):
        parser.error('显式选择 Judge 不得同时修订门槛或使用 --current-gates')
    if args.threshold_reason is not None and getattr(args, 'current_gates', False):
        parser.error('--current-gates 与 --threshold-reason 互斥')
    if args.evidence_runtime:
        if args.threshold_reason is None and not selecting:
            parser.error('冻结来源复核仅用于明确修订门槛或显式选择 Judge')
        os.environ.setdefault('DH_ENV_FILE', str(ROOT / '.env'))
        os.environ.setdefault('OMP_NUM_THREADS', '1')
        with snapshot_imports(Path(args.evidence_runtime).resolve()):
            return execute(args)
    return execute(args)


def execute(args):
    from src.infrastructure.config import ConfigError
    from src.iteration import experiment, promote, runtime, versions
    if getattr(args, "instance", None):
        versions.switch_instance(args.instance)
        print(f"实例: {args.instance}")

    selecting = getattr(args, 'select_from', None) is not None
    if getattr(args, 'archive_profile', None):
        if not selecting or args.evidence_runtime:
            raise ConfigError('存档同稿采用须显式指定选择和原开发指针')
        os.umask(0o077)
        pointers = promote.select_archive(args.archive_profile, args.exp, args.select_from, args.selection_reason)
        print('production_judge', pointers['production_judge'], 'iteration_judge', pointers['iteration_judge'])
        return
    if args.threshold_reason is None and not selecting and not getattr(args, 'current_gates', False):
        directory = experiment.load_experiment(args.exp)
        if (directory / 'runtime.json').exists():
            expected = 'gen_ab' if args.kind == 'gen' else 'judge_eval'
            if experiment.spec_of(directory)['kind'] != expected:
                raise ConfigError('晋级类型与冻结实验不一致')
            from src.iteration import pack_transport
            code = pack_transport.launch(directory, instance=versions.PRIVATE.name,
                job=args.exp, workers=1, seconds=60, kind='promotion')
            if code:
                raise SystemExit(code)
            return

    if args.threshold_reason is not None or selecting:
        directory = experiment.load_experiment(args.exp)
        descriptor = directory / 'runtime.json'
        if selecting and not descriptor.exists():
            raise ConfigError('显式选择 Judge 必须保留原冻结运行记录')
        if descriptor.exists() or args.evidence_runtime:
            snapshot = runtime.verify(descriptor)
            if args.evidence_runtime:
                if (snapshot.resolve() != Path(args.evidence_runtime).resolve() or
                        Path(runtime.__file__).resolve() != snapshot / 'src/iteration/runtime.py'):
                    raise ConfigError('采用复核必须使用此实验的原冻结执行器')
                promote = review_policy(thresholds=False) if selecting else review_policy()
            else:
                # A separate process prevents the current runner from contaminating
                # historical evidence checks. No evaluation or model request runs.
                command = [sys.executable, str(Path(__file__).resolve())]
                if args.instance:
                    command += ['--instance', args.instance]
                command += [args.kind, '--exp', args.exp]
                if selecting:
                    command += ['--select-from', args.select_from, '--selection-reason', args.selection_reason]
                else:
                    command += ['--threshold-reason', args.threshold_reason]
                command += ['--evidence-runtime', str(snapshot)]
                subprocess.run(command, check=True)
                return

    prev_prod = versions.load_pointers()["production_gen"]
    promote_fn = promote.promote_gen if args.kind == 'gen' else promote.promote_judge
    options = dict(threshold_reason=args.threshold_reason)
    if selecting:
        options.update(select_from=args.select_from, selection_reason=args.selection_reason)
    pointers = promote_fn(args.exp, **options)
    print("指针:", pointers)
    if args.kind == "gen" and pointers["production_gen"] != prev_prod:
        print("注意：生产生成器已更新；Judge 无需重训（对抗绑定已移除，SOP §4），历史识别率按 Judge 版本断代")


if __name__ == "__main__":
    main()
