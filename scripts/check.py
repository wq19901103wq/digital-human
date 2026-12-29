#!/usr/bin/env python3
"""统一校验入口：框架回归、Judge 材料/已存观察、正式开发证据。不会运行实验或晋级。"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class Report:
    def __init__(self, mode):
        self.value = {'schema': 1, 'mode': mode, 'checks': []}

    def run(self, name, function):
        print(f'check: {name}', file=sys.stderr, flush=True)
        started = time.monotonic()
        item = {'name': name}
        try:
            item.update(status='passed', detail=function())
        except Exception as exc:
            item.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        item['seconds'] = round(time.monotonic() - started, 3)
        self.value['checks'].append(item)
        return item['status'] == 'passed'

    def failure(self, name, exc):
        self.value['checks'].append(dict(name=name, status='failed',
                                         error=f'{type(exc).__name__}: {exc}'))

    def finish(self):
        self.value['status'] = ('passed' if self.value['checks'] and
            all(x['status'] == 'passed' for x in self.value['checks']) else 'failed')
        return self.value


def command(argv, *, timeout=None):
    try:
        result = subprocess.run([sys.executable, *argv], cwd=ROOT, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'}, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout or ''
        if isinstance(output, bytes):
            output = output.decode('utf-8', errors='replace')
        raise RuntimeError(f'timeout={timeout}s\n{output}') from exc
    if result.returncode:
        raise RuntimeError(f'exit={result.returncode}\n{result.stdout}')
    return result.stdout.strip()


def check_code(args, report):
    staged = ['--staged'] if args.staged else []
    history = ['--history'] if args.history else []
    # Keep one implementation of every rule; aggregate failures instead of hiding
    # all checks after the first failure. Experiment checks never run this suite.
    checks = [('rules', ['scripts/check_rules.py', *staged]),
              ('docs', ['scripts/check_docs.py'])]
    if args.public or args.history:
        checks.append(('public', ['scripts/check_public.py', *staged, *history]))
    for name, argv in checks:
        report.run(name, lambda argv=argv: command(argv))
    if args.full or args.tests:
        report.run('regression', lambda: command(['-m', 'pytest', '-q', '-p', 'no:cacheprovider',
                                                  *(args.tests or [])]))
    if getattr(args, 'ranking_profile', False):
        from src.iteration.retrieval_profile import measure_ranking
        report.run('ranking_kernel_profile', measure_ranking)
    if getattr(args, 'eligibility_profile', False):
        from src.iteration.retrieval_profile import measure_eligibility
        report.run('eligibility_kernel_profile', lambda: measure_eligibility(repeats=args.eligibility_repeats))
    if args.demo_output:
        report.run('offline_demo', lambda: command(['scripts/offline_demo.py', '--output', args.demo_output]))


def check_inference(args, report):
    def saved_prediction():
        output = command(['-m', 'src.iteration.inference_check', '--kind', args.kind,
                          '--model', str(args.model)], timeout=60)
        return json.loads(output.splitlines()[-1])
    report.run('saved_model_loading_and_prediction', saved_prediction)


@contextmanager
def offline():
    from src.judge.corrected import CodexJudgeClient
    from src.llm import ChatClient
    def forbidden(*args, **kwargs):
        raise RuntimeError('校验禁止请求大模型；缺失证据必须由正式实验流程处理')
    with patch.object(CodexJudgeClient, 'run', forbidden), patch.object(ChatClient, 'chat', forbidden), \
            patch.object(ChatClient, '_send', forbidden):
        yield


def check_replay(path, pack, baseline, candidate):
    from src.iteration import draw_replay
    binding, value = draw_replay.manifest(path, pack, baseline, candidate)
    replay = draw_replay.SavedDrawReplay(binding, pack, baseline, candidate)
    count = 0
    for case in pack['rows']:
        for rnd in value['draws'][str(case['case_id'])]:
            replay.get(case, int(rnd), None)
            count += 1
    return dict(manifest=binding, cases=len(pack['rows']), saved_draws=count,
                note='核验已有观察；正式运行器仍按分歧要求独立补验，缺失则拒绝，无实时请求回退')


def check_judge_pack(args, report):
    from src.infrastructure.config import valid_name
    from src.iteration import datasets, versions
    from src.iteration.materials import validation
    path = versions.PRIVATE / 'judge_eval' / valid_name(args.pack) / 'pack.json'
    pack = json.loads(path.read_text())
    purpose = 'judge_development' if args.dataset == 'development' else 'fixed_test'
    report.run('pack_sources', lambda: datasets.assert_pack(
        versions.data_version_dir(pack['data_ref']), pack, purpose))
    report.run('pack_generation_proof', lambda: validation.verify_pack(pack, args.dataset))
    report.value.update(pack=args.pack, data_ref=pack['data_ref'],
                        generator_ref=pack['c0_gen_version'], cases=len(pack['rows']))


def check_judge(args, report):
    from src.infrastructure.config import ConfigError
    from src.infrastructure.config import valid_name
    from src.iteration import datasets, versions
    from src.iteration.materials import validation
    from src.iteration.materials import seals as guard
    path = versions.PRIVATE / 'judge_eval' / valid_name(args.pack) / 'pack.json'
    pack = json.loads(path.read_text())
    pointers = versions.load_pointers()
    baseline = versions.judge_dir(args.baseline or pointers['iteration_judge'])
    candidate = versions.judge_dir(args.candidate)
    data = versions.data_version_dir(pack['data_ref'])
    dirs = [versions.generator_dir(pack['c0_gen_version']), baseline['dir'], candidate['dir']]
    seal = guard.RunSeal([data, *dirs], [path, versions.POINTERS_PATH])
    report.value['selection'] = dict(data=pack['data_ref'], generator=pack['c0_gen_version'],
                                     baseline=baseline['id'], candidate=candidate['id'])
    report.value['current_pointers'] = pointers

    def check_pack():
        datasets.assert_pack(data, pack, 'judge_development')
        validation.verify_pack(pack, 'development')
        return {'cases': len(pack['rows'])}

    report.run('development_pack', check_pack)
    def learning_sources():
        from src.infrastructure import cache
        proof = validation.snapshot(pack['data_ref'], dirs, 'judge_development')
        return dict(snapshot_sha256=cache.digest(proof), materials=list(proof['materials']),
                    guard_code=proof['guard_code'])
    report.run('learning_sources', learning_sources)
    def current_context():
        expected = dict(data=pack['data_ref'], production_gen=pack['c0_gen_version'], iteration_judge=baseline['id'])
        differences = {k: dict(current=pointers.get(k), required=v) for k, v in expected.items() if pointers.get(k) != v}
        if differences:
            raise ConfigError('材料可以核验，但当前基线尚未衔接：' + json.dumps(differences, ensure_ascii=False))
        # Ordinary creation also validates the production Judge, if different.
        if pointers['production_judge'] != baseline['id']:
            validation.require_materials(pack['data_ref'], [versions.judge_dir(pointers['production_judge'])['dir']])
        return expected
    report.run('current_baseline_context', current_context)
    if args.saved_draw_manifest:
        report.run('saved_observations', lambda: check_replay(args.saved_draw_manifest, pack, baseline, candidate))
    report.run('unchanged_inputs', seal.check)


def check_experiment(args, report):
    from src.infrastructure.config import ConfigError
    from src.iteration import experiment, gates, protocol, record_contract, versions
    if not args.exp:
        from scripts.check_rules import check_instance
        def registry():
            findings = check_instance(versions.PRIVATE)
            if findings:
                raise ConfigError('\n'.join(findings))
            return '已存结果登记检查通过'
        report.run('registered_results', registry)
        return
    directory = experiment.load_experiment(args.exp)
    if args.gate in ('evidence', 'fixed-entry'):
        from src.iteration import evidence_audit
        def archived_evidence():
            options = {'selected_proposal': args.selected_proposal}
            if args.gate == 'fixed-entry':
                options['fixed_entry'] = True
            if args.native_preflight:
                options.update(native_preflight=True, timeout_seconds=60)
            if args.evidence_timeout_seconds is not None:
                options['timeout_seconds'] = args.evidence_timeout_seconds
            value = evidence_audit.audit(directory, **options)
            if not args.native_preflight:
                report.value.update(metrics=value['metrics'], development_decision=value['development_decision'])
            if args.gate == 'fixed-entry':
                report.value['fixed_entry'] = value['fixed_entry']
            return value
        verified = report.run('frozen_native_preflight' if args.native_preflight else 'frozen_development_evidence',
                              archived_evidence)
        if verified and args.gate == 'fixed-entry':
            def admission():
                entry = report.value['fixed_entry']
                if not entry['eligible']:
                    raise ConfigError(f"开发版对生产版确认净胜 {entry['net_win_confirmed']:+d}/{entry['pairs']}，"
                                      f"未达到固定轮门槛 +{entry['required_net_win']}；未进入固定轮、未采用")
                return entry
            report.run('fixed-entry', admission)
        if getattr(args, 'metrics_report', False):
            from src.iteration.metrics import summarize
            report.run('experiment_metrics', lambda: summarize(directory,
                verified_metrics=report.value.get('metrics')))
        return
    fixed_report = ((getattr(args, 'reply_model_report', False) or getattr(args, 'metrics_report', False)) and args.gate == 'development'
        and experiment.spec_of(directory).get('dataset') == 'fixed_test')
    def completion():
        state = experiment.state_of(directory)
        if state.get('status') != 'finished':
            raise ConfigError('固定实验尚未完成；当前报告仅为进度')
        metrics = state.get('metrics', {})
        record_contract.validate_completion(directory, metrics)
        report.value['metrics'] = metrics
        return {'completion_passed': True, 'note': '只复核固定题单及逐题汇总，不执行开发晋级或生产采用'}
    def evidence():
        spec, metrics = gates.evidence(directory)
        record_contract.validate_completion(directory, experiment.state_of(directory).get('metrics', {}))
        decision = protocol.decide(metrics, 'development', spec['protocol'])
        report.value['metrics'] = metrics
        report.value['development_decision'] = decision
        if decision['verdict'] != 'merge_to_iteration_baseline':
            raise ConfigError(decision['reason'])
        return {'evidence_passed': True, 'note': '只核验开发证据；实际晋级仍由 promote 重新核验当前指针'}
    report.run('fixed_completion' if fixed_report else args.gate,
        completion if fixed_report else evidence)
    if getattr(args, 'reply_model_report', False):
        from src.iteration.reply_model_report import summarize
        report.run('reply_model_comparison', lambda: summarize(directory,
            verified_metrics=report.value.get('metrics')))
    if getattr(args, 'metrics_report', False):
        from src.iteration.metrics import summarize
        report.run('experiment_metrics', lambda: summarize(directory,
            verified_metrics=report.value.get('metrics')))


def check_data(args, report):
    from src.data import conversations
    from src.data import data_quality
    from src.data import import_coverage
    from src.iteration import versions
    overrides = {k: getattr(args, k) for k in
        ('context_gap_seconds', 'response_gap_seconds', 'reply_gap_seconds') if getattr(args, k) is not None}
    report.value['data_quality'] = {}
    for ref in args.data:
        def inspect(ref=ref):
            directory = versions.data_version_dir(ref)
            binding = None if args.import_coverage_only else data_quality.acceptance_binding(directory)
            result = (import_coverage.audit(directory) if args.import_coverage_only else
                data_quality.audit(directory,
                    segmentation=conversations.policy(**overrides) if overrides else None))
            report.value['data_quality'][ref] = result
            if binding is not None:
                if binding != data_quality.acceptance_binding(directory):
                    from src.infrastructure.config import ConfigError
                    raise ConfigError('数据内容或验收代码在检查过程中变化')
                result['acceptance_binding'] = binding
            data_quality.require_passed(result)
            return dict(data_ref=ref, passed=True)
        report.run('data:' + ref, inspect)


def check_judge_population(args, report):
    from src.data import judge_population
    from src.iteration import versions

    def inspect():
        result = judge_population.plan(versions.data_version_dir(args.data),
            versions.generator_dir(args.generator), development_start=args.development_start)
        report.value['judge_population'] = result
        if not result['feasible']:
            from src.infrastructure.config import ConfigError
            raise ConfigError('隔离后配额不足；仅保存人口容量，不创建数据或请求模型')
        return dict(feasible=True, data_version_created=False, model_requests=0)

    report.run('judge_population', inspect)


def check_materials(args, report):
    from src.infrastructure.config import ConfigError
    from src.iteration import material_compatibility, versions
    if args.question_answer_isolation:
        def isolation():
            value = material_compatibility.training_isolation(versions.data_version_dir(args.data),
                versions.generator_dir(args.generator), policy=getattr(args, 'isolation_policy',
                    material_compatibility.QUESTION_ANSWER_POLICY))
            report.value['question_answer_isolation'] = value
            if not value['passed']:
                raise ConfigError('训练/评测边界存在题答重合；详见 blocking_comparisons 和 conflicts')
            return '训练复用允许；未见跨评测边界的题答重合；正式训练仍须认证材料并冻结许可'
        report.run('question_answer_isolation', isolation)
        return
    if args.generation_source:
        from src.iteration import gbdt_evidence, generation_reuse, pack_transport, runtime
        def inventory():
            with pack_transport.archived_gbdt_paths(gbdt_evidence, runtime):
                value = generation_reuse.inventory(args.data, args.generator,
                    args.generation_source, args.reference_pack)
            report.value['generation_inventory'] = value
            return value
        report.run('fixed_generation_inventory', inventory)
        return
    def inspect():
        value = material_compatibility.inspect(versions.data_version_dir(args.data),
            versions.judge_dir(args.judge)['dir'], versions.generator_dir(args.generator))
        report.value['material_compatibility'] = value
        if value['source_conflicts']:
            raise ConfigError('学习来源与新版开发用途冲突；详见 material_compatibility.summary')
        return '来源记录未见冲突；不替代模型重建和正式实验保护'
    report.run('material_source_compatibility', inspect)
    if args.reconstruct:
        from src.iteration import gbdt_evidence, pack_transport, runtime
        from src.iteration.materials import validation
        def reconstruct():
            with pack_transport.archived_gbdt_paths(gbdt_evidence, runtime):
                return validation.require_materials(args.data,
                    [versions.judge_dir(args.judge)['dir'], versions.generator_dir(args.generator)])
        report.run('material_reconstruction', reconstruct)


def check_dashboard(args, report):
    from src.dashboard.diagnostics import inspect, inspect_access
    from src.iteration import versions
    if args.base_url:
        report.run('dashboard_access', lambda: inspect_access(args.base_url, args.instance, args.share,
                                                             download=args.download))
        return
    report.run('dashboard_render', lambda: inspect(versions.PRIVATE))


def check_retrieval(args, report):
    from src.iteration import retrieval_compare
    from src.iteration.retrieval_profile import inspect
    if args.candidate_terms:
        preparation_options = ({'preparation_reference': args.preparation_reference}
                               if args.preparation_reference else {})
        if args.full_history:
            preparation_options['full_history'] = True
        if args.retrieval_detail:
            preparation_options['retrieval_detail'] = args.retrieval_detail
        if args.workers != 1:
            preparation_options['workers'] = args.workers
        if report.run('candidate_term_retrieval_profile', lambda: inspect(
                args.instance, args.exp, cases=args.cases, repeats=args.repeats, candidate_terms=True,
                **preparation_options)):
            result = report.value['checks'][-1]['detail']
            if result.get('equivalent') is not True:
                report.failure('retrieval_equivalence', RuntimeError('candidate term reads are not equivalent'))
            if args.compare_output:
                from src.infrastructure.storage import write_once_json
                report.run('retrieval_profile_output', lambda: write_once_json(Path(args.compare_output), result))
        return
    if not report.run('retrieval_three_way_compare', lambda: retrieval_compare.compare(
            args.instance, args.exp, cases=args.cases,
            baseline_runtime=args.baseline_runtime, output=args.compare_output)):
        return
    # 对比完成但不等价 = 校验失败：必须让入口整体失败，不能让下游 profile 盖过。
    compare_result = report.value['checks'][-1]['detail']
    if compare_result.get('equivalent') is not True:
        mismatches = compare_result.get('mismatches') or []
        report.failure('retrieval_equivalence', RuntimeError(
            f'三方检索对比不等价：{len(mismatches)} 处差异，首条={mismatches[:1]}'))
        return
    if not report.run('frozen_retrieval_profile', lambda: inspect(args.instance, args.exp,
            cases=args.cases, repeats=args.repeats, materials=args.materials)):
        return
    if args.materials:
        result = report.value['checks'][-1]['detail']['materials']
        if result['status'] == 'failed':
            report.failure('material_reuse', RuntimeError(result['error']))
        else:
            report.run('material_reuse', lambda: result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', help='可选 JSON 报告路径（不可覆盖既有文件）')
    sub = parser.add_subparsers(dest='mode', required=True)
    fewshot = sub.add_parser('fewshot-recall', help='离线重放已保存线上检索，诊断示例资格、覆盖和排名')
    fewshot.add_argument('--instance', required=True)
    fewshot.add_argument('--generator', required=True)
    fewshot_source = fewshot.add_mutually_exclusive_group(required=True)
    fewshot_source.add_argument('--source-trace')
    fewshot_source.add_argument('--saved-inputs')
    fewshot.add_argument('--case-id')
    fewshot.add_argument('--data-ref')
    fewshot.add_argument('--sent-replies', help='已确认发送记录 JSON，与原运行绑定一致')
    fewshot.add_argument('--example-ids', nargs='+', required=True)
    fewshot.add_argument('--trace-dir', required=True)
    transport = sub.add_parser('codex-transport', help='Codex 传输检查；--live 或 --live-writer 发公共探针')
    transport_mode = transport.add_mutually_exclusive_group()
    transport_mode.add_argument('--live', action='store_true')
    transport_mode.add_argument('--rate-limits', action='store_true',
                                help='只读账号限流窗口，不发模型请求，不证明生产恢复')
    transport_mode.add_argument('--live-writer', action='store_true', help='用写稿客户端发送一条无聊天数据的公开探针')
    transport.add_argument('--model', default='gpt-5.6-luna')
    transport.add_argument('--timeout-seconds', type=float, default=180)
    generation = sub.add_parser('llm-transport', help='生成连接诊断；HEAD 不带密钥，--live 每模型/路径仅发一次公共探针')
    generation.add_argument('--instance', required=True)
    generation.add_argument('--exp', required=True)
    generation.add_argument('--route', choices=['configured', 'direct', 'both'], default='configured')
    generation.add_argument('--live', action='store_true')
    generation.add_argument('--timeout-seconds', type=float, default=15)
    code = sub.add_parser('code', help='改框架后：规则、文档及所选回归；公开发布检查按需启用')
    scope = code.add_mutually_exclusive_group()
    scope.add_argument('--staged', action='store_true')
    scope.add_argument('--history', action='store_true', help='显式检查公开发布边界及 Git 历史')
    code.add_argument('--public', action='store_true', help='公开发布时检查导出边界')
    tests = code.add_mutually_exclusive_group()
    tests.add_argument('--tests', nargs='+', help='相关测试文件；省略不运行 pytest')
    tests.add_argument('--full', action='store_true', help='运行全部离线回归')
    code.add_argument('--demo-output', help='另运行合成演示；输出目录须为空')
    code.add_argument('--ranking-profile', action='store_true',
                      help='离线比较参考稳定排序与当前排序内核；合成输入，不代表实验整体速度')
    code.add_argument('--eligibility-profile', action='store_true',
                      help='离线交替比较 SQLite 资格缓存的冷/热两路耗时；不代表实验整体速度')
    code.add_argument('--eligibility-repeats', type=int, default=5,
                      help='每组资格缓存对照的重复次数（默认 5）；仅用于离线微基准')
    inference = sub.add_parser('inference', help='只读加载已有评分资产并合成预测；不训练、不请求、不核验来源证明')
    inference.add_argument('--kind', required=True,
                           choices=('judge-gbdt', 'fewshot-xgboost', 'judge-embedding'))
    inference.add_argument('--model', required=True, type=Path)
    wiki = sub.add_parser('wiki', help='核对 Wiki 批次产物及已知转发称呼归属问题；不生成事实')
    wiki.add_argument('--batch', action='append', required=True, type=Path)
    wiki.add_argument('--require-complete', action='store_true', help='批次仍有未完成任务时检查失败')
    wiki.add_argument('--catalog', type=Path, help='同时核对已交付对象正文及 JSON、XML、离线卡片')
    selection = sub.add_parser('wiki-selection', help='离线对比冻结 Wiki 选材与共享索引；不请求模型、不改冻结产物')
    selection.add_argument('--batch', required=True, type=Path)
    selection.add_argument('--jobs', type=int, default=1)
    judge_pack = sub.add_parser('judge-pack', help='只读核验已有正式包的来源和生成证明；不重建、不请求')
    judge_pack.add_argument('--instance', required=True)
    judge_pack.add_argument('--pack', required=True)
    judge_pack.add_argument('--dataset', choices=['development', 'fixed_test'], default='development')
    judge = sub.add_parser('judge', help='开发轮材料和已存观察；不创建评测、不请求、不切基线')
    judge.add_argument('--instance', required=True)
    judge.add_argument('--pack', required=True)
    judge.add_argument('--baseline', help='默认当前开发 Judge；显式指定可核验待迁移对照')
    judge.add_argument('--candidate', required=True)
    judge.add_argument('--saved-draw-manifest')
    exp = sub.add_parser('experiment', help='复核已完成正式开发实验及分层门槛')
    exp.add_argument('--instance', required=True)
    exp.add_argument('--exp', help='正式开发实验 ID；省略则检查实例历史结果登记')
    exp.add_argument('--gate', choices=['development', 'fixed-entry', 'evidence'], default='development')
    exp.add_argument('--selected-proposal', type=Path,
                     help='--gate evidence 同时核对候选来自所选联合特征方案；不训练、不评测')
    exp.add_argument('--native-preflight', action='store_true',
                     help='--gate evidence 仅诊断归档环境的两侧 GBDT 加载；不核验来源或结果')
    exp.add_argument('--evidence-timeout-seconds', type=int,
                     help='证据/固定准入的子进程时限；超时保留周期堆栈，不重跑评测')
    exp.add_argument('--reply-model-report', action='store_true',
                     help='附加群/私回复模型质量和耗时汇总；区分真实调用与缓存历史，不改变晋级门槛')
    exp.add_argument('--metrics-report', action='store_true',
                     help='附加通用逐题 Gen/Judge 耗时、缓存前证据、群/私质量和失败损耗；仅读保存记录')
    data = sub.add_parser('data', help='只读检查数据来源、会话切分及用途隔离；只输出聚合统计')
    data.add_argument('--instance', required=True)
    data.add_argument('--data', nargs='+', required=True)
    data.add_argument('--import-coverage-only', action='store_true',
                      help='只核对冻结导出清单到消息归档的全类型覆盖，不重复样本检查')
    for name in ('context-gap-seconds', 'response-gap-seconds', 'reply-gap-seconds'):
        data.add_argument('--' + name, type=int, help='覆盖审计阈值，不修改冻结数据')
    population = sub.add_parser('judge-population', help='离线规划新 Gen 的隔离训练/开发人口；不创建版本或请求模型')
    population.add_argument('--instance', required=True)
    population.add_argument('--data', required=True)
    population.add_argument('--generator', required=True)
    population.add_argument('--development-start', required=True, type=int)
    materials = sub.add_parser('materials', help='数据变更后的已绑定学习来源诊断；不授权评测')
    materials.add_argument('--instance', required=True)
    materials.add_argument('--data', required=True)
    materials.add_argument('--judge')
    materials.add_argument('--generator', required=True)
    materials.add_argument('--question-answer-isolation', action='store_true',
                           help='检查新 Judge 训练原人口与 Gen/teacher 的实际题答重合，不按日期推断泄漏')
    materials.add_argument('--isolation-policy', default='question_answer_disjoint_v1',
                           choices=['question_answer_disjoint_v1', 'source_question_answer_disjoint_v1'],
                           help='显式选择全文题目或原始问答事件隔离；不改变 Data')
    materials.add_argument('--generation-source', help='只读认证已有固定 Gen 实验的成功生成实录；不创建目标 receipt')
    materials.add_argument('--reference-pack', help='--generation-source 所沿用的原固定 Judge 包')
    materials.add_argument('--reconstruct', action='store_true',
                           help='同时使用正式运行器的保护重建材料；无模型请求')
    dashboard = sub.add_parser('dashboard', help='只读分析首页及实时接口渲染耗时、体积与调用热点')
    dashboard.add_argument('--instance', required=True)
    dashboard.add_argument('--base-url', help='只读检查部署后的匿名拒绝及登录访问；远程必须为 HTTPS')
    dashboard.add_argument('--share', nargs='+', default=[], help='需核验页面及 XML 下载的 Share 版本')
    dashboard.add_argument('--download', choices=['knowledge.json', 'wiki.xml'], default='knowledge.json',
                           help='Share 下载文件；XML 快照使用 wiki.xml')
    retrieval = sub.add_parser('retrieval', help='离线三方对比：归档旧基准 vs 当前树内存/索引召回；无模型请求、无实验写入')
    retrieval.add_argument('--instance', required=True)
    retrieval.add_argument('--exp', required=True)
    retrieval.add_argument('--cases', type=int, default=3)
    retrieval.add_argument('--repeats', type=int, default=1)
    retrieval.add_argument('--workers', type=int, choices=range(1, 17), default=1,
                           help='词项批次测速并发数；大于 1 时按每题双侧各两路召回计入总墙钟')
    retrieval.add_argument('--materials', action='store_true', help='附加跨上下文材料校验凭据复用耗时')
    retrieval.add_argument('--candidate-terms', action='store_true',
                           help='同一冻结索引上交替测量候选词项优化前后，核对完整行、trace 和渲染')
    retrieval.add_argument('--preparation-reference', help='复用既有离线报告，对比独立进程准备耗时及完整输出')
    retrieval.add_argument('--full-history', action='store_true',
                           help='复用准备池，对全部合格历史规则排序；仅诊断上游候选覆盖与耗时，不请求模型')
    retrieval.add_argument('--retrieval-detail', choices=('calls', 'timing'),
                           help='复用既有全历史对照输出，分题测完整调用热点或无 profiler 耗时；跳过旧词项 A/B')
    retrieval.add_argument('--baseline-runtime', help='认证归档 runtime 名或路径（旧基准，默认 a5118947 归档）')
    retrieval.add_argument('--output', dest='compare_output', help='三方对比完整数据落盘路径（默认 '
                           'instances/<instance>/analysis/retrieval-compare-<日期>.json；不可覆盖）')
    args = parser.parse_args(argv)
    if args.mode == 'retrieval' and args.workers != 1 and (
            not args.candidate_terms or args.retrieval_detail or args.full_history):
        parser.error('--workers 大于 1 只用于 --candidate-terms 独立批次测速')
    if args.mode == 'retrieval' and args.candidate_terms and (args.materials or args.baseline_runtime):
        parser.error('--candidate-terms 不与 --materials 或 --baseline-runtime 组合')
    if args.mode == 'retrieval' and args.preparation_reference and not args.candidate_terms:
        parser.error('--preparation-reference 需要 --candidate-terms')
    if args.mode == 'retrieval' and args.full_history and not args.candidate_terms:
        parser.error('--full-history 需要 --candidate-terms')
    if args.mode == 'retrieval' and args.retrieval_detail and not (
            args.candidate_terms and args.preparation_reference):
        parser.error('--retrieval-detail 需要 --candidate-terms 与 --preparation-reference')
    if args.mode == 'materials':
        if args.question_answer_isolation and (args.judge or args.generation_source or
                args.reference_pack or args.reconstruct):
            parser.error('题答隔离诊断不与其它材料模式组合')
        if bool(args.generation_source) != bool(args.reference_pack):
            parser.error('--generation-source 与 --reference-pack 必须同时指定')
        if args.generation_source and (args.judge or args.reconstruct):
            parser.error('固定生成盘点不与 --judge 或 --reconstruct 组合')
        if not args.question_answer_isolation and not args.generation_source and not args.judge:
            parser.error('学习来源诊断需要 --judge')
    if args.mode == 'experiment' and args.gate == 'fixed-entry' and not args.exp:
        parser.error('--gate fixed-entry 需要 --exp 正式开发实验 ID')
    if args.mode == 'experiment' and args.gate in ('evidence', 'fixed-entry'):
        if not args.exp:
            parser.error('--gate evidence 需要 --exp 正式开发实验 ID')
        if args.reply_model_report:
            parser.error('证据/固定准入不支持 --reply-model-report；使用 --metrics-report')
    if args.mode == 'experiment' and args.selected_proposal and args.gate != 'evidence':
        parser.error('--selected-proposal 只适用于 --gate evidence')
    if args.mode == 'experiment' and args.evidence_timeout_seconds is not None and (
            args.gate not in ('evidence', 'fixed-entry') or args.evidence_timeout_seconds <= 0):
        parser.error('--evidence-timeout-seconds 需要证据/固定准入核验且为正整数')
    if args.mode == 'experiment' and args.native_preflight and (args.gate != 'evidence'
            or args.selected_proposal or args.metrics_report or args.reply_model_report):
        parser.error('--native-preflight 只适用于 --gate evidence，不能与来源或指标核验组合')
    if args.output and Path(args.output).exists():
        parser.error('报告已存在；使用新路径，禁止覆盖历史产物')
    report = Report(args.mode)
    if args.mode == 'code':
        check_code(args, report)
    elif args.mode == 'inference':
        check_inference(args, report)
        report.value.update(evaluation_started=False, model_requests_prohibited=True,
                            training_started=False, project_case_count=0)
    elif args.mode == 'wiki':
        from src.share.wiki.wiki_delivery import require_valid
        with offline():
            report.run('wiki_artifacts', lambda: require_valid(args.batch,
                require_complete=args.require_complete, catalog=args.catalog))
        report.value.update(evaluation_started=False, model_requests_prohibited=True)
    elif args.mode == 'wiki-selection':
        from src.share.wiki.wiki_selection import check_batch
        with offline():
            report.run('wiki_selection_equivalence', lambda: check_batch(args.batch, args.jobs))
        report.value.update(evaluation_started=False, model_requests_prohibited=True)
    elif args.mode == 'codex-transport':
        from src.judge import codex_transport
        if args.live_writer:
            from src.generator import codex_writer
            report.run('codex_writer', lambda: codex_writer.probe(args.model, args.timeout_seconds))
        elif args.rate_limits:
            report.run('codex_account_rate_limits', lambda: codex_transport.read_rate_limits(
                timeout_seconds=args.timeout_seconds))
        else:
            report.run('codex_http_transport', lambda: codex_transport.probe(args.model,
                timeout_seconds=args.timeout_seconds) if args.live else
                codex_transport.provider_config({'layers': []}))
        report.value.update(evaluation_started=False, model_requests_prohibited=not (args.live or args.live_writer),
                            project_case_count=0)
    elif args.mode == 'llm-transport':
        from src.iteration import generation_transport
        if report.run('generation_connection', lambda: generation_transport.probe_experiment(
                args.instance, args.exp, route=args.route, live=args.live,
                timeout_seconds=args.timeout_seconds)):
            if not report.value['checks'][-1]['detail']['healthy']:
                report.failure('generation_connection_health', RuntimeError('生成连接探针失败；禁止盲目续跑'))
        report.value.update(evaluation_started=False, model_requests_prohibited=not args.live,
                            project_case_count=0)
    else:
        from src.iteration import versions
        from src.infrastructure.config import ConfigError
        before = None
        try:
            versions.switch_instance(args.instance)
            before = versions.POINTERS_PATH.read_bytes()
            with offline():
                if args.mode == 'fewshot-recall':
                    from src.iteration.fewshot_diagnostics import inspect
                    report.run('fewshot_recall', lambda: inspect(args.instance, args.generator,
                        args.source_trace, args.example_ids, args.trace_dir,
                        saved_inputs=args.saved_inputs, case_id=args.case_id,
                        data_ref=args.data_ref, sent_replies=args.sent_replies))
                else:
                    {'judge': check_judge, 'judge-pack': check_judge_pack,
                     'experiment': check_experiment, 'data': check_data,
                     'judge-population': check_judge_population,
                     'materials': check_materials, 'dashboard': check_dashboard,
                     'retrieval': check_retrieval}[args.mode](args, report)
        except Exception as exc:
            report.failure('validation_setup', exc)
        finally:
            if before is not None:
                def unchanged():
                    if versions.POINTERS_PATH.read_bytes() != before:
                        raise ConfigError('校验期间基线指针发生变化，请重试')
                    return True
                report.run('unchanged_pointers', unchanged)
        report.value.update(evaluation_started=False, model_requests_prohibited=True)
    value = report.finish()
    if args.output:
        from src.infrastructure.storage import write_once_json
        write_once_json(Path(args.output), value)
    print(json.dumps(value, ensure_ascii=False, indent=2))
    return int(value['status'] != 'passed')


if __name__ == '__main__':
    raise SystemExit(main())
