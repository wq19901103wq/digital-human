"""Read-only development evidence audit in its authenticated frozen executor."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext, redirect_stdout
import faulthandler
import hashlib
from importlib import import_module
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch


def audit(directory, *, selected_proposal=None, timeout_seconds=900, native_preflight=False,
          fixed_entry=False):
    from dotenv import dotenv_values
    from src.infrastructure.config import ConfigError, ROOT
    argv = [sys.executable, '-B', '-X', 'faulthandler', str(Path(__file__).resolve()),
            '--worker', str(Path(directory).resolve())]
    if native_preflight:
        if selected_proposal is not None or fixed_entry:
            raise ConfigError('原生加载预检不核验所选方案来源；请单独执行正式证据核验')
        argv.append('--native-preflight')
    if fixed_entry:
        argv.append('--fixed-entry')
    if selected_proposal is not None:
        argv.extend(['--selected-proposal', str(Path(selected_proposal).resolve())])
    connection_env = {name: value for name, value in dotenv_values(
        Path(os.environ.get('DH_ENV_FILE', str(ROOT / '.env')))).items() if value is not None}
    try:
        result = subprocess.run(argv, cwd=ROOT, text=True, capture_output=True,
            env={**connection_env, **os.environ, 'PYTHONDONTWRITEBYTECODE': '1'}, timeout=timeout_seconds)
    except subprocess.TimeoutExpired as exc:
        detail = exc.stderr or ''
        if isinstance(detail, bytes):
            detail = detail.decode('utf-8', errors='replace')
        raise ConfigError(f'归档证据核验超时（{timeout_seconds}s）；不重跑评测' +
            ('\n' + detail.strip() if detail.strip() else '')) from exc
    if result.returncode:
        raise ConfigError(f'归档证据核验失败（exit={result.returncode}）：' +
            (result.stderr.strip() or '子进程未返回错误详情；证据仍未核实'))
    value = json.loads(result.stdout)
    if native_preflight:
        if (value.get('native_preflight_passed') is not True or any(value.get(name) is not False for name in
                ('evidence_passed', 'source_provenance_verified', 'training_started', 'evaluation_started'))
                or 'metrics' in value or 'development_decision' in value):
            raise ConfigError('归档原生加载预检没有返回有效诊断结果')
    elif value.get('evidence_passed') is not True:
        raise ConfigError('归档证据核验没有返回通过凭据')
    if fixed_entry and (not isinstance(value.get('fixed_entry'), dict)
            or type(value['fixed_entry'].get('eligible')) is not bool):
        raise ConfigError('归档固定准入核验没有返回有效判定')
    return value


def _authentication():
    path = Path(__file__).with_name('runtime_auth.py')
    spec = importlib.util.spec_from_file_location('_evidence_audit_auth', path)
    module = importlib.util.module_from_spec(spec)
    exec(compile(path.read_bytes(), str(path), 'exec'), module.__dict__)
    return module


def _archive(directory):
    record = json.loads((directory / 'runtime.json').read_text())
    ref = record.get('ref')
    if (record.get('schema') != 1 or not isinstance(ref, str) or len(ref) != 64
            or any(character not in '0123456789abcdef' for character in ref)):
        raise ValueError('invalid frozen runtime descriptor')
    archive = directory.parent.parent / 'runtimes' / ref
    if hashlib.sha256((archive / 'manifest.json').read_bytes()).hexdigest() != record.get('manifest_sha256'):
        raise ValueError('runtime manifest changed')
    return archive, record


@contextmanager
def _offline():
    from src.judge.corrected import CodexJudgeClient
    from src.llm import ChatClient
    def forbidden(*args, **kwargs):
        raise RuntimeError('归档证据核验禁止模型请求；不重跑实验或补齐缺失证据')
    with patch.object(CodexJudgeClient, 'run', forbidden), patch.object(ChatClient, 'chat', forbidden), \
            patch.object(ChatClient, '_send', forbidden):
        yield


def _require_archived_imports(archive):
    for name, module in tuple(sys.modules.items()):
        if name == 'src' or name.startswith('src.'):
            path = getattr(module, '__file__', None)
            if path is None or not Path(path).resolve().is_relative_to(archive):
                raise RuntimeError(f'evidence audit imported non-archived code: {name}')


def _native_preflight(directory, manifest):
    import numpy as np
    from src.iteration import versions
    from src.iteration.materials.seals import RunSeal
    print('frozen native preflight: importing evidence dependencies', file=sys.stderr, flush=True)
    import_module('src.iteration.training_evidence')
    import_module('src.iteration.gbdt_evidence')
    if 'src/iteration/identity_training_evidence.py' in manifest['files']:
        import_module('src.iteration.identity_training_evidence')
    from src.judge.gbdt import GBDTScorer
    spec = json.loads((directory / 'spec.json').read_text())
    if spec['kind'] != 'judge_eval':
        raise ValueError('原生加载预检只支持已有 Judge 比较')
    models = []
    for side in ('baseline', 'candidate'):
        ref = spec[side + '_ref']
        info = versions.judge_dir(ref)
        filename = info['config'].get('scorer_file')
        if (info['config'].get('decision_policy') != 'gbdt_only' or not isinstance(filename, str)
                or Path(filename).name != filename or filename in ('', '.', '..')):
            raise ValueError('原生加载预检需要冻结的 GBDT 资产')
        path = info['dir'] / filename
        seal = RunSeal([info['dir']])
        document = path.read_bytes()
        checksum = hashlib.sha256(document).hexdigest()
        if checksum != info['config']['assets'].get(filename):
            raise ValueError(f'{side} scorer asset changed')
        print(f'frozen native preflight: loading {side} {ref} sha256={checksum}',
              file=sys.stderr, flush=True)
        scorer = GBDTScorer(json.loads(document))
        values = np.asarray(scorer.score(np.zeros((2, scorer.dimensions))))
        if values.shape != (2,) or not np.isfinite(values).all():
            raise ValueError('原生加载预检返回无效预测')
        seal.check()
        models.append(dict(side=side, ref=ref, model_sha256=checksum, predictions=2))
        print(f'frozen native preflight: passed {side} {ref}', file=sys.stderr, flush=True)
    return dict(native_preflight_passed=True, evidence_passed=False, models=models,
        source_provenance_verified=False, training_started=False, performance_claim=False,
        note='仅认证归档环境下的加载诊断；未重建来源、不核验公平性、不生成淘汰或晋级结论')


def _verified_audit(directory, archive, descriptor, manifest, selected_proposal, native_preflight=False,
                    fixed_entry=False):
    config_name = ('src.infrastructure.config' if 'src/infrastructure/config.py' in manifest['files']
                   else 'src.config')
    ConfigError = import_module(config_name).ConfigError
    from src.iteration import experiment, gates, protocol, record_contract, runtime, versions
    from src.iteration.materials.seals import RunSeal
    if runtime.environment() != manifest['environment']:
        raise ConfigError('runtime interpreter or dependency versions changed; use the pinned environment')
    versions.switch_instance(directory.parent.parent.name)
    files = [versions.POINTERS_PATH]
    if selected_proposal is not None:
        files.append(selected_proposal)
    seal = RunSeal([directory, archive], files)
    _require_archived_imports(archive)
    with _offline():
        if native_preflight:
            value = _native_preflight(directory, manifest)
            _require_archived_imports(archive)
            seal.check()
            return dict(schema=1, executor='authenticated_frozen_runtime', runtime=descriptor,
                environment_verified=True, evaluation_started=False, model_requests_prohibited=True,
                **value)
        from src.iteration.materials import validation
        print('frozen evidence: original evidence gate with authenticated material reuse',
            file=sys.stderr, flush=True)
        entry = None
        with validation.verified_materials():
            if fixed_entry:
                spec = experiment.spec_of(directory)
                print('frozen evidence: original fixed-entry gate', file=sys.stderr, flush=True)
                # This gate authenticates the direct comparison itself. Do not
                # run the full evidence/provenance walk a second time here.
                entry = gates.fixed_entry(spec['kind'], spec['data_ref'], spec['baseline_ref'],
                    spec['candidate_ref'], spec['protocol'], judge_ref=spec.get('judge_ref'),
                    development_pack=spec.get('pack_ref'), evidence_id=directory.name)
                metrics = experiment.state_of(directory)['metrics']
            else:
                spec, metrics = gates.evidence(directory)
        print('frozen evidence: completion contract', file=sys.stderr, flush=True)
        record_contract.validate_completion(directory, experiment.state_of(directory).get('metrics', {}))
        decision = protocol.decide(metrics, 'development', spec['protocol'])
        selection = {name: spec[name] for name in
            ('kind', 'dataset', 'data_ref', 'baseline_ref', 'candidate_ref')}
        if 'pack_ref' in spec:
            selection['pack_ref'] = spec['pack_ref']
        if selected_proposal is not None:
            print('frozen evidence: selected proposal binding', file=sys.stderr, flush=True)
            if spec['kind'] != 'judge_eval':
                raise ConfigError('所选特征方案核验只支持 Judge 开发比较')
            from src.iteration import identity_training_evidence
            candidate = versions.judge_dir(spec['candidate_ref'])['dir']
            study = identity_training_evidence.candidate_study(candidate)
            proposal = json.loads(selected_proposal.read_text())
            if proposal != json.loads((study / 'proposal.json').read_text()):
                raise ConfigError('已存比较候选不属于所选特征方案')
            selection.update(selected_proposal_matches=True, training_study=study.name,
                proposal_sha256=hashlib.sha256(selected_proposal.read_bytes()).hexdigest(),
                feature_channel=versions.judge_dir(spec['candidate_ref'])['config']['feature_channel'])
        _require_archived_imports(archive)
        print('frozen evidence: unchanged inputs', file=sys.stderr, flush=True)
        seal.check()
    return dict(schema=1, evidence_passed=True, executor='authenticated_frozen_runtime',
        runtime=descriptor, environment_verified=True, selection=selection, metrics=metrics,
        development_decision=decision, evaluation_started=False, model_requests_prohibited=True,
        **({'fixed_entry': entry} if entry is not None else {}),
        note='只读复核原始证据；证据通过不等于晋级通过，不更新指针或替代正式采用核验')


def _worker(directory, selected_proposal=None, native_preflight=False, fixed_entry=False):
    directory = Path(directory).resolve()
    if directory.parent.name != 'experiments' or not (directory / 'runtime.json').is_file():
        raise ValueError('需要有冻结执行器的正式实验目录')
    if any(name == 'src' or name.startswith('src.') for name in sys.modules):
        raise RuntimeError('frozen evidence audit requires an isolated worker')
    archive, descriptor = _archive(directory)
    authentication = _authentication()
    manifest = authentication.authenticate(archive)
    print('frozen evidence: archive authenticated', file=sys.stderr, flush=True)
    os.environ.update(DH_INSTANCES_ROOT=str(directory.parent.parent.parent),
        DH_INSTANCE=directory.parent.parent.name, DH_ENV_FILE=os.devnull,
        DH_SETTINGS_FILE=str(archive / 'settings.snapshot.yaml'))
    sys.path.insert(0, str(archive))
    os.chdir(archive)
    with authentication.source_only_imports(archive), redirect_stdout(sys.stderr):
        config_name = ('src.infrastructure.config' if 'src/infrastructure/config.py' in manifest['files']
                       else 'src.config')
        config = import_module(config_name)
        def progress(path, size, event):
            print(f'frozen evidence: streaming sha256 {event} {path.name} bytes={size}',
                file=sys.stderr, flush=True)
        with authentication.reusable_file_digests(config, progress=progress) as digests:
            source_scope = nullcontext([])
            pool_scope = lambda loaded: nullcontext({})
            index_scope = nullcontext([])
            if not native_preflight and 'src/generator/disk_history.py' in manifest['files']:
                source_name = ('src.data.history.sources' if 'src/data/history/sources.py' in manifest['files']
                               else 'src.history.sources')
                sources = import_module(source_name)
                storage = import_module('src.generator.disk_history')
                training_evidence = import_module('src.iteration.training_evidence')
                _require_archived_imports(archive)
                def source_progress(path, event):
                    print(f'frozen evidence: indexed history {event} {path.name}',
                        file=sys.stderr, flush=True)
                source_scope = authentication.indexed_history_sources(sources, storage,
                    progress=source_progress)
                pool_scope = lambda loaded: authentication.indexed_evidence_lines(
                    training_evidence, storage, loaded)
                def index_progress(path, event, seconds):
                    print(f'frozen evidence: bounded index build {event} {path.name} '
                        f'cache_kib=8192 seconds={seconds}', file=sys.stderr, flush=True)
                index_scope = authentication.bounded_index_builds(storage, progress=index_progress)
            with index_scope as builds, source_scope as loaded, pool_scope(loaded) as readers:
                value = _verified_audit(directory, archive, descriptor, manifest,
                    selected_proposal, native_preflight, fixed_entry)
                value['history_source_storage'] = dict(
                    indexed_directories=[str(subject.directory) for subject in loaded],
                    indexed_pools=[str(path) for path in readers],
                    executor='authenticated_frozen_runtime', source_guards_unchanged=True,
                    message_fields='deferred_offset_reads',
                    message_window_rows=authentication._MESSAGE_WINDOW_ROWS,
                    message_window_capacity=authentication._MESSAGE_WINDOW_CAPACITY)
                value['index_build_storage'] = dict(builds=builds, cache_kib=8192,
                    archived_builder_and_publication_checks_unchanged=True)
        value['file_digest_reuse'] = digests.summary()
        return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', required=True, type=Path)
    parser.add_argument('--selected-proposal', type=Path)
    parser.add_argument('--native-preflight', action='store_true')
    parser.add_argument('--fixed-entry', action='store_true')
    args = parser.parse_args(argv)
    if args.native_preflight and (args.selected_proposal or args.fixed_entry):
        parser.error('--native-preflight 不能与来源或固定准入核验组合')
    faulthandler.enable()
    faulthandler.dump_traceback_later(30, repeat=True)
    try:
        value = _worker(args.worker, args.selected_proposal, args.native_preflight, args.fixed_entry)
    except Exception as exc:
        print(f'{type(exc).__name__}: {exc}', file=sys.stderr)
        return 1
    finally:
        faulthandler.cancel_dump_traceback_later()
    print(json.dumps(value, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
