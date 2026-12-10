"""Reusable generation and feature stages with source-checked checkpoints."""
from __future__ import annotations
from threading import local
from src.infrastructure import cache
from src.infrastructure import tracing
from src.infrastructure.config import ConfigError
from src.infrastructure.config import load_settings
from ..generator.generator import GenerationConstraints, ReplyGenerator
from ..llm import build_clients
from ..judge import lr_retrain as lr, corrected_v1 as rt
from ..judge.corrected import CodexJudgeClient
from . import versions
from .parallel import completed_map
from src.infrastructure.storage import write_json
from src.infrastructure.storage import read_json as read
from .task_state import update as status
from .training_evidence import checkpoint


class FeatureEnvironmentUnavailable(ConfigError):
    pass


def _feature_environment_unavailable(exc):
    if isinstance(exc, PermissionError):
        return True
    message = str(exc).lower()
    if isinstance(exc, RuntimeError) and message.startswith('codex configuration preflight exited during '):
        return True
    return (isinstance(exc, RuntimeError)
            and message.startswith('codex judge 执行失败（exit ')
            and 'failed to initialize in-process app-server client' in message
            and any(reason in message for reason in ('operation not permitted', 'permission denied')))


def check_generations(value, cases, identity):
    if value['identity'] != identity:
        raise ConfigError('生成检查点输入已变化')
    by_id = {c['case_id']: c for c in cases}
    for key, entry in value['entries'].items():
        if key not in by_id or entry['input_sha256'] != cache.digest(by_id[key]):
            raise ConfigError('训练题内容或来源已变化')
        if entry['status'] == 'ok':
            if ReplyGenerator._validate({'replies': entry['replies']}, True) is None:
                raise ConfigError('保存的训练 AI 回复无效')
            if entry['output_sha256'] != cache.digest(entry['replies']):
                raise ConfigError('保存的训练 AI 回复被修改')

def generate(directory, spec, snapshot, workers, limit=0):
    from .training_selection import load as load_selection
    cases = snapshot['cases']
    from .materials import validation
    seal = validation.verify_generation(spec, cases)
    identity = cache.digest(spec)
    path = directory / 'generations.json'
    value = read(path) if path.exists() else {'identity': identity, 'entries': {}}
    check_generations(value, cases, identity)
    selection = load_selection(directory, spec, cases, value)
    excluded = set(selection['excluded']) if selection else set()
    selected = cases[:limit] if limit else cases
    pending = [c for c in selected if c['case_id'] not in excluded
               and value['entries'].get(c['case_id'], {}).get('status') != 'ok']
    tls, settings = local(), load_settings()
    gen = versions.load_generator(spec['generator_ref'])

    def one(case):
        seal.check()
        trace = tracing.CaseTrace(directory, case, spec)
        entry = {'input_sha256': cache.digest(case), 'trace_ref': trace.ref}
        try:
            if not hasattr(tls, 'generator'):
                tls.generator = ReplyGenerator(settings, gen['config'], build_clients(settings, gen['config']['llm']),
                    prompt_root=gen['dir'], pool_path=versions.data_version_dir(spec['data_ref']) / 'fewshot_pool.jsonl')
            excluded = snapshot['retrieval_excluded_ids_by_chat'][case['source_message_id'].rpartition(':')[0]]
            constraints = GenerationConstraints(frozenset(excluded), seal.check,
                getattr(seal, 'generation_permits', {}).get(case['case_id']))
            with trace.operation('generation', 'training', 0, {'excluded_ids_sha256': cache.digest(excluded)}) as op:
                result = tls.generator.generate(case, constraints=constraints)
                op['result'] = result
            entry.update(status='ok', replies=result['replies'], output_sha256=cache.digest(result['replies']))
        except ConfigError:
            trace.finish('interrupted')
            raise
        except Exception as exc:
            entry.update(status='failed', error=f'{type(exc).__name__}: {exc}'[:1200])
        except BaseException:
            trace.finish('interrupted')
            raise
        seal.check()
        trace.finish(entry['status'])
        return case['case_id'], entry

    _run_pending(directory, 'generating', cases, pending, value, path, one, seal, workers)
    return value


def train_features(directory, spec, rows, workers, limit, *, case_ids=None):
    from .materials import validation
    from .materials.seals import runtime_inputs
    from .training_checkpoint import CheckpointSeal, verified_checkpoint
    previous = CheckpointSeal(directory)
    try:
        value, seal = verified_checkpoint(directory, spec, rows, checkpoint, validation.verify_training)
    except (KeyError, ValueError, TypeError) as exc:
        raise ConfigError('特征检查点缺少有效的冻结来源信息') from exc
    previous.check()
    seal = runtime_inputs(seal)
    if spec.get('feature_channel') is not None:
        from src.judge.scoring.identity_channels import resolve
        joint = resolve(spec['feature_channel'])
        prompt_for, extract = joint.prompt_for, joint.extract
    else:
        prompt_for, extract = rt.feature_extractor_prompt, lr.extract
    tls = local()
    def one(row):
        seal.check()
        trace = tracing.CaseTrace(directory, {'case_id': row['case_id'], 'blind': row['blind']}, spec)
        entry = {'input_sha256': cache.digest(row), 'trace_ref': trace.ref}
        try:
            if not hasattr(tls, 'client'):
                tls.client = CodexJudgeClient(spec['feature_config'])
            with trace.operation('feature_extraction', 'training', 0, {'prompt_sha256': cache.digest(prompt_for(row['blind']))}):
                features = extract(tls.client, row['blind'], seal.check)
            entry.update(status='ok', features=features, features_sha256=cache.digest(features))
        except ConfigError:
            trace.finish('interrupted')
            raise
        except Exception as exc:
            entry.update(status='failed', error=f'{type(exc).__name__}: {exc}'[:1200])
            if _feature_environment_unavailable(exc):
                entry['error_kind'] = 'feature_environment_unavailable'
        except BaseException:
            trace.finish('interrupted')
            raise
        seal.check()
        trace.finish(entry['status'])
        return row['case_id'], entry
    pending = [r for r in rows if value['entries'].get(r['case_id'], {}).get('status') != 'ok']
    if case_ids is not None:
        pending = [row for row in pending if row['case_id'] in case_ids]
    if limit:
        pending = pending[:limit]
    return _run_pending(directory, 'extracting', rows, pending, value,
                        directory / 'features.json', one, seal, workers)


def _run_pending(directory, phase, rows, pending, checkpoint_value, path, execute, seal, workers):
    """Retry failed cases and retain every attempt's trace in one checkpoint loop."""
    entries = checkpoint_value['entries']

    def progress():
        successful = sum(entry['status'] == 'ok' for entry in entries.values())
        status(directory, phase, total=len(rows), successful=successful,
               failed=len(entries) - successful, workers=workers)
        return successful

    progress()
    for attempt in range(3):
        environment_error = None

        def pending_rows():
            for row in pending:
                if environment_error is not None:
                    break
                yield row

        for key, entry in completed_map(execute, pending_rows(), workers):
            seal.check()
            previous = entries.get(key, {})
            entry['attempts'] = previous.get('attempts', 0) + 1
            entry['previous_traces'] = [*previous.get('previous_traces', []),
                                       *([previous['trace_ref']] if previous else [])]
            entries[key] = entry
            write_json(path, checkpoint_value)
            successful = progress()
            print(f'{phase} {successful}/{len(rows)}; case={key} status={entry["status"]}', flush=True)
            if entry.get('error_kind') == 'feature_environment_unavailable':
                environment_error = entry['error']
        if environment_error is not None:
            raise FeatureEnvironmentUnavailable(
                f'特征抽取运行环境不可用，已停止派发并保存断点；修复权限后续跑原任务：{environment_error}')
        pending = [row for row in pending if entries[row['case_id']]['status'] != 'ok']
        if not pending:
            break
        if attempt < 2:
            print(f'retrying {len(pending)} failed cases; pass={attempt + 2}', flush=True)
    seal.check()
    return progress() == len(rows)
