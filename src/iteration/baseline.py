"""Explicit, audited initialization/migration of a compatible baseline tuple.

A migration establishes a starting point. Performance promotion still requires
an experiment and its ordinary development/fixed gates.
"""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

from src.infrastructure.cache import digest
from src.infrastructure.config import ConfigError, valid_name
from . import versions
from .materials import RunSeal
from .materials import validation as guard
from src.infrastructure.storage import read_json, write_json


def _selection(data, generator, judge):
    return {'data': data, 'production_gen': generator, 'iteration_gen': generator,
            'production_judge': judge, 'iteration_judge': judge}


def _proof(target, *, generator_role='production'):
    from src.generator import disk_history, disk_source_reads, fewshot
    from . import gbdt_evidence, pack_transport, runtime
    dirs = [versions.generator_dir(target[generator_role + '_gen']),
            versions.judge_dir(target['production_judge'])['dir']]
    config = read_json(dirs[0] / 'config.json')
    if 'reply_pipeline' in config:
        from src.generator.reply_policy import resolve
        from src.infrastructure.config import load_settings
        resolve(config, load_settings())
    seal = RunSeal([versions.data_version_dir(target['data']), *dirs])
    with pack_transport.archived_gbdt_paths(gbdt_evidence, runtime), \
            disk_source_reads.source_reads(disk_history, retrievers=fewshot), \
            pack_transport.indexed_source_transport(fewshot), guard.verified_materials():
        proof = guard.snapshot(target['data'], dirs, 'development')
    seal.check()
    return proof, seal


@versions.transaction
def prepare(data, generator, judge, *, reason):
    if not reason or not reason.strip():
        raise ConfigError('基线初始化/迁移必须说明原因')
    before = versions.load_pointers() if versions.POINTERS_PATH.exists() else {}
    return _prepare(before, _selection(data, generator, judge), 'baseline_migration', reason)


@versions.transaction
def prepare_judge(judge, *, reason):
    """Migrate the two Judge defaults without resetting generator or branch state."""
    if not reason or not reason.strip():
        raise ConfigError('Judge 基线迁移必须说明原因')
    before = versions.load_pointers()
    target = {key: value for key, value in before.items() if key != 'baseline_migration'}
    target['production_judge'] = target['iteration_judge'] = valid_name(judge)
    if 'judge' in target:
        target['judge'] = judge
    return _prepare(before, target, 'judge_baseline_migration', reason)


def _prepare(before, target, kind, reason):
    proof, seal = _proof(target)
    receipt = {'schema': 1, 'kind': kind, 'id': uuid.uuid4().hex,
               'before': before, 'after': target, 'source_proof': proof,
               'reason': reason, 'created_at': time.time(), 'performance_claim': False}
    receipt['sha256'] = digest(receipt)
    path = versions.PRIVATE / 'baseline_migrations' / (receipt['id'] + '.json')
    seal.check()
    write_json(path, receipt)
    return path


@versions.transaction
def prepare_generator(generator, *, reason, role='both'):
    """Migrate both Gen pointers or only development; retain other pointers."""
    if not reason or not reason.strip():
        raise ConfigError('生成器基线迁移必须说明原因')
    if role not in ('both', 'iteration'):
        raise ConfigError('生成器迁移角色必须为 both 或 iteration')
    before = versions.load_pointers()
    target = {key: value for key, value in before.items() if key != 'baseline_migration'}
    target['iteration_gen'] = generator
    if role == 'both':
        target['production_gen'] = generator
    proof, seal = _proof(target, generator_role='iteration')
    receipt = dict(schema=1, kind='generator_baseline_migration', id=uuid.uuid4().hex,
        before=before, after=target, source_proof=proof, reason=reason,
        created_at=time.time(), performance_claim=False)
    if role == 'iteration':
        receipt['generator_role'] = role
    receipt['sha256'] = digest(receipt)
    path = versions.PRIVATE / 'baseline_migrations' / (receipt['id'] + '.json')
    seal.check()
    write_json(path, receipt)
    return path


def _data_proof(data, report):
    from src.data.data_quality import accepted_report
    directory = versions.data_version_dir(data)
    seal = RunSeal([directory], [Path(report)])
    proof = accepted_report(directory, report)
    seal.check()
    return proof, seal


@versions.transaction
def prepare_data(data, report, *, reason):
    """Adopt an accepted dataset only; never certify retained model materials."""
    if not reason or not reason.strip():
        raise ConfigError('数据基线迁移必须说明原因')
    before = versions.load_pointers()
    proof, seal = _data_proof(data, report)
    target = {k: v for k, v in before.items() if k != 'baseline_migration'}
    target['data'] = data
    receipt = dict(schema=1, kind='data_baseline_migration', id=uuid.uuid4().hex,
        before=before, after=target, source_proof=proof, reason=reason,
        created_at=time.time(), performance_claim=False, model_compatibility_verified=False,
        evaluation_started=False)
    receipt['sha256'] = digest(receipt)
    path = versions.PRIVATE / 'baseline_migrations' / (receipt['id'] + '.json')
    seal.check()
    write_json(path, receipt)
    return path


def _receipt(receipt_id):
    if not isinstance(receipt_id, str) or len(receipt_id) != 32 or any(c not in '0123456789abcdef' for c in receipt_id):
        raise ConfigError('非法基线迁移凭证')
    path = versions.PRIVATE / 'baseline_migrations' / (receipt_id + '.json')
    receipt = json.loads(path.read_text())
    if receipt.get('sha256') != digest({k: v for k, v in receipt.items() if k != 'sha256'}):
        raise ConfigError('迁移凭证内容变化')
    return receipt


def _previous_production(pointers, kind, target):
    data, key = pointers['data'], 'production_' + kind
    history = read_json(versions.PRIVATE / 'production_history' / (kind + '.json'), default={})
    if target in history.get(data, {}):
        return True
    # Existing instances already have a chain of applied baseline migrations.
    receipt_id = pointers.get('baseline_migration')
    seen = set()
    while receipt_id and receipt_id not in seen:
        seen.add(receipt_id)
        receipt = _receipt(receipt_id)
        for state in (receipt['before'], receipt['after']):
            if state.get('data') == data and state.get(key) == target:
                return True
        receipt_id = receipt['before'].get('baseline_migration')
    return False


@versions.transaction
def rollback_production(kind, target):
    """Restore one previously active component without moving development or data."""
    if kind not in ('judge', 'gen'):
        raise ConfigError('只能回退生产 Judge 或 Gen')
    target = valid_name(target)
    pointers = versions.load_pointers()
    key = 'production_' + kind
    if pointers[key] == target:
        return pointers
    if not _previous_production(pointers, kind, target):
        raise ConfigError('目标版本没有当前数据下的生产记录，候选须先走正式采用')
    if kind == 'judge':
        versions.judge_dir(target)
        if pointers.get('judge') == pointers[key]:
            pointers['judge'] = target
    else:
        versions.generator_dir(target)
    pointers[key] = target
    versions.save_pointers(pointers)
    return pointers


@versions.transaction
def rollback(receipt_id, *, reason):
    """Undo the current migration using its exact saved pointers; keep all evidence."""
    if not reason or not reason.strip():
        raise ConfigError('撤销基线迁移必须说明原因')
    receipt = _receipt(receipt_id)
    current = versions.load_pointers()
    target = receipt['before']
    audit_path = versions.PRIVATE / 'baseline_rollbacks' / (receipt_id + '.json')
    if current == target and audit_path.exists():
        return current
    if current != {**receipt['after'], 'baseline_migration': receipt_id}:
        raise ConfigError('当前基线已变化；禁止撤销其他迁移或覆盖后续晋升')
    if not target:
        raise ConfigError('迁移前无基线，不能恢复为空')
    audit = dict(schema=1, kind='baseline_rollback', migration=receipt_id,
                 migration_sha256=receipt['sha256'], before=current, after=target,
                 reason=reason, created_at=time.time(), performance_claim=False)
    audit['sha256'] = digest(audit)
    write_json(audit_path, audit)
    versions.save_pointers(target)
    return target


@versions.transaction
def apply(receipt_id):
    receipt = _receipt(receipt_id)
    before = versions.load_pointers() if versions.POINTERS_PATH.exists() else {}
    target = {**receipt['after'], 'baseline_migration': receipt_id}
    if before == target:
        return before
    if before != receipt['before']:
        raise ConfigError('当前基线已前进；重新准备迁移，禁止覆盖新基线')
    if receipt['kind'] == 'data_baseline_migration':
        proof, seal = _data_proof(receipt['after']['data'], receipt['source_proof']['report'])
    else:
        role = 'iteration' if receipt.get('generator_role') == 'iteration' else 'production'
        proof, seal = _proof(receipt['after'], generator_role=role)
    if proof != receipt['source_proof']:
        raise ConfigError('迁移材料或来源规则变化；禁止采用旧凭证')
    # Receipt persists the exact previous tuple before the single atomic switch.
    seal.check()
    versions.save_pointers(target)
    return target
