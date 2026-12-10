"""One source-bound joint extraction study and one fixed paired GBDT fit."""
from __future__ import annotations

import hashlib
import time

from src.infrastructure.config import ConfigError
from src.infrastructure.config import sha256_file
from src.judge.scoring import identity_channels
from . import runtime, task_state, versions, training_evidence as audit, training_operations as operations
from . import identity_training_evidence as proof
from .materials import validation
from src.infrastructure.storage import read_json as read
from src.infrastructure.storage import write_once_json as save_once


def submit(name, value):
    proof.proposal(value)
    proof.source(value)
    directory = versions.PRIVATE / 'judge_training' / name
    if directory.exists():
        raise ConfigError('study already exists; resume the same frozen study')
    directory.mkdir(parents=True)
    save_once(directory / 'proposal.json', value)
    runtime.freeze(directory)
    task_state.update(directory, 'queued', status='queued')
    return directory


def prepare(directory):
    if (directory / 'spec.json').exists():
        return read(directory / 'spec.json')
    evidence = audit.Evidence()
    try:
        spec, rows, layout, _ = proof.reconstruct(directory, read(directory / 'proposal.json'), evidence)
        save_once(directory / 'training.json', {'rows': rows})
        save_once(directory / 'base_layout.json', layout)
        save_once(directory / 'feature_channel.json', spec['channel'])
        save_once(directory / 'spec.json', spec)
        return spec
    finally:
        evidence.store.db.close()


def preflight(directory, spec, rows, workers, preparation_seconds):
    from .gbdt_training import representative_order
    count = min(8, len(rows))
    population = [dict(case_id=row['case_id'], chat_type=row['blind']['relationship'],
                       context=row['blind']['context_original']) for row in rows]
    selected = [case['case_id'] for case in representative_order(population, count)[:count]]
    started = time.monotonic()
    operations.train_features(directory, spec, rows, workers, 0, case_ids=set(selected))
    entries = audit.checkpoint(directory, spec, rows)['entries']
    successful = sum(entries.get(key, {}).get('status') == 'ok' for key in selected)
    report = dict(spec_sha256=sha256_file(directory / 'spec.json'), workers=workers,
        case_ids=selected, successful=successful, preparation_seconds=preparation_seconds,
        extraction_seconds=time.monotonic() - started, training_total=len(rows),
        status='passed' if successful == count else 'incomplete')
    path = directory / f'preflight-{time.time_ns()}.json'
    save_once(path, report)
    if successful != count:
        raise ConfigError('joint feature preflight incomplete; resume the same frozen study')
    task_state.update(directory, 'preflight_complete', status='needs_attention',
        reason='training_preflight_only', report=path.name, adopted=False)


def run(directory, workers, *, preflight_only=False):
    from .training import blob
    started = time.monotonic()
    task_state.update(directory, 'preparing')
    if read(directory / 'proposal.json')['kind'] == proof.PARTS_KIND:
        if preflight_only:
            raise ConfigError('分部训练复用完整认证特征，无需重复模型预检')
        from .ownership_parts_evidence import initialize
        spec, rows, entries, seal = initialize(directory)
    else:
        spec = prepare(directory)
        identity_channels.for_spec(spec)
        rows = read(directory / 'training.json')['rows']
        if preflight_only:
            return preflight(directory, spec, rows, workers, time.monotonic() - started)
        if not operations.train_features(directory, spec, rows, workers, 0):
            raise ConfigError('joint features incomplete; fitting a smaller set is forbidden')
        entries = audit.checkpoint(directory, spec, rows)['entries']
        seal = proof.verify_training(directory, spec, rows, entries, complete=True)
    layout = read(directory / 'base_layout.json')
    task_state.update(directory, 'fitting', total=len(rows))
    left, right, labels = proof.matrices(rows, entries, layout, spec['feature_channel'])
    save_once(directory / 'scorer.json', proof._refit(proof.RECIPE, left, right, labels))
    save_once(directory / 'fit_receipt.json', proof.receipt(directory, spec, rows, entries, layout))
    seal.check()
    if not (directory / 'candidate.json').exists():
        assets = proof.candidate_assets(directory, spec)
        bound = {name: hashlib.sha256(value).hexdigest() for name, value in assets.items()}
        assets['learning.json'] = blob(dict(schema=2, verified=True, information_end=spec['information_end'],
            asset_files=bound, evidence_files=proof.proof_files(directory, spec)))
        cfg = proof.candidate_config(spec, {**bound, 'learning.json': hashlib.sha256(assets['learning.json']).hexdigest()})
        ref = versions.create_judge_version(cfg, dict(origin=spec['kind'], study=directory.name), assets=assets)
        save_once(directory / 'candidate.json', dict(judge_ref=ref, artifact_sha256=sha256_file(directory / 'scorer.json')))
    candidate = read(directory / 'candidate.json')
    audit.require(set(candidate) == {'judge_ref', 'artifact_sha256'}
        and candidate['artifact_sha256'] == sha256_file(directory / 'scorer.json'),
        '联合候选断点与本次拟合产物不同')
    ref = candidate['judge_ref']
    target = versions.judge_dir(ref)['dir']
    audit.require(read(target / 'source_judge.json') == dict(origin=spec['kind'], study=directory.name),
        '联合候选断点不属于本次训练')
    for name, payload in proof.candidate_assets(directory, spec).items():
        audit.require((target / name).read_bytes() == payload,
            '联合候选断点资产与本次训练不同')
    validation.require_materials(spec['data_ref'], [target])
    task_state.update(directory, 'finished', status='finished', candidate_ref=ref)
    return ref
