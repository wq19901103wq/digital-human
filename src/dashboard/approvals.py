"""Explicit owner approvals for generated drafts, isolated from experiment records."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from src.data.history.sources import digest
from src.infrastructure.storage import file_lock, write_json
from src.iteration import experiment, protocol

from .run_data import _json

DIRECTORY = 'reply-approvals'


def inputs(instance: Path, spec: dict) -> tuple[dict, str]:
    if spec.get('kind') == 'judge_eval' and spec.get('pack_ref'):
        pack = _json(instance / 'judge_eval' / spec['pack_ref'] / 'pack.json')
        return {str(r['case_id']): r for r in pack.get('rows', [])}, pack.get('c0_gen_version', '')
    if spec.get('data_ref'):
        source = instance / 'data' / spec['data_ref'] / 'dev_pool.jsonl'
        if source.exists():
            with source.open(encoding='utf-8') as stream:
                return {str(r['case_id']): r for r in map(json.loads, filter(str.strip, stream))}, ''
    return {}, ''


def directory(run: Path) -> Path:
    folder = run.parent.parent / DIRECTORY / run.name
    if folder.parent.is_symlink() or folder.is_symlink():
        raise ValueError('Invalid feedback directory')
    return folder


def sample(spec: dict, row: dict, side: str, pack_gen: str) -> dict | None:
    if spec.get('dataset') != 'development' or row.get('status') != 'ok':
        return None
    sides = {'gen_ab': ('baseline', 'candidate'), 'judge_eval': ('ai',)}
    if side not in sides.get(spec.get('kind'), ()):
        return None
    draft = row.get(side + '_replies')
    context = row.get('context')
    if (not isinstance(draft, list) or not draft or not isinstance(context, list) or not context
            or not all(isinstance(s, str) and s.strip() for s in draft)):
        return None
    source = {k: spec[k] for k in ('id', 'kind', 'dataset', 'data_ref', 'pack_ref') if k in spec}
    source.update(case_id=str(row['case_id']), side=side,
                  generator_ref=pack_gen if side == 'ai' else spec.get(side + '_ref'))
    if side == 'candidate' and spec.get('candidate_fingerprint'):
        source['candidate_fingerprint'] = spec['candidate_fingerprint']
    for field in ('source_chat_id', 'source_message_id', 'input_cutoff', 'context_message_ids'):
        if field in row:
            source[field] = row[field]
    return dict(source=source, chat_type=row.get('chat_type'), context=context,
                replies=draft, author='ai', label='owner_approved')


def save(run: Path, request: dict) -> None:
    spec = experiment.spec_of(run)
    if spec.get('dataset') != 'development' or spec.get('id') != run.name:
        raise PermissionError('Only development drafts can be approved')
    key = request['case_id']
    final, _ = protocol.summarize_final_records(run / 'cases.jsonl')
    if key not in final:
        raise LookupError('Missing case')
    original, pack_gen = inputs(run.parent.parent, spec)
    row = {**original.get(key, {}), **final[key]}
    example = sample(spec, row, request['side'], pack_gen)
    if not example or digest(example) != request['token']:
        raise LookupError('Draft changed')
    folder = directory(run)
    folder.parent.mkdir(mode=0o700, exist_ok=True)
    folder.mkdir(mode=0o700, exist_ok=True)
    path = folder / (request['token'] + '.json')
    with file_lock(folder / '.lock'):
        if not request['approved']:
            path.unlink(missing_ok=True)
        elif not path.exists():
            write_json(path, dict(example, approved_at=datetime.now(timezone.utc).isoformat()))
