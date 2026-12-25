"""Explicit owner feedback for generated drafts, isolated from experiment records."""
from __future__ import annotations

import hmac
import json
import re
import secrets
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
    if folder.parent.is_symlink() or folder.is_symlink() or (folder / 'rejected').is_symlink():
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


def _stage_sample(spec: dict, row: dict, stage: str, replies: list) -> dict | None:
    if not re.fullmatch(r'[a-z][a-z0-9-]*', stage) or stage in ('baseline', 'candidate', 'human'):
        raise ValueError('Invalid draft stage')
    example = sample(spec, dict(row, candidate_replies=replies), 'candidate', '')
    if example:
        example['source']['stage'] = stage
    return example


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
    if 'stage' in request:
        example = _stage_sample(spec, row, request['stage'], request['replies'])
    else:
        example = sample(spec, row, request['side'], pack_gen)
    if not example or digest(example) != request['token']:
        raise LookupError('Draft changed')
    _record(run, example, request)


def _record(run: Path, example: dict, request: dict) -> None:
    # The original approval-only client cannot revoke an unseen rejection.
    rating = request.get('rating') if 'rating' in request else ('approved' if request['approved'] else 'unapprove')
    if rating not in ('approved', 'rejected', 'clear', 'unapprove'):
        raise ValueError('Invalid rating')
    folder = directory(run)
    folder.parent.mkdir(mode=0o700, exist_ok=True)
    folder.mkdir(mode=0o700, exist_ok=True)
    name = request['token'] + '.json'
    positive = folder / name
    negative = folder / 'rejected' / name
    with file_lock(folder / '.lock'):
        if rating in ('clear', 'unapprove'):
            positive.unlink(missing_ok=True)
            if rating == 'clear':
                negative.unlink(missing_ok=True)
            return
        path, opposite = (positive, negative) if rating == 'approved' else (negative, positive)
        if not path.exists():
            path.parent.mkdir(mode=0o700, exist_ok=True)
            stamp = {rating + '_at': datetime.now(timezone.utc).isoformat()}
            write_json(path, dict(example, label='owner_' + rating, **stamp))
        opposite.unlink(missing_ok=True)


def _pages(root: Path) -> Path:
    return root / '.cache' / 'approval-pages'


def publish_page(instance: Path, spec: dict, numbered_rows: dict, *, pilot: bool = False,
                 stages: dict | None = None) -> dict:
    """Opt in one development page. The browser gets opaque IDs, never training inputs."""
    if (spec.get('dataset') != 'development' or spec.get('kind') != 'gen_ab'
            or not re.fullmatch(r'[\w-]+', spec['id'])):
        raise ValueError('Only development comparisons can be shared')
    run = instance / 'experiments' / spec['id']
    if pilot and (not run.name.startswith('pilot-') or run.exists()):
        raise ValueError('Use a separate pilot ID')
    if not pilot and experiment.spec_of(run) != spec:
        raise ValueError('Wrong experiment')
    drafts, marks = {}, {}
    for n, row in numbered_rows.items():
        for side in ('baseline', 'candidate'):
            example = sample(spec, row, side, '')
            if not example:
                continue
            token = digest(example)
            drafts[token] = example if pilot else dict(case_id=str(row['case_id']), side=side)
            marks[f'{n}-{side}'] = token
        for stage, replies in (stages or {}).get(n, {}).items():
            example = _stage_sample(spec, row, stage, replies)
            if not example:
                continue
            if replies == row.get('candidate_replies'):
                # The selected draft may also appear in the editing history.
                marks[f'{n}-{stage}'] = marks[f'{n}-candidate']
                continue
            token = digest(example)
            drafts[token] = example if pilot else dict(case_id=str(row['case_id']), stage=stage, replies=replies)
            marks[f'{n}-{stage}'] = token
    page = digest([instance.name, run.name])
    folder = _pages(instance.parent)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = folder / (page + '.json')
    previous = json.loads(path.read_bytes()) if path.is_file() else {}
    key = previous.get('key') or secrets.token_urlsafe(32)
    current = dict(instance=instance.name, run=run.name, key=key, pilot=pilot, drafts=drafts)
    if current != previous:
        write_json(path, current)
    return dict(page=page, key=key, marks=marks)


def page_action(root: Path, data: dict) -> list[str] | dict[str, str] | None:
    """Check the page capability before reading state or applying an exact draft choice."""
    fields = ({'page', 'key'}, {'page', 'key', 'ratings'}, {'page', 'key', 'token', 'approved'},
              {'page', 'key', 'token', 'rating'})
    if (not isinstance(data, dict) or set(data) not in fields
            or ('ratings' in data and data['ratings'] is not True)
            or not isinstance(data['page'], str) or not re.fullmatch('[0-9a-f]{64}', data['page'])
            or not isinstance(data['key'], str)):
        raise ValueError
    path = _pages(root) / (data['page'] + '.json')
    if not path.is_file():
        raise PermissionError
    page = json.loads(path.read_bytes())
    if not hmac.compare_digest(page['key'].encode(), data['key'].encode()):
        raise PermissionError
    run = root / page['instance'] / 'experiments' / page['run']
    drafts = page['drafts']
    if 'token' not in data:
        folder = directory(run)
        if not folder.exists():
            return {} if data.get('ratings') else []
        with file_lock(folder / '.lock'):
            positive = [p.stem for p in folder.glob('*.json') if p.stem in drafts]
            if not data.get('ratings'):
                return positive
            ratings = dict.fromkeys(positive, 'approved')
            ratings.update({p.stem: 'rejected' for p in (folder / 'rejected').glob('*.json') if p.stem in drafts})
            return ratings
    token = data['token']
    if (not isinstance(token, str)
            or ('approved' in data and type(data['approved']) is not bool)
            or ('rating' in data and data['rating'] not in ('approved', 'rejected', 'clear'))):
        raise ValueError
    draft = drafts.get(token)
    if not draft:
        raise LookupError
    if page['pilot']:
        if digest(draft) != token or draft['source']['dataset'] != 'development':
            raise LookupError
        _record(run, draft, data)
    else:
        field = 'rating' if 'rating' in data else 'approved'
        save(run, dict(draft, token=token, **{field: data[field]}))
    return None
