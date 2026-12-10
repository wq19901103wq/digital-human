"""Reusable frozen acceptance batches with immutable experiment bindings."""
from __future__ import annotations

import json
import random
import time
from collections import defaultdict

from src.infrastructure.cache import digest
from src.infrastructure.config import ConfigError
from src.infrastructure.config import sha256_file
from . import datasets, versions
from src.infrastructure.storage import file_lock
from src.infrastructure.storage import write_json


def _root(data_ref):
    versions.data_version_dir(data_ref)
    return versions.PRIVATE / 'acceptance' / data_ref


def exists(data_ref):
    return (_root(data_ref) / 'manifest.json').is_file()


def _original_source(data_ref):
    directory = versions.data_version_dir(data_ref)
    metadata_path, purposes_path = directory / 'manifest.json', directory / 'purposes.json'
    metadata = json.loads(metadata_path.read_text())
    purposes = datasets.manifest(directory)
    path = datasets.case_path(directory, 'fixed_test')
    declared = metadata.get('testsets', {}).get('fixed_test', {})
    role = purposes.get('roles', {}).get('fixed_test', {})
    source_rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    if (metadata.get('id') != data_ref or purposes.get('data_ref') != data_ref
            or metadata.get('purposes_sha256') != sha256_file(purposes_path)
            or declared.get('file') != path.name or role.get('file') != path.name
            or declared.get('sha256') != sha256_file(path)
            or declared.get('total') != len(source_rows) or role.get('total') != len(source_rows)):
        raise ConfigError('original fixed source lacks matching authenticated declarations')
    return path, source_rows, {'data_manifest_sha256': sha256_file(metadata_path),
                               'purposes_sha256': sha256_file(purposes_path)}


def original_batch_size(data_ref):
    root = _root(data_ref)
    manifest = json.loads((root / 'manifest.json').read_text())
    ledger = json.loads((root / 'ledger.json').read_text())
    if (manifest.get('registration_mode') != 'original_full_set'
            or sha256_file(root / 'manifest.json') != ledger.get('manifest_sha256')):
        raise ConfigError('validation requires the registered original fixed set')
    return manifest['batch_size']


def seal(data_ref, batch_size, seed=42, *, reuse_original=False):
    if type(batch_size) is not int or batch_size < 1:
        raise ConfigError('batch size must be positive')
    root = _root(data_ref)
    with file_lock(root / '.lock'):
        if any((root / name).exists() for name in ('manifest.json', 'ledger.json')):
            raise ConfigError('acceptance pool is already sealed; create a new data version')
        for p in (versions.PRIVATE / 'experiments').glob('*/spec.json'):
            spec = json.loads(p.read_text())
            if (spec.get('data_ref') == data_ref and spec.get('dataset') == 'fixed_test'
                    and not (reuse_original and spec.get('kind') == 'gen_ab')):
                raise ConfigError('cannot seal after acceptance has been exposed')
        for directory in (versions.PRIVATE / 'judge_eval').glob('*'):
            for name in ('pack.json', 'recipe.json'):
                record_path = directory / name
                if not record_path.is_file():
                    continue
                pack = json.loads(record_path.read_text())
                recipe = pack.get('generation_proof', {}).get('recipe', pack)
                fixed = ('validation' in directory.name or recipe.get('dataset') == 'fixed_test'
                         or recipe.get('purpose') == 'fixed_test' or bool(pack.get('acceptance')))
                if pack.get('data_ref') == data_ref and fixed:
                    if not reuse_original or not pack.get('acceptance'):
                        raise ConfigError('cannot repartition an existing validation pack or recipe')
        original = None
        if reuse_original:
            path, rows, original = _original_source(data_ref)
            if batch_size != len(rows):
                raise ConfigError('original fixed set must remain one complete ordered batch')
        else:
            path = datasets.case_path(versions.data_version_dir(data_ref), 'fixed_test')
            rows = [json.loads(s) for s in path.read_text().splitlines() if s]
        if len({r['case_id'] for r in rows}) != len(rows) or len(rows) < batch_size:
            raise ConfigError('acceptance pool is too small or has duplicate cases')
        if len(rows) % batch_size:
            raise ConfigError('pool size must be an exact multiple of the predeclared batch size')
        # Stratified round-robin partitioning is frozen before candidate evaluation.
        if reuse_original:
            batches = [rows]
        else:
            groups, rng = defaultdict(list), random.Random(seed)
            for r in rows:
                groups[(r.get('chat_type'), r.get('familiarity'))].append(r)
            batches = [[] for _ in range(len(rows) // batch_size)]
            index = 0
            for group in groups.values():
                rng.shuffle(group)
                for row in group:
                    batches[index % len(batches)].append(row)
                    index += 1
        value = {'schema': 1, 'data_ref': data_ref, 'source_sha256': sha256_file(path),
                 'batch_size': batch_size, 'seed': seed,
                 'batches': [{'id': f'b-{i + 1:04d}', 'case_ids': [r['case_id'] for r in batch],
                              'rows_sha256': digest(batch)} for i, batch in enumerate(batches)]}
        if original is not None:
            value.update(registration_mode='original_full_set', original_source=original)
        write_json(root / 'manifest.json', value)
        write_json(root / 'ledger.json', {'manifest_sha256': sha256_file(root / 'manifest.json'), 'claims': {}})
        return {'batches': len(batches), 'cases_per_batch': batch_size}


def binding(spec):
    return {k: spec.get(k) for k in ('kind', 'data_ref', 'baseline_ref', 'candidate_ref', 'judge_ref', 'generator_ref', 'protocol')}


def claim(spec):
    root = _root(spec['data_ref'])
    with file_lock(root / '.lock'):
        manifest = json.loads((root / 'manifest.json').read_text())
        ledger = json.loads((root / 'ledger.json').read_text())
        if sha256_file(root / 'manifest.json') != ledger['manifest_sha256']:
            raise ConfigError('sealed acceptance manifest changed')
        claims = ledger['claims']
        identity = binding(spec)
        if spec['id'] in claims:
            receipt = claims[spec['id']]['receipt']
            if receipt['binding'] != identity:
                raise ConfigError('acceptance owner cannot change its baseline or candidate')
            return receipt
        # All new comparisons use the same frozen benchmark. Existing receipts
        # retain their original batch; using questions never consumes them.
        batch = manifest['batches'][0]
        receipt = {'schema': 1, 'experiment_id': spec['id'], 'data_ref': spec['data_ref'],
                   'batch_id': batch['id'], 'rows_sha256': batch['rows_sha256'],
                   'manifest_sha256': ledger['manifest_sha256'], 'binding': identity}
        # Bind the experiment without consuming or changing the frozen questions.
        claims[spec['id']] = {'receipt': receipt, 'status': 'reserved', 'reserved_at': time.time()}
        write_json(root / 'ledger.json', ledger)
        return receipt


def rows(receipt, spec=None):
    root = _root(receipt['data_ref'])
    manifest = json.loads((root / 'manifest.json').read_text())
    ledger = json.loads((root / 'ledger.json').read_text())
    saved = ledger['claims'].get(receipt['experiment_id'], {})
    if (saved.get('receipt') != receipt or sha256_file(root / 'manifest.json') != receipt['manifest_sha256']
            or (spec is not None and (binding(spec) != receipt['binding'] or spec['id'] != receipt['experiment_id']))):
        raise ConfigError('acceptance ownership or sealed contents changed')
    if manifest.get('registration_mode') == 'original_full_set':
        path, original_rows, original = _original_source(receipt['data_ref'])
        if original != manifest.get('original_source'):
            raise ConfigError('registered original source declarations changed')
    else:
        path = datasets.case_path(versions.data_version_dir(receipt['data_ref']), 'fixed_test')
    if sha256_file(path) != manifest['source_sha256']:
        raise ConfigError('acceptance source changed')
    all_rows = {r['case_id']: r for r in (json.loads(s) for s in path.read_text().splitlines() if s)}
    batch = next(b for b in manifest['batches'] if b['id'] == receipt['batch_id'])
    selected = [all_rows[cid] for cid in batch['case_ids']]
    if manifest.get('registration_mode') == 'original_full_set' and selected != original_rows:
        raise ConfigError('registered original fixed order or completeness changed')
    if digest(selected) != receipt['rows_sha256']:
        raise ConfigError('acceptance batch changed')
    return selected


def transition(spec, status):
    receipt = spec.get('acceptance')
    if not receipt:
        return
    rows(receipt, spec)
    root = _root(spec['data_ref'])
    with file_lock(root / '.lock'):
        ledger = json.loads((root / 'ledger.json').read_text())
        claim = ledger['claims'][spec['id']]
        if claim['status'] == 'finished' and status != 'finished':
            raise ConfigError('finished acceptance cannot be reopened')
        claim.update(status=status, updated_at=time.time())
        write_json(root / 'ledger.json', ledger)


def status(data_ref):
    root = _root(data_ref)
    manifest = json.loads((root / 'manifest.json').read_text())
    ledger = json.loads((root / 'ledger.json').read_text())
    return {'total': len(manifest['batches']), 'consumed': 0,
            'remaining': len(manifest['batches']), 'reusable': True,
            'jobs': {k: {'batch': v['receipt']['batch_id'], 'status': v['status']} for k, v in ledger['claims'].items()}}
