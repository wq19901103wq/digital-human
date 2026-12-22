"""Explicit, whole-pair carry-over between two development Judges."""
from __future__ import annotations

from src.infrastructure.config import ConfigError, sha256_file, valid_name
from src.infrastructure.storage import file_lock
from . import experiment, gates, protocol, record_contract


def _branch(spec):
    gates.require_promotable(spec)
    if (spec['kind'] != 'gen_ab' or spec['dataset'] != 'development'
            or spec.get('branch_stage') != 'development' or spec.get('against_production')
            or spec['protocol']['flip_extra_rounds'] != 0 or not spec.get('branch_round')):
        raise ConfigError('Only single-draw generator development rounds can reuse pairs')
    return spec['branch_round'].split('/')[0]


def source(experiment_id, branch, basis, candidate):
    directory = experiment.load_experiment(experiment_id)
    with file_lock(directory / '.run.lock', blocking=False):
        spec, _ = record_contract.require_registered(directory)
        if (_branch(spec) != branch or 'development_reuse' in spec
                or spec['data_ref'] != basis['data'] or spec['baseline_ref'] != basis['production_gen']
                or spec['candidate_ref'] != candidate or spec['judge_ref'] == basis['production_judge']):
            raise ConfigError('Expected the same branch, data and generators under the previous Judge')
        return dict(experiment=experiment_id, judge_ref=spec['judge_ref'],
                    spec_sha256=sha256_file(directory / 'spec.json'),
                    cases_sha256=sha256_file(directory / 'cases.jsonl'))


def _pairs(spec):
    binding = spec['development_reuse']
    directory = experiment.load_experiment(binding['experiment'])
    old = experiment.spec_of(directory)
    if (spec['evaluation_materials'].get('development_reuse') != binding
            or _branch(old) != _branch(spec) or 'development_reuse' in old
            or binding['judge_ref'] != old['judge_ref'] or old['judge_ref'] == spec['judge_ref']
            or directory.name == spec['id'] or old['id'] != directory.name
            or sha256_file(directory / 'spec.json') != binding['spec_sha256']):
        raise ConfigError('Development reuse source does not match the frozen selection')
    for key in ('data_ref', 'baseline_ref', 'candidate_ref', 'candidate_fingerprint',
                'data_snapshot', 'purpose_snapshot', 'protocol', 'record_contract'):
        if old[key] != spec[key]:
            raise ConfigError(f'Development reuse changed {key}')
    for ref in (spec['baseline_ref'], spec['candidate_ref']):
        if old['evaluation_materials']['versions'][ref] != spec['evaluation_materials']['versions'][ref]:
            raise ConfigError('Generator assets changed')
    path = directory / 'cases.jsonl'
    with file_lock(directory / '.run.lock', blocking=False):
        if sha256_file(path) != binding['cases_sha256']:
            raise ConfigError('Development reuse source results changed')
        rows, _ = protocol.summarize_final_records(path)
    origin = dict(experiment=directory.name, judge_ref=old['judge_ref'])
    pairs = {cid: dict(row, development_source=origin) for cid, row in rows.items()
             if row['status'] == 'ok'}
    ids = set(spec['record_contract']['case_ids'])
    if not pairs or not pairs.keys() <= ids:
        raise ConfigError('Expected eligible paired development records')
    return pairs


def verify(spec, final):
    expected = _pairs(spec)
    if {cid: row for cid, row in final.items() if 'development_source' in row} != expected:
        raise ConfigError('Carried development pairs are missing or changed')


def seed(directory):
    from .measurements import _migrate_trace
    spec = experiment.spec_of(directory)
    pairs = _pairs(spec)
    with record_contract.writer(directory) as append:
        for row in pairs.values():
            ref = valid_name(row['trace_ref'])
            trace = directory / 'traces' / (ref + '.json')
            if not trace.is_file():
                _migrate_trace(directory.parent.parent, row['development_source']['experiment'],
                               ref, directory)
                if not trace.is_file():
                    raise ConfigError('Original development trace is missing')
            append(row)  # The canonical writer rejects overwrites and skips exact duplicates.
    return dict(replayed=len(pairs), run=len(spec['record_contract']['case_ids']) - len(pairs))
