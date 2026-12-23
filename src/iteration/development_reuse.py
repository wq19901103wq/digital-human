"""Explicit whole-pair carry-over after a Judge change or a development rebase."""
from __future__ import annotations

from src.infrastructure.config import ConfigError, sha256_file, valid_name
from src.infrastructure.storage import file_lock
from . import experiment, gates, protocol, record_contract


def _branch(spec, dataset):
    gates.require_promotable(spec)
    if (spec['kind'] != 'gen_ab' or spec['dataset'] != dataset
            or spec.get('branch_stage') != dataset or spec.get('against_production')
            or (dataset == 'fixed_test' and not spec.get('fixed_entry', {}).get('eligible'))
            or spec['protocol']['flip_extra_rounds'] != 0 or not spec.get('branch_round')):
        raise ConfigError('Only eligible single-draw generator rounds can reuse pairs')
    return spec['branch_round'].split('/')[0]


def _rebase_targets(old, baseline, candidate):
    from . import branches
    if (old['production_basis']['production_gen'] != old['baseline_ref']
            or baseline == old['baseline_ref'] or candidate == baseline):
        raise ConfigError('Expected a direct development comparison on a new production baseline')
    base, proposed, latest, target = (branches._snapshot('gen', ref) for ref in
                                     (old['baseline_ref'], old['candidate_ref'], baseline, candidate))
    # An unconditional production hint can be retained ahead of the entire proposed policy.
    key = 'group_draft_hints'
    if key not in base['config'] and key in proposed['config'] and key in latest['config']:
        policy = latest['config'].pop(key)
        if policy == proposed['config'][key] or policy['rules'] or policy['repeat'] != policy['fallback']:
            raise ConfigError('Conditional production hints cannot be moved into a prefix')
        hints = proposed['config'][key]
        hints['prefix'] = [*policy['prefix'], policy['fallback'], *hints['prefix']]
    if branches.rebase(base, proposed, latest) != target or target == latest:
        raise ConfigError('Candidate must replay exactly the original development change')
    return dict(baseline_ref=baseline, candidate_ref=candidate)


def source(experiment_id, branch, basis, candidate, *, fixed=False):
    dataset = 'fixed_test' if fixed else 'development'
    directory = experiment.load_experiment(experiment_id)
    with file_lock(directory / '.run.lock', blocking=False):
        spec, _ = record_contract.require_registered(directory)
        if (_branch(spec, dataset) != branch or 'fixed_reuse' in spec or spec['data_ref'] != basis['data']):
            raise ConfigError('Pair reuse requires the same branch, stage and data')
        extra = {}
        if not fixed and spec['judge_ref'] == basis['production_judge']:
            if gates.materials(spec)['versions'] != spec['evaluation_materials']['versions']:
                raise ConfigError('Source version assets changed')
            extra['rebase'] = _rebase_targets(spec, basis['production_gen'], candidate)
        elif ('development_reuse' in spec or spec['baseline_ref'] != basis['production_gen']
              or spec['candidate_ref'] != candidate or spec['judge_ref'] == basis['production_judge']):
            raise ConfigError('Expected the same branch, data and generators under the previous Judge')
        return dict(experiment=experiment_id, judge_ref=spec['judge_ref'],
                    spec_sha256=sha256_file(directory / 'spec.json'),
                    cases_sha256=sha256_file(directory / 'cases.jsonl'), **extra)


def _pairs(spec):
    fixed = 'fixed_reuse' in spec
    key = 'fixed_reuse' if fixed else 'development_reuse'
    dataset = 'fixed_test' if fixed else 'development'
    binding = spec[key]
    directory = experiment.load_experiment(binding['experiment'])
    old = experiment.spec_of(directory)
    rebased = 'rebase' in binding
    if (spec['evaluation_materials'].get(key) != binding
            or _branch(old, dataset) != _branch(spec, dataset)
            or ('development_reuse' in old and not rebased) or 'fixed_reuse' in old
            or (fixed and ('development_reuse' in spec or rebased))
            or binding['judge_ref'] != old['judge_ref'] or (old['judge_ref'] == spec['judge_ref']) != rebased
            or directory.name == spec['id'] or old['id'] != directory.name
            or sha256_file(directory / 'spec.json') != binding['spec_sha256']):
        raise ConfigError('Pair reuse source does not match the frozen selection')
    fields = ('data_ref', 'data_snapshot', 'purpose_snapshot', 'protocol', 'record_contract')
    if rebased:
        if (spec['baseline_ref'] != spec['production_basis']['production_gen']
                or binding['rebase'] != _rebase_targets(old, spec['baseline_ref'], spec['candidate_ref'])):
            raise ConfigError('Rebased version binding changed')
        refs = [spec['judge_ref']]
    else:
        fields += ('baseline_ref', 'candidate_ref', 'candidate_fingerprint')
        refs = [spec['baseline_ref'], spec['candidate_ref']]
    for key in fields:
        if old[key] != spec[key]:
            raise ConfigError(f'Pair reuse changed {key}')
    if fixed:
        for field in ('batch_id', 'rows_sha256', 'manifest_sha256'):
            if old.get('acceptance', {}).get(field) != spec.get('acceptance', {}).get(field):
                raise ConfigError('Fixed acceptance batch changed')
    for ref in refs:
        if old['evaluation_materials']['versions'][ref] != spec['evaluation_materials']['versions'][ref]:
            raise ConfigError('Frozen version assets changed')
    path = directory / 'cases.jsonl'
    with file_lock(directory / '.run.lock', blocking=False):
        if sha256_file(path) != binding['cases_sha256']:
            raise ConfigError('Pair reuse source results changed')
        rows, _ = protocol.summarize_final_records(path)
    origin = dict(experiment=directory.name, judge_ref=old['judge_ref'])
    if rebased:
        if 'development_reuse' in old:
            verify(old, rows)
        elif any('development_source' in row for row in rows.values()):
            raise ConfigError('Unbound development provenance')
        origin.update(baseline_ref=old['baseline_ref'], candidate_ref=old['candidate_ref'])
    marker = 'fixed_source' if fixed else 'development_source'
    pairs = {cid: {**row, marker: {**origin, **row.get(marker, {})}} for cid, row in rows.items()
             if row['status'] == 'ok'}
    ids = set(spec['record_contract']['case_ids'])
    if not pairs or not pairs.keys() <= ids:
        raise ConfigError('Expected eligible paired records')
    return pairs


def verify(spec, final):
    expected = _pairs(spec)
    marker = 'fixed_source' if 'fixed_reuse' in spec else 'development_source'
    if {cid: row for cid, row in final.items() if marker in row} != expected:
        raise ConfigError('Carried pairs are missing or changed')


def seed(directory):
    from .measurements import _migrate_trace
    spec = experiment.spec_of(directory)
    pairs = _pairs(spec)
    binding = spec['fixed_reuse'] if 'fixed_reuse' in spec else spec['development_reuse']
    with record_contract.writer(directory) as append:
        for row in pairs.values():
            ref = valid_name(row['trace_ref'])
            trace = directory / 'traces' / (ref + '.json')
            if not trace.is_file():
                _migrate_trace(directory.parent.parent, binding['experiment'], ref, directory)
                if not trace.is_file():
                    raise ConfigError('Original paired trace is missing')
            append(row)  # The canonical writer rejects overwrites and skips exact duplicates.
    return dict(replayed=len(pairs), run=len(spec['record_contract']['case_ids']) - len(pairs))
