"""Direct, source-policy-preserving paired GBDT training and reconstruction."""
from __future__ import annotations

import hashlib
import importlib.metadata

import numpy as np

from src.infrastructure.cache import digest
from src.infrastructure.config import ConfigError, sha256_file
from src.infrastructure.storage import read_json as read, write_once_json as save_once
from src.judge import normalize_mode
from src.judge import corrected_v1 as rt
from src.judge.corrected import MODE
from src.judge.gbdt import GBDTScorer, option_vectors
from . import gbdt_evidence, versions

KIND = 'history_gbdt_training'
ORIGIN = 'history_gbdt_v1'
ARM = 'inherited'


def inherited(source_ref):
    info = versions.judge_dir(source_ref)
    config = info['config']
    if normalize_mode(config.get('mode')) != MODE or config.get('decision_policy') != 'gbdt_only':
        raise ConfigError('direct GBDT training requires a corrected paired GBDT source')
    if config.get('scorer_file') != 'scorer.json':
        raise ConfigError('unsupported source GBDT asset')
    scorer = read(info['dir'] / 'scorer.json')
    GBDTScorer(scorer)
    policy = {key: value for key, value in config.items() if key not in ('assets', 'prompt_sha256')}
    return policy, scorer['recipe']


def normalize(plan):
    required = {'kind', 'data_ref', 'generator_ref', 'source_judge', 'change'}
    allowed = required | {'queue', 'preflight_count', 'isolation_policy'}
    if not required <= plan.keys() or set(plan) - allowed or not str(plan['change']).strip():
        raise ConfigError('GBDT plan must name data, generator and source; policy/recipe overrides are forbidden')
    if plan['kind'] != KIND or type(plan.get('queue', False)) is not bool:
        raise ConfigError('invalid direct GBDT plan')
    from src.data.judge_isolation import study_mode
    study_mode(plan)
    count = plan.get('preflight_count', 4)
    if type(count) is not int or not 4 <= count <= 24:
        raise ConfigError('GBDT preflight requires 4 to 24 representative training cases')
    policy, recipe = inherited(plan['source_judge'])
    return {**plan, 'queue': plan.get('queue', False), 'preflight_count': count,
        'judge_policy': policy, 'recipe': recipe,
        'feature_configs': {ARM: policy.get('feature_llm', policy['llm'])},
        'scoring': {'initial': policy['llm'], 'correction_threshold': policy['correction_threshold'],
                    'decision_policy': policy['decision_policy']}}


def validate_spec(spec):
    policy, recipe = inherited(spec['source_judge'])
    expected = normalize({key: spec[key] for key in
        ('kind', 'data_ref', 'generator_ref', 'source_judge', 'isolation_policy') if key in spec}
        | {'change': 'reconstruct'})
    for key in ('judge_policy', 'recipe', 'feature_configs', 'scoring'):
        if spec[key] != expected[key]:
            raise ConfigError('GBDT inherited training condition changed: ' + key)
    if spec.get('packages') != {'xgboost': importlib.metadata.version('xgboost')}:
        raise ConfigError('GBDT training dependency version changed')
    return policy, recipe


def representative_order(train, count):
    if count > len(train):
        raise ConfigError('GBDT preflight exceeds the training population')
    selected = []
    for kind in sorted({case['chat_type'] for case in train}):
        population = [case for case in train if case['chat_type'] == kind]
        for case in (population[0], max(population, key=lambda row: len(str(row['context'])))):
            if case not in selected:
                selected.append(case)
    for case in train:
        if len(selected) >= count:
            break
        if case not in selected:
            selected.append(case)
    selected = selected[:count]
    identifiers = {case['case_id'] for case in selected}
    return selected + [case for case in train if case['case_id'] not in identifiers]


def matrices(directory, rows, entries):
    if not rows or any(row.get('split') != 'train' for row in rows):
        raise ConfigError('GBDT fit accepts only complete training rows')
    if len({row['case_id'] for row in rows}) != len(rows) or set(entries) != {row['case_id'] for row in rows}:
        raise ConfigError('GBDT training features are missing, duplicated or extra')
    template = rt.load_formal_judge(directory / 'model_template.json')
    pairs = []
    for row in rows:
        entry = entries[row['case_id']]
        if (entry.get('status') != 'ok' or entry['input_sha256'] != digest(row)
                or entry['features_sha256'] != digest(entry['features'])):
            raise ConfigError('GBDT training feature binding changed')
        pairs.append(option_vectors(template, entry['features'], row['blind'], row['metadata']))
    left = np.stack([pair[0] for pair in pairs])
    right = np.stack([pair[1] for pair in pairs])
    labels = np.array([row['human_option'] == 'A' for row in rows], dtype=float)
    return left, right, labels


def proof_paths(directory, arm):
    from .training_selection import FILENAME
    paths = [directory / name for name in ('spec.json', 'sources.json', 'source_audit.json',
        'model_template.json', 'prompt.md', 'profile.json', 'reference.json')] + [
        directory / arm / name for name in ('spec.json', 'training.json', 'features.json',
                                           'correction.json', 'scorer.json')]
    if (directory / 'isolation.json').exists():
        paths.append(directory / 'isolation.json')
    if (directory / FILENAME).exists():
        paths.append(directory / FILENAME)
    return paths


def require_source(plan):
    from .materials.validation import require_materials
    from . import pack_transport, runtime
    from src.data.judge_isolation import study_mode
    source = versions.judge_dir(plan['source_judge'])['dir']
    data_ref = plan['data_ref']
    if study_mode(plan) is not None:
        from .material_compatibility import judge_sources
        _, data_ref = judge_sources(source, {})
    with pack_transport.archived_gbdt_paths(gbdt_evidence, runtime):
        require_materials(data_ref, [source])


def dependency_files(directory, arm):
    target = directory / arm
    files = proof_paths(directory, arm) + [directory / 'runtime.json', directory / 'generations.json',
                                         target / 'candidate.json']
    for checkpoint, root in ((directory / 'generations.json', directory),
                             (target / 'features.json', target)):
        files.extend(root / 'traces' / (entry['trace_ref'] + '.json')
                     for entry in read(checkpoint)['entries'].values() if entry['status'] == 'ok')
    return files


def asset_bytes(directory, arm):
    from .training import blob
    assets = {name: (directory / name).read_bytes() for name in ('prompt.md', 'profile.json', 'reference.json')}
    assets.update({name: (directory / arm / name).read_bytes() for name in ('correction.json', 'scorer.json')})
    assets['source_judge.json'] = blob({'origin': ORIGIN, 'study': directory.name, 'arm': arm})
    return assets


def learning_record(directory, spec, arm, assets):
    return {'schema': 2, 'verified': True, 'information_end': spec['information_end'],
        'asset_files': {name: hashlib.sha256(value).hexdigest() for name, value in assets.items()},
        'evidence_files': {str(path.resolve()): sha256_file(path) for path in proof_paths(directory, arm)}}


def candidate_config(spec, assets):
    return {**spec['judge_policy'],
        'assets': {name: hashlib.sha256(value).hexdigest() for name, value in assets.items() if name != 'prompt.md'},
        'prompt_sha256': hashlib.sha256(assets['prompt.md']).hexdigest()}


def fit_candidate(directory, spec, arm, rows, entries):
    from .training import blob
    from .training_selection import require_rows
    validate_spec(spec)
    require_rows(directory, spec, rows)
    if arm != ARM:
        raise ConfigError('GBDT fit cannot use an unselected arm or partial training')
    target = directory / arm
    artifact = target / 'scorer.json'
    if not artifact.exists():
        save_once(artifact, gbdt_evidence._refit(spec['recipe'], *matrices(directory, rows, entries)))
    save_once(target / 'correction.json', read(directory / 'model_template.json'))
    if not (target / 'candidate.json').exists():
        assets = asset_bytes(directory, arm)
        assets['learning.json'] = blob(learning_record(directory, spec, arm, assets))
        ref = versions.create_judge_version(candidate_config(spec, assets),
            {'origin': ORIGIN, 'study': directory.name}, assets=assets)
        save_once(target / 'candidate.json', {'judge_ref': ref, 'artifact_sha256': sha256_file(artifact)})
    return read(target / 'candidate.json')['judge_ref']


def verify_fit(directory, spec, arm, rows, entries):
    from .training import blob
    from .training_selection import require_rows
    validate_spec(spec)
    require_rows(directory, spec, rows)
    if arm != ARM:
        raise ConfigError('GBDT audit requires the full frozen training arm')
    target = directory / arm
    model = read(target / 'scorer.json')
    if model != gbdt_evidence._refit(spec['recipe'], *matrices(directory, rows, entries)):
        raise ConfigError('GBDT saved trees cannot be reproduced from training features')
    if read(target / 'correction.json') != read(directory / 'model_template.json'):
        raise ConfigError('GBDT schema carrier retained learned or foreign weights')
    receipt = read(target / 'candidate.json')
    if receipt['artifact_sha256'] != sha256_file(target / 'scorer.json'):
        raise ConfigError('GBDT candidate receipt differs')
    info = versions.judge_dir(receipt['judge_ref'])
    assets = asset_bytes(directory, arm)
    assets['learning.json'] = blob(learning_record(directory, spec, arm, assets))
    if info['config'] != candidate_config(spec, assets):
        raise ConfigError('GBDT candidate policy differs from its frozen source')
    for name, value in assets.items():
        if (info['dir'] / name).read_bytes() != value:
            raise ConfigError('GBDT candidate asset differs: ' + name)
    return {'judge_ref': receipt['judge_ref'], 'training_cases': len(rows), 'dimensions': model['dimensions']}
