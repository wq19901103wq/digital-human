"""Explicit, immutable acceptance of failed generations in an existing study."""
from __future__ import annotations

from src.infrastructure.cache import digest
from src.infrastructure.config import ConfigError, sha256_file
from src.infrastructure.storage import file_lock, read_json as read, write_once_json as save_once

FILENAME = 'training_selection.json'


def _value(directory, spec, cases, generated, excluded_ids, reason):
    from .training_operations import check_generations
    if spec.get('kind') != 'history_gbdt_training' or not str(reason).strip():
        raise ConfigError('training selection requires a GBDT study and explicit authorization reason')
    check_generations(generated, cases, digest(spec))
    identifiers = [case['case_id'] for case in cases]
    entries = generated['entries']
    if (len(identifiers) != spec['training_total'] or len(set(identifiers)) != len(identifiers)
            or set(entries) != set(identifiers)):
        raise ConfigError('training selection cannot omit missing, duplicate or unplanned cases')
    failed = {key for key, entry in entries.items() if entry['status'] == 'failed'}
    if (not failed or failed != set(excluded_ids) or len(excluded_ids) != len(failed)
            or any(entry['status'] not in ('ok', 'failed') for entry in entries.values())):
        raise ConfigError('training selection must explicitly accept exactly the failed generations')
    selected = [key for key in identifiers if key not in failed]
    if not selected or failed.intersection(spec.get('preflight_case_ids', identifiers[:2])):
        raise ConfigError('training selection cannot remove all training or the completed preflight')
    return dict(schema=1, kind='accepted_generation_failures_v1', reason=reason,
                spec_sha256=sha256_file(directory / 'spec.json'),
                sources_sha256=sha256_file(directory / 'sources.json'),
                generations_sha256=digest(generated), planned_cases=len(cases),
                training_case_ids=selected,
                excluded={key: entries[key] for key in identifiers if key in failed})


def load(directory, spec, cases=None, generated=None):
    path = directory / FILENAME
    if not path.exists():
        return None
    value = read(path)
    cases = read(directory / 'sources.json')['train'] if cases is None else cases
    generated = read(directory / 'generations.json') if generated is None else generated
    expected = _value(directory, spec, cases, generated, list(value['excluded']), value['reason'])
    if value != expected:
        raise ConfigError('approved training selection or its frozen inputs changed')
    return value


def accept(name, case_ids, reason):
    from . import branches, versions
    directory = versions.PRIVATE / 'judge_training' / branches._name(name)
    with file_lock(directory / '.run.lock', blocking=False):
        spec = read(directory / 'spec.json')
        value = _value(directory, spec, read(directory / 'sources.json')['train'],
                       read(directory / 'generations.json'), case_ids, reason)
        path = directory / FILENAME
        if path.exists():
            if load(directory, spec) != value:
                raise ConfigError('an approved training selection cannot be replaced')
            return value
        artifacts = ('spec.json', 'training.json', 'features.json', 'scorer.json', 'candidate.json')
        if ((directory / 'audit.json').exists() or any((directory / arm / name).exists()
                for arm in spec['feature_configs'] for name in artifacts)):
            raise ConfigError('accept failed generations before full feature extraction or fitting')
        save_once(path, value)
        return value


def require_rows(directory, spec, rows):
    selected = load(directory, spec)
    if selected is None:
        if len(rows) != spec['training_total']:
            raise ConfigError('unapproved partial training: generation incomplete')
    elif [row['case_id'] for row in rows] != selected['training_case_ids']:
        raise ConfigError('training rows differ from the approved generation selection')
