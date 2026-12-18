"""Instance-scoped offline Judge dispatch. Never adopts or contacts a generator."""
import json
import os

from src.data.history.sources import digest
from src.infrastructure.config import ConfigError, ROOT, load_settings, sha256_file, valid_name
from src.infrastructure.storage import file_lock, read_json, write_json
from src.bootstrap.judge_archive import workflow as archive
from src.infrastructure.predictions import ScoreCache
from . import versions
from .materials import validation


def task(name):
    directory = versions.PRIVATE / 'analysis' / 'offline-judge'
    profile = read_json(directory / (valid_name(name) + '.json'))
    return directory / digest(profile), profile


def selected(work):
    pointers = versions.load_pointers()
    saved = read_json(work / 'selection.json', default=None)
    if saved and all(pointers[k] == saved['pointers_after'][k]
                     for k in ('production_judge', 'iteration_judge', 'data', 'production_gen')):
        return saved


def run(name='default', *, prepare=False):
    work, profile = task(name)
    directory = work.parent
    if not prepare and (receipt := selected(work)):
        return dict(receipt['result'], adopted=receipt['pointers_after']['production_judge'])
    settings = ROOT / 'config' / (valid_name(profile['settings']) + '.yaml')
    if sha256_file(settings) != profile['settings_sha256']:
        raise ConfigError('冻结协议设置已变化')
    prior = os.environ.get('DH_SETTINGS_FILE')
    os.environ['DH_SETTINGS_FILE'] = str(settings)
    try:
        with file_lock(directory / '.run.lock', blocking=False), validation.verified_materials():
            settings = load_settings()
            spec, development, material = archive.development(profile, settings)
            fixed, counts = None, {}
            if development['eligible']:
                fixed, counts = archive.fixed_test(profile, settings, work, spec, material, ScoreCache)
            result = dict(scope='offline', candidate=spec['candidate_ref'], baseline=spec['baseline_ref'],
                          development=development, fixed=fixed, cache=counts,
                          thresholds_met=bool(fixed and fixed['verdict'] == 'local_pass'))
            if prepare:
                if not result['thresholds_met']:
                    raise ConfigError('本机同稿对照未达到采用门槛')
                config, assets = archive.freeze_candidate(profile, material, spec, fixed)
                return work, spec, result, config, assets
            write_json(work / 'result.json', result)
            return result
    finally:
        if prior is None:
            os.environ.pop('DH_SETTINGS_FILE', None)
        else:
            os.environ['DH_SETTINGS_FILE'] = prior


def command(args):
    os.umask(0o077)
    try:
        result = run(args.profile)
    except (ConfigError, OSError, ValueError, KeyError) as exc:
        raise SystemExit(json.dumps(dict(status='blocked', reason=str(exc)), ensure_ascii=False)) from exc
    print(json.dumps(result, ensure_ascii=False, indent=2))


def register(sub, *, compatibility=False):
    job = sub.add_parser('offline-judge', help='按实例配置复用同条件材料、补本机缺分并报告资格')
    job.add_argument('--profile', default='default')
    job.set_defaults(func=command)
    if compatibility:
        from src.bootstrap import judge_archive
        judge_archive.register_legacy(sub)
