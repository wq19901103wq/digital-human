"""Bind historical sources to the scoring adapter, independently of their folder names."""
import json
from pathlib import Path

from src.data.history.sources import digest
from src.infrastructure.config import ConfigError, sha256_file
from src.infrastructure.storage import read_json
from src.iteration import experiment, record_contract, versions
from src.judge.judge import build_judge
from . import legacy, rpa
from src.judge.scoring.jev import adapter
from src.judge.scoring.jev.adapter import state
from .legacy import require


def find(root, pattern, expected):
    for path in sorted(root.glob(pattern)):
        if path.is_file() and sha256_file(path) == expected:
            return path
    raise ConfigError('未找到冻结来源 ' + pattern + ' ' + expected[:12])


def import_scores(cache, root, manifest, archive_sha, assets):
    for path in sorted(root.glob('*/inference.json')):
        folder = path.parent
        run = read_json(path)
        if (run.get('adapter') != assets['adapter.safetensors']
                or run.get('features') != assets['features.safetensors']):
            continue
        source = read_json(folder / 'materials.json', default={})
        if (source.get('summary') != archive_sha or source.get('channel') != manifest['channel']
                or source.get('fixed') != manifest['fixed'] or source.get('gen') != manifest['generator']
                or source.get('judge') != manifest['judge'] or source.get('dataset') != manifest['data']):
            continue
        predictions = read_json(folder / 'predictions.local.json', default=None)
        if predictions is None:
            continue
        require(run['inputs'] == source['inputs'] and run['scores'] == digest(predictions)
                and run['n'] == len(predictions), '判分库与推理回执不符')
        cache.include(predictions)


def contexts(manifest):
    result = set()
    for key in ('personal', 'training'):
        source = manifest['files'][key]
        path = Path(source['path'])
        require(sha256_file(path) == source['sha256'], '训练隔离来源发生变化')
        rows = read_json(path)
        states = ((r['state'] for r in rows.values()) if key == 'personal'
                  else (s for r in rows for s in r['states']))
        result.update(digest(s['messages']) for s in states)
        del rows
    return result


def relative(root, name):
    path = (root / name).resolve()
    require(path.is_relative_to(root), '历史档案路径越界')
    return path


def bind_trace(judge, root, summary, row, case):
    base = row['base']
    path = relative(root, base['steps'])
    require(path.parent.name == 'steps', '历史判分路径不符')
    original = read_json(path.parent.parent / 'results' / f"{row['number']:04d}.json")
    draft = original['draft']
    require(original['trace_id'] == base['trace_id'] and original['case_id'] == case['case_id']
            and draft['binding']['generator'] == summary['baseline']
            and draft['binding']['parent_data'] == summary['dataset'], '原稿来源不符')
    if base.get('supplemental_score'):
        extra = read_json(relative(root, base['supplemental_score']))
        path = relative(root, extra['score_steps'])
    events = [json.loads(line) for line in path.read_text().splitlines()]
    ok = [e for e in events if e.get('status') == 'ok']
    bridge, = [e for e in ok if e['kind'] == 'bridge.score']
    mapping, = [e['result'] for e in ok if e['kind'] == 'blind_mapping']
    verdict, = [e['result'] for e in ok if e['kind'] == 'correction']
    req, score = bridge['request'], bridge['result']
    require(req['case'] == case and req['replies'] == draft['replies']
            and score['config_sha256'] == summary['judge_sha256'] and score['judge_ref'] == summary['judge']
            and score['identified_ai'] is base['ai'] is verdict['identified_ai']
            and base['ai'] == ((verdict['small_model_probability_a'] >= 0.5) == (mapping['human_option'] == 'A')),
            '历史判定、题目或稿件不符')
    parsed = next((e['result']['parsed'] for e in reversed(ok) if e['kind'] == 'features'
                   and e['result'].get('valid') and 'utterance_attribution' in e['result']['parsed']), None)
    if parsed is None:
        return None
    judge.bind(case, req['replies'], mapping, parsed)
    item = dict(draft_trace=base['trace_id'], n=row['number'], judge=base['ai'],
                trace=str(path.relative_to(root)), web=base['web'])
    return item, req['replies']


def score_fixed(judge, protected, root, summary, stored, cases):
    bound, excluded = {}, set()
    for number, case in enumerate(cases, 1):
        cid = case['case_id']
        row = stored.get(cid)
        if not row or (row.get('base') or {}).get('status') != 'scored':
            continue
        require(row['number'] == number and row['chat_type'] == case['chat_type'], '固定题题序不符')
        base = row['base']
        if not base.get('steps') or base.get('web') not in ('archived', 'unused', 'missing'):
            continue
        if digest(state(case, [])['messages']) in protected:
            excluded.add(cid)
            continue
        try:
            pair = bind_trace(judge, root, summary, row, case)
        except FileNotFoundError:
            continue
        if pair:
            bound[cid] = (case, *pair)
    judge.complete()
    return {cid: (item, judge.is_ai(case, replies))
            for cid, (case, item, replies) in bound.items()}, excluded


def development(profile, settings):
    approval = profile['manifest_sha256']
    root = Path(profile['sources'])
    path = find(root, '*/jev-*.local.json', approval)
    manifest = read_json(path)
    proto = experiment._protocol_snapshot(settings)
    dev = record_contract.directory('judge-jev-cache-' + digest([approval, proto])[:20])
    if not (dev / 'jev-inventory.json').is_file():
        legacy.run(path, approval, fixed=True)
    spec = experiment.spec_of(dev)
    entry = legacy.local_entry(dev, approval, proto)
    require(versions.load_pointers()['iteration_judge'] == spec['baseline_ref']
            and spec['jev_cache']['allowed_development_cases'] == manifest['development_exception'],
            '开发授权或迭代基线已变化')
    development = dict(entry, overlap=len(manifest['development_exception']), experiment=dev.name)
    return spec, development, (path, manifest, entry)


def fixed_test(profile, settings, work, spec, material, cache_factory):
    path, manifest, entry = material
    approval = profile['manifest_sha256']
    root = Path(profile['sources'])
    archive = find(Path(profile['archives']), '*/*/summary-*.json', profile['archive_sha256'])
    info = versions.judge_dir(spec['candidate_ref'])
    assets = info['config']['assets']
    require(all(assets[name] == manifest['files'][key]['sha256'] for name, key in (
        ('adapter.safetensors', 'adapter'), ('features.safetensors', 'fusion'), ('paired.json', 'config'))),
        '缓存候选与本机模型不符')
    baseline = versions.judge_dir(spec['baseline_ref'])['dir']
    require(sha256_file(baseline / 'feature_channel.json') == manifest['channel'], '共享特征通道已变化')
    identity = [profile['mode'], profile['model_sha256'], assets, manifest['channel'], manifest['layout'],
                sha256_file(Path(adapter.__file__)), sha256_file(Path(adapter.__file__).with_name('worker.py'))]
    cache = cache_factory(versions.PRIVATE / '.cache' / 'offline-judge', identity)
    import_scores(cache, root, manifest, profile['archive_sha256'], assets)
    options = dict(profile=profile, cache=cache, layout=baseline / 'base_layout.json', layout_sha256=manifest['layout'])
    judge = build_judge(dict(settings, offline_judge=options),
                        dict(dir=info['dir'], config=dict(mode=profile['mode'], assets=assets)))

    def score(*args):
        return score_fixed(judge, contexts(manifest), *args)

    fixed = rpa.run(path, approval, archive, reuse_web_drafts=True, scorer=score, output=work, entry=entry)
    return fixed, cache.counts


def freeze_candidate(profile, material, spec, fixed):
    """Rebind the measured assets to a new runnable Judge, keeping every old record immutable."""
    from src.infrastructure.config import ROOT
    from src.iteration import datasets
    from src.judge.scoring.jev.training import freeze, overlaps
    path, manifest, _ = material
    data = versions.data_version_dir(spec['data_ref'])
    baseline = versions.judge_dir(spec['baseline_ref'])
    version = baseline['config']['feature_llm']['codex_cli_version']
    tools = ROOT / 'private' / 'tools' / ('judge-' + version) / 'node_modules' / '@openai'
    client, = tools.glob('codex-*/vendor/*/bin/codex')
    config, assets, training = freeze(profile, path, baseline, client)
    for role, key in (('judge_development', 'development'), ('fixed_test', 'fixed')):
        source = datasets.case_path(data, role)
        require(sha256_file(source) == manifest[key], '题集版本已变化')
        ids = overlaps([json.loads(line) for line in source.read_text().splitlines()], training)
        expected = manifest['development_exception'] if key == 'development' else []
        require(ids == expected, '训练交集超出本轮授权范围')
    require(fixed['policy'] == 'scored_web_drafts_silence_zero_v2'
            and fixed['archive_sha256'] == profile['archive_sha256']
            and fixed['fixed_sha256'] == manifest['fixed']
            and fixed['candidate'] == spec['candidate_ref'], '判分策略与已测权重不符')
    return config, assets
