"""Single-draw, local-only replay of a frozen two-stage JEV model and Luna observations."""
from collections import Counter
import json
import math
from pathlib import Path

from src.data.history.sources import digest, load, stamp
from src.infrastructure.config import ConfigError, load_settings, sha256_file, valid_name
from src.infrastructure.storage import file_lock, read_json, write_json
from src.judge.features import citation_features as channel
from src.iteration import datasets, experiment, gates, generation_reuse, protocol, record_contract, runner, versions
from src.iteration.materials import validation
from src.iteration.materials.seals import InputSeal


from src.judge.scoring.jev.adapter import clean, require
from src.judge.scoring.jev.training import overlaps, training_scope


def bind_candidate(paths, manifest, approval):
    """Freeze local assets without copying the baseline's training certificate."""
    baseline = versions.judge_dir(manifest['judge'])
    candidate = 'j-jev-' + approval[:20]
    assets = {'prompt.md': (baseline['dir'] / 'prompt.md').read_bytes(),
              'adapter.safetensors': paths['adapter'].read_bytes(),
              'features.safetensors': paths['fusion'].read_bytes(),
              'paired.json': paths['config'].read_bytes()}
    import hashlib
    config = dict(mode='jev_cache_only', cache_manifest_sha256=approval,
                  assets={k: hashlib.sha256(v).hexdigest() for k,v in assets.items()},
                  prompt_sha256=sha256_file(baseline['dir'] / 'prompt.md'))
    if not (versions.JUDGE_ROOT / candidate).exists():
        versions.create_judge_version(config, dict(origin='jev_cache_only', adoption_allowed=False),
                                      version_dir_name=candidate, assets=assets)
    info = versions.judge_dir(candidate)
    require(info['config'] == config and all((info['dir']/k).read_bytes() == v for k,v in assets.items()),
            '本机候选与冻结模型不符')
    return candidate


def replay(case, row, binding, origin, panel, scores, layout):
    cid = case['case_id']
    if row.get('generation_status') == 'failed':
        return dict(case_id=cid, status='failed', reason=row['generation_error']['message'])
    folder, spec, branch = origin
    ref = valid_name(binding['trace'])
    path = folder / 'traces' / (ref + '.json')
    trace = read_json(path)
    require(trace['trace_ref'] == ref and generation_reuse.operation(trace, spec, branch, case)['replies']
            == row['ai_replies'], '生成实录与冻结回复不符')
    op, = [o for o in trace['operations'] if o['kind']=='judge' and o['branch']==branch
           and o['round']==0 and o['status']=='ok']
    events = op['events']
    mapping, = [e['data'] for e in events if e['kind']=='blind_mapping']
    correction, = [e['data'] for e in events if e['kind']=='correction']
    blind = mapping['blind_case']
    human, ai = mapping['human_option'], mapping['candidate_option']
    require({human,ai} == {'A','B'} and blind['option_'+human] == case['human_reply']
            and blind['option_'+ai] == row['ai_replies'] and blind['relationship'] == case['chat_type']
            and correction['identified_ai'] is op['result']['identified_ai']
            and type(correction['identified_ai']) is bool, '原始盲序或基线判定不匹配')
    parsed = next(e['data']['parsed'] for e in reversed(events) if e['kind']=='features'
                  and e['data'].get('valid') and 'utterance_attribution' in e['data']['parsed'])
    vectors = channel.option_vectors(layout, channel.parse_response(json.dumps(parsed), blind),
                                     blind, mapping['context_metadata'])
    key = binding['key']
    inputs = panel[key]
    require(digest(inputs) == key and [v.tolist() for v in vectors] == inputs['vectors']
            and len(inputs['states']) == 2 and len(vectors[0]) == 392, 'JEV 输入或共享特征与原始抽取不符')
    speakers, messages = {}, []
    for m in case['context'][-8:]:
        who = 'self' if m['is_self'] else speakers.setdefault(m['sender'], 'p'+str(len(speakers)+1))
        messages.append(dict(speaker=who, text=clean(m['text'])))
    for state, side in zip(inputs['states'], 'AB'):
        require(state['messages'] == messages and state['draft'] ==
                [clean(t) for t in blind['option_'+side] if clean(t)], 'JEV 缓存的上文或选项顺序变化')
    a,b = scores[key]['logits']
    require(math.isfinite(a-b) and scores[key]['margin'] == a-b, 'JEV 缓存分数不完整')
    old = op['result']['identified_ai']
    new = (a >= b) == (human == 'A')
    result = dict(case_id=cid, status='ok', baseline_correct=old, candidate_correct=new,
                  source_experiment=folder.name, source_trace=ref, source_sha256=sha256_file(path),
                  input_sha256=key, generation_trace_ref=row['generation_trace_ref'])
    if old != new:
        result.update(flip_verified=True, baseline_votes=[old], candidate_votes=[new],
                      baseline_identified_final=old, candidate_identified_final=new)
    return result


def observations(manifest, paths, pack, cases, baseline):
    run = read_json(paths['inference'])
    panel, scores = read_json(paths['panel']), read_json(paths['predictions'])
    require(run['adapter'] == sha256_file(paths['adapter']) and run['features'] == sha256_file(paths['fusion'])
            and digest(panel) == run['inputs'] and digest(scores) == run['scores']
            and set(scores) == set(panel) and len(scores) == run['n'], '模型输出与推理回执不匹配')
    layout = channel.load_layout(read_json(baseline/'base_layout.json'))
    require(sha256_file(baseline/'base_layout.json') == manifest['layout']
            and sha256_file(baseline/'feature_channel.json') == manifest['channel'], '共享特征版本变化')
    bindings = read_json(paths['index'])
    require([r['case'] for r in bindings] == [c['case_id'] for c in cases], '缓存索引与原开发题单不匹配')
    recipe = pack['generation_proof']['recipe']
    origins = {}
    for name in {b['source'] for b in bindings if b.get('source')}:
        folder, spec, branch = generation_reuse.source(recipe, name, cases)
        assets = spec['evaluation_materials']['versions'][baseline.name]
        require(spec['judge_ref'] == baseline.name and assets and all(
            sha256_file(baseline/k) == v for k,v in assets.items()), '来源试验的 Judge 资产不符')
        origins[name] = (folder, spec, branch)
    return [replay(case, row, binding, origins.get(binding.get('source')), panel, scores, layout)
            for case,row,binding in zip(cases, pack['rows'], bindings)]


def fixed_inventory(data, manifest, training):
    """Look only for existing same-purpose sources. Do not allocate an empty batch."""
    cases = load(data).role('fixed_test')
    require(sha256_file(datasets.case_path(data, 'fixed_test')) == manifest['fixed'],
            '固定题清单变化')
    conflicts = overlaps(cases, training)
    candidates = []
    if not conflicts:
        for path in sorted((versions.PRIVATE/'experiments').glob('*/spec.json')):
            spec = read_json(path)
            if (spec.get('kind') == 'gen_ab' and spec.get('dataset') == 'fixed_test'
                    and spec.get('data_ref') == data.name and spec.get('acceptance')
                    and spec['protocol'].get('force_reply') is True
                    and manifest['generator'] in (spec['baseline_ref'], spec['candidate_ref'])):
                candidates.append(path.parent.name)
    packs = []
    if not conflicts:
        for path in sorted((versions.PRIVATE/'judge_eval').glob('*/recipe.json')):
            recipe = read_json(path)
            if (recipe.get('data_ref') == data.name and recipe.get('generator_ref') == manifest['generator']
                    and recipe.get('dataset') == 'fixed_test' and recipe.get('acceptance')
                    and (path.parent/'pack.json').exists()):
                packs.append(path.parent.name)
    return dict(planned=len(cases), by_chat_type=Counter(c['chat_type'] for c in cases),
                training_conflicts=len(conflicts), generation_sources=candidates, packs=packs,
                status='blocked_by_overlap' if conflicts else
                ('sources_found' if candidates or packs else 'no_same_condition_cache'))


def local_entry(directory: Path, approval: str, proto: dict) -> dict:
    """Local inventory only. Never issue a transferable promotion receipt."""
    current = versions.load_pointers()
    spec, state = experiment.spec_of(directory), experiment.state_of(directory)
    binding = spec['jev_cache']
    candidate = versions.judge_dir(spec['candidate_ref'])['config']
    if not (spec['kind'] == 'judge_eval' and spec['dataset'] == 'development'
            and spec['adoption_allowed'] is False and spec['against_production']
            and state['status'] == 'finished' and state['verdict'] == 'local_pass'
            and spec['protocol'] == proto and spec['data_ref'] == current['data']
            and spec['baseline_ref'] == current['production_judge']
            and spec['generator_ref'] == current['production_gen']
            and candidate.get('mode') == 'jev_cache_only'
            and binding['manifest_sha256'] == candidate['cache_manifest_sha256'] == approval):
        raise ConfigError('本机 JEV 开发证据不匹配')
    gates.verify_materials(spec, historical_directory=directory)
    rows = gates.development_rows(spec, historical_directory=directory)
    record_contract.validate_completion(directory, state['metrics'])
    final, _ = protocol.summarize_final_records(directory / 'cases.jsonl')
    if digest([final[r['case_id']] for r in rows]) != binding['records_sha256']:
        raise ConfigError('JEV 逐题记录变化')
    metrics = gates.confirmed_metrics(directory, rows, spec)
    if (any(state['metrics'][k] != v for k,v in metrics.items())
            or protocol.decide(metrics, 'development', proto, higher_is_better=True)['verdict']
            != 'merge_to_iteration_baseline'):
        raise ConfigError('JEV 开发成绩未达到冻结门槛')
    need = gates.required_fixed_wins(proto, metrics)
    return dict(scope='local_cache_only', eligible=metrics['net_win_confirmed'] >= need,
                required_net_win=need, pairs=metrics['pairs'], net_win_confirmed=metrics['net_win_confirmed'])


def run(path, approval, *, fixed=False):
    require(sha256_file(path) == approval, '开发例外未绑定当前清单')
    manifest = read_json(path)
    ptr = versions.load_pointers()
    require(manifest['schema'] == 1 and manifest['data'] == ptr['data']
            and manifest['generator'] == ptr['production_gen']
            and manifest['judge'] == ptr['production_judge'] == ptr['iteration_judge'],
            '开发数据、生产生成器或 Judge 已变化')
    proto = experiment._protocol_snapshot(load_settings())
    require(proto['flip_extra_rounds'] == 0 and proto['force_reply'] is True, '仅支持单票强制生成协议')
    data = versions.data_version_dir(ptr['data'])
    baseline = versions.judge_dir(manifest['judge'])['dir']
    pack_path = versions.PRIVATE/'judge_eval'/valid_name(manifest['pack'])/'pack.json'
    paths = {k:Path(v['path']) for k,v in manifest['files'].items()}
    seal = InputSeal({p:stamp(p) for p in [path, versions.POINTERS_PATH, pack_path, *paths.values()]})
    require(sha256_file(path) == approval and all(sha256_file(p) == manifest['files'][k]['sha256']
            for k,p in paths.items()), '冻结的本机输入变化')
    require(sha256_file(datasets.case_path(data,'judge_development')) == manifest['development']
            and sha256_file(pack_path) == manifest['pack_sha256'], '评测包或开发题单已变化')
    pack = read_json(pack_path)
    recipe = pack['generation_proof']['recipe']
    require(pack['pack_id'] == manifest['pack'] and pack['data_ref'] == data.name
            and pack['c0_gen_version'] == manifest['generator'] and recipe.get('cache_only') is True
            and recipe.get('purpose') == 'judge_development' and recipe.get('generation_reuse'),
            '需要已认证的同生成器纯缓存开发包')
    datasets.assert_pack(data, pack, 'judge_development')
    validation.verify_pack(pack, 'development')
    gates.require_learning_materials(data.name, [baseline])
    cases = datasets.pack_cases(pack)
    training = training_scope(paths, manifest)
    hits = overlaps(cases, training)
    require(hits == manifest['development_exception'], '开发交集超出本轮授权范围')
    key = digest([approval, proto])[:20]
    directory = record_contract.directory('judge-jev-cache-' + key)
    if (directory/'spec.json').is_file() and experiment.state_of(directory)['status'] == 'finished':
        entry = local_entry(directory, approval, proto)
        report = read_json(directory/'jev-inventory.json', default=None)
        if report and fixed:
            require(report['fixed_entry'] == entry, '历史准入记录变化')
            seal.check()
            return report
        saved = experiment.spec_of(directory)
        candidate = saved['candidate_ref']
    else:
        records = observations(manifest, paths, pack, cases, baseline)
        seal.check()
        with file_lock(versions.PRIVATE/'.iteration.lock'):
            candidate = bind_candidate(paths, manifest, approval)
            spec = dict(id=directory.name, kind='judge_eval', dataset='development', data_ref=data.name,
                        baseline_ref=baseline.name, judge_ref=baseline.name, candidate_ref=candidate,
                        generator_ref=manifest['generator'], protocol=proto, purpose_snapshot=datasets.snapshot(data),
                        pack_ref=manifest['pack'], pack_sha256=manifest['pack_sha256'], against_production=True,
                        single_change='Shared feature scorer to frozen local JEV', adoption_allowed=False,
                        jev_cache=dict(manifest_sha256=approval, allowed_development_cases=hits,
                                       records_sha256=digest(records), implementation=sha256_file(Path(__file__))))
            spec['evaluation_materials'] = gates.materials(spec)
            if not (directory/'spec.json').exists():
                directory.mkdir(exist_ok=True)
                experiment.write_spec(directory, spec)
            saved = experiment.spec_of(directory)
            require(saved == dict(spec,record_contract=record_contract.plan(pack['rows'])), '已登记实验条件变化')
    with file_lock(directory/'.run.lock', blocking=False):
        if experiment.state_of(directory)['status'] != 'finished':
            prior,_ = protocol.summarize_final_records(directory/'cases.jsonl')
            with record_contract.writer(directory) as append:
                for row in records:
                    if prior.get(row['case_id']) != row:
                        append(row)
            runner.finish_judge(directory, saved, pack, seal, local_only=True)
        state = experiment.state_of(directory)
        report = dict(experiment=directory.name, candidate=candidate, scope='local_cache_only',
                      status=state['status'], verdict=state['verdict'], metrics=state['metrics'],
                      overlap=len(hits), adoption_allowed=False)
        if state['verdict'] == 'local_pass':
            entry = local_entry(directory, approval, proto)
            report['fixed_entry'] = entry
            if fixed and entry['eligible']:
                report['fixed_inventory'] = fixed_inventory(data, manifest, training)
        seal.check()
        target = directory/('jev-inventory.json' if fixed else 'jev-development.json')
        if read_json(target, default={}) != report:
            write_json(target, report)
        return report
