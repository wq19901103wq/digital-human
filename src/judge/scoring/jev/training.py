"""Bound two-stage training inputs and exact source intersections."""
from src.data.history.sources import digest
from src.infrastructure.config import sha256_file
from src.infrastructure.storage import read_json
from .adapter import clean, require


def training_scope(paths, manifest):
    """Link both training stages and the reserved private-chat sources to the model."""
    first, second = (read_json(paths[k]) for k in ('first_config', 'config'))
    weights = read_json(paths['run'])
    require(first['stage'] == 'individual' and second['stage'] == 'paired'
            and first['revision'] == second['revision'] and first['question'] == second['question']
            and second['parent'] == read_json(paths['first_run'])['adapter'] == sha256_file(paths['first_adapter'])
            and weights['adapter'] == sha256_file(paths['adapter'])
            and weights['fusion'] == sha256_file(paths['fusion'])
            and second['columns'] == sha256_file(paths['columns'])
            and second['echo'] == read_json(paths['echo'])['delta'], 'JEV 两阶段权重或特征配置不匹配')
    for key, config in [('personal', first), ('training', second)]:
        rows = read_json(paths[key])
        require(len(rows) == config['samples'] and digest(rows) == config['training'], 'JEV 训练材料变化')
        del rows
    private = read_json(paths['private'])['protected']
    for role, field in [('judge_development', 'development'), ('fixed_test', 'fixed')]:
        require(private[role]['sha256'] == manifest[field], '私聊预留记录不匹配')
    source = read_json(paths['sources'])
    counts = source['counts']
    require(sum(counts['domains'].values()) == first['samples']
            and counts['stage_two']['mapped'] == second['samples']
            and counts['linked_to_base'] == counts['additional']
            and not counts['group_base']['unmapped'] and not counts['echo']['unmapped']
            and set(source['stages']) == {'stage_one', 'stage_two', 'echo'}, 'JEV 来源索引不完整')
    return {name: {k: set(values) for k, values in row.items()} for name, row in source['stages'].items()}


def overlaps(cases, training):
    found = []
    for case in cases:
        last = case['context'][-1]
        chat = case['source_span']['chat_id']
        peers = [chat.rsplit(':', 1)[-1]]
        if case['chat_type'] == 'private':
            peers.append(chat)
        keys = {digest([p, last['timestamp'], clean(last['text'])]) for p in peers}
        answers = set(case['reply_message_ids'])
        messages = answers.union(case['context_message_ids'])
        for index in training.values():
            if (keys & index['event'] or case['context_message_ids'][-1] in index['anchor']
                    or answers & index['message'] or messages & index['reply_id'] or answers & index['wiki']):
                found.append(case['case_id'])
                break
    return found


def freeze(profile, manifest_path, baseline, client):
    import hashlib
    import json
    from pathlib import Path

    manifest = read_json(manifest_path)
    files = manifest['files']
    inputs = {k: Path(f['path']) for k, f in files.items()}
    require(sha256_file(manifest_path) == profile['manifest_sha256']
            and all(sha256_file(path) == files[k]['sha256'] for k, path in inputs.items()),
            '冻结的训练来源或判分输入变化')
    training = training_scope(inputs, manifest)
    config = baseline['config']
    assets = {k: (baseline['dir'] / k).read_bytes() for k in ('prompt.md', 'base_layout.json', 'feature_channel.json')}
    assets.update({'adapter.safetensors': inputs['adapter'].read_bytes(), 'features.safetensors': inputs['fusion'].read_bytes(),
                   'paired.json': inputs['config'].read_bytes(), 'question.json': Path(profile['question']).read_bytes()})
    runtime = {k: profile[k] for k in ('model', 'model_sha256', 'revision', 'python')}
    runtime['client'] = str(client)
    extractor = {k: v for k, v in config.items() if k not in ('assets', 'prompt_sha256')}
    implementation = {name: sha256_file(Path(__file__).with_name(name))
                      for name in ('adapter.py', 'runtime.py', 'worker.py')}
    behavior = dict(mode=profile['mode'], extractor=extractor, runtime=runtime, implementation=implementation,
                    share_ref=config['share_ref'], share_sha256=config['share_sha256'])
    source = dict(origin='paired_archive_v1', manifest=str(manifest_path), sha256=profile['manifest_sha256'],
                  data=manifest['data'], development=manifest['development'], fixed=manifest['fixed'],
                  extractor_ref=baseline['id'], behavior=digest(behavior))
    assets['source_judge.json'] = json.dumps(source, sort_keys=True).encode()
    hashes = {k: hashlib.sha256(blob).hexdigest() for k, blob in assets.items()}
    evidence = {str(manifest_path): source['sha256'], str(baseline['dir'] / 'config.json'): sha256_file(baseline['dir'] / 'config.json')}
    evidence.update({f['path']: f['sha256'] for k, f in files.items()
                     if k not in ('index', 'panel', 'predictions', 'inference', 'overlap')})
    proof = dict(schema=1, verified=True, isolation='paired_archive_v1', data_ref=manifest['data'],
                 development=manifest['development'], fixed=manifest['fixed'], asset_files=hashes,
                 evidence_files=evidence)
    assets['learning.json'] = json.dumps(proof, sort_keys=True).encode()
    return dict(behavior, assets={**hashes, 'learning.json': hashlib.sha256(assets['learning.json']).hexdigest()}), assets, training


def verify(data_ref, directory, record, source):
    config = read_json(directory / 'config.json')
    manifest = read_json(source['manifest'])
    files = manifest['files']
    evidence = record['evidence_files']
    require(record['isolation'] == source['origin'] == 'paired_archive_v1'
            and data_ref == record['data_ref'] == source['data'] == manifest['data']
            and source['sha256'] == evidence[source['manifest']]
            and all(source[k] == record[k] == manifest[k] for k in ('development', 'fixed'))
            and source['behavior'] == digest({k: v for k, v in config.items() if k not in ('assets', 'prompt_sha256')})
            and all(record['asset_files'][name] == files[k]['sha256'] for name, k in (
                ('adapter.safetensors', 'adapter'), ('features.safetensors', 'fusion'), ('paired.json', 'config')))
            and all(evidence.get(files[k]['path']) == files[k]['sha256'] for k in
                    ('personal', 'training', 'sources', 'private', 'echo', 'first_config', 'config', 'run'))
            and sha256_file(directory / 'learning.json') == config['assets']['learning.json'],
            '已冻结的模型、来源或数据版本变化')
