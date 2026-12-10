"""Reuse frozen same-purpose generations independently of their Judge outcome.

The source executor, source data/materials and each selected generation are
bound before pack creation. Missing outputs use the ordinary guarded builder.
"""
from __future__ import annotations

from src.infrastructure.config import ConfigError
from src.infrastructure.config import sha256_file
from src.infrastructure.config import valid_name
from . import runtime, versions
from src.infrastructure.storage import read_json


def require(condition, message):
    if not condition:
        raise ConfigError('生成复用：' + message)


def _same_generation_materials(recipe, saved, current):
    from .materials import validation
    if validation.same_materials(saved, current):
        return True
    development = (recipe.get('dataset') == 'development'
                   and recipe.get('purpose') == 'judge_development'
                   and saved.get('role') == 'development' and current.get('role') == 'judge_development')
    fixed = (recipe.get('dataset') == recipe.get('purpose') == 'fixed_test'
             and saved.get('role') == current.get('role') == 'fixed_test')
    if recipe.get('kind') != 'judge_pack' or not (development or fixed):
        return False
    generator = str(versions.generator_dir(recipe['generator_ref']).resolve())
    saved_materials, current_materials = saved.get('materials'), current.get('materials')
    if not (isinstance(saved_materials, dict) and isinstance(current_materials, dict)
            and set(current_materials) == {generator} and generator in saved_materials):
        return False
    projected = {**saved, 'role': current['role'],
                 'materials': {generator: saved_materials[generator]}}
    if fixed and saved.get('data_ref') != current.get('data_ref'):
        from . import datasets
        old, new = (versions.data_version_dir(snapshot['data_ref']) for snapshot in (saved, current))
        proof = datasets.manifest(new).get('acceptance_repair', {})
        if proof.get('parent_ref') != saved['data_ref']:
            return False
        datasets.fixed_refresh_compatible(saved['data_ref'], current['data_ref'], required=True)
        for snapshot, directory in ((saved, old), (current, new)):
            sources = {name: sha256_file(directory / name) for name in
                       ('messages.jsonl', 'purposes.json', 'fewshot_pool.jsonl', 'report.json')}
            require(snapshot.get('sources') == sources
                    and snapshot.get('purposes') == datasets.snapshot(directory), '跨修复数据的快照与真实输入不符')
        projected.update(data_ref=current['data_ref'], sources=current['sources'], purposes=current['purposes'])
    return validation.same_materials(projected, current)


def _source_branch(recipe, spec):
    fixed = recipe.get('dataset') == 'fixed_test' and spec.get('dataset') == 'fixed_test'
    development = recipe.get('dataset') == 'development' and spec.get('dataset') == 'development'
    require(spec.get('kind') == 'gen_ab' and (development or fixed), '仅复用同用途生成，不跨固定验收')
    same_data = spec.get('data_ref') == recipe['data_ref']
    if not same_data and fixed:
        from . import datasets
        proof = datasets.manifest(versions.data_version_dir(recipe['data_ref'])).get('acceptance_repair', {})
        same_data = proof.get('parent_ref') == spec.get('data_ref')
    require(same_data and spec.get('protocol', {}).get('force_reply') is True, '数据或强制回复条件不符')
    branches = [side for side in ('baseline', 'candidate')
                if spec.get(side + '_ref') == recipe['generator_ref']]
    require(len(branches) == 1, '来源生成器分支不唯一或不匹配')
    return branches[0]


def _source_materials(recipe, directory, spec):
    old, current = spec.get('learning_snapshot', {}), recipe['learning_snapshot']
    require(old.get('data_ref') == spec.get('data_ref')
            and current.get('data_ref') == recipe['data_ref'], '快照数据版本与配方不符')
    require(_same_generation_materials(recipe, old, current), '原始数据、用途清单或冻结生成器材料变化')
    runtime.verify_historical_implementation(directory, old.get('guard_code'))


def source(recipe, experiment_id, cases):
    directory = versions.PRIVATE / 'experiments' / valid_name(experiment_id)
    spec = read_json(directory / 'spec.json')
    branch = _source_branch(recipe, spec)
    fixed = recipe.get('dataset') == 'fixed_test'
    if fixed:
        from . import acceptance
        require(recipe.get('kind') == 'judge_pack' and recipe.get('purpose') == 'fixed_test'
                and bool(recipe.get('acceptance')), '固定生成复用必须绑定目标验收 receipt')
        receipt = recipe['acceptance']
        require(receipt.get('data_ref') == recipe['data_ref']
                and receipt.get('binding', {}).get('generator_ref') == recipe['generator_ref']
                and receipt.get('binding', {}).get('kind') == 'judge_eval', '目标验收条件不符')
        require(acceptance.rows(receipt) == cases, '目标清单与验收 receipt 不符')
    _source_materials(recipe, directory, spec)
    return directory, spec, branch


def operation(trace, spec, branch, case):
    require(trace.get('case') == case and trace.get('case_id') == str(case['case_id']),
            '上文、答案或样本来源与冻结题目不符')
    require(all(trace.get('versions', {}).get(key) == spec.get(key) for key in
                ('kind', 'dataset', 'data_ref', 'baseline_ref', 'candidate_ref', 'judge_ref')),
            '生成实录版本不符')
    ops = [op for op in trace.get('operations', []) if op.get('kind') == 'generation'
           and op.get('branch') == branch and op.get('round') == 0 and op.get('status') == 'ok']
    require(len(ops) == 1, '缺少唯一的首轮成功生成')
    op = ops[0]
    require(op.get('input') == {'forced_reply': True}, '生成没有强制回复')
    replies = op.get('result', {}).get('replies')
    require(isinstance(replies, list) and bool(replies)
            and all(isinstance(s, str) and s.strip() for s in replies), '生成回复无效')
    return op['result']


def prepare(recipe, cases, experiment_id):
    directory, spec, branch = source(recipe, experiment_id, cases)
    return _select(directory, spec, branch, cases, experiment_id)


def _select(directory, spec, branch, cases, experiment_id):
    expected = {str(c['case_id']): c for c in cases}
    selected = {}
    # Earliest successful generation, regardless of Judge success or verdict.
    for path in sorted((directory / 'traces').glob('*.json')):
        trace = read_json(path)
        cid = trace.get('case_id')
        if cid not in expected or not any(op.get('kind') == 'generation'
                and op.get('branch') == branch and op.get('round') == 0
                and op.get('status') == 'ok' for op in trace.get('operations', [])):
            continue
        operation(trace, spec, branch, expected[cid])
        require(path.stem == trace.get('trace_ref'), '实录 ID 不符')
        rank = (trace['started_at'], path.name)
        if cid not in selected or rank < selected[cid][0]:
            selected[cid] = (rank, path)
    return {'schema': 1, 'experiment': experiment_id, 'branch': branch,
            'source_files': {name: sha256_file(directory / name)
                             for name in ('spec.json', 'runtime.json')},
            'traces': {cid: {'ref': p.stem, 'sha256': sha256_file(p)}
                       for cid, (_, p) in selected.items()}}


def inventory(data_ref, generator_ref, experiment_id, reference_pack):
    """Authenticate available fixed generations without claiming target acceptance."""
    from . import acceptance
    from .materials import validation
    reference = read_json(versions.PRIVATE / 'judge_eval' / valid_name(reference_pack) / 'recipe.json')
    reference_receipt = reference.get('acceptance', {})
    require(reference.get('dataset') == 'fixed_test' and reference.get('data_ref') == data_ref
            and reference_receipt.get('data_ref') == data_ref
            and reference_receipt.get('binding', {}).get('kind') == 'judge_eval'
            and reference_receipt['binding'].get('generator_ref') == reference.get('generator_ref'),
            '参考包未绑定同数据的正式固定题目')
    cases = acceptance.rows(reference_receipt)
    directory = versions.PRIVATE / 'experiments' / valid_name(experiment_id)
    spec = read_json(directory / 'spec.json')
    recipe = {'kind': 'judge_pack', 'dataset': 'fixed_test', 'purpose': 'fixed_test',
              'data_ref': data_ref, 'generator_ref': generator_ref}
    branch = _source_branch(recipe, spec)
    receipt = spec.get('acceptance', {})
    require(all(receipt.get(key) == reference_receipt.get(key) for key in
                ('data_ref', 'batch_id', 'rows_sha256', 'manifest_sha256')),
            '来源不属于原固定题目及顺序')
    require(acceptance.rows(receipt, spec) == cases, '来源题目与参考固定清单不符')
    with validation.verified_materials():
        recipe['learning_snapshot'] = validation.snapshot(data_ref,
            [versions.generator_dir(generator_ref)], 'fixed_test')
    _source_materials(recipe, directory, spec)
    proof = _select(directory, spec, branch, cases, experiment_id)
    missing = [str(case['case_id']) for case in cases if str(case['case_id']) not in proof['traces']]
    return {'schema': 1, 'scope': 'source_generation_only', 'data_ref': data_ref,
            'generator_ref': generator_ref, 'experiment': experiment_id, 'branch': branch,
            'reference_pack': reference_pack, 'batch_id': receipt['batch_id'],
            'rows_sha256': receipt['rows_sha256'], 'manifest_sha256': receipt['manifest_sha256'],
            'source_files': proof['source_files'], 'selected_traces_sha256': acceptance.digest(proof['traces']),
            'total': len(cases), 'reusable': len(proof['traces']), 'missing_case_ids': missing,
            'additional_generation_requests': len(missing), 'target_acceptance_created': False,
            'formal_entry_checked': False, 'judge_results_reused': False}


def load(recipe, cases):
    proof = recipe.get('generation_reuse')
    if not proof:
        return {}, []
    if proof.get('schema') == 2:
        return _load_pack(recipe, cases, proof)
    require(proof.get('schema') == 1, '未知复用证明格式')
    directory, spec, branch = source(recipe, proof['experiment'], cases)
    require(proof['branch'] == branch, '来源分支变化')
    require(set(proof['source_files']) == {'spec.json', 'runtime.json'}, '来源绑定不完整')
    paths = []
    for name, digest in proof['source_files'].items():
        path = directory / name
        require(sha256_file(path) == digest, '来源配方或运行环境变化')
        paths.append(path)
    expected = {str(c['case_id']): c for c in cases}
    results = {}
    for cid, binding in proof['traces'].items():
        require(cid in expected, '复用题目不属于目标清单')
        ref = valid_name(binding['ref'])
        path = directory / 'traces' / (ref + '.json')
        require(sha256_file(path) == binding['sha256'], '来源实录变化')
        trace = read_json(path)
        require(trace.get('trace_ref') == ref, '来源实录 ID 不符')
        results[cid] = {'result': operation(trace, spec, branch, expected[cid]),
                        'source': {'experiment': proof['experiment'], **binding}}
        paths.append(path)
    return results, paths


def _development_pack(recipe, cases, reference):
    """Authenticate the entire old pack before reusing unchanged development replies."""
    from . import datasets
    from .materials import validation
    require(recipe.get('kind') == 'judge_pack' and recipe.get('dataset') == 'development'
            and recipe.get('purpose') == 'judge_development', '回复包复用仅适用于完整 Judge 开发清单')
    path = versions.PRIVATE / 'judge_eval' / valid_name(reference) / 'pack.json'
    pack = read_json(path)
    require(pack.get('c0_gen_version') == recipe['generator_ref'], '回复包生成器不同')
    validation.verify_pack(pack, 'development')
    old = versions.data_version_dir(pack['data_ref'])
    current = versions.data_version_dir(recipe['data_ref'])
    datasets.fixed_refresh_compatible(pack['data_ref'], recipe['data_ref'], required=True)
    for directory in (old, current):
        datasets.assert_pack(directory, pack, 'judge_development')
    require(datasets.pack_cases(pack) == cases, '回复包题目、答案或顺序不同')
    for row in pack['rows']:
        replies = row.get('ai_replies')
        require(row.get('generation_status') != 'failed' and isinstance(replies, list)
                and bool(replies) and all(isinstance(s, str) and s.strip() for s in replies),
                '来源回复包包含未完成或无效生成')
    return path, pack


def prepare_pack(recipe, cases, reference):
    path, _ = _development_pack(recipe, cases, reference)
    return {'schema': 2, 'source_pack': reference, 'pack_sha256': sha256_file(path)}


def _load_pack(recipe, cases, proof):
    require(set(proof) == {'schema', 'source_pack', 'pack_sha256'}, '回复包复用绑定不完整')
    path = versions.PRIVATE / 'judge_eval' / valid_name(proof['source_pack']) / 'pack.json'
    require(sha256_file(path) == proof['pack_sha256'], '来源回复包变化')
    path, pack = _development_pack(recipe, cases, proof['source_pack'])
    return {str(row['case_id']): {'result': {'replies': row['ai_replies']},
            'source': {'pack': proof['source_pack'], 'sha256': proof['pack_sha256']}}
            for row in pack['rows']}, [path]


def verify_rows(recipe, cases, rows):
    reused, _ = load(recipe, cases)
    for row in rows:
        if str(row['case_id']) in reused:
            require(row.get('ai_replies') == reused[str(row['case_id'])]['result']['replies']
                    and row.get('generation_status') != 'failed', '复用回复被替换')
