"""Source-certified citation supplementation, without creating serving versions."""
from __future__ import annotations

from pathlib import Path
import json
import time

import numpy as np

from src.data import judge_supplement as data_proof
from src.infrastructure.cache import digest
from src.infrastructure.config import ConfigError, sha256_file, valid_name
from src.infrastructure.storage import read_json as read, write_once_json as save_once
from src.judge.features import citation_cues as cues, utterance_attribution_features as channel
from src.judge.features import response_role_features as role
from src.judge.features import wiki_conflict_features as wiki
from src.judge.features import wiki_search_features as search
from . import identity_training_evidence as joint, training_evidence as audit
from . import runtime, task_state, versions, training_operations as operations
from .materials import validation
from .materials.seals import RunSeal, runtime_inputs

KIND = data_proof.KIND
KINDS = data_proof.KINDS
_PARENTS = {}


def proposal(value):
    audit.require(isinstance(value, dict) and set(value) == {'kind', 'source_study', 'limit', 'change'}
        and value['kind'] in KINDS and type(value['limit']) is int and 1 <= value['limit'] <= 120
        and isinstance(value['change'], str) and bool(value['change'].strip()), '无效的引用补充训练配方')
    valid_name(value['source_study'])
    return value


def source(value):
    directory = versions.PRIVATE / 'judge_training' / proposal(value)['source_study']
    key = directory, value['kind']
    if key in _PARENTS:
        sealed, result = _PARENTS[key]
        sealed.check()
        return result
    spec = read(directory / 'spec.json')
    extractor = {data_proof.WIKI_KIND: wiki, data_proof.SEARCH_KIND: search}.get(value['kind'], channel)
    audit.require(spec['kind'] == extractor.KIND
        and spec['feature_channel'] == extractor.CHANNEL and spec['recipe'] == joint.RECIPE,
        '引用补充必须继承已认证言论归属抽取与固定GBDT配方')
    rows, entries = read(directory / 'training.json')['rows'], read(directory / 'features.json')['entries']
    seal = joint.verify_training(directory, spec, rows, entries, complete=True)
    layout = read(directory / 'base_layout.json')
    result = directory, spec, rows, entries, layout
    _PARENTS[key] = runtime_inputs(seal), result
    return result


def submit(name, value):
    source(value)
    directory = versions.PRIVATE / 'judge_training' / valid_name(name)
    audit.require(not directory.exists(), '补充训练已存在；请续跑原任务')
    directory.mkdir(parents=True)
    save_once(directory / 'proposal.json', value)
    runtime.freeze(directory)
    task_state.update(directory, 'queued', status='queued')
    return directory


def prepare(directory):
    if (directory / 'generation_spec.json').exists():
        return read(directory / 'generation_spec.json')
    value = proposal(read(directory / 'proposal.json'))
    parent, inherited, parent_rows, _, layout = source(value)
    data, generator = (versions.data_version_dir(inherited['data_ref']),
                       versions.generator_dir(inherited['generator_ref']))
    cases, proof = data_proof.certify(data, generator, value['limit'],
                                    **data_proof.parent_options(value['kind'], inherited, parent_rows))
    save_once(directory / 'sources.json', {'train': cases})
    save_once(directory / 'isolation.json', proof)
    save_once(directory / 'base_layout.json', layout)
    from src import llm
    paths = [directory / name for name in ('proposal.json', 'sources.json', 'isolation.json', 'base_layout.json')]
    paths.extend(parent / name for name in ('proposal.json', 'spec.json', 'training.json', 'features.json',
        'base_layout.json', 'feature_channel.json', 'scorer.json', 'fit_receipt.json'))
    paths.append(versions.PRIVATE / 'judge_training' / inherited['proposal']['source_study'] / 'spec.json')
    paths.extend(Path(path) for path in (__file__, data_proof.__file__, cues.__file__, llm.__file__))
    inputs = {**proof['bindings'], **{str(p.resolve()): sha256_file(p) for p in paths}}
    spec = dict(schema=1, id=directory.name, kind=value['kind'], dataset='training', proposal=value,
        data_ref=inherited['data_ref'], generator_ref=inherited['generator_ref'],
        information_end=max(inherited['information_end'], max(c['source_span']['end_timestamp'] for c in cases)),
        training_total=len(cases), selection=data_proof.selection(value['kind']), inputs=inputs,
        evaluation_used_for_fit=False)
    runtime.archive_inputs(inputs)
    save_once(directory / 'generation_spec.json', spec)
    return spec


def reconstructed_rows(directory, generation_spec, *, complete=True):
    cases, seal = data_proof.verify(directory, generation_spec)
    parent, inherited, _, _, layout = source(generation_spec['proposal'])
    evidence = audit.Evidence()
    try:
        pool = {row['id']: row for row in audit.lines(
            versions.data_version_dir(generation_spec['data_ref']) / 'fewshot_pool.jsonl')}
        with audit.generation_cache(evidence, directory):
            generated = audit.generations(directory, generation_spec, cases, pool, evidence, complete)
    finally:
        evidence.store.db.close()
    fields = (*joint.BACKGROUND_FIELDS, 'scorer_file')
    context = {key: inherited[key] for key in fields}
    if generation_spec['kind'] == data_proof.SEARCH_KIND:
        context['wiki_search'] = inherited['wiki_search']
    rows = audit.training_rows(cases, {'entries': generated}, config=context)
    from src.judge.background import Background
    config = dict(mode='rpa_corrected_pairwise', decision_policy='gbdt_only',
                  feature_channel=inherited['feature_channel'], **context)
    if generation_spec['kind'] == data_proof.SEARCH_KIND:
        from src.judge.wiki_search import SearchBackground
        background = SearchBackground(role.compatible_config(config))
    else:
        background = Background(role.compatible_config(config))
    by_id = {case['case_id']: case for case in cases}
    for row in rows:
        row['blind']['background'] = background.query(by_id[row['case_id']])
    background.check()
    rows = json.loads(json.dumps(rows, ensure_ascii=False, allow_nan=False))
    feature_spec = dict(generation_spec, feature_config=inherited['feature_config'],
        feature_channel=inherited['feature_channel'], channel=inherited['channel'], recipe=joint.RECIPE,
        training_sha256=digest(rows), context_render=inherited['context_render'])
    if generation_spec['kind'] == data_proof.SEARCH_KIND:
        feature_spec['wiki_search'] = inherited['wiki_search']
    seal.check()
    return feature_spec, rows, layout, seal


def verify_training(directory, spec, rows, entries=None, *, complete=False):
    directory = Path(directory)
    expected, canonical, layout, source_seal = reconstructed_rows(directory, read(directory / 'generation_spec.json'))
    audit.require(spec == expected == read(directory / 'spec.json'), '补充训练规范或抽取条件变化')
    audit.require(rows == canonical and read(directory / 'training.json') == {'rows': canonical},
                  '补充训练回复、标签或来源变化')
    audit.require(read(directory / 'base_layout.json') == layout, '补充训练不得改变原特征布局')
    checkpoint = audit.checkpoint(directory, spec, rows)
    audit.require(entries is None or entries == checkpoint['entries'], '补充训练抽取检查点不同')
    evidence = audit.Evidence()
    try:
        if entries is not None:
            validation.verify_features(directory, rows, entries, spec['feature_config'], evidence,
                complete=complete, channel=spec['feature_channel'])
        audit.require(not complete or entries is not None, '完整补充训练缺少抽取证明')
    finally:
        evidence.store.db.close()
    immutable = [directory / name for name in ('spec.json', 'training.json', 'generation_spec.json',
        'generations.json', 'base_layout.json')]
    if complete:
        immutable.extend([directory / 'features.json', *directory.glob('traces/*.json')])
    sealed = RunSeal([], [*runtime_inputs(source_seal).files, *immutable])
    source_seal.check()
    sealed.check()
    return sealed


def vectors(rows, entries, layout):
    model = channel.load_layout(layout)
    # Exactly the previous 376+16 probe; the unused 8 utterance-summary columns
    # remain excluded. They are still extracted as evidence for the 16 cues.
    width = len(layout['feature_names']) + len(role.FEATURE_NAMES)
    left, right = [], []
    for row in rows:
        features = entries[row['case_id']]['features']
        original = channel.option_vectors(model, features, row['blind'], row['metadata'])
        added = cues.option_additions(features, row['blind'])
        for target, vector, extra in zip((left, right), original, added):
            target.append(np.concatenate((vector[:width], extra)))
    return np.asarray(left), np.asarray(right), np.asarray([r['human_option'] == 'A' for r in rows], dtype=float)


def matrix_hash(rows, matrices):
    left, right, labels = matrices
    return digest(dict(case_ids=[r['case_id'] for r in rows], left=left.tolist(), right=right.tolist(),
                       labels=labels.tolist()))


def fitting_matrices(spec, rows, entries):
    """Shared original/supplement vectors; source certification stays at entry."""
    parent, inherited, old_rows, old_entries, layout = source(spec['proposal'])
    audit.require(not {r['case_id'] for r in rows} & {r['case_id'] for r in old_rows}, '补样重复原训练题')
    wiki_channel = {data_proof.WIKI_KIND: wiki, data_proof.SEARCH_KIND: search}.get(spec['kind'])
    def matrix(items, values):
        return (joint.matrices(items, values, layout, wiki_channel.CHANNEL) if wiki_channel
                else vectors(items, values, layout))
    old, new = matrix(old_rows, old_entries), matrix(rows, entries)
    added_names = wiki_channel.FEATURE_NAMES if wiki_channel else cues.FEATURE_NAMES
    names = [*layout['feature_names'], *role.FEATURE_NAMES, *added_names]
    return parent, old_rows, old, new, names, added_names


def fit(directory, spec, rows, entries):
    parent, old_rows, old, new, names, added_names = fitting_matrices(spec, rows, entries)
    combined = tuple(np.concatenate((a, b)) for a, b in zip(old, new))
    document = joint._refit(joint.RECIPE, *combined)
    left, right, labels = new
    human = np.where(labels[:, None] == 1, left, right)
    generated = np.where(labels[:, None] == 1, right, left)
    support = {name: dict(human=int(human[:, index].sum()), generated=int(generated[:, index].sum()))
               for index, name in enumerate(names) if name in added_names}
    receipt = dict(schema=1, kind=spec['kind'], source_study=parent.name, original_pairs=len(old_rows),
        supplement_pairs=len(rows), training_pairs=len(old_rows) + len(rows), dimensions=len(names),
        recipe=joint.RECIPE, evaluation_used_for_fit=False, feature_names=names,
        original_matrix_sha256=matrix_hash(old_rows, old), supplement_matrix_sha256=matrix_hash(rows, new),
        matrix_sha256=matrix_hash([*old_rows, *rows], combined), supplement_support=support,
        features_sha256=sha256_file(directory / 'features.json'), training_sha256=digest(rows),
        scorer_content_sha256=digest(document))
    return document, receipt


def verified_fit(directory):
    spec, rows = read(directory / 'spec.json'), read(directory / 'training.json')['rows']
    # The verifier restores admitted Wiki sessions before parsing these entries.
    entries = read(directory / 'features.json')['entries']
    seal = verify_training(directory, spec, rows, entries, complete=True)
    document, receipt = fit(directory, spec, rows, entries)
    audit.require(read(directory / 'scorer.json') == document and read(directory / 'fit_receipt.json') == receipt,
                  '补充训练模型或矩阵证明不能复现')
    seal.check()
    return spec, document, receipt


def run(directory, workers, *, preflight_only=False):
    from .training import generate
    audit.require(type(workers) is int and 1 <= workers <= 4, '补样并发须为 1–4')
    started = time.monotonic()
    generation_spec = prepare(directory)
    cases = read(directory / 'sources.json')['train']
    count = min(8, len(cases))
    generated = generate(directory, generation_spec, cases, workers, count)
    successful = sum(generated['entries'].get(c['case_id'], {}).get('status') == 'ok' for c in cases[:count])
    report = dict(stage='generation', workers=workers, cases=count, successful=successful,
                  seconds=time.monotonic() - started, total=len(cases))
    save_once(directory / f'preflight-{time.time_ns()}.json', report)
    audit.require(successful == count, '补样生成预检未完成；续跑原任务')
    if preflight_only:
        task_state.update(directory, 'preflight_complete', status='needs_attention',
                          reason='training_preflight_only', adopted=False, report=report)
        return report
    generated = generate(directory, generation_spec, cases, workers)
    audit.require(all(generated['entries'].get(c['case_id'], {}).get('status') == 'ok' for c in cases),
                  '补样生成未完成；不剔除失败题或拟合较小训练集')
    spec, rows, layout, seal = reconstructed_rows(directory, generation_spec)
    save_once(directory / 'spec.json', spec)
    save_once(directory / 'training.json', {'rows': rows})
    seal.check()
    if not (directory / 'feature_preflight.json').exists():
        feature_started = time.monotonic()
        operations.train_features(directory, spec, rows, workers, count)
        entries = audit.checkpoint(directory, spec, rows)['entries']
        audit.require(all(entries.get(row['case_id'], {}).get('status') == 'ok' for row in rows[:count]),
                      '补样抽取预检未完成；续跑原任务')
        save_once(directory / 'feature_preflight.json', dict(cases=count, workers=workers,
            seconds=time.monotonic() - feature_started, total=len(rows)))
    audit.require(operations.train_features(directory, spec, rows, workers, 0), '补样抽取未完成；续跑原任务')
    entries = audit.checkpoint(directory, spec, rows)['entries']
    seal = verify_training(directory, spec, rows, entries, complete=True)
    document, receipt = fit(directory, spec, rows, entries)
    save_once(directory / 'scorer.json', document)
    save_once(directory / 'fit_receipt.json', receipt)
    seal.check()
    task_state.update(directory, 'finished', status='finished', adopted=False,
        original_pairs=receipt['original_pairs'], supplement_pairs=len(rows),
        total_seconds=time.monotonic() - started)
    return receipt
