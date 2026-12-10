"""Publish and authenticate a completed citation supplement without changing its fit."""
from pathlib import Path
import hashlib
import json

from src.infrastructure.config import sha256_file, valid_name
from src.infrastructure.storage import read_json as read, write_once_json as save_once
from src.judge.features import citation_features as channel
from src.judge.features import wiki_conflict_features as wiki
from src.judge.features import wiki_search_features as search
from . import citation_training as training, citation_recipe as recipe, identity_training_evidence as joint
from . import training_evidence as audit, utterance_attribution_evidence, wiki_conflict_evidence, wiki_search_evidence, versions
from .training import blob

ORIGIN = training.KIND
ORIGINS = training.KINDS


def study_directory(origin):
    audit.require(set(origin) in ({'origin', 'study'}, {'origin', 'study', 'recipe_study'})
                  and origin['origin'] in ORIGINS,
                  '引用补样候选来源不符')
    if 'recipe_study' in origin:
        valid_name(origin['recipe_study'])
    return versions.PRIVATE / 'judge_training' / valid_name(origin['study'])


def parent_directory(study, spec):
    parent = versions.PRIVATE / 'judge_training' / valid_name(spec['proposal']['source_study'])
    candidate = read(parent / 'candidate.json')
    directory = versions.judge_dir(candidate['judge_ref'])['dir']
    audit.require(joint.candidate_study(directory) == parent,
                  '引用补样父候选与训练来源不符')
    return directory


def proof_paths(study, spec):
    parent = versions.PRIVATE / 'judge_training' / spec['proposal']['source_study']
    directory = parent_directory(study, spec)
    paths = [directory / name for name in ('config.json', 'learning.json', 'source_judge.json')]
    paths.extend(study / name for name in ('proposal.json', 'spec.json', 'generation_spec.json',
        'sources.json', 'isolation.json', 'training.json', 'base_layout.json', 'generations.json',
        'features.json', 'scorer.json', 'fit_receipt.json'))
    paths.extend(study.glob('traces/*.json'))
    paths.extend(Path(path) for path in spec['inputs'])
    paths.append(parent / 'candidate.json')
    return paths


def proof_files(study, spec):
    parent = versions.PRIVATE / 'judge_training' / spec['proposal']['source_study']
    files = joint.proof_files(parent, read(parent / 'spec.json'))
    return {**files, **{str(path.resolve()): sha256_file(path)
                       for path in proof_paths(study, spec)}}


def candidate_assets(study, spec, recipe_study=None):
    extractor = {training.data_proof.WIKI_KIND: wiki,
                 training.data_proof.SEARCH_KIND: search}.get(spec['kind'], channel)
    source = dict(origin=spec['kind'], study=study.name)
    if recipe_study is not None:
        source['recipe_study'] = recipe_study
    scorer = recipe.directory(recipe_study) if recipe_study is not None else study
    return {'prompt.md': extractor.prompt_template().encode(),
        'base_layout.json': (study / 'base_layout.json').read_bytes(),
        'scorer.json': (scorer / 'scorer.json').read_bytes(),
        'feature_channel.json': blob(extractor.channel_document(read(study / 'base_layout.json'))),
        'source_judge.json': blob(source)}


def candidate_config(spec, assets):
    parent = versions.PRIVATE / 'judge_training' / spec['proposal']['source_study']
    if spec['kind'] == training.data_proof.SEARCH_KIND:
        return wiki_search_evidence.candidate_config(read(parent / 'spec.json'), assets)
    if spec['kind'] == training.data_proof.WIKI_KIND:
        return wiki_conflict_evidence.candidate_config(read(parent / 'spec.json'), assets)
    config = utterance_attribution_evidence.candidate_config(read(parent / 'spec.json'), assets)
    config['feature_channel'] = channel.CHANNEL
    channel.require_policy(config)
    return config


def learning_record(study, spec, assets, recipe_study=None):
    evidence = proof_files(study, spec)
    if recipe_study is not None:
        evidence.update(recipe.proof_files(recipe_study))
    return dict(schema=2, verified=True, information_end=spec['information_end'],
        asset_files=assets, evidence_files=evidence)


def verify_candidate(data_ref, directory, record):
    origin = read(directory / 'source_judge.json')
    study = study_directory(origin)
    recipe_study = origin.get('recipe_study')
    spec, document, receipt = (recipe.verified_fit(study, recipe_study) if recipe_study is not None
                              else training.verified_fit(study))
    audit.require(origin['origin'] == spec['kind'], '引用补样候选来源类型不同')
    expected = candidate_assets(study, spec, recipe_study)
    for name, payload in expected.items():
        if name == 'feature_channel.json':
            from src.judge.scoring.identity_bindings import bound_channel
            payload = blob(bound_channel(read(directory / name), json.loads(payload)))
        audit.require((directory / name).read_bytes() == payload, '引用补样候选资产变化')
    assets = {name: sha256_file(directory / name) for name in expected}
    audit.require(record == learning_record(study, spec, assets, recipe_study), '引用补样学习证明不完整或变化')
    audit.require(read(directory / 'config.json') == candidate_config(spec,
        {**assets, 'learning.json': sha256_file(directory / 'learning.json')}),
        '引用补样候选配置不同或含规则改判')
    audit.require(document['dimensions'] == receipt['dimensions'] ==
        len(read(directory / 'feature_channel.json')['feature_names']), '引用补样推理与训练维度不同')
    if data_ref != spec['data_ref']:
        from .material_compatibility import judge_sources, require_current
        require_current(data_ref, directory, judge_sources)


def dependencies(directory):
    origin = read(directory / 'source_judge.json')
    study = study_directory(origin)
    spec = read(study / 'spec.json')
    directories, files, packages = joint.dependencies(parent_directory(study, spec))
    extra = recipe.proof_files(origin['recipe_study']) if 'recipe_study' in origin else {}
    # Parent dependencies already include their proof. Enumerate our own inputs
    # for the seal; full proof hashes belong to candidate authentication below
    # the receipt boundary, not to discovering whether that receipt is reusable.
    return directories, [*files, *proof_paths(study, spec),
                         *(Path(path) for path in extra)], packages


def create(name, data_ref, *, recipe_study=None, candidate_max_depth=None):
    from .materials import validation
    from . import task_state
    study = versions.PRIVATE / 'judge_training' / valid_name(name)
    audit.require((recipe_study is None) == (candidate_max_depth is None), '派生配方须同时指定名称和深度')
    target = recipe.directory(recipe_study) if recipe_study is not None else study
    with validation.verified_materials():
        if not (target / 'candidate.json').exists():
            spec, _, _ = (recipe.fitted(study, recipe_study, candidate_max_depth, prepare=True)
                         if recipe_study is not None else training.verified_fit(study))
            assets = candidate_assets(study, spec, recipe_study)
            bound = {name: hashlib.sha256(value).hexdigest() for name, value in assets.items()}
            assets['learning.json'] = blob(learning_record(study, spec, bound, recipe_study))
            config = candidate_config(spec,
                {**bound, 'learning.json': hashlib.sha256(assets['learning.json']).hexdigest()})
            ref = versions.create_judge_version(config, read_source(assets), assets=assets)
            save_once(target / 'candidate.json', dict(judge_ref=ref,
                artifact_sha256=sha256_file(target / 'scorer.json')))
        if recipe_study is not None:
            audit.require(read(target / 'plan.json')['recipe']['max_depth'] == candidate_max_depth,
                          '派生配方续跑深度变化')
        candidate = read(target / 'candidate.json')
        audit.require(set(candidate) == {'judge_ref', 'artifact_sha256'}
            and candidate['artifact_sha256'] == sha256_file(target / 'scorer.json'),
            '引用补样候选断点与拟合产物不同')
        directory = versions.judge_dir(candidate['judge_ref'])['dir']
        audit.require(study_directory(read(directory / 'source_judge.json')) == study,
                      '引用补样候选断点不属于本次训练')
        audit.require(read(directory / 'source_judge.json').get('recipe_study') == recipe_study,
                      '引用补样候选断点配方不同')
        validation.require_materials(data_ref, [directory])
        task_state.update(target, 'finished', status='finished', candidate_ref=candidate['judge_ref'], adopted=False)
        return candidate['judge_ref']


def read_source(assets):
    import json
    return json.loads(assets['source_judge.json'])
