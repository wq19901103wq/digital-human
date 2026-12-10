"""One depth change on the exact matrices returned by source certification."""
from pathlib import Path
from unittest.mock import patch

from src.infrastructure.config import ConfigError, sha256_file, valid_name
from src.infrastructure.cache import digest
from src.infrastructure.storage import read_json as read, write_once_json as save_once
from . import citation_training as training, versions
from .materials.seals import RunSeal


def certified_matrices(directory):
    refit = training.joint._refit
    fitted = None

    def capture(recipe, left, right, labels):
        nonlocal fitted
        document = refit(recipe, left, right, labels)
        fitted = recipe, (left, right, labels), document
        return document

    with patch.object(training.joint, '_refit', capture):
        spec, document, receipt = training.verified_fit(directory)
    if fitted is None or fitted[2] is not document or fitted[0] != spec['recipe']:
        raise ConfigError('未捕获已认证补样模型的拟合矩阵')
    return spec, document, receipt, fitted[1]


def directory(name):
    return versions.PRIVATE / 'judge_training' / valid_name(name)


def plan_for(study, name, depth, spec, receipt, matrices):
    if type(depth) is not int or depth < 1 or depth == spec['recipe']['max_depth']:
        raise ConfigError('候选深度必须是不同于源配方的正整数')
    if directory(name).resolve() == Path(study).resolve():
        raise ConfigError('派生配方不得覆盖源训练')
    if (matrices[0].shape != matrices[1].shape or len(matrices[2]) != receipt['training_pairs']
            or matrices[0].shape != (receipt['training_pairs'], receipt['dimensions'])):
        raise ConfigError('派生配方矩阵与认证训练不符')
    return dict(schema=1, kind='citation_depth_recipe_v1', source_study=study.name,
        source_spec_sha256=sha256_file(study / 'spec.json'),
        source_runtime_sha256=sha256_file(study / 'runtime.json'),
        source_receipt_sha256=sha256_file(study / 'fit_receipt.json'),
        source_scorer_sha256=sha256_file(study / 'scorer.json'),
        matrix_sha256=receipt['matrix_sha256'], dimensions=receipt['dimensions'],
        training_pairs=receipt['training_pairs'], evaluation_used_for_fit=False,
        baseline_recipe=spec['recipe'], recipe={**spec['recipe'], 'max_depth': depth})


def fitted(study, name, depth, *, prepare=False):
    study = Path(study)
    # Source certification owns provenance. Only files read again for this
    # derivation are watched after certification; the matrices stay in memory.
    seal = RunSeal(files=[study / file for file in
        ('spec.json', 'runtime.json', 'fit_receipt.json', 'scorer.json')])
    spec, _, source_receipt, matrices = certified_matrices(study)
    plan = plan_for(study, name, depth, spec, source_receipt, matrices)
    target = directory(name)
    if prepare:
        save_once(target / 'plan.json', plan)
    if read(target / 'plan.json') != plan:
        raise ConfigError('派生配方计划或认证来源变化')
    seal.check()
    derived = RunSeal(files=[target / file for file in
        ('plan.json', 'scorer.json', 'fit_receipt.json') if (target / file).exists()])
    # The plan is immutable before this full-training fit. No held-out or
    # evaluation rows, new features, extraction or parameter search enter here.
    document = training.joint._refit(plan['recipe'], *matrices)
    receipt = dict(schema=1, plan_sha256=digest(plan),
        scorer_content_sha256=digest(document), dimensions=plan['dimensions'],
        training_pairs=plan['training_pairs'], evaluation_used_for_fit=False)
    seal.check()
    derived.check()
    if prepare:
        save_once(target / 'scorer.json', document)
        save_once(target / 'fit_receipt.json', receipt)
    if read(target / 'scorer.json') != document or read(target / 'fit_receipt.json') != receipt:
        raise ConfigError('派生配方模型或训练证明不能复现')
    return spec, document, receipt


def verified_fit(study, name):
    plan = read(directory(name) / 'plan.json')
    if plan.get('source_study') != study.name:
        raise ConfigError('派生配方不属于源训练')
    return fitted(study, name, plan['recipe']['max_depth'])


def proof_files(name):
    target = directory(name)
    return {str((target / file).resolve()): sha256_file(target / file)
            for file in ('plan.json', 'scorer.json', 'fit_receipt.json')}
