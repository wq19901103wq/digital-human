"""Rebuild only conflicting Judge cases; preserve fixed and Gen materials bytewise."""
from collections import Counter
from copy import deepcopy
import json
import random
import shutil
from pathlib import Path

from src.infrastructure.config import ConfigError, sha256_file
from src.infrastructure.storage import read_json, write_json
from src.iteration import datasets, versions
from src.iteration.material_compatibility import _row, ranker_sources, question_answer_overlap
from . import history_build, judge_isolation
from .history.sources import load

ROLES = ('judge_training', 'judge_development')


def preserved_files(purpose):
    return {'messages.jsonl', 'fewshot_pool.jsonl', 'report.json'} | {
        entry['file'] for role, entry in purpose['roles'].items() if role not in ROLES}


def select(candidates, original, fixed, learning, protocol, seed):
    heldout = set(protocol['unseen_chat_ids'])
    protected = judge_isolation.IdentityIndex([_row(case, True) for case in fixed] + learning)
    ordered = sorted(candidates, key=lambda case: case['case_id'])
    random.Random(seed).shuffle(ordered)
    result, retained = {}, {}
    for role in reversed(ROLES):
        required = judge_isolation.quotas(original[role])
        counts, chats, selected, questions = Counter(), Counter(), [], set()
        cap = protocol['learning_chat_cap' if role == 'judge_training' else 'evaluation_chat_cap']
        original_ids = {case['case_id'] for case in original[role]}
        for case in [*original[role], *(case for case in ordered if case['case_id'] not in original_ids)]:
            chat = case['source_span']['chat_id']
            cohort = case['familiarity']
            bucket = (case['chat_type'], cohort)
            if role == 'judge_training' and chat in heldout:
                continue
            if role == 'judge_development' and chat not in heldout and cohort != 'familiar':
                continue
            identity = _row(case, True)
            if (counts[bucket] >= required[bucket] or chats[(cohort, chat)] >= cap
                    or identity['question_sha256'] in questions or protected.conflicts(identity)):
                continue
            selected.append(case)
            questions.add(identity['question_sha256'])
            counts[bucket] += 1
            chats[(cohort, chat)] += 1
        if counts != required:
            raise ConfigError(f'{role} 题答去重后原配额容量不足: {dict(counts)} / {dict(required)}')
        result[role] = selected
        retained[role] = sum(case['case_id'] in original_ids for case in selected)
        for case in selected:
            protected.add(_row(case, True))
    return result, retained


def verify_population(directory):
    purpose = datasets.manifest(directory)
    mode = judge_isolation.configuration(purpose)
    if mode is None:
        raise ConfigError('新 Judge 人口缺少显式隔离策略')
    path = directory / mode['population_file']
    if sha256_file(path) != mode['population_sha256']:
        raise ConfigError('Judge 人口证明变化')
    proof = read_json(path)
    if (proof.get('schema') != 1 or proof.get('policy') != mode['policy']
            or proof.get('generator_ref') != mode['generator_ref']):
        raise ConfigError('Judge 人口证明策略或生成器不符')
    generator = versions.generator_dir(mode['generator_ref'])
    if sha256_file(generator / 'learning.json') != mode['generator_learning_sha256']:
        raise ConfigError('Judge 人口生成器学习来源变化')
    parent = versions.data_version_dir(proof['parent_ref'])
    previous = datasets.manifest(parent)
    ignored = {'data_ref', 'roles', 'judge_isolation'}
    if ({key: value for key, value in purpose.items() if key not in ignored} !=
            {key: value for key, value in previous.items() if key not in ignored}):
        raise ConfigError('Judge 人口重建改变了原有非 Judge 条件')
    if (set(purpose['roles']) != set(previous['roles']) or
            set(proof['selected']) != set(ROLES) or set(proof['retained']) != set(ROLES)):
        raise ConfigError('Judge 人口证明用途不完整')
    if set(proof['preserved_files']) != preserved_files(previous):
        raise ConfigError('Judge 人口未绑定全部保留文件')
    for name, expected in proof['preserved_files'].items():
        if sha256_file(parent / name) != expected or sha256_file(directory / name) != expected:
            raise ConfigError('Judge 人口重建改变了固定或 Gen 材料')
    for role in purpose['roles']:
        if role not in ROLES and purpose['roles'][role] != previous['roles'][role]:
            raise ConfigError('Judge 人口重建改变了非 Judge 用途')
    old = load(parent)
    required = {str(path.resolve()): sha256_file(path) for path in
                [*old.files, parent / 'manifest.json',
                 *(datasets.case_path(parent, role) for role in (*ROLES, 'fixed_test')),
                 *(parent / name for name in preserved_files(previous))]}
    ranker_sources(generator, required, detailed=True)
    if proof['inputs'] != required:
        raise ConfigError('Judge 人口证明未完整绑定实际来源')
    for name, expected in proof['inputs'].items():
        if sha256_file(Path(name)) != expected:
            raise ConfigError('Judge 人口重建来源变化')
    source = load(directory)
    for role in ROLES:
        cases, originals = source.role(role), old.role(role)
        retained = sum(case['case_id'] in {row['case_id'] for row in originals} for case in cases)
        if proof['selected'].get(role) != history_build.digest(cases) or proof['retained'].get(role) != retained:
            raise ConfigError('Judge 人口题目或保留数量与冻结证明不符')
        if judge_isolation.quotas(cases) != judge_isolation.quotas(originals):
            raise ConfigError('Judge 人口重建缩减或改变了原配额')
        cap = source.protocol['learning_chat_cap' if role == 'judge_training' else 'evaluation_chat_cap']
        if max(Counter((case['familiarity'], case['source_span']['chat_id']) for case in cases).values()) > cap:
            raise ConfigError('Judge 人口超出原聊天配额')
    return proof


def rebuild(parent_ref, generator_ref, *, build=False):
    from . import data_quality
    with versions.file_lock(versions.PRIVATE / '.iteration.lock'):
        parent = versions.data_version_dir(parent_ref)
        generator = versions.generator_dir(generator_ref)
        source = load(parent)
        if judge_isolation.configuration(source.purpose) is not None:
            raise ConfigError('从原始人口版本重建，不串联人口替换')
        original = {role: source.role(role) for role in ROLES}
        fixed = source.role('fixed_test')
        bindings = {str(path.resolve()): sha256_file(path) for path in [*source.files, parent / 'manifest.json']}
        for role in (*ROLES, 'fixed_test'):
            path = datasets.case_path(parent, role)
            bindings[str(path.resolve())] = sha256_file(path)
        materials, _ = ranker_sources(generator, bindings, detailed=True)
        learning = [row for rows in materials.values() for row in rows]
        if any(question_answer_overlap(learning, [_row(case, True) for case in fixed]).values()):
            raise ConfigError('生成器学习来源与原固定题答重合；不能替换固定题规避')
        with (parent / 'fewshot_pool.jsonl').open() as stream:
            candidates = []
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    source.validate(row, example=True)
                    candidates.append(history_build.as_case(row, source.heldout))
        selected, retained = select(candidates, original, fixed, learning, source.protocol, source.protocol['seed'])
        preserved = {name: sha256_file(parent / name) for name in sorted(preserved_files(source.purpose))}
        bindings.update({str((parent / name).resolve()): value for name, value in preserved.items()})
        proof = dict(schema=1, policy=judge_isolation.POLICY, parent_ref=parent_ref,
            generator_ref=generator_ref, inputs=bindings, preserved_files=preserved, retained=retained,
            selected={role: history_build.digest(cases) for role, cases in selected.items()})
        if any(sha256_file(Path(path)) != expected for path, expected in bindings.items()):
            raise ConfigError('Judge 人口选择期间来源变化')
        summary = dict(parent_ref=parent_ref, generator_ref=generator_ref, retained=retained,
            replaced={role: len(selected[role]) - retained[role] for role in ROLES},
            totals={role: len(cases) for role, cases in selected.items()},
            fixed_sha256=preserved[source.purpose['roles']['fixed_test']['file']], model_requests=0)
        if not build:
            return summary
        ref = versions.create_data_version(None, read_json(parent / 'manifest.json'))
        directory = versions.data_version_dir(ref)
        for name in preserved:
            shutil.copyfile(parent / name, directory / name)
        write_json(directory / 'judge_population.json', proof)
        purpose = deepcopy(source.purpose)
        purpose.update(data_ref=ref, judge_isolation=dict(policy=judge_isolation.POLICY,
            generator_ref=generator_ref, generator_learning_sha256=sha256_file(generator / 'learning.json'),
            population_file='judge_population.json', population_sha256=sha256_file(directory / 'judge_population.json')))
        for role, cases in selected.items():
            path = directory / purpose['roles'][role]['file']
            history_build.write_rows(path, cases)
            purpose['roles'][role].update(total=len(cases), sha256=sha256_file(path),
                chat_types=dict(Counter(case['chat_type'] for case in cases)),
                cohorts=dict(Counter(case['familiarity'] for case in cases)),
                chats=len({case['source_span']['chat_id'] for case in cases}))
        write_json(directory / 'purposes.json', purpose)
        manifest = read_json(directory / 'manifest.json')
        manifest['purposes_sha256'] = sha256_file(directory / 'purposes.json')
        for role in ROLES:
            if role in manifest.get('testsets', {}):
                manifest['testsets'][role] = deepcopy(purpose['roles'][role])
        write_json(directory / 'manifest.json', manifest)
        data_quality.require_passed(data_quality.audit(directory))
        versions.finalize_data_version(ref)
        return dict(summary, data_ref=ref, adopted=False)
