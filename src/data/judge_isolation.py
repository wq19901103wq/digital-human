"""Versioned Judge question/answer isolation, independent of calendar partitions."""
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from src.infrastructure.config import ConfigError

POLICY = 'question_answer_disjoint_v1'
SOURCE_POLICY = 'source_question_answer_disjoint_v1'
_ISSUER = object()
_CERTIFICATIONS = {}


def configuration(purpose):
    value = purpose.get('judge_isolation')
    if value is None:
        return None
    if (not isinstance(value, dict) or set(value) != {
            'policy', 'generator_ref', 'generator_learning_sha256', 'population_file', 'population_sha256'}
            or value['policy'] != POLICY or value['population_file'] != 'judge_population.json'
            or not all(isinstance(item, str) and item for item in value.values())):
        raise ConfigError('未知或不完整的 Judge 题答隔离策略')
    return value


class IdentityIndex:
    def __init__(self, rows=()):
        self.questions, self.messages, self.answers = set(), set(), set()
        for row in rows:
            self.add(row)

    def add(self, row):
        self.questions.add(row['question_sha256'])
        self.messages.update(row['message_ids'])
        self.answers.update(row['answer_ids'])

    def conflicts(self, row):
        return (row['question_sha256'] in self.questions or
                bool(set(row['answer_ids']) & self.messages) or
                bool(self.answers & set(row['message_ids'])))


def quotas(cases):
    return Counter((case['chat_type'], case['familiarity']) for case in cases)


def role_matrix(roles):
    from itertools import combinations
    from src.iteration.material_compatibility import _row, question_answer_overlap
    identities = {role: [_row(case, True) for case in cases] for role, cases in roles.items()}
    return {left + ':' + right: question_answer_overlap(identities[left], identities[right])
            for left, right in combinations(identities, 2)}


def study_mode(spec):
    from src.iteration import datasets, versions
    mode = configuration(datasets.manifest(versions.data_version_dir(spec['data_ref'])))
    policy = spec.get('isolation_policy')
    if policy == SOURCE_POLICY:
        if spec.get('kind') != 'history_gbdt_training':
            raise ConfigError('原始问答事件策略只适用于显式 GBDT 训练')
        return dict(policy=SOURCE_POLICY, generator_ref=spec['generator_ref'])
    if policy is None and mode is None:
        return None
    if (policy != POLICY or mode is None or mode['generator_ref'] != spec['generator_ref']
            or spec.get('kind') != 'history_gbdt_training'):
        raise ConfigError('训练隔离策略与冻结 Data/Gen 不符')
    return mode


def certify(data, generator, *, policy=POLICY):
    from src.data.history.sources import stamp
    from src.infrastructure.config import sha256_file
    from src.iteration.materials.seals import InputSeal
    from .judge_rebuild import verify_population
    from src.iteration.material_compatibility import training_isolation
    key = Path(data).resolve(), Path(generator).resolve(), policy
    if key in _CERTIFICATIONS:
        seal, result = _CERTIFICATIONS[key]
        seal.check()
        return deepcopy(result)
    if policy == POLICY:
        verify_population(data)
    elif policy != SOURCE_POLICY:
        raise ConfigError('未知的训练隔离策略')
    result = training_isolation(data, generator, policy=policy)
    if not result['passed']:
        raise ConfigError('Judge 训练题答隔离未通过')
    seal = InputSeal({Path(name): stamp(Path(name)) for name in result['bindings']})
    if any(sha256_file(Path(name)) != expected for name, expected in result['bindings'].items()):
        raise ConfigError('训练题答隔离认证期间来源变化')
    seal.check()
    _CERTIFICATIONS[key] = seal, deepcopy(result)
    return result


def require_generator(spec):
    from src.infrastructure.config import sha256_file
    from src.infrastructure.storage import read_json
    from src.iteration import versions
    from src.iteration.materials import validation
    generator = versions.generator_dir(spec['generator_ref'])
    mode = study_mode(spec)
    data_ref = spec['data_ref']
    if mode is not None and mode['policy'] == SOURCE_POLICY:
        marker = read_json(generator / 'learning.json')
        path = generator / 'ranker/provenance.json'
        if marker.get('asset_files', {}).get('ranker/provenance.json') != sha256_file(path):
            raise ConfigError('生成器原始学习来源未绑定或变化')
        data_ref = read_json(path)['data_ref']
    return validation.require_materials(data_ref, [generator])


def verify_study(directory, spec):
    from src.infrastructure.config import sha256_file
    from src.infrastructure.storage import read_json
    from src.iteration import versions
    mode = study_mode(spec)
    if mode is None:
        return None
    path = directory / 'isolation.json'
    if spec['inputs'].get(str(path.resolve())) != sha256_file(path):
        raise ConfigError('训练题答隔离证明未冻结或变化')
    result = certify(versions.data_version_dir(spec['data_ref']), versions.generator_dir(spec['generator_ref']),
                     policy=mode['policy'])
    if result != read_json(path):
        raise ConfigError('训练题答隔离证明不能独立重建')
    return result


@dataclass(frozen=True)
class GenerationPermit:
    issuer: object
    study_sha256: str
    proof_sha256: str
    data: object
    generator: object
    case_sha256: str
    seal: object

    def check(self, case, data, generator):
        from src.infrastructure.cache import digest
        if (self.issuer is not _ISSUER or data.resolve() != self.data
                or generator.resolve() != self.generator or digest(case) != self.case_sha256):
            raise ConfigError('题答隔离许可不能跨题、Data 或生成器复用')
        self.seal.check()


def generation_permits(spec, cases, seal):
    import json
    from src.data.history.sources import load, stamp
    from src.infrastructure.cache import digest
    from src.infrastructure.config import sha256_file
    from src.infrastructure.storage import read_json
    from src.iteration import datasets, versions
    from src.iteration.runtime import material_inputs
    from src.iteration.materials.seals import InputSeal
    mode = study_mode(spec)
    if mode is None:
        return {}
    directory = versions.PRIVATE / 'judge_training' / spec['id']
    data = versions.data_version_dir(spec['data_ref'])
    generator = versions.generator_dir(spec['generator_ref'])
    spec_path = directory / 'spec.json'
    proof_path = directory / 'isolation.json'
    captured = {path.resolve(): stamp(path) for path in (spec_path, proof_path)}
    frozen = read_json(directory / 'spec.json')
    if ({**spec, 'dataset': 'training'} != frozen or
            spec['dataset'] not in ('training', 'development')):
        raise ConfigError('生成任务与冻结训练规范不符')
    verify_study(directory, spec)
    role = 'judge_training' if spec['dataset'] == 'training' else 'judge_development'
    role_path = datasets.case_path(data, role).resolve()
    required = [*load(data).files, role_path,
                generator / 'config.json', generator / 'learning.json', proof_path]
    if 'population_file' in mode:
        required.append(data / mode['population_file'])
    if mode['policy'] == SOURCE_POLICY:
        required.extend(Path(name) for name in read_json(proof_path)['bindings'])
    if (not isinstance(seal, InputSeal) or any(str(path.resolve()) not in spec['inputs'] for path in required)
            or any(Path(name) not in seal.files for name in material_inputs(spec['inputs']))):
        raise ConfigError('生成隔离许可缺少冻结直接输入封印')
    if spec['inputs'][str(role_path)] != sha256_file(role_path):
        raise ConfigError('生成隔离许可的角色清单变化')
    canonical = [json.loads(line) for line in role_path.read_text().splitlines() if line.strip()]
    identities = {case['case_id']: digest(case) for case in canonical}
    if (len(identities) != len(canonical) or len({case['case_id'] for case in cases}) != len(cases)
            or any(identities.get(case['case_id']) != digest(case) for case in cases)):
        raise ConfigError('生成隔离许可的样本不属于冻结角色')
    files = dict(seal.files)
    if any(path in files and files[path] != saved for path, saved in captured.items()):
        raise ConfigError('生成隔离许可的训练规范已变化')
    bound = InputSeal({**files, **captured})
    bound.check()
    proof = sha256_file(proof_path)
    return {case['case_id']: GenerationPermit(_ISSUER, digest(frozen), proof,
        data.resolve(), generator.resolve(), digest(case), bound) for case in cases}
