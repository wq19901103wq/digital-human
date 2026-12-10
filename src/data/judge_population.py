"""Read-only population planning for a newer frozen generator, not publication."""
from collections import Counter
import json
import math

from src.infrastructure.config import ConfigError, sha256_file
from src.iteration import datasets
from . import history_build as history
from .history.sources import stamp


def _quotas(total, group_weight):
    groups = round(total * group_weight)
    return {'group': groups, 'private': total - groups}


def select_population(rows, protocol, *, information_end, development_start, protected_ids):
    if not information_end < development_start < protocol['acceptance_start']:
        raise ConfigError('新训练/开发分界必须晚于生成器学习截止且早于原固定窗口')
    heldout = set(protocol['unseen_chat_ids'])
    populations = {'training': [], 'development_familiar': [], 'development_unseen': []}
    rejected = Counter()
    for row in rows:
        span = row['source_span']
        if span['end_timestamp'] >= protocol['acceptance_start']:
            continue
        if set(row['context_message_ids'] + row['reply_message_ids']) & protected_ids:
            rejected['protected_message_overlap'] += 1
            continue
        if information_end < span['start_timestamp'] and span['end_timestamp'] < development_start:
            if span['chat_id'] not in heldout:
                populations['training'].append(row)
        elif development_start <= span['start_timestamp']:
            if span['chat_id'] in heldout:
                populations['development_unseen'].append(row)
            elif row['familiarity'] == 'familiar':
                populations['development_familiar'].append(row)
    familiar_total = round(protocol['development_total'] * protocol['familiar_weight'])
    sizes = {'training': protocol['training_total'], 'development_familiar': familiar_total,
             'development_unseen': protocol['development_total'] - familiar_total}
    capacities, selected = {}, {}
    for name, candidates in populations.items():
        training = name == 'training'
        ratio = protocol['training_group_weight'] if training else protocol['group_weight']
        cap = protocol['learning_chat_cap'] if training else protocol['evaluation_chat_cap']
        capacities[name] = {}
        for kind, required in _quotas(sizes[name], ratio).items():
            chats = Counter(row['source_span']['chat_id'] for row in candidates
                            if row['relationship'] == kind)
            capacities[name][kind] = {'required': required, 'available': sum(chats.values()),
                'chats': len(chats), 'chat_cap': cap,
                'capacity': sum(min(count, cap) for count in chats.values())}
        if all(value['capacity'] >= value['required'] for value in capacities[name].values()):
            selected[name] = history.choose(candidates, sizes[name], ratio, cap,
                                           protocol['seed'] + int(training))
    feasible = len(selected) == len(populations)
    return {'feasible': feasible, 'capacity': capacities, 'excluded': dict(rejected),
            'selection': {name: {'total': len(cases), 'case_ids_sha256': history.digest(
                [row['id'] for row in cases]),
                'input_start': min((row['input_cutoff']['timestamp'] for row in cases), default=None),
                'information_end': max((row['source_span']['end_timestamp'] for row in cases), default=None)}
                for name, cases in selected.items()}}


def plan(directory, generator, *, development_start):
    purpose = datasets.manifest(directory)
    if purpose.get('history_policy') != 'complete_before_input_v1':
        raise ConfigError('隔离人口方案需要已有完整历史用途清单')
    protected_roles = ('development', 'judge_development', 'fixed_test')
    role_paths = {role: datasets.case_path(directory, role) for role in protected_roles}
    files = [directory / name for name in ('purposes.json', 'report.json', 'fewshot_pool.jsonl')]
    files += [generator / 'learning.json', *role_paths.values()]
    before = [stamp(path) for path in files]
    bindings = {str(path.resolve()): sha256_file(path) for path in files}
    report = json.loads((directory / 'report.json').read_text())
    if (report.get('review_status') != 'approved' or
            report.get('history_policy') != purpose['history_policy'] or
            report.get('examples_sha256') != bindings[str((directory / 'fewshot_pool.jsonl').resolve())]):
        raise ConfigError('历史池未获批准或内容与来源绑定不符')
    learning = json.loads((generator / 'learning.json').read_text())
    information_end = learning.get('information_end')
    if (learning.get('verified') is not True or type(information_end) not in (int, float)
            or not math.isfinite(information_end)):
        raise ConfigError('生成器缺少已验证的静态学习截止时间')
    protected_ids = set()
    for path in role_paths.values():
        with path.open() as stream:
            for line in stream:
                if line.strip():
                    case = json.loads(line)
                    protected_ids.update(case['context_message_ids'] + case['reply_message_ids'])
    with (directory / 'fewshot_pool.jsonl').open() as stream:
        result = select_population((json.loads(line) for line in stream if line.strip()),
            purpose['protocol'], information_end=information_end,
            development_start=development_start, protected_ids=protected_ids)
    if before != [stamp(path) for path in files]:
        raise ConfigError('人口方案输入在读取过程中变化')
    return {**result, 'schema': 1, 'stage': 'population_plan_only', 'data_ref': directory.name,
        'generator_ref': generator.name, 'generator_information_end': information_end,
        'development_start': development_start, 'acceptance_start': purpose['protocol']['acceptance_start'],
        'protected_roles': list(protected_roles), 'protected_message_ids': len(protected_ids),
        'preserve_fixed_sha256': purpose['roles']['fixed_test']['sha256'],
        'preserve_heldout_chat_ids_sha256': history.digest(sorted(purpose['protocol']['unseen_chat_ids'])),
        'inputs': bindings, 'data_version_created': False, 'model_requests': 0,
        'source_certification_completed': False,
        'publication_requires': '新版本冻结、逐行来源核验、学习材料兼容与原固定题绑定核验'}
