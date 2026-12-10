"""Repair ineligible fixed answers without resampling valid acceptance cases."""
from collections import Counter
from copy import deepcopy
import json
import random
import shutil
import subprocess
import sys

from src.infrastructure.config import ConfigError, sha256_file
from src.infrastructure.storage import read_json, write_json
from src.iteration import datasets, versions
from . import history_build as history
from .acceptance_refresh import preserved_files


def account(row):
    parts = row['source_span']['chat_id'].split(':', 2)
    if len(parts) != 3 or parts[0] not in {'group', 'private'} or not all(parts[1:]):
        raise ConfigError('固定答案来源缺少可认证的原始账号')
    return parts[1]


def _rows(path):
    with path.open() as stream:
        yield from (json.loads(line) for line in stream if line.strip())


def _copy_material(source, destination):
    if sys.platform == 'darwin':
        subprocess.run(['cp', '-c', str(source), str(destination)], check=True)
    else:
        shutil.copyfile(source, destination)


def _messages(row):
    return set(row['context_message_ids']) | set(row['reply_message_ids'])


def capacity_report(counts, retained_chats, cap):
    return dict(cases=sum(counts.values()), chats=len(counts),
        capacity=sum(min(count, max(0, cap - retained_chats[chat])) for chat, count in counts.items()))


def minimum_chat_cap(required, candidates, retained_chats, previous_cap):
    def sufficient(cap):
        return all(capacity_report(candidates.get(key, Counter()), retained_chats, cap)['capacity'] >= count
                   for key, count in required.items())
    upper = max([previous_cap] + [retained_chats[chat] + count
                for counts in candidates.values() for chat, count in counts.items()])
    if not sufficient(upper):
        return None
    lower = previous_cap
    while lower < upper:
        middle = (lower + upper) // 2
        if sufficient(middle):
            upper = middle
        else:
            lower = middle + 1
    return lower


def plan(parent_ref, *, human_accounts, seed, minimize_chat_cap=False):
    parent = versions.data_version_dir(parent_ref)
    purpose = datasets.manifest(parent)
    accounts = sorted(set(human_accounts))
    if not accounts or any(not isinstance(value, str) or not value or ':' in value for value in accounts):
        raise ConfigError('固定答案修复需要显式真人账号名单')
    if not purpose or purpose.get('history_policy') != 'complete_before_input_v1':
        raise ConfigError('固定答案修复需要完整历史用途清单')
    protocol = purpose['protocol']
    original = list(_rows(datasets.case_path(parent, 'fixed_test')))
    retained = [row for row in original if account(row) in accounts]
    removed = [row for row in original if account(row) not in accounts]
    if not removed:
        raise ConfigError('固定答案无不合格账号；无需创建新数据')
    blocked = set()
    for role in purpose['roles']:
        if role != 'fixed_test':
            for row in _rows(datasets.case_path(parent, role)):
                blocked.update(_messages(row))
    heldout = set(protocol['unseen_chat_ids'])
    previous_cap = purpose['roles']['fixed_test'].get('chat_cap', protocol['evaluation_chat_cap'])
    cap = previous_cap
    chats = Counter(row['source_span']['chat_id'] for row in retained)
    need = Counter((row['familiarity'], row['chat_type']) for row in removed)
    available, isolated = {}, {}
    candidates = []
    original_ids = {str(row['case_id']) for row in original}
    for row in _rows(parent / 'fewshot_pool.jsonl'):
        if (account(row) not in accounts or str(row['id']) in original_ids
                or row['source_span']['start_timestamp'] < protocol['acceptance_start']):
            continue
        cohort = 'unseen_holdout' if row['source_span']['chat_id'] in heldout else row['familiarity']
        key = (cohort, row['relationship'])
        if not need[key]:
            continue
        chat = row['source_span']['chat_id']
        available.setdefault(key, Counter())[chat] += 1
        if _messages(row) & blocked:
            continue
        isolated.setdefault(key, Counter())[chat] += 1
        candidates.append(row)
    if minimize_chat_cap:
        minimum = minimum_chat_cap(need, isolated, chats, previous_cap)
        if minimum is not None:
            cap = minimum
    capacity = {f'{cohort}/{kind}': dict(required=count,
        human_window=capacity_report(available.get((cohort, kind), Counter()), chats, cap),
        after_role_isolation=capacity_report(isolated.get((cohort, kind), Counter()), chats, cap))
        for (cohort, kind), count in need.items()}
    candidates.sort(key=lambda row: row['id'])
    random.Random(seed).shuffle(candidates)
    replacements = []
    for row in candidates:
        case = history.as_case(row, heldout)
        key = (case['familiarity'], case['chat_type'])
        chat = case['source_span']['chat_id']
        if not need[key] or chats[chat] >= cap:
            continue
        replacements.append(case)
        need[key] -= 1
        chats[chat] += 1
    if any(need.values()):
        raise ConfigError('原条件下真人替补容量不足（未创建数据或启动评测）：' + json.dumps(
            {'missing': {f'{cohort}/{kind}': count for (cohort, kind), count in need.items() if count},
             'retained': len(retained), 'removed': len(removed), 'selected': len(replacements),
             'chat_cap': cap, 'capacity': capacity}, ensure_ascii=False))
    replacement_iter = iter(replacements)
    cases = [row if account(row) in accounts else next(replacement_iter) for row in original]
    proof = dict(schema=1, parent_ref=parent_ref, human_accounts=accounts, seed=seed,
        parent_manifest_sha256=sha256_file(parent / 'manifest.json'),
        parent_purposes_sha256=sha256_file(parent / 'purposes.json'),
        preserved_files={name: sha256_file(parent / name) for name in sorted(preserved_files(purpose))},
        removed_case_ids=[str(row['case_id']) for row in removed],
        replacement_case_ids=[str(row['case_id']) for row in replacements])
    if minimize_chat_cap:
        proof['fixed_sampling'] = dict(mode='minimum_increase_v1', previous_chat_cap=previous_cap, chat_cap=cap)
    return cases, proof


def verify(parent_ref, child_ref):
    child = versions.data_version_dir(child_ref)
    purpose = datasets.manifest(child)
    proof = purpose.get('acceptance_repair', {})
    sampling = proof.get('fixed_sampling', {})
    cases, expected = plan(parent_ref, human_accounts=proof.get('human_accounts', []), seed=proof.get('seed'),
                           minimize_chat_cap=sampling.get('mode') == 'minimum_increase_v1')
    if proof != expected or list(_rows(datasets.case_path(child, 'fixed_test'))) != cases:
        raise ConfigError('固定答案修复的来源、保留题或替补题与冻结计划不符')
    parent = datasets.manifest(versions.data_version_dir(parent_ref))
    cap = sampling.get('chat_cap', parent['roles']['fixed_test'].get(
        'chat_cap', parent['protocol']['evaluation_chat_cap']))
    if purpose['roles']['fixed_test'].get('chat_cap', parent['protocol']['evaluation_chat_cap']) != cap:
        raise ConfigError('固定答案修复的每聊天上限与冻结计划不符')


def repair(parent_ref, *, human_accounts, seed, build=False, minimize_chat_cap=False):
    with versions.file_lock(versions.PRIVATE / '.iteration.lock'):
        cases, proof = plan(parent_ref, human_accounts=human_accounts, seed=seed,
                            minimize_chat_cap=minimize_chat_cap)
        summary = dict(parent_ref=parent_ref, total=len(cases),
            retained=len(cases) - len(proof['removed_case_ids']), replaced=len(proof['removed_case_ids']),
            human_accounts=proof['human_accounts'], seed=seed,
            chat_types=dict(Counter(row['chat_type'] for row in cases)),
            cohorts=dict(Counter(row['familiarity'] for row in cases)),
            max_cases_per_chat=max(Counter(row['source_span']['chat_id'] for row in cases).values()))
        if 'fixed_sampling' in proof:
            summary['fixed_sampling'] = proof['fixed_sampling']
        if not build:
            return summary
        parent = versions.data_version_dir(parent_ref)
        ref = versions.create_data_version(None, read_json(parent / 'manifest.json'))
        directory = versions.data_version_dir(ref)
        for name, digest in proof['preserved_files'].items():
            _copy_material(parent / name, directory / name)
            if sha256_file(directory / name) != digest:
                raise ConfigError('复制固定答案修复材料期间来源变化')
        purpose = deepcopy(datasets.manifest(parent))
        purpose.pop('acceptance_refresh', None)
        purpose.update(data_ref=ref, acceptance_repair=proof)
        entry = purpose['roles']['fixed_test']
        if 'fixed_sampling' in proof:
            entry['chat_cap'] = proof['fixed_sampling']['chat_cap']
        fixed = directory / entry['file']
        history.write_rows(fixed, cases)
        entry.update(sha256=sha256_file(fixed), total=len(cases),
            chat_types=summary['chat_types'], cohorts=summary['cohorts'],
            chats=len({row['source_span']['chat_id'] for row in cases}))
        write_json(directory / 'purposes.json', purpose)
        manifest = read_json(directory / 'manifest.json')
        manifest['purposes_sha256'] = sha256_file(directory / 'purposes.json')
        manifest['testsets']['fixed_test'] = {**entry, 'group': summary['chat_types'].get('group', 0),
            'private': summary['chat_types'].get('private', 0), 'file_sha256': entry['sha256']}
        write_json(directory / 'manifest.json', manifest)
        datasets.fixed_refresh_compatible(parent_ref, ref, required=True)
        from .data_quality import audit, require_passed
        quality = audit(directory)
        write_json(directory / 'data_quality.json', quality)
        require_passed(quality)
        versions.finalize_data_version(ref)
        return dict(summary, data_ref=ref, adopted=False, requires='check.py data and prepare-data')
