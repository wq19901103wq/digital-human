"""Certified, deterministic training additions from approved learning cases.

This is a distinct role grant. It does not change existing Data roles or permit
evaluation cases to become training data. Source-event isolation follows the
existing SOURCE_POLICY, including answer exposure in both directions.
"""
from collections import Counter, defaultdict, deque
from pathlib import Path
import re

from src.infrastructure.cache import digest
from src.infrastructure.config import ConfigError, sha256_file, valid_name
from src.infrastructure.storage import read_json
from src.judge.features import citation_cues
from . import judge_isolation as isolation

KIND = 'citation_supplement_gbdt_v1'
SELECTION = 'citation_learning_strata_v1'
WIKI_KIND = 'wiki_identity_supplement_gbdt_v1'
WIKI_SELECTION = 'wiki_identity_learning_strata_v1'
SEARCH_KIND = 'wiki_search_supplement_gbdt_v1'
SEARCH_SELECTION = 'wiki_content_learning_strata_v1'
WIKI_KINDS = (WIKI_KIND, SEARCH_KIND)
KINDS = (KIND, *WIKI_KINDS)


def selection(kind):
    if kind not in KINDS:
        raise ConfigError('未知的补样类型')
    return {KIND: SELECTION, WIKI_KIND: WIKI_SELECTION, SEARCH_KIND: SEARCH_SELECTION}[kind]


def parent_kind(kind):
    selection(kind)
    return {KIND: 'utterance_attribution_gbdt_v1', WIKI_KIND: 'wiki_conflict_gbdt_v1',
            SEARCH_KIND: 'wiki_search_gbdt_v1'}[kind]


def parent_options(kind, inherited, rows):
    selection(kind)
    if kind not in WIKI_KINDS:
        return {}
    options = dict(kind=kind, parent_case_ids=[row['case_id'] for row in rows])
    if kind == WIKI_KIND:
        options['self_name'] = inherited['background']['self_name']
    return options


def content_stratum(case):
    """Broad training coverage; syntax is neither a truth label nor a query filter.

    All eligible learning cases remain selectable, including ordinary replies
    with no fact to verify. The model's later content query is unrestricted by
    these buckets, so unnamed events and people outside the self profile work.
    """
    text = '\n'.join([*case['human_reply'],
                     *(m.get('text', '') for m in case.get('context', [])[-6:])])
    if re.search(r'会议|活动|比赛|项目|出差|旅行|旅游|聚会|毕业|搬家|婚礼|考试|'
                 r'发布|演出|开幕|展览|讲座|培训|入职|离职|上次|当时|那次|去年|前年|'
                 r'\d{4}年|\d{1,2}月\d{1,2}[日号]', text):
        form = 'event_content'
    elif (citation_cues.QUOTE.search(text)
            or re.search(r'@\S+|我叫|你叫|他叫|她叫|是谁|哪位|名字|同事|同学|老师|家人|老家|职业', text)):
        form = 'person_content'
    else:
        form = 'general_content'
    return form, case['chat_type']


def wiki_stratum(case, self_name):
    """Training syntax selects coverage, never labels or serving decisions."""
    replies = '\n'.join(case['human_reply'])
    if any(self_name in match.group(0) for match in citation_cues.QUOTE.finditer(replies)):
        form = 'reply_quote_identity'
    elif self_name in replies:
        form = 'reply_identity_reference'
    else:
        mentions = [m['text'] for m in case.get('context', [])[-6:]
                    if m.get('is_self') is False and self_name in m.get('text', '')]
        if not mentions:
            return None
        form = ('context_named_request' if any(re.search(r'@|问|解释|交代|帮|记得|麻烦|[?？]', t)
                for t in mentions) else 'context_identity_reference')
    return form, case['chat_type']


def identity(case):
    from src.iteration.material_compatibility import _row
    value = _row(case, True)
    return {**value, 'question_sha256': value['source_question_sha256']}


def stratum(case):
    text = '\n'.join(case['human_reply'])
    if citation_cues.QUOTE.search(text):
        form = 'quote'
    else:
        roles = {match['role'] for match in citation_cues.SPEECH_INLINE.finditer(text)}
        form = 'speech_other' if roles & {'你', '您'} else 'speech_self' if '我' in roles else None
    return (form, case['chat_type']) if form else None


def select(learning, original, evaluation, limit, *, kind=KIND, self_name=None):
    """Only source identities and human training syntax affect selection."""
    policy = selection(kind)
    if kind == WIKI_KIND and (not isinstance(self_name, str) or not self_name.strip()):
        raise ConfigError('Wiki 补样需要父训练冻结的本人姓名')
    blocked = isolation.IdentityIndex(identity(case) for case in [*original, *evaluation])
    buckets, excluded = defaultdict(list), Counter()
    for case in learning:
        group = (content_stratum(case) if kind == SEARCH_KIND else
                 wiki_stratum(case, self_name) if kind == WIKI_KIND else stratum(case))
        if group is None:
            excluded['no_identity_syntax' if kind == WIKI_KIND else 'no_citation_syntax'] += 1
        elif blocked.conflicts(identity(case)):
            excluded['original_or_evaluation_overlap'] += 1
        else:
            buckets[group].append(case)
    capacity = {':'.join(group): len(rows) for group, rows in sorted(buckets.items())}
    queues = {group: deque(sorted(rows, key=lambda c: digest([policy, c['case_id']])))
              for group, rows in sorted(buckets.items())}
    selected, counts = [], Counter()
    while queues and len(selected) < limit:
        for group in list(queues):
            case = queues[group].popleft()
            if not queues[group]:
                del queues[group]
            if blocked.conflicts(identity(case)):
                excluded['within_supplement_overlap'] += 1
                continue
            selected.append(case)
            blocked.add(identity(case))
            counts[':'.join(group)] += 1
            if len(selected) == limit:
                break
    if not selected:
        raise ConfigError('没有满足引用语法和题答隔离的补充训练案例')
    return selected, dict(capacity=capacity, selected=dict(counts), excluded=dict(excluded))


def certify(data, generator, limit, *, kind=KIND, self_name=None, parent_case_ids=None):
    if type(limit) is not int or not 1 <= limit <= 120:
        raise ConfigError('补样数量须为 1–120 的整数')
    from src.data.history.sources import load
    from src.iteration import datasets
    history = load(data)
    original = history.role('judge_training')
    evaluation = [*history.role('judge_development'), *history.role('fixed_test')]
    learning = history.role('gen_learning')
    if kind in WIKI_KINDS:
        # The accepted parent must be a subset of this certified original role.
        # Excluding the whole role therefore protects every inherited pair's
        # question and answer events, including the original failed pair.
        if (not parent_case_ids or len(parent_case_ids) != len(set(parent_case_ids))
                or not set(parent_case_ids) <= {case['case_id'] for case in original}):
            raise ConfigError('Wiki 父训练配对必须全部属于认证原训练来源')
    base = isolation.certify(data, generator, policy=isolation.SOURCE_POLICY)
    cases, population = select(learning, original, evaluation, limit, kind=kind, self_name=self_name)
    bindings = dict(base['bindings'])
    paths = [*history.files, *(datasets.case_path(data, role) for role in
        ('judge_training', 'judge_development', 'fixed_test', 'gen_learning'))]
    bindings.update({str(path.resolve()): sha256_file(path) for path in paths})
    history.check()
    extra = dict(self_name=self_name, parent_case_ids=parent_case_ids) if kind == WIKI_KIND else {}
    if kind == SEARCH_KIND:
        extra = dict(parent_case_ids=parent_case_ids)
    return cases, dict(schema=1, kind=kind, selection=selection(kind), limit=limit, **extra,
        policy=isolation.SOURCE_POLICY, gen_learning_reuse_allowed=True,
        cases_sha256=digest(cases), case_ids=[case['case_id'] for case in cases],
        population=population, original_isolation_sha256=digest(base), bindings=bindings)


def verify(directory, spec):
    from src.iteration import versions, runtime
    from src.iteration.citation_training import source as certified_parent
    from src.iteration.materials.seals import RunSeal
    data, generator = (versions.data_version_dir(spec['data_ref']),
                       versions.generator_dir(spec['generator_ref']))
    paths = [directory / name for name in ('proposal.json', 'generation_spec.json', 'sources.json', 'isolation.json')]
    seal = RunSeal([data, generator], [*runtime.verify_inputs(spec['inputs']), *paths])
    if (spec != read_json(directory / 'generation_spec.json') or spec.get('kind') not in KINDS
            or spec.get('id') != directory.name):
        raise ConfigError('补充生成规范与冻结任务不同')
    parent, inherited, parent_rows, _, _ = certified_parent(spec['proposal'])
    cases, proof = certify(data, generator, spec['proposal']['limit'],
                          **parent_options(spec['kind'], inherited, parent_rows))
    if (read_json(directory / 'isolation.json') != proof
            or read_json(directory / 'sources.json') != {'train': cases}
            or spec['inputs'].get(str((directory / 'isolation.json').resolve())) != sha256_file(directory / 'isolation.json')):
        raise ConfigError('补充训练来源或隔离证明不能重建')
    required = {**proof['bindings'], **{str(p.resolve()): sha256_file(p) for p in paths
                if p.name in ('proposal.json', 'sources.json')}}
    if any(spec['inputs'].get(name) != value for name, value in required.items()):
        raise ConfigError('补充训练来源缺少冻结绑定')
    # The original study certifies the generator against its original Data.
    if (inherited.get('kind') != parent_kind(spec['kind']) or spec['proposal']['kind'] != spec['kind']
            or spec['proposal'] != read_json(directory / 'proposal.json')
            or spec.get('dataset') != 'training' or spec.get('selection') != selection(spec['kind'])
            or spec.get('evaluation_used_for_fit') is not False
            or spec.get('data_ref') != inherited['data_ref']
            or spec.get('generator_ref') != inherited['generator_ref']
            or spec['inputs'].get(str((parent / 'spec.json').resolve())) != sha256_file(parent / 'spec.json')):
        raise ConfigError('补样不得改变原训练条件或来源绑定')
    source = versions.PRIVATE / 'judge_training' / valid_name(inherited['proposal']['source_study'])
    original = read_json(source / 'spec.json')
    if (original['data_ref'] != spec['data_ref'] or original['generator_ref'] != spec['generator_ref']
            or original.get('isolation_policy') != isolation.SOURCE_POLICY
            or spec['inputs'].get(str((source / 'spec.json').resolve())) != sha256_file(source / 'spec.json')):
        raise ConfigError('补样生成器与原始隔离训练不同')
    isolation.require_generator(original)
    seal.check()
    return cases, seal


def verify_generation(spec, cases):
    from src.iteration import versions
    from src.iteration.materials.seals import runtime_inputs
    directory = versions.PRIVATE / 'judge_training' / spec['id']
    original, sealed = verify(directory, spec)
    if cases != original:
        raise ConfigError('补充生成题单不属于认证训练选择')
    seal = runtime_inputs(sealed)
    data = versions.data_version_dir(spec['data_ref']).resolve()
    generator = versions.generator_dir(spec['generator_ref']).resolve()
    proof = sha256_file(directory / 'isolation.json')
    seal.generation_permits = {case['case_id']: isolation.GenerationPermit(
        isolation._ISSUER, digest(spec), proof, data, generator, digest(case), seal) for case in cases}
    return seal
