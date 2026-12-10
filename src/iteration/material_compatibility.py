"""Read-only source coverage diagnostics when evaluation data changes.

Reports bound learning records, not model execution or adoption eligibility.
The normal experiment guards remain authoritative and are never bypassed here.
"""
from pathlib import Path
import unicodedata

from src.infrastructure.cache import digest
from src.infrastructure.config import ConfigError
from src.infrastructure.config import sha256_file
from . import datasets
from src.infrastructure.storage import read_json


def _require(ok, message):
    if not ok:
        raise ConfigError(message)


def _read(path, bindings, expected=None):
    path = Path(path).resolve()
    actual = sha256_file(path)
    _require(expected is None or expected == actual, f'学习来源内容变化: {path.name}')
    bindings[str(path)] = actual
    return read_json(path)


def _bound(path, evidence, bindings):
    path = Path(path).resolve()
    _require(str(path) in evidence, f'学习来源未绑定: {path.name}')
    return _read(path, bindings, evidence[str(path)])


def _marker(directory, bindings):
    value = _read(directory / 'learning.json', bindings)
    _require(value.get('verified') is True and value.get('evidence_files'), '缺少已绑定学习来源')
    return value


QUESTION_ANSWER_POLICY = 'question_answer_disjoint_v1'
SOURCE_QUESTION_ANSWER_POLICY = 'source_question_answer_disjoint_v1'


def source_question_identity(record):
    identifiers = record['context_message_ids']
    _require(bool(identifiers), '原始问答事件缺少提问消息')
    return digest([SOURCE_QUESTION_ANSWER_POLICY, record['source_span']['chat_id'], identifiers[-1]])


def question_identity(record):
    speakers = {}
    context = []
    for message in record['context_messages'] if 'context_messages' in record else record['context']:
        speaker = 'self' if message['is_self'] else speakers.setdefault(message['sender'], len(speakers))
        text = unicodedata.normalize('NFC', message['text']).strip()
        context.append([speaker, text])
    return digest([QUESTION_ANSWER_POLICY, record.get('chat_type', record.get('relationship')), context])


def _row(record, detailed=False):
    value = dict(chat_id=record['source_span']['chat_id'],
                information_end=record['source_span']['end_timestamp'],
                message_ids=record['context_message_ids'] + record['reply_message_ids'])
    if detailed:
        value.update(question_sha256=question_identity(record), answer_ids=record['reply_message_ids'],
                     source_question_sha256=source_question_identity(record),
                     case_id=record.get('case_id', record.get('id')))
    return value


def judge_sources(directory, bindings, *, detailed=False):
    marker = _marker(directory, bindings)
    evidence = marker['evidence_files']
    if 'source_judge.json' in marker.get('asset_files', {}):
        origin_bindings = {}
        origin = _read(directory / 'source_judge.json', origin_bindings, marker['asset_files']['source_judge.json'])
        from . import citation_candidate
        if origin.get('origin') in citation_candidate.ORIGINS:
            bindings.update(origin_bindings)
            study = citation_candidate.study_directory(origin)
            spec = _bound(study / 'spec.json', evidence, bindings)
            parent = citation_candidate.parent_directory(study, spec)
            _bound(parent / 'config.json', evidence, bindings)
            _bound(parent / 'learning.json', evidence, bindings)
            _bound(parent / 'source_judge.json', evidence, bindings)
            sources, source_data = judge_sources(parent, bindings, detailed=detailed)
            _require(source_data == spec['data_ref'], '引用补样与父训练数据不同')
            additions = _bound(study / 'sources.json', evidence, bindings)['train']
            if detailed:
                from src.data.history.sources import load
                from . import versions
                history = load(versions.data_version_dir(source_data))
                bindings.update({str(path.resolve()): sha256_file(path) for path in history.files})
                for row in additions:
                    history.validate(row)
            combined = dict(sources, judge_training=[*sources['judge_training'],
                                                     *(_row(row, detailed) for row in additions)])
            _require(max(row['information_end'] for rows in combined.values() for row in rows)
                     == marker['information_end'] == spec['information_end'], '引用补样学习截止不一致')
            return combined, source_data
        from . import utterance_correction
        if origin.get('origin') == utterance_correction.ORIGIN:
            bindings.update(origin_bindings)
            parents = utterance_correction.parent_directories(origin)
            sources = []
            for parent in parents:
                _bound(parent / 'config.json', evidence, bindings)
                parent_marker = _bound(parent / 'learning.json', evidence, bindings)
                _bound(parent / 'source_judge.json', evidence, bindings)
                _require(parent_marker['information_end'] == marker['information_end'],
                         'Judge 组合材料学习截止不一致')
                sources.append(judge_sources(parent, bindings, detailed=detailed))
            _require(sources[0] == sources[1], 'Judge 组合材料训练或参考来源不一致')
            return sources[0]
    paths = [path for path in evidence if path.endswith('/sources.json')]
    assets = marker.get('asset_files', {})
    source_files = [path for path in evidence if any(path.endswith('/' + name)
                    for name in ('sources.json', 'source_audit.json', 'reference.json'))]
    if len(paths) == 1 and len(source_files) == 3 and len({Path(path).parent for path in source_files}) == 1:
        source_directory = Path(paths[0]).parent
    else:
        from . import versions
        from src.judge.scoring.identity_channels import KINDS
        _require('source_judge.json' in assets, 'Judge 学习来源缺少绑定的训练入口')
        origin = _read(directory / 'source_judge.json', bindings, assets['source_judge.json'])
        def study_directory(name):
            _require(isinstance(name, str) and name not in ('', '.', '..') and Path(name).name == name,
                     'Judge 学习来源名称无效')
            return versions.PRIVATE / 'judge_training' / name
        source_directory = study_directory(origin.get('study'))
        if origin.get('origin') in KINDS:
            spec = _bound(source_directory / 'spec.json', evidence, bindings)
            proposal = spec.get('proposal', {})
            _require(spec.get('kind') == proposal.get('kind') == origin['origin'],
                     'Judge 学习来源配方不一致')
            from src.judge.features.ownership_parts_features import KIND as PARTS_KIND, PARTS
            if origin['origin'] == PARTS_KIND:
                from src.judge.features.ownership_factor_features import KIND as FACTOR_KIND
                parents = []
                _require(set(spec.get('sources', {})) == set(PARTS), 'Judge 分部学习来源不完整')
                for part, key in zip(PARTS, ('base_study', 'ownership_study')):
                    name = proposal.get(key)
                    path = study_directory(name) / 'spec.json'
                    binding = spec['sources'][part]
                    parent = _bound(path, evidence, bindings)
                    _require(binding == dict(study=name, spec_sha256=bindings[str(path.resolve())])
                             and parent.get('kind') == parent.get('proposal', {}).get('kind') == FACTOR_KIND
                             and all(parent.get(field) == spec.get(field) for field in
                                     ('data_ref', 'information_end', 'training_sha256', 'source_spec_sha256')),
                             'Judge 分部学习来源绑定不一致')
                    parents.append(parent)
                _require(all(parents[0]['proposal'].get(key) == parents[1]['proposal'].get(key)
                             for key in ('source_study', 'source_arm')),
                         'Judge 分部学习来源训练入口不同')
                spec = parents[0]
                proposal = spec['proposal']
            source_directory = study_directory(proposal.get('source_study'))
            parent = _bound(source_directory / 'spec.json', evidence, bindings)
            _require(sha256_file(source_directory / 'spec.json') == spec.get('source_spec_sha256') and
                     parent.get('data_ref') == spec.get('data_ref'), 'Judge 学习来源父配方不一致')
    def source(suffix):
        return _bound(source_directory / suffix, evidence, bindings)
    sources, audit = source('sources.json'), source('source_audit.json')
    train = [_row(row, detailed) for row in sources['train']]
    references = [dict(chat_id=row['chat_id'], information_end=row['information_end'],
                       message_ids=row['message_ids']) for row in audit['reference_spans']]
    if detailed:
        from src.data.history.sources import load
        from . import versions
        from .training_evidence import source_text_matches
        history = load(versions.data_version_dir(audit['data_ref']))
        bindings.update({str(path.resolve()): sha256_file(path) for path in history.files})
        for row in sources['train']:
            history.validate(row)
        reference = source('reference.json')
        _require(not reference['facts'] and len(reference['examples']) == len(references),
                 'Judge 参考来源数量不一致')
        for value, span, example in zip(references, audit['reference_spans'], reference['examples']):
            messages = history.chats[span['chat_id']]
            start, end = span['start'], span['end']
            middle = start + len(example['context'])
            selected = messages[start:end]
            _require(start < middle < end and span.get('reply_start', middle) == middle and
                     [message.message_id for message in selected] == span['message_ids'] and
                     len(selected) == len(example['context']) + len(example['human_reply']) and
                     all(source_text_matches(text, message.text) for text, message in
                         zip(example['context'] + example['human_reply'], selected)),
                     'Judge 参考来源与原始消息不一致')
            record = dict(chat_type=messages[start].chat_type,
                          context=[message._asdict() for message in messages[start:middle]])
            value.update(question_sha256=question_identity(record),
                         source_question_sha256=digest([SOURCE_QUESTION_ANSWER_POLICY,
                             span['chat_id'], messages[middle - 1].message_id]),
                         answer_ids=[message.message_id for message in messages[middle:end]])
    _require(max(r['information_end'] for r in train + references) ==
             marker['information_end'] == audit['training_information_end'], 'Judge 学习截止记录不一致')
    return dict(judge_training=train, judge_references=references), audit['data_ref']


def ranker_sources(directory, bindings, *, detailed=False):
    marker = _marker(directory, bindings)
    name = 'ranker/provenance.json'
    _require(name in marker['asset_files'], '生成器没有绑定的排序模型来源')
    proof = _read(directory / name, bindings, marker['asset_files'][name])
    evidence = proof['evidence_files']
    model = Path(proof['model_directory'])
    parent = _bound(model.parent / 'manifest.json', evidence, bindings)
    manifest = _bound(Path(parent['source']) / 'manifest.json', evidence, bindings)
    inventory = Path(manifest['inventory'])
    labeling = _bound(inventory / 'labeling/manifest.json', evidence, bindings)
    _require(labeling['data'] == proof['data_ref'], '排序模型学习数据记录不一致')
    history = None
    if detailed:
        from src.data.history.sources import load
        from . import versions
        history = load(versions.data_version_dir(proof['data_ref']))
        bindings.update({str(path.resolve()): sha256_file(path) for path in history.files})
    targets, examples, identities = [], {}, set()
    for selected in labeling['targets']:
        identity = selected['target_id']
        _require(identity not in identities, '排序模型学习上文重复')
        identities.add(identity)
        row = _bound(inventory / 'targets' / (identity + '.json'), evidence, bindings)
        _require(row['target_id'] == identity, '排序模型学习上文绑定不符')
        if history is not None:
            history.validate(row['target'])
        targets.append(_row(row['target'], detailed))
        for entry in row['candidates']:
            example = entry['example']
            if history is not None:
                history.validate(example, example=True)
            value = _row(example, detailed)
            _require(example['id'] not in examples or examples[example['id']] == value,
                     '同一示例的学习来源不一致')
            examples[example['id']] = value
    _require(len(targets) == proof['samples']['contexts'] and
             len(examples) == proof['samples']['unique_examples'], '排序模型学习来源数量不一致')
    _require(max(r['information_end'] for r in targets + list(examples.values())) <=
             proof['information_end'] == marker['information_end'], '排序模型学习截止记录不一致')
    result = dict(ranker_targets=targets, ranker_examples=list(examples.values()))
    if detailed:
        from . import versions
        teacher, _ = judge_sources(versions.judge_dir(labeling['teacher'])['dir'], bindings, detailed=True)
        result.update({'teacher_' + key: value for key, value in teacher.items()})
    return result, proof['data_ref']


def question_answer_overlap(left, right, *, details=False, policy=QUESTION_ANSWER_POLICY):
    _require(policy in (QUESTION_ANSWER_POLICY, SOURCE_QUESTION_ANSWER_POLICY), '未知的题答隔离策略')
    key = 'source_question_sha256' if policy == SOURCE_QUESTION_ANSWER_POLICY else 'question_sha256'
    left_questions = {row[key] for row in left}
    right_questions = {row[key] for row in right}
    left_messages = {key for row in left for key in row['message_ids']}
    right_messages = {key for row in right for key in row['message_ids']}
    questions = left_questions & right_questions
    left_answers = [(row, sorted(set(row['answer_ids']) & right_messages)) for row in left
                    if set(row['answer_ids']) & right_messages]
    right_answers = [(row, sorted(set(row['answer_ids']) & left_messages)) for row in right
                     if set(row['answer_ids']) & left_messages]
    result = dict(questions=len(questions), left_answers_exposed=len(left_answers),
                  right_answers_exposed=len(right_answers))
    if details:
        def locator(row):
            value = {key: row[key] for key in ('case_id', 'chat_id', 'information_end',
                    'question_sha256', 'message_ids', 'answer_ids') if key in row}
            if policy == SOURCE_QUESTION_ANSWER_POLICY:
                value['source_question_sha256'] = row[key]
            return value
        result['conflicts'] = dict(questions=[{key: identity,
            'left': [locator(row) for row in left if row[key] == identity],
            'right': [locator(row) for row in right if row[key] == identity]}
            for identity in sorted(questions)],
            left_answers_exposed=[dict(source=locator(row), message_ids=messages)
                                  for row, messages in left_answers],
            right_answers_exposed=[dict(source=locator(row), message_ids=messages)
                                   for row, messages in right_answers])
    return result


def training_isolation(data_dir, generator_dir, *, policy=QUESTION_ANSWER_POLICY):
    """Separate allowed training reuse from question/answer exposure to evaluation."""
    from itertools import combinations
    from src.data.history.sources import load
    data_dir, generator_dir = Path(data_dir), Path(generator_dir)
    bindings = {}
    history = load(data_dir)
    bindings.update({str(path.resolve()): sha256_file(path) for path in history.files})
    roles = {}
    for role in ('judge_training', 'judge_development', 'fixed_test'):
        records = history.role(role)
        path = datasets.case_path(data_dir, role)
        bindings[str(path.resolve())] = sha256_file(path)
        roles[role] = [_row(record, True) for record in records]
    sources, source_data = ranker_sources(generator_dir, bindings, detailed=True)
    matrix, conflicts, training_reuse, text_collisions = {}, {}, [], {}
    def compare(name, left, right):
        value = question_answer_overlap(left, right, details=True, policy=policy)
        detail = value.pop('conflicts')
        matrix[name] = value
        if policy == SOURCE_QUESTION_ANSWER_POLICY:
            text_collisions[name] = question_answer_overlap(left, right)['questions']
        if any(value.values()):
            conflicts[name] = detail
    for source, records in sources.items():
        for role, cases in roles.items():
            name = source + ':' + role
            compare(name, records, cases)
            if role == 'judge_training':
                training_reuse.append(name)
    for left, right in combinations(roles, 2):
        compare(left + ':' + right, roles[left], roles[right])
    blocking = [name for name, value in matrix.items()
                if name not in training_reuse and any(value.values())]
    _require(all(sha256_file(Path(path)) == expected for path, expected in bindings.items()),
             '题答隔离检查期间来源发生变化')
    return dict(schema=3 if policy == SOURCE_QUESTION_ANSWER_POLICY else 2, policy=policy, data_ref=data_dir.name,
                generator_ref=generator_dir.name, generator_source_data=source_data,
                roles={key: len(value) for key, value in roles.items()},
                learning_sources={key: len(value) for key, value in sources.items()},
                comparisons=matrix, conflicts=conflicts, training_reuse=training_reuse,
                blocking_comparisons=blocking, bindings=bindings, passed=not blocking,
                **(dict(nonblocking_text_collisions=text_collisions)
                   if policy == SOURCE_QUESTION_ANSWER_POLICY else {}))


def summarize(cases, unseen_chats, materials):
    """Keep unseen-chat exposure separate from answer overlap and future data."""
    unseen_chats = set(unseen_chats)
    exposed, answer_cases, future_cases, details = set(), set(), set(), {}
    unseen_cases = {c['case_id'] for c in cases if c['source_span']['chat_id'] in unseen_chats}
    for name, rows in materials.items():
        chats = {r['chat_id'] for r in rows}
        messages = {m for r in rows for m in r['message_ids']}
        end = max((r['information_end'] for r in rows), default=0)
        affected = {c['case_id'] for c in cases if c['case_id'] in unseen_cases and
                    c['source_span']['chat_id'] in chats}
        answers = {c['case_id'] for c in cases if messages.intersection(c['reply_message_ids'])}
        future = {c['case_id'] for c in cases if end >= c['input_cutoff']['timestamp']}
        exposed.update(affected)
        answer_cases.update(answers)
        future_cases.update(future)
        details[name] = dict(records=len(rows), information_end=end,
            records_in_unseen_chats=sum(r['chat_id'] in unseen_chats for r in rows),
            unseen_chats_exposed=len(chats & unseen_chats),
            development_unseen_cases_exposed=len(affected),
            development_answer_id_overlap_cases=len(answers), development_time_conflict_cases=len(future))
    return dict(development_cases=len(cases), unseen_cases=len(unseen_cases),
        unseen_cases_exposed=len(exposed), unseen_cases_unexposed=len(unseen_cases - exposed),
        answer_id_overlap_cases=len(answer_cases), time_conflict_cases=len(future_cases),
        source_conflicts=bool(answer_cases or future_cases), materials=details)


def require_current(data_ref, directory, source_loader):
    """After original-source reconstruction, guard reuse on changed development data.

    Explicit Judge populations use question and bidirectional answer isolation.
    Legacy populations retain the global learning cutoff and temporal gate.
    """
    import json
    from . import versions
    data = versions.data_version_dir(data_ref)
    from src.data.judge_isolation import configuration
    mode = configuration(datasets.manifest(data))
    if mode is not None:
        from src.data.judge_rebuild import verify_population
        from src.data.history.sources import load
        verify_population(data)
        if source_loader is ranker_sources:
            _require(directory.resolve() == versions.generator_dir(mode['generator_ref']).resolve(),
                     '题答隔离人口绑定了其他生成器')
            result = training_isolation(data, directory)
            _require(result['passed'], '生成器学习来源与 Judge 题答重合')
            return result
        bindings = {}
        materials, _ = source_loader(directory, bindings, detailed=True)
        history = load(data)
        matrix = {name + ':' + role: question_answer_overlap(records,
                  [_row(case, True) for case in history.role(role)])
                  for name, records in materials.items()
                  for role in ('judge_development', 'fixed_test')}
        _require(not any(any(value.values()) for value in matrix.values()), 'Judge 学习来源与评测题答重合')
        _require(all(sha256_file(Path(path)) == expected for path, expected in bindings.items()),
                 '题答隔离检查期间来源变化')
        return dict(policy=mode['policy'], comparisons=matrix, bindings=bindings, passed=True)
    bindings = {}
    materials, _ = source_loader(directory, bindings)
    path = datasets.case_path(data, 'development')
    cases = [json.loads(line) for line in path.read_text().splitlines() if line]
    _require(bool(cases), '开发集为空')
    result = summarize(cases, (), materials)
    _require(not result['source_conflicts'], '学习材料包含新版评测答案或未来信息')
    _require(all(sha256_file(Path(p)) == h for p, h in bindings.items()), '检查期间来源发生变化')
    return result


def inspect(data_dir, judge_dir, generator_dir):
    """Only read development and bound learning sources; never open fixed answers."""
    import json
    data_dir, judge_dir, generator_dir = map(Path, (data_dir, judge_dir, generator_dir))
    bindings = {}
    purpose = _read(data_dir / 'purposes.json', bindings)
    path = datasets.case_path(data_dir, 'development')
    bindings[str(path.resolve())] = sha256_file(path)
    cases = [json.loads(line) for line in path.read_text().splitlines() if line]
    _require(bool(cases), '开发集为空')
    judge, judge_data = judge_sources(judge_dir, bindings)
    ranker, ranker_data = ranker_sources(generator_dir, bindings)
    result = summarize(cases, purpose['protocol']['unseen_chat_ids'], {**judge, **ranker})
    _require(all(sha256_file(Path(p)) == expected for p, expected in bindings.items()), '检查期间来源发生变化')
    return dict(schema=1, scope='bound_source_records_only_not_model_execution',
        data_ref=data_dir.name, judge_ref=judge_dir.name, generator_ref=generator_dir.name,
        learning_data=dict(judge=judge_data, ranker=ranker_data), summary=result,
        source_conflicts=result['source_conflicts'],
        evaluation_authorized=False, bindings=bindings)
