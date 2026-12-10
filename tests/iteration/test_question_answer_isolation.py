import json
from types import SimpleNamespace

import pytest

from src.iteration import material_compatibility as materials


def record(text='问题', answer='answer-1', context_ids=None):
    return dict(chat_type='group', source_span=dict(chat_id='chat', end_timestamp=100),
                context=[dict(sender='someone', is_self=False, text=text)],
                context_message_ids=context_ids or ['context-1'], reply_message_ids=[answer])


def rows(*records):
    return [materials._row(value, True) for value in records]


def test_same_question_with_different_source_identity_is_detected():
    first = record()
    second = record(answer='other', context_ids=['other-context'])
    second['context'][0]['sender'] = 'renamed'
    second['source_span']['end_timestamp'] = 999
    assert materials.question_answer_overlap(rows(first), rows(second))['questions'] == 1


def test_answer_as_opposing_context_is_detected():
    result = materials.question_answer_overlap(rows(record()),
        rows(record('另一题', 'answer-2', ['answer-1'])))
    assert result == dict(questions=0, left_answers_exposed=1, right_answers_exposed=0)


def test_shared_nonanswer_context_and_same_short_reply_are_not_duplicate_events():
    first = record('不同题一')
    second = record('不同题二', 'answer-2')
    first['human_reply'] = second['human_reply'] = ['好']
    assert not any(materials.question_answer_overlap(rows(first), rows(second)).values())


def test_question_identity_retains_speaker_semantics_and_message_order():
    first = record()
    second = record()
    second['context'][0]['is_self'] = True
    assert materials.question_identity(first) != materials.question_identity(second)
    first['context'].append(dict(sender='self', is_self=True, text='引用：别人的话'))
    second['context'] = list(reversed(first['context']))
    assert materials.question_identity(first) != materials.question_identity(second)


def test_retrieval_example_and_case_have_the_same_question_identity():
    case = record()
    example = {**case, 'relationship': case['chat_type'],
               'context_messages': case['context'], 'context': ['someone: 问题']}
    del example['chat_type']
    assert materials.question_identity(example) == materials.question_identity(case)


def test_source_policy_allows_incidental_text_but_not_the_same_event_with_another_window():
    first = record()
    other = record(answer='other-answer', context_ids=['other-event'])
    policy = materials.SOURCE_QUESTION_ANSWER_POLICY
    assert not any(materials.question_answer_overlap(rows(first), rows(other), policy=policy).values())
    wider = record('另一个历史窗口', 'third-answer', ['earlier', 'context-1'])
    assert materials.question_answer_overlap(rows(first), rows(wider), policy=policy)['questions'] == 1


@pytest.mark.parametrize('reverse', [False, True])
def test_source_policy_preserves_answer_exposure_in_both_directions(reverse):
    left, right = rows(record()), rows(record('另一题', 'answer-2', ['answer-1']))
    if reverse:
        left, right = right, left
    result = materials.question_answer_overlap(left, right, policy=materials.SOURCE_QUESTION_ANSWER_POLICY)
    assert result['right_answers_exposed' if reverse else 'left_answers_exposed'] == 1


def test_conflict_locations_do_not_include_question_or_answer_text():
    first = record('private question')
    first.update(case_id='original', human_reply=['private answer'])
    second = record('private question', 'answer-2', ['answer-1'])
    second['case_id'] = 'evaluation'
    result = materials.question_answer_overlap(rows(first), rows(second), details=True)
    question = result['conflicts']['questions'][0]
    assert question['left'][0]['case_id'] == 'original'
    assert question['right'][0]['case_id'] == 'evaluation'
    assert result['conflicts']['left_answers_exposed'][0]['message_ids'] == ['answer-1']
    assert 'private question' not in json.dumps(result)
    assert 'private answer' not in json.dumps(result)


@pytest.mark.parametrize('overlap', [None, 'source:judge_development', 'source:fixed_test',
    'judge_training:judge_development', 'judge_training:fixed_test', 'judge_development:fixed_test'])
def test_training_reuse_is_allowed_but_evaluation_overlap_blocks(tmp_path, monkeypatch, overlap):
    from src.data.history import sources
    roles = {role: [record(role, role + '-answer', [role + '-context'])]
             for role in ('judge_training', 'judge_development', 'fixed_test')}
    learning = {'source': rows(roles['judge_training'][0])}
    if overlap is not None:
        left, right = overlap.split(':')
        roles[right] = [dict(roles[right][0], context=roles[
            'judge_training' if left == 'source' else left][0]['context'])]
    for role in roles:
        (tmp_path / role).write_text(role)
    monkeypatch.setattr(sources, 'load', lambda directory: SimpleNamespace(files=[], role=roles.__getitem__))
    monkeypatch.setattr(materials.datasets, 'case_path', lambda directory, role: tmp_path / role)
    monkeypatch.setattr(materials, 'ranker_sources', lambda *args, **kwargs: (learning, 'source-data'))
    result = materials.training_isolation(tmp_path, tmp_path / 'generator')
    assert result['comparisons']['source:judge_training']['questions'] == 1
    assert result['training_reuse'] == ['source:judge_training']
    assert result['passed'] == (overlap is None)
    assert 'source:judge_training' not in result['blocking_comparisons']
    if overlap is not None:
        assert overlap in result['blocking_comparisons']
        assert result['conflicts'][overlap]['questions']


@pytest.mark.parametrize('damage_origin', [False, True])
def test_single_judge_source_retains_frozen_isolation_bindings(tmp_path, monkeypatch, damage_origin):
    from src.data.history import sources as history_sources
    from src.infrastructure.config import ConfigError, sha256_file
    from src.iteration import versions
    monkeypatch.setattr(versions, 'data_version_dir', lambda ref: tmp_path / ref)
    monkeypatch.setattr(history_sources, 'load', lambda path:
        SimpleNamespace(files=[], validate=lambda value: None))
    evidence = {}
    for name, value in {
            'sources.json': dict(train=[record()]),
            'source_audit.json': dict(data_ref='original', training_information_end=100,
                                      reference_spans=[]),
            'reference.json': dict(facts=[], examples=[])}.items():
        path = tmp_path / name
        path.write_text(json.dumps(value))
        evidence[str(path)] = sha256_file(path)
    origin = tmp_path / 'source_judge.json'
    origin.write_text(json.dumps(dict(origin='history_gbdt_v1', study='original')))
    marker = tmp_path / 'learning.json'
    marker.write_text(json.dumps(dict(verified=True, information_end=100, evidence_files=evidence,
        asset_files={'source_judge.json': sha256_file(origin)})))
    bindings = {}
    if damage_origin:
        origin.write_text(origin.read_text() + ' ')
        with pytest.raises(ConfigError, match='学习来源内容变化'):
            materials.judge_sources(tmp_path, bindings, detailed=True)
        return
    result, data_ref = materials.judge_sources(tmp_path, bindings, detailed=True)
    assert result['judge_training'] == rows(record())
    assert data_ref == 'original'
    assert bindings == {**evidence, str(marker): sha256_file(marker)}


@pytest.mark.parametrize('damage', [None, 'origin', 'spec', 'parent', 'sources', 'audit', 'reference',
                                   'unbound', 'missing_origin', 'unsafe_study', 'parent_binding'])
def test_judge_sources_follow_bound_training_entry_not_transitive_basenames(tmp_path, monkeypatch, damage):
    from src.infrastructure.config import ConfigError, sha256_file
    from src.iteration import versions
    from src.data.history import sources as history_sources
    from src.iteration import training_evidence
    monkeypatch.setattr(versions, 'PRIVATE', tmp_path)
    directory = tmp_path / 'judge'
    directory.mkdir()
    evidence = {}
    files = {}
    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
        return sha256_file(path)
    for name in ('primary', 'teacher'):
        study = tmp_path / 'judge_training' / name
        values = {'sources': dict(train=[record(name, name + '-answer', [name + '-context'])]),
                  'source_audit': dict(data_ref='original', training_information_end=100,
                      reference_spans=[dict(chat_id=name, information_end=100,
                          message_ids=['question', 'reply'], start=0, end=2)]),
                  'reference': dict(facts=[], examples=[dict(context=['question'], human_reply=['reply'])]),
                  'spec': dict(data_ref='original')}
        for basename, value in values.items():
            path = study / (basename + '.json')
            evidence[str(path)] = write(path, value)
            if name == 'primary':
                files[{'source_audit': 'audit'}.get(basename, basename)] = path
    spec = tmp_path / 'judge_training' / 'role' / 'spec.json'
    origin = directory / 'source_judge.json'
    origin_hash = write(origin, dict(origin='response_role_gbdt_v1', study='role'))
    evidence[str(spec)] = write(spec, dict(kind='response_role_gbdt_v1', data_ref='original',
        proposal=dict(kind='response_role_gbdt_v1', source_study='primary'),
        source_spec_sha256=evidence[str(files['spec'])]))
    files.update(origin=origin, spec=spec, parent=files['spec'])
    extra = directory / 'reference.json'
    evidence[str(extra)] = write(extra, dict(facts=['not the training reference']))
    marker = dict(verified=True, evidence_files=evidence, information_end=100,
                  asset_files={'source_judge.json': origin_hash})
    if damage in files:
        files[damage].write_text(files[damage].read_text() + ' ')
    elif damage == 'unbound':
        del evidence[str(files['sources'])]
    elif damage == 'missing_origin':
        marker['asset_files'] = {}
    elif damage == 'unsafe_study':
        marker['asset_files']['source_judge.json'] = write(origin,
            dict(origin='response_role_gbdt_v1', study='../role'))
    elif damage == 'parent_binding':
        value = json.loads(spec.read_text())
        value['source_spec_sha256'] = 'wrong'
        evidence[str(spec)] = write(spec, value)
    write(directory / 'learning.json', marker)
    class Message(SimpleNamespace):
        def _asdict(self):
            return vars(self)
    history = SimpleNamespace(files=[], validate=lambda row: None, chats={'primary': [
        Message(message_id='question', text='question', chat_type='group', sender='other', is_self=False),
        Message(message_id='reply', text='reply', chat_type='group', sender='self', is_self=True)]})
    monkeypatch.setattr(history_sources, 'load', lambda path: history)
    monkeypatch.setattr(versions, 'data_version_dir', lambda ref: tmp_path / ref)
    monkeypatch.setattr(training_evidence, 'source_text_matches', lambda text, source: text == source)
    bindings = {}
    if damage is not None:
        with pytest.raises(ConfigError, match='学习来源'):
            materials.judge_sources(directory, bindings, detailed=True)
    else:
        result, data_ref = materials.judge_sources(directory, bindings, detailed=True)
        assert data_ref == 'original'
        assert result['judge_training'] == rows(record('primary', 'primary-answer', ['primary-context']))
        assert result['judge_references'][0]['answer_ids'] == ['reply']
        assert str(origin) in bindings and str(spec) in bindings
        assert str(files['reference']) in bindings and str(extra) not in bindings


@pytest.mark.parametrize('damage', [None, 'detailed', 'unbound_part', 'changed_part',
                                   'part_hash', 'different_entry', 'different_data', 'missing_part'])
def test_composed_judge_sources_bind_both_parts_to_the_common_training_entry(tmp_path, monkeypatch, damage):
    from src.infrastructure.config import ConfigError, sha256_file
    from src.infrastructure.storage import write_json, read_json
    from src.iteration import versions
    from src.judge.features.ownership_parts_features import KIND, PARTS
    from src.judge.features.ownership_factor_features import KIND as FACTOR_KIND
    from src.data.history import sources as history_sources

    monkeypatch.setattr(versions, 'PRIVATE', tmp_path)
    monkeypatch.setattr(versions, 'data_version_dir', lambda ref: tmp_path / ref)
    monkeypatch.setattr(history_sources, 'load', lambda path:
        SimpleNamespace(files=[], validate=lambda value: None, chats={}))
    evidence = {}

    def bind(path, document):
        write_json(path, document)
        evidence[str(path)] = sha256_file(path)
        return evidence[str(path)]

    for name in ('primary', 'transitive'):
        study = tmp_path / 'judge_training' / name
        for filename, document in {
                'spec': dict(data_ref='data'), 'sources': dict(train=[record(name)]),
                'source_audit': dict(data_ref='data', training_information_end=100, reference_spans=[]),
                'reference': dict(facts=[], examples=[])}.items():
            bind(study / (filename + '.json'), document)
    shared = dict(data_ref='data', information_end=100, training_sha256='same-training',
                  source_spec_sha256=evidence[str(tmp_path / 'judge_training/primary/spec.json')])
    source_bindings = {}
    for part, name in zip(PARTS, ('luna', 'sol')):
        path = tmp_path / 'judge_training' / name / 'spec.json'
        document = dict(shared, kind=FACTOR_KIND, proposal=dict(kind=FACTOR_KIND,
            source_study='primary', source_arm='inherited'))
        if name == 'sol' and damage == 'different_entry':
            document['proposal']['source_study'] = 'transitive'
        if name == 'sol' and damage == 'different_data':
            document['data_ref'] = 'other-data'
        source_bindings[part] = dict(study=name, spec_sha256=bind(path, document))
    second = tmp_path / 'judge_training/sol/spec.json'
    if damage == 'unbound_part':
        del evidence[str(second)]
    elif damage == 'changed_part':
        second.write_text(second.read_text() + ' ')
    elif damage == 'part_hash':
        source_bindings[PARTS[1]]['spec_sha256'] = 'wrong'
    elif damage == 'missing_part':
        del source_bindings[PARTS[1]]
    bind(tmp_path / 'judge_training/mixed/spec.json', dict(shared, kind=KIND,
        proposal=dict(kind=KIND, base_study='luna', ownership_study='sol'), sources=source_bindings))
    candidate = tmp_path / 'judge'
    write_json(candidate / 'source_judge.json', dict(origin=KIND, study='mixed'))
    write_json(candidate / 'learning.json', dict(verified=True, evidence_files=evidence,
        information_end=100, asset_files={'source_judge.json': sha256_file(candidate / 'source_judge.json')}))
    bindings = {}
    if damage not in (None, 'detailed'):
        with pytest.raises(ConfigError, match='学习来源'):
            materials.judge_sources(candidate, bindings)
        return
    result, data_ref = materials.judge_sources(candidate, bindings, detailed=damage == 'detailed')
    assert data_ref == 'data'
    assert result['judge_training'] == [materials._row(record('primary'), damage == 'detailed')]
    assert all(str(tmp_path / 'judge_training' / name / 'spec.json') in bindings
               for name in ('mixed', 'luna', 'sol', 'primary'))
    assert not any('/transitive/' in path for path in bindings)
