"""Grounded material stays source-isolated, literal, resumable and unlabelled."""
from copy import deepcopy
from contextlib import nullcontext
import json
from types import SimpleNamespace

import pytest

from src.data import wiki_pairs as material
from src.data.history.sources import Message
from src.infrastructure.config import ConfigError
from src.infrastructure.storage import read_json, write_json
from src.iteration import wiki_pairs as runner
from tests.share.test_wiki_runtime_library import admit_fixture, library_case, open_library


def sample(key):
    return dict(case_id=key, human_reply=['当时你说你是一名工程师，我记得这件事。'],
        context=[dict(sender='peer', is_self=False, text=key)],
        source_span=dict(chat_id='group:self:room', end_timestamp=100),
        context_message_ids=[key + '-question'], reply_message_ids=[key + '-answer'])


@pytest.mark.parametrize('role', ['judge_training', 'judge_development', 'fixed_test', 'extra'])
@pytest.mark.parametrize('overlap', ['question', 'answer_in_context', 'context_in_answer'])
def test_material_selection_reuses_bidirectional_isolation(role, overlap):
    protected, bad, safe = sample('protected'), sample('bad'), sample('safe')
    if overlap == 'question':
        bad['context_message_ids'] = protected['context_message_ids']
    elif overlap == 'answer_in_context':
        bad['context_message_ids'] = protected['reply_message_ids']
    else:
        bad['reply_message_ids'] = protected['context_message_ids']
    roles = {key: [] for key in ('judge_training', 'judge_development', 'fixed_test')}
    if role != 'extra':
        roles[role] = [protected]
    roles['gen_learning'] = [bad, safe]
    history = SimpleNamespace(role=lambda name: roles[name], check=lambda: None, validate=lambda c: None)
    selected, report = material.select(history, 2, [protected] if role == 'extra' else [])
    assert selected == [safe]
    assert report['excluded']['source_overlap'] == 1
    assert report['certified_for_training'] is False


@pytest.fixture
def grounded(library_case):
    f = library_case
    f.case['human_reply'] = ['当时你说你是一名工程师，我记得这件事。']
    f.data['attributes'][0]['polarity'] = 'affirmed'
    rows = f.sources.chats[f.case['source_span']['chat_id']]
    rows[0] = rows[0]._replace(text='我当时是一名工程师。')
    library = open_library(f)
    context = material.evidence(library, f.case, material.source_index(library))
    proposal = dict(status='proposed', reason='同一人的同一时期职业自述冲突', reply_index=0,
        original_span='工程师', replacement='医生', fact_ref='job', fact_field='value',
        fact_span='工程师', subject_id='peer', time_scope='当时', source_id='past',
        source_span='我当时是一名工程师', normal_support='原文正确转述当时自述',
        conflict='同一时期自述职业从工程师改为医生')
    return f, library, context, proposal


def test_pair_preserves_real_reply_and_edits_only_one_span(grounded):
    f, _, context, proposal = grounded
    before = deepcopy(f.case)
    pair = material.pair(f.case, context, proposal)
    assert pair['normal'] == before['human_reply']
    assert pair['conflict'] == ['当时你说你是一名医生，我记得这件事。']
    assert f.case == before
    assert pair['conflict_origin'] == 'synthetic_single_span_edit'
    assert pair['reviewed'] is pair['certified_for_training'] is False


@pytest.mark.parametrize('key,value', [('fact_ref', 'unknown'), ('fact_span', '医生'),
    ('subject_id', 'other'), ('source_id', 'answer'), ('source_span', '不存在的原文'),
    ('original_span', '未提到'), ('replacement', '')])
def test_unverifiable_proposals_are_rejected(grounded, key, value):
    f, _, context, proposal = grounded
    proposal[key] = value
    with pytest.raises(ValueError):
        material.pair(f.case, context, proposal)


def test_identity_evidence_is_not_fact_evidence(library_case):
    f = library_case
    chat = f.case['source_span']['chat_id']
    f.sources.chats[chat][0] = f.sources.chats[chat][0]._replace(text='我不是工程师')
    f.sources.chats[chat].append(Message('小李', '我是小李', False, 60, 'identity',
        'group', 'room', 'room', {'sender_id': 'peer'}))
    f.data['evidence']['identity'] = dict(f.data['evidence']['e'], message_id='identity', timestamp=60)
    f.data['entities'][0]['evidence_refs'] = ['identity']
    f.case['human_reply'] = ['工程师']
    library = open_library(f)
    context = material.evidence(library, f.case, material.source_index(library))
    assert context['facts'][0]['source_ids'] == ['past']
    assert {s['message_id'] for s in context['sources']} == {'past'}


def test_material_filters_and_ranks_support_before_top_five(grounded):
    f, _, _, _ = grounded
    # Broad, secondhand records otherwise occupy every top-five slot.
    for i in range(6):
        fact = dict(f.data['attributes'][0], id=f'rumour-{i}', mode='reported',
                    value=f.case['human_reply'][0] + str(i))
        f.data['attributes'].append(fact)
    library = open_library(f)
    default = library.search(f.case, f.case['human_reply'][0], top_k=5)
    assert len(default['results']) == 5
    assert all(result['card']['facts'][0]['mode'] == 'reported' for result in default['results'])
    found = material.evidence(library, f.case, material.source_index(library))
    assert [item['fact']['ref'] for item in found['facts']] == ['job']


def test_name_only_match_does_not_displace_or_become_fact_support(grounded):
    f, _, _, _ = grounded
    f.data['entities'][0]['label'] = '工程师'
    f.data['attributes'][0]['value'] = '散步'
    library = open_library(f)
    assert library.search(f.case, '工程师')['results']
    assert not material.evidence(library, f.case, material.source_index(library))['facts']


@pytest.mark.parametrize('reason', ['future', 'answer', 'heldout'])
def test_material_evidence_keeps_wiki_temporal_and_answer_boundaries(grounded, reason):
    f, library, _, _ = grounded
    if reason == 'future':
        f.case['input_cutoff']['timestamp'] = 80
    elif reason == 'answer':
        f.case['reply_message_ids'].append('past')
    else:
        f.case['history_excluded_chat_ids'].append(f.case['source_span']['chat_id'])
    assert not material.evidence(library, f.case, material.source_index(library))['facts']


def test_rejection_does_not_create_training_pair(grounded):
    f, _, context, _ = grounded
    proposal = dict.fromkeys(material.FIELDS, '')
    proposal.update(status='rejected', reason='证据不足', reply_index=-1)
    assert material.pair(f.case, context, proposal) is None


def test_dialogue_queue_keeps_short_contextual_replies_and_has_a_fixed_budget():
    short, long, empty = sample('short'), sample('long'), sample('empty')
    short['human_reply'] = ['对，就是那儿。']
    long['human_reply'] = ['长' * 601]
    empty['human_reply'] = ['  ']
    roles = {key: [] for key in ('judge_training', 'judge_development', 'fixed_test')}
    roles['gen_learning'] = [long, empty, short, sample('another')]
    history = SimpleNamespace(role=lambda name: roles[name], check=lambda: None)
    selected, report = material.select(history, 2)
    assert short in selected and len(selected) == 2
    assert report['excluded'] == {'reply_length': 2}
    assert report['strategy'] == 'bounded_dialogue_queue'
    roles['gen_learning'].reverse()
    assert material.select(history, 1)[0] == selected[:1]


def claim_for(case):
    return dict(status='searchable', reason='回复中有可核对的断言', reply_index=0,
        assertion_span=case['human_reply'][0], subject='对方', attribute_or_event='职业自述',
        time_scope='原回复中的当时', query='工程师 职业 自述')


def test_reuse_preserves_order_and_rechecks_live_training_and_event_isolation():
    first, second = sample('first'), sample('second')
    roles = {key: [] for key in ('judge_training', 'judge_development', 'fixed_test')}
    roles['gen_learning'] = [first, second]
    history = SimpleNamespace(role=lambda name: roles[name], check=lambda: None)
    selected, report = material.select(history, 2, reuse=[second, first])
    assert selected == [second, first]
    assert report['reused_selection'] is True
    changed = deepcopy(first)
    changed['human_reply'] = ['伪造的训练内容不允许作为现有来源']
    with pytest.raises(ConfigError, match='当前隔离训练候选池'):
        material.select(history, 2, reuse=[changed])
    roles['fixed_test'] = [second]
    with pytest.raises(ConfigError, match='当前隔离训练候选池'):
        material.select(history, 2, reuse=[second, first])
    roles['fixed_test'] = []
    second['context_message_ids'] = first['reply_message_ids']
    with pytest.raises(ConfigError, match='题答事件重叠'):
        material.select(history, 2, reuse=[first, second])


def test_claim_uses_complete_context_and_content_query_for_events(grounded):
    f, library, _, _ = grounded
    f.case.setdefault('context', []).append(dict(text='大会在北馆举行，明年移到南馆。', is_self=False))
    f.case['human_reply'] = ['对，今年在北馆。']
    claim = dict(status='searchable', reason='回复断言当届地点', reply_index=0,
        assertion_span='今年在北馆', subject='大会', attribute_or_event='当届会场',
        time_scope='今年', query='大会 今年 北馆 会场')
    assert material.parse_claim(json.dumps(claim), f.case) == claim
    assert '明年移到南馆' in material.claim_prompt(f.case)
    calls = []
    fake = SimpleNamespace(pages=library.pages, search=lambda case, query, **kwargs:
        calls.append((query, kwargs)) or dict(results=[], matched_facts=0))
    material.evidence(fake, f.case, {}, query=claim['query'])
    assert calls[0][0] == claim['query']
    assert calls[0][1]['top_k'] == 5
    assert calls[0][1]['recover_prior_people'] is True
    assert callable(calls[0][1]['rank_result'])


def test_claim_is_extracted_before_any_evidence_query(tmp_path, monkeypatch, grounded):
    f, library, _, proposal = grounded
    spec = dict(feature_config={}, identity='fixture')
    index = material.source_index(library)
    monkeypatch.setattr(runner.versions, 'PRIVATE', tmp_path)
    monkeypatch.setattr(runner, 'prepare', lambda *a: (
        spec, [f.case], library, index, SimpleNamespace(check=lambda: None)))
    stages = []
    original_evidence = material.evidence
    claim = claim_for(f.case)
    def evidence(library, case, index, *, query=None, diagnostics=None):
        assert stages == ['claim']
        assert query == claim['query']
        stages.append('search')
        return original_evidence(library, case, index, query=query, diagnostics=diagnostics)
    monkeypatch.setattr(material, 'evidence', evidence)
    class Client:
        def __init__(self, config):
            pass
        def run(self, prompt, schema):
            if 'assertion_span' in schema['properties']:
                assert stages == []
                payload = json.loads(prompt.split('输入：', 1)[1])
                assert payload == dict(context=f.case.get('context', []), normal=f.case['human_reply'])
                stages.append('claim')
                return json.dumps(claim)
            stages.append('proposal')
            return json.dumps(proposal)
    monkeypatch.setattr(runner, 'CodexJudgeClient', Client)
    monkeypatch.setattr(runner.tracing, 'CaseTrace', lambda *a: SimpleNamespace(
        ref='trace', finish=lambda status: None, operation=lambda *a: nullcontext()))
    report = runner.run('claim-first', 'd-test', 's-test', 'j-test', limit=1)
    assert stages == ['claim', 'search', 'proposal']
    assert report['counts'] == {'proposed': 1}


@pytest.fixture
def prepared_material(tmp_path, monkeypatch, grounded):
    """Real prepare/select/seal path with fixture Data and admitted Wiki inputs."""
    f, _, _, _ = grounded
    f.case['source_span']['end_timestamp'] = 100
    f.case['context_message_ids'] = ['question']
    f.case.setdefault('context', [dict(sender='peer', is_self=False, text='你当时的职业是什么？')])
    roles = {key: [] for key in ('judge_training', 'judge_development', 'fixed_test')}
    roles['gen_learning'] = [f.case]
    f.sources.role = lambda name: roles[name]
    f.sources.validate = lambda case: None
    f.sources.files = [f.path]
    baseline = tmp_path / 'judge/j-test'
    config = dict(background=dict(self_account='self'), feature_llm=dict(model='fixture'))
    write_json(baseline / 'config.json', config)
    write_json(baseline / 'source_judge.json', dict(origin='citation_supplement_gbdt_v1', study='parent'))
    write_json(tmp_path / 'judge_training/parent/sources.json', dict(train=[]))
    write_json(tmp_path / 'share/s-test/content/library.json', f.payload)
    for role, rows in roles.items():
        write_json(tmp_path / ('data/' + role + '.json'), rows)
    monkeypatch.setattr(runner.versions, 'PRIVATE', tmp_path)
    monkeypatch.setattr(runner.versions, 'data_version_dir', lambda ref: tmp_path / 'data')
    monkeypatch.setattr(runner.versions, 'judge_dir', lambda ref: dict(dir=baseline, config=config))
    monkeypatch.setattr(runner.datasets, 'case_path', lambda directory, role: directory / (role + '.json'))
    monkeypatch.setattr(runner, 'load', lambda path: f.sources)
    monkeypatch.setattr(runner, 'require_library', admit_fixture)
    return f, config


def test_actual_prepare_keeps_anaphoric_reply_and_searches_only_extracted_claim(
        tmp_path, monkeypatch, prepared_material):
    f, _ = prepared_material
    f.case['human_reply'] = ['对，当时是。']
    f.case['context'] = [dict(sender='peer', is_self=False, text='你记得我当时是工程师吗？')]
    claim = dict(claim_for(f.case), subject='小李', assertion_span='当时是')
    proposal = dict.fromkeys(material.FIELDS, '')
    proposal.update(status='rejected', reason='测试只观察事实核对入口', reply_index=-1)
    calls = []
    original_search = runner.WikiLibrary.search
    def search(library, case, query, **kwargs):
        assert calls == ['claim']
        assert query == claim['query']
        calls.append('search')
        return original_search(library, case, query, **kwargs)
    monkeypatch.setattr(runner.WikiLibrary, 'search', search)
    class Client:
        def __init__(self, config):
            pass
        def run(self, prompt, schema):
            if 'assertion_span' in schema['properties']:
                assert calls == []
                assert '你记得我当时是工程师吗' in prompt
                calls.append('claim')
                return json.dumps(claim)
            calls.append('proposal')
            return json.dumps(proposal)
    monkeypatch.setattr(runner, 'CodexJudgeClient', Client)
    report = runner.run('real-path', 'd-test', 's-test', 'j-test', limit=1)
    assert report['total'] == 1
    assert calls == ['claim', 'search', 'proposal']
    saved = read_json(tmp_path / 'judge_materials/real-path/proposals.json')['entries']['c']
    assert saved['evidence']['facts'][0]['source_ids'] == ['past']
    assert saved['claim'] == claim


def test_claim_sources_do_not_choose_the_queue_and_use_first_exact_match(
        tmp_path, prepared_material):
    f, config = prepared_material
    first_claim = claim_for(f.case)
    for name in ['first', 'second']:
        previous = tmp_path / 'judge_materials' / name
        # Previous batch order/population is independent of today's queue.
        old_cases = [sample('old'), f.case]
        spec = dict(data_ref='d-test', share_ref='s-test', baseline_ref='j-test',
                    cases_sha256=runner.cache.digest(old_cases))
        claim = first_claim if name == 'first' else dict(first_claim, reason='另一抽取')
        request = dict(prompt=material.claim_prompt(f.case), schema=material.claim_schema(),
                       config=config['feature_llm'])
        write_json(previous / 'spec.json', spec)
        write_json(previous / 'sources.json', dict(cases=old_cases))
        write_json(previous / 'proposals.json', dict(identity=runner.cache.digest(spec), entries={
            'c': dict(input_sha256=runner.cache.digest(f.case), claim=claim, trace_ref='trace')}))
        write_json(previous / 'traces/trace.json', dict(case_id='c', operations=[dict(
            kind='wiki_claim', status='ok', events=[dict(kind='codex', status='ok',
                request=request, response=dict(text=json.dumps(claim)))])]))
    spec, cases, _, _, _ = runner.prepare(tmp_path / 'judge_materials/new',
        'd-test', 's-test', 'j-test', 1, claims_from=['first', 'second'])
    assert cases == [f.case]
    assert spec['reused_claims'] == {'c': first_claim}
    assert spec['claim_origins'] == {'c': 'first'}
    assert spec['selection_from'] is None


@pytest.mark.parametrize('field,value', [('assertion_span', '编造的断言'),
    ('reply_index', True), ('query', 'x' * 121), ('query', ''), ('status', 'true')])
def test_claim_rejects_unlocatable_spans_and_invalid_queries(grounded, field, value):
    f, _, _, _ = grounded
    claim = claim_for(f.case)
    claim[field] = value
    with pytest.raises(ValueError):
        material.parse_claim(json.dumps(claim), f.case)


def test_edit_cannot_switch_to_a_different_assertion(grounded):
    f, _, context, proposal = grounded
    claim = claim_for(f.case)
    claim['assertion_span'] = '我记得这件事'
    with pytest.raises(ValueError, match='同一断言'):
        material.pair(f.case, context, proposal, claim)


@pytest.mark.parametrize('stage', ['claim', 'proposal'])
@pytest.mark.parametrize('rejected', [True, False])
@pytest.mark.parametrize('reason', ['', ' \n '])
def test_missing_explanation_cannot_be_saved_as_a_success_or_rejection(
        grounded, stage, rejected, reason):
    f, _, context, proposal = grounded
    value = claim_for(f.case) if stage == 'claim' else dict(proposal)
    if rejected:
        value = dict.fromkeys(value, '')
        value.update(status='rejected', reply_index=-1)
    value['reason'] = reason
    parser = (lambda raw: material.parse_claim(raw, f.case)) if stage == 'claim' else (
        lambda raw: material.parse(raw, f.case, context))
    with pytest.raises(ValueError):
        parser(json.dumps(value))


def test_resume_reuses_proposals_and_detects_modified_evidence_or_reply(tmp_path, monkeypatch, grounded):
    f, library, _, proposal = grounded
    spec = dict(feature_config={}, identity='fixture')
    seal = SimpleNamespace(check=lambda: None)
    index = material.source_index(library)
    monkeypatch.setattr(runner.versions, 'PRIVATE', tmp_path)
    monkeypatch.setattr(runner, 'prepare', lambda *a: (spec, [f.case], library, index, seal))
    monkeypatch.setattr(material, 'source_index', lambda *a: pytest.fail('入口索引不得重复构建'))
    calls = []
    class Client:
        def __init__(self, config):
            pass
        def run(self, prompt, schema):
            calls.append(prompt)
            return json.dumps(claim_for(f.case) if 'assertion_span' in schema['properties'] else proposal)
    monkeypatch.setattr(runner, 'CodexJudgeClient', Client)
    monkeypatch.setattr(runner.tracing, 'CaseTrace', lambda *a: SimpleNamespace(
        ref='trace', finish=lambda status: None, operation=lambda *a: nullcontext()))
    args = ('test', 'd-test', 's-test', 'j-test')
    assert runner.run(*args, limit=1)['counts'] == {'proposed': 1}
    runner.run(*args, limit=1)
    assert len(calls) == 2
    path = tmp_path / 'judge_materials/test/proposals.json'
    original = read_json(path)
    for field in ('evidence', 'pair'):
        changed = deepcopy(original)
        changed['entries']['c'][field] = {}
        write_json(path, changed)
        with pytest.raises(ConfigError, match='事实或配对变化'):
            runner.run(*args, limit=1)
    assert len(calls) == 2


@pytest.mark.parametrize('reject_claim', [True, False])
def test_claim_rejection_skips_generation_and_failed_generation_reuses_claim(
        tmp_path, monkeypatch, grounded, reject_claim):
    f, library, _, proposal = grounded
    spec = dict(feature_config={}, identity='fixture')
    monkeypatch.setattr(runner.versions, 'PRIVATE', tmp_path)
    monkeypatch.setattr(runner, 'prepare', lambda *a: (
        spec, [f.case], library, material.source_index(library), SimpleNamespace(check=lambda: None)))
    claim = claim_for(f.case)
    if reject_claim:
        claim = dict.fromkeys(material.CLAIM_FIELDS, '')
        claim.update(status='rejected', reason='只是提问，没有事实断言', reply_index=-1)
    calls = []
    class Client:
        def __init__(self, config):
            pass
        def run(self, prompt, schema):
            stage = 'claim' if 'assertion_span' in schema['properties'] else 'proposal'
            calls.append(stage)
            if stage == 'claim':
                return json.dumps(claim)
            if calls.count('proposal') == 1:
                raise RuntimeError('请求中断')
            return json.dumps(proposal)
    monkeypatch.setattr(runner, 'CodexJudgeClient', Client)
    monkeypatch.setattr(runner.tracing, 'CaseTrace', lambda *a: SimpleNamespace(
        ref='trace', finish=lambda status: None, operation=lambda *a: nullcontext()))
    args = ('stages', 'd-test', 's-test', 'j-test')
    first = runner.run(*args, limit=1)
    if reject_claim:
        assert first['counts'] == {'rejected': 1}
        assert first['rejected'][0]['category'] == 'no_assertion'
        assert calls == ['claim']
        runner.run(*args, limit=1)
        assert calls == ['claim']
    else:
        assert first['counts'] == {'failed': 1}
        assert runner.run(*args, limit=1)['counts'] == {'proposed': 1}
        assert calls == ['claim', 'proposal', 'proposal']


def test_material_budgets_fact_sources_after_removing_identity_only_evidence(grounded):
    f, _, _, _ = grounded
    chat = f.case['source_span']['chat_id']
    for i in range(120):
        key = f'identity-{i}'
        f.sources.chats[chat].append(Message('小李', '我是小李', False, 70, key,
            'group', 'room', 'room', {'sender_id': 'peer'}))
        f.data['evidence'][key] = dict(f.data['evidence']['e'], message_id=key, timestamp=70)
        f.data['entities'][0]['evidence_refs'].append(key)
    library = open_library(f)
    default_diagnostics, diagnostics = {}, {}
    default = library.search(f.case, '工程师', diagnostics=default_diagnostics)
    assert default['matched_facts'] == 1 and default['results'] == []
    assert default_diagnostics['omitted_for_budget'] == 1
    found = material.evidence(library, f.case, material.source_index(library),
                              query='工程师', diagnostics=diagnostics)
    assert [item['fact']['ref'] for item in found['facts']] == ['job']
    assert {s['message_id'] for s in found['sources']} == {'past'}
    assert diagnostics['returned_facts'] == 1
    assert diagnostics['examined_sizes'][0]['original_characters'] > 16000
    assert diagnostics['selected_characters'] < 16000
    assert diagnostics['omitted_for_budget'] == 0


def test_material_raw_source_text_counts_towards_budget(grounded):
    f, _, _, _ = grounded
    rows = f.sources.chats[f.case['source_span']['chat_id']]
    rows[0] = rows[0]._replace(text=rows[0].text + '长原文' * 6000)
    library = open_library(f)
    assert library.search(f.case, '工程师')['results']
    diagnostics = {}
    found = material.evidence(library, f.case, material.source_index(library),
                              query='工程师', diagnostics=diagnostics)
    assert found['matched_facts'] == 1 and found['facts'] == []
    assert diagnostics['omitted_for_budget'] == 1
    assert diagnostics['omitted_for_top_k'] == 0
    assert diagnostics['examined_sizes'][0]['characters'] > 16000


def test_retrieval_diagnostics_distinguish_top_k_from_budget(grounded):
    f, _, _, _ = grounded
    for i in range(6):
        f.data['attributes'].append(dict(f.data['attributes'][0], id=f'job-{i}'))
    library = open_library(f)
    diagnostics = {}
    result = library.search(f.case, '工程师', top_k=2, diagnostics=diagnostics)
    assert len(result['results']) == 2
    assert diagnostics['omitted_for_top_k'] == 5
    assert diagnostics['omitted_for_budget'] == 0


@pytest.mark.parametrize('change', [None, 'prompt', 'schema', 'config', 'input', 'response'])
def test_saved_claim_reuse_requires_exact_request_input_and_response(tmp_path, grounded, change):
    f, _, context, _ = grounded
    claim = claim_for(f.case)
    config, spec = dict(model='fixture'), dict(kind='previous-material')
    request = dict(prompt=material.claim_prompt(f.case), schema=material.claim_schema(), config=config)
    entry = dict(input_sha256=runner.cache.digest(f.case), claim=claim, trace_ref='trace', evidence=context)
    if change in {'prompt', 'schema', 'config'}:
        request[change] = 'different'
    elif change == 'input':
        entry['input_sha256'] = 'different'
    response = dict(claim, reason='不同响应') if change == 'response' else claim
    trace = dict(case_id=f.case['case_id'], operations=[dict(kind='wiki_claim', status='ok',
        events=[dict(kind='codex', status='ok', request=request,
                     response=dict(text=json.dumps(response)))])])
    write_json(tmp_path / 'proposals.json', dict(identity=runner.cache.digest(spec), entries={'c': entry}))
    write_json(tmp_path / 'traces/trace.json', trace)
    if change == 'response':
        with pytest.raises(ConfigError, match='原始模型响应不符'):
            runner.reusable_claims(tmp_path, spec, [f.case], config)
    else:
        claims, previous, _ = runner.reusable_claims(tmp_path, spec, [f.case], config)
        assert claims == ({'c': claim} if change is None else {})
        assert previous == ({'c': dict(matched_facts=1, returned_facts=1)} if change is None else {})


@pytest.mark.parametrize('reason', ['no_assertion', 'no_admitted_fact', 'retrieval_budget'])
def test_reused_claim_skips_requests_and_reports_retrieval_failure(
        tmp_path, monkeypatch, grounded, reason):
    f, _, _, _ = grounded
    claim = claim_for(f.case)
    if reason == 'no_assertion':
        claim = dict.fromkeys(material.CLAIM_FIELDS, '')
        claim.update(status='rejected', reason='只有提问', reply_index=-1)
    elif reason == 'no_admitted_fact':
        f.case['input_cutoff']['timestamp'] = 80
    else:
        rows = f.sources.chats[f.case['source_span']['chat_id']]
        rows[0] = rows[0]._replace(text=rows[0].text + '长原文' * 6000)
    library = open_library(f)
    spec = dict(feature_config={}, reused_claims={'c': claim})
    monkeypatch.setattr(runner.versions, 'PRIVATE', tmp_path)
    monkeypatch.setattr(runner, 'prepare', lambda *a: (
        spec, [f.case], library, material.source_index(library), SimpleNamespace(check=lambda: None)))
    monkeypatch.setattr(runner, 'CodexJudgeClient', lambda *a: pytest.fail('不应请求模型'))
    monkeypatch.setattr(runner.tracing, 'CaseTrace', lambda *a: SimpleNamespace(
        ref='trace', finish=lambda status: None, operation=lambda *a: nullcontext()))
    report = runner.run('reused', 'd-test', 's-test', 'j-test', limit=1)
    assert report['counts'] == {'rejected': 1}
    assert report['claims_reused'] == 1
    assert report['rejected'][0]['category'] == reason


@pytest.mark.parametrize('stage', ['admission', 'query', 'material', 'returned'])
def test_retrieval_stage_counts_do_not_change_evidence(grounded, stage):
    f, _, _, _ = grounded
    query = '工程师'
    if stage == 'admission':
        f.case['input_cutoff']['timestamp'] = 80
    elif stage == 'query':
        query = '完全无关'
    elif stage == 'material':
        f.data['entities'][0]['label'] = '工程师'
        f.data['attributes'][0]['value'] = '散步'
    library = open_library(f)
    index = material.source_index(library)
    diagnostics = {}
    context = material.evidence(library, f.case, index, query=query, diagnostics=diagnostics)
    assert context == material.evidence(library, f.case, index, query=query)
    assert bool(diagnostics['admitted_records']) == (stage != 'admission')
    assert bool(diagnostics['query_matched_records']) == (stage not in {'admission', 'query'})
    assert bool(diagnostics['rank_filtered_records']) == (stage == 'material')
    assert bool(context['facts']) == (stage == 'returned')


@pytest.mark.parametrize('preflight', [0, 1])
def test_offline_diagnosis_reuses_exact_claims_and_leaves_missing_work_untouched(
        tmp_path, monkeypatch, prepared_material, preflight):
    f, config = prepared_material
    rejected, missing = deepcopy(f.case), deepcopy(f.case)
    rejected['case_id'], missing['case_id'] = 'rejected', 'missing'
    for case in (rejected, missing):
        case['context_message_ids'] = [case['case_id'] + '-question']
        case['reply_message_ids'] = [case['case_id'] + '-answer']
    cases = [f.case, rejected, missing]
    f.sources.role('gen_learning').extend([rejected, missing])
    previous = tmp_path / 'judge_materials/previous'
    spec = dict(data_ref='d-test', share_ref='s-test', baseline_ref='j-test',
                cases_sha256=runner.cache.digest(cases))
    claims = {'c': claim_for(f.case), 'rejected': dict.fromkeys(material.CLAIM_FIELDS, '')}
    claims['rejected'].update(status='rejected', reason='只有提问', reply_index=-1)
    entries = {}
    for case in cases[:2]:
        key = case['case_id']
        request = dict(prompt=material.claim_prompt(case), schema=material.claim_schema(),
                       config=config['feature_llm'])
        entries[key] = dict(input_sha256=runner.cache.digest(case), claim=claims[key], trace_ref=key)
        write_json(previous / f'traces/{key}.json', dict(case_id=key, operations=[dict(
            kind='wiki_claim', status='ok', events=[dict(kind='codex', status='ok',
                request=request, response=dict(text=json.dumps(claims[key])))])]))
    write_json(previous / 'spec.json', spec)
    write_json(previous / 'sources.json', dict(cases=cases))
    saved = dict(identity=runner.cache.digest(spec), entries=entries)
    write_json(previous / 'proposals.json', saved)
    monkeypatch.setattr(runner, 'CodexJudgeClient', lambda *a: pytest.fail('离线模式不得创建模型客户端'))
    report = runner.run('diagnose', 'd-test', 's-test', 'j-test', limit=3,
                        selection_from='previous', diagnose_only=True, preflight=preflight)
    assert report['total'] == (preflight or 3)
    assert sum(report['counts'].values()) == report['total']
    assert report['counts'] == ({'facts_returned_unreviewed': 1} if preflight else
        {'facts_returned_unreviewed': 1, 'no_assertion': 1, 'missing_claim': 1})
    assert report['model_requests'] == 0
    assert report['certified_for_training'] is False
    assert report == read_json(tmp_path / 'judge_materials/diagnose/diagnostics.json')
    assert not (tmp_path / 'judge_materials/diagnose/proposals.json').exists()
    assert saved == read_json(previous / 'proposals.json')
