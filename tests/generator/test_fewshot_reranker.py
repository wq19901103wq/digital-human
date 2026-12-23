"""Reranking uses eligible history, request caching and source guards end to end."""
import io
import json

import pytest

from src.infrastructure import cache
from src import llm
from src.infrastructure import tracing
from src.infrastructure.config import ConfigError
from src.infrastructure.config import load_settings
from src.generator.generator import ReplyGenerator
from src.generator.fewshot.reranker import FewShotReranker
from src.generator.context.timeline import prefix
from test_leakage_guards import env as env

@pytest.mark.parametrize('overrides', [
    {'reranker_scope': 'unknown'}, {'learned': None}, {'reranker': None},
    {'reranker_selection': 'context_fit_v6'}, {'reranker_recall': 'latest3_latest1_v1'},
    {'enabled': False},
])
def test_group_selected_scope_rejects_incompatible_configuration(env, overrides):
    switches = {'enabled': True, 'learned': 'pairwise_xgb_v1',
        'reranker_scope': 'group_selected_v1', 'reranker_selection': 'context_fit_v7',
        'reranker': {'model': 'synthetic'}, **overrides}
    with pytest.raises(ConfigError, match='reranker_scope'):
        ReplyGenerator(load_settings(), {**env.cfg, 'retriever': switches}, env.client,
            prompt_root=env.gdir, pool_path=env.source.directory / 'fewshot_pool.jsonl')


@pytest.mark.parametrize('chat_type', ['private', 'group'])
@pytest.mark.parametrize('indices', [[], [1]])
def test_group_selected_scope_keeps_original_top_three_and_private_prompt(env, monkeypatch,
                                                                         chat_type, indices):
    from copy import deepcopy
    from src.generator.fewshot import learned_selection
    rows = env.source.examples[:6]
    original = deepcopy(rows)
    learned_calls, rerank_calls = [], []

    class Selector:
        def select(self, case, recalled, *, count, budget, **options):
            assert recalled is rows
            learned_calls.append((count, budget, options.get('same_sender_selection')))
            return recalled[:count]

    def rerank(self, case, selected, *, count, budget, **options):
        rerank_calls.append(([row['id'] for row in selected], count, budget))
        return [selected[i] for i in indices]

    monkeypatch.setattr(learned_selection, 'LearnedSelector', lambda *args: Selector())
    monkeypatch.setattr(learned_selection, 'recall', lambda *args, **kwargs: rows)
    monkeypatch.setattr(FewShotReranker, 'select', rerank)
    switches = {'enabled': True, 'learned': 'pairwise_xgb_v1',
        'same_sender_recall': 'same_chat_latest_sender_v1',
        'same_sender_selection': 'one_same_chat_latest_sender_v1'}

    def model(scoped):
        policy = {**switches}
        if scoped:
            policy.update(reranker_scope='group_selected_v1', reranker_selection='context_fit_v7',
                reranker={'model': 'synthetic'})
        return ReplyGenerator(load_settings(), {**env.cfg, 'max_shots_per_case': 3,
            'shots_char_budget': 5000, 'retriever': policy}, env.client,
            prompt_root=env.gdir, pool_path=env.source.directory / 'fewshot_pool.jsonl')

    baseline, candidate = model(False), model(True)
    case = env.source.roles['fixed_test'][-1]
    assert case['chat_type'] == 'private'
    if chat_type == 'private':
        assert candidate.build_prompt(case) == baseline.build_prompt(case)
        assert not rerank_calls
    else:
        target = {**case, 'chat_type': 'group'}
        baseline._style_block(target)
        rendered = candidate._style_block(target)
        expected, _ = candidate._retriever.render_selected([rows[i] for i in indices], max_chars=5000)
        assert rendered == expected
        assert rerank_calls == [([row['id'] for row in rows[:3]], 3, 5000)]
    assert learned_calls == [(3, 5000, switches['same_sender_selection'])] * 2
    assert rows == original

    # Existing learned reranking still widens the shortlist and runs for private chats.
    legacy = {**switches, 'same_sender_selection': None, 'reranker_selection': 'context_fit_v7',
              'reranker': {'model': 'synthetic'}}
    generator = ReplyGenerator(load_settings(), {**env.cfg, 'max_shots_per_case': 3,
        'shots_char_budget': 5000, 'retriever': legacy}, env.client,
        prompt_root=env.gdir, pool_path=env.source.directory / 'fewshot_pool.jsonl')
    generator.build_prompt(case)
    assert learned_calls[-1] == (6, 10000, None)
    assert rerank_calls[-1] == ([row['id'] for row in rows], 3, 5000)


@pytest.fixture(autouse=True)
def offline_client(monkeypatch):
    monkeypatch.setenv('DH_LLM_BASE_URL', 'https://example.invalid/api/coding')
    monkeypatch.setenv('DH_LLM_API_KEY', 'synthetic')
    monkeypatch.setattr(llm.urllib.request, 'urlopen', lambda *a, **kw: pytest.fail('unexpected request'))


@pytest.fixture(params=[(None, None), ('latest3_latest1_v1', None),
                        ('latest3_latest1_v1', 'response_need_v1'),
                        ('latest3_latest1_v1', 'response_scale_v1')])
def reranked(env, monkeypatch, request):
    monkeypatch.setenv('RERANK_URL', 'https://example.invalid/api/coding')
    monkeypatch.setenv('RERANK_KEY', 'synthetic')
    calls, answers, hooks = [], [], []
    def send(request, **kwargs):
        body = json.loads(request.data)
        calls.append(body)
        if hooks:
            hooks.pop(0)()
        payload = json.loads(body['messages'][0]['content'])
        raw = answers.pop(0) if answers else json.dumps({'indices': list(reversed(range(payload['select_count'])))})
        return io.BytesIO(json.dumps({'content': [{'type': 'text', 'text': raw}],
            'stop_reason': 'end_turn'}).encode())
    monkeypatch.setattr(llm.urllib.request, 'urlopen', send)
    cfg = {**env.cfg, 'max_shots_per_case': 2, 'retriever': {'enabled': True,
        'reranker_recall': request.param[0], 'reranker_selection': request.param[1], 'reranker': {
        'model': 'synthetic-reranker', 'base_url_env': 'RERANK_URL', 'api_key_env': 'RERANK_KEY'}}}
    if len(request.param) > 2:
        cfg['retriever']['reranker_review'] = request.param[2]
    generator = ReplyGenerator(load_settings(), cfg, env.client, prompt_root=env.gdir,
                                pool_path=env.source.directory / 'fewshot_pool.jsonl')
    return generator, calls, answers, hooks


def build_cached(env, generator, case):
    trace = tracing.CaseTrace(env.root / 'experiments/reranking', case, {'dataset': 'development'})
    with trace.operation('generation', 'candidate', 0, {}):
        result = generator.build_prompt(case)
    trace.finish('ok')
    return result


@pytest.mark.parametrize('selection,reranker', [('unknown', {'model': 'synthetic'}),
                                             ('response_need_v1', None)])
def test_reranker_selection_requires_supported_policy_and_model(env, selection, reranker):
    cfg = {**env.cfg, 'retriever': {'enabled': True,
        'reranker_selection': selection, 'reranker': reranker}}
    with pytest.raises(ConfigError, match='reranker_selection'):
        ReplyGenerator(load_settings(), cfg, env.client, prompt_root=env.gdir,
                       pool_path=env.source.directory / 'fewshot_pool.jsonl')


def test_real_history_filtered_answers_hidden_and_cache_reused(env, reranked):
    generator, calls, _, _ = reranked
    case = env.source.roles['development'][0]
    first = build_cached(env, generator, case)
    assert build_cached(env, generator, case) == first
    assert len(calls) == 1
    wire = json.dumps(calls, ensure_ascii=False)
    for future in env.source.cases[3:]:
        assert all(answer not in wire for answer in future['human_reply'])
    payload = json.loads(calls[0]['messages'][0]['content'])
    assert payload['select_count'] == 2
    assert payload['candidates']
    expected_keys = {'sender', 'text'}
    if generator._reranker.selection in ('response_need_v1', 'response_scale_v1'):
        expected_keys.add('is_self')
        assert [m['is_self'] for m in payload['current']['context']] == [
            bool(m.get('is_self', False)) for m in case['context']]
    assert all(set(m) == expected_keys for m in payload['current']['context'])
    assert 'human_reply' not in wire and 'reply_message_ids' not in wire
    # A changed current input must not use the previous selection request.
    build_cached(env, generator, env.source.roles['development'][1])
    assert len(calls) == 2


@pytest.mark.parametrize('reranked', [('latest3_latest1_v1', None),
                                     ('latest3_latest1_v1', 'response_need_v1'),
                                     ('latest3_latest1_v1', 'response_scale_v1')], indirect=True)
def test_latest_route_adds_candidates_before_reranking(env, reranked, monkeypatch):
    generator, calls, _, _ = reranked
    case = env.source.roles['development'][0]
    retriever = generator._retriever
    original = retriever.retrieve
    queries, contributed = [], []

    def split_routes(**kwargs):
        rows = original(**kwargs)
        queries.append(kwargs['query'])
        selected = rows[:1] if len(queries) == 1 else rows[1:2]
        contributed.extend(selected)
        return selected

    monkeypatch.setattr(retriever, 'retrieve', split_routes)
    build_cached(env, generator, case)
    assert queries == ['\n'.join(m['text'] for m in case['context'][-3:]),
                       case['context'][-1]['text']]
    assert len({row['id'] for row in contributed}) == 2
    payload = json.loads(calls[0]['messages'][0]['content'])
    assert len(payload['candidates']) == 2
    assert all(row['id'] in json.dumps(payload['candidates']) for row in contributed)


@pytest.mark.parametrize('raw', ['{}', '{"indices":[0,0]}', '{"indices":[-1,0]}',
    '{"indices":[0,999]}', '{"indices":[true,0]}', '{"indices":[0]}', 'not json'])
def test_invalid_selections_never_cached_or_silently_fallback(env, reranked, raw):
    generator, calls, answers, _ = reranked
    answers.extend([raw, raw])
    case = env.source.roles['development'][0]
    with pytest.raises(RuntimeError, match='两次'):
        build_cached(env, generator, case)
    assert len(calls) == 2
    build_cached(env, generator, case)
    assert len(calls) == 3
    build_cached(env, generator, case)
    assert len(calls) == 3


@pytest.mark.parametrize('timing', ['before', 'during', 'after_cached'])
def test_changed_sources_rejected_including_cache_hits(env, reranked, timing):
    generator, calls, _, hooks = reranked
    case = env.source.roles['development'][0]
    source = env.source.directory / 'messages.jsonl'
    def mutate():
        source.write_text(source.read_text() + '\n')
    if timing == 'after_cached':
        build_cached(env, generator, case)
    if timing == 'during':
        hooks.append(mutate)
    else:
        mutate()
    with pytest.raises(ConfigError):
        build_cached(env, generator, case)
    assert len(calls) == (0 if timing == 'before' else 1)


@pytest.mark.parametrize('raw,expected', [('{"indices":[]}', []), ('{"indices":[0]}', [0]),
    ('{"indices":[0,0]}', None), ('{"indices":[true]}', None), ('{"indices":[9]}', None),
    ('{"indices":[0,1,2]}', None)])
def test_context_fit_allows_fewer_but_keeps_index_contract(raw, expected):
    assert FewShotReranker.parse(raw, 2, 3, allow_fewer=True) == expected


@pytest.mark.parametrize('changes', [dict(indices=[0]), dict(indices=[1, 1]),
    dict(indices=[True]), dict(verdicts=[]), dict(verdicts=[dict(index=0, basis='依据', issues=[])]),
    dict(verdicts=[dict(index=0, basis='', issues=[]), dict(index=1, basis='依据', issues=[])]),
    dict(verdicts=[dict(index=0, basis='依据', issues=['unknown']), dict(index=1, basis='依据', issues=[])])])
def test_evidence_selection_rejects_missing_reviews_and_conflicting_indices(changes):
    payload = dict(indices=[1], verdicts=[dict(index=0, basis='方向不同', issues=['intent']),
                                        dict(index=1, basis='普通询问相容', issues=[])])
    assert FewShotReranker.parse_evidence_selection(json.dumps({**payload, **changes}), 2, 2) is None


@pytest.mark.parametrize('reranked', [('latest3_latest1_v1', 'context_fit_v3'),
                                    ('latest3_latest1_v1', 'context_fit_v4'),
                                    ('latest3_latest1_v1', 'context_fit_v6')], indirect=True)
def test_evidence_selection_considers_all_rows_once_and_preserves_source_guard(env, reranked):
    generator, calls, answers, hooks = reranked
    answers.append(json.dumps(dict(indices=[1], verdicts=[
        dict(index=0, basis='整例无关隐私', issues=['privacy']),
        dict(index=1, basis='完整前文和普通询问相容', issues=[]),
        dict(index=2, basis='回应方向不同', issues=['intent'])])))
    case = env.source.roles['development'][0]
    prompt = build_cached(env, generator, case)
    assert build_cached(env, generator, case) == prompt
    assert len(calls) == 1
    payload = json.loads(calls[0]['messages'][0]['content'])
    assert len(payload['candidates']) == 3
    explicit = generator._reranker.selection in ('context_fit_v4', 'context_fit_v6')
    if explicit:
        assert [m['speaker'] for m in payload['current']['context']] == [
            FewShotReranker.speaker(m) for m in case['context']]
        assert all('is_self' not in m for m in payload['current']['context'])
    else:
        assert [m['is_self'] for m in payload['current']['context']] == [
            bool(m.get('is_self', False)) for m in case['context']]
    wire = json.dumps(payload)
    assert 'human_reply' not in wire and 'reply_message_ids' not in wire and 'verified_human' not in wire
    content = '\n'.join(m['content'] for m in prompt)
    for i, candidate in enumerate(payload['candidates']):
        assert candidate['context'] and candidate['reply']
        if explicit:
            assert all(m['speaker'] in ('SELF', 'OTHER', 'UNKNOWN') and 'is_self' not in m
                       for m in candidate['context'])
            assert all(m['speaker'] == 'SELF' for m in candidate['reply'])
        texts = [m['text'] for m in candidate['reply']] if explicit else candidate['reply']
        assert all((text in content) == (i == 1) for text in texts)
    hooks.append(lambda: (env.source.directory / 'messages.jsonl').write_text('changed'))
    answers.append('{"indices":[],"verdicts":[]}')
    with pytest.raises(ConfigError):
        build_cached(env, generator, env.source.roles['development'][1])


@pytest.mark.parametrize('reranked', [('latest3_latest1_v1', 'context_fit_v3'),
                                    ('latest3_latest1_v1', 'context_fit_v4'),
                                    ('latest3_latest1_v1', 'context_fit_v5'),
                                    ('latest3_latest1_v1', 'context_fit_v6'),
                                    ('latest3_latest1_v1', 'context_fit_v7')], indirect=True)
@pytest.mark.parametrize('answer', ['{"indices":[0]}', 'not json', llm.LLMError('timeout')])
def test_evidence_selection_failure_is_bounded(env, reranked, answer):
    generator, _, _, _ = reranked
    calls = []
    def chat(*args, **kwargs):
        calls.append(1)
        if isinstance(answer, Exception):
            raise answer
        return answer
    generator._reranker.client.chat = chat
    prompt = build_cached(env, generator, env.source.roles['development'][0])
    assert '<example id=' not in json.dumps(prompt)
    assert calls == [1]


def test_explicit_speakers_preserve_unknown_roles_and_complete_messages():
    context = [{'sender': 'account', 'text': 'self', 'is_self': True, 'timestamp': 1},
               {'sender': 'contact', 'text': 'other', 'is_self': False},
               {'sender': 'unknown', 'text': 'missing role'},
               {'sender': 'invalid', 'text': 'not a boolean', 'is_self': 'false'}]
    row = dict(chat_name='synthetic', context_messages=context, reply=['first', 'second'])
    result = FewShotReranker.source_example(row, 0, explicit_speakers=True)
    assert result['context'] == [
        {**{k: v for k, v in m.items() if k != 'is_self'}, 'speaker': speaker}
        for m, speaker in zip(context, ('SELF', 'OTHER', 'UNKNOWN', 'UNKNOWN'))]
    assert result['reply'] == [{'speaker': 'SELF', 'text': text} for text in row['reply']]
    current = FewShotReranker(None, 'context_fit_v4')._current({'context': context})
    assert [m['speaker'] for m in current['context']] == ['SELF', 'OTHER', 'UNKNOWN', 'UNKNOWN']
    assert row['context_messages'] == context and row['reply'] == ['first', 'second']


@pytest.mark.parametrize('answer', ['{"indices":[]}', 'not json', llm.LLMError('timeout')])
def test_context_fit_failure_is_bounded_and_does_not_hide_source_errors(env, reranked, monkeypatch, answer):
    generator, _, _, _ = reranked
    selector = generator._reranker
    selector.selection = 'context_fit_v1'
    calls = []
    def chat(*args, **kwargs):
        calls.append(1)
        if isinstance(answer, Exception):
            raise answer
        return answer
    monkeypatch.setattr(selector.client, 'chat', chat)
    case = env.source.roles['development'][0]
    prompt = build_cached(env, generator, case)
    assert '<example id=' not in json.dumps(prompt)
    assert calls == [1]
    source = env.source.directory / 'messages.jsonl'
    source.write_text(source.read_text() + '\n')
    with pytest.raises(ConfigError):
        build_cached(env, generator, case)
    assert calls == [1]


@pytest.mark.parametrize('reranked', [('latest3_latest1_v1', 'context_fit_v1')], indirect=True)
def test_learned_prefilter_uses_same_complete_examples_before_context_fit(env, reranked, monkeypatch):
    generator, calls, answers, _ = reranked
    captured = []
    class Prefilter:
        def select(self, case, rows, **kwargs):
            captured.append(kwargs)
            return rows
    generator._learned = Prefilter()
    answers.append('{"indices":[0]}')
    case = env.source.roles['development'][0]
    build_cached(env, generator, case)
    assert captured[0]['count'] == 2 * generator._max_shots
    assert captured[0]['budget'] == 2 * generator._budget
    payload = json.loads(calls[0]['messages'][0]['content'])
    assert payload['current']['context'] == [
        {**{k: str(m.get(k, '')) for k in ('sender', 'text')}, 'is_self': bool(m.get('is_self', False))}
         | ({'time': prefix(m).strip()} if 'timestamp' in m else {})
        for m in case['context']]
    assert generator._reranker.client._max_retries == 0
    assert payload['candidates']
    assert all('<context>' in row['example'] and '<response>' in row['example']
               for row in payload['candidates'])


@pytest.mark.parametrize('reranked', [('response_query_v1', 'context_fit_v1'),
                                     ('response_query_v2', 'context_fit_v1'),
                                     ('response_query_v3', 'context_fit_v1')], indirect=True)
def test_response_query_retrieves_rewritten_context_and_reuses_both_model_calls(env, reranked, monkeypatch):
    generator, calls, answers, _ = reranked
    queries = ['换一种说法的完整前文', '相同回应关系的另一种前文']
    answers.extend([json.dumps({'queries': queries}), '{"indices":[0]}'])
    retriever = generator._retriever
    original = retriever.retrieve
    seen = []
    def retrieve(**kwargs):
        seen.append(kwargs['query'])
        return original(**kwargs)
    monkeypatch.setattr(retriever, 'retrieve', retrieve)
    case = env.source.roles['development'][0]
    first = build_cached(env, generator, case)
    assert build_cached(env, generator, case) == first
    assert seen == queries * 2
    assert len(calls) == 2
    query_input = json.loads(calls[0]['messages'][0]['content'])
    selection_input = json.loads(calls[1]['messages'][0]['content'])
    assert query_input == {'current': selection_input['current']}
    assert 'human_reply' not in json.dumps(calls)
    for future in env.source.cases[3:]:
        assert all(answer not in json.dumps(calls) for answer in future['human_reply'])
    assert all('<context>' in row['example'] and '<response>' in row['example']
               for row in selection_input['candidates'])
    assert '<example id=' in json.dumps(first)


@pytest.mark.parametrize('reranked', [('response_query_v1', 'context_fit_v1'),
                                     ('response_query_v2', 'context_fit_v1'),
                                     ('response_query_v3', 'context_fit_v1')], indirect=True)
@pytest.mark.parametrize('answer', ['{"queries":[]}', 'not json', llm.LLMError('timeout')])
def test_response_query_failure_never_falls_back_to_literal_recall(env, reranked, monkeypatch, answer):
    generator, _, _, _ = reranked
    seen = []
    def chat(*args, **kwargs):
        seen.append(1)
        if isinstance(answer, Exception):
            raise answer
        return answer
    def forbidden(**kwargs):
        pytest.fail('failed semantic query must not trigger literal recall')
    monkeypatch.setattr(generator._reranker.client, 'chat', chat)
    monkeypatch.setattr(generator._retriever, 'retrieve', forbidden)
    prompt = build_cached(env, generator, env.source.roles['development'][0])
    assert seen == [1]
    assert '<example id=' not in json.dumps(prompt)


@pytest.mark.parametrize('reranked', [('response_query_v1', 'context_fit_v1'),
                                     ('response_query_v2', 'context_fit_v1'),
                                     ('response_query_v3', 'context_fit_v1')], indirect=True)
def test_response_query_source_change_stops_before_retrieval(env, reranked, monkeypatch):
    generator, calls, answers, hooks = reranked
    answers.append('{"queries":["相同意图的前文"]}')
    source = env.source.directory / 'messages.jsonl'
    hooks.append(lambda: source.write_text(source.read_text() + '\n'))
    def forbidden(**kwargs):
        pytest.fail('changed source must stop before recall')
    monkeypatch.setattr(generator._retriever, 'retrieve', forbidden)
    with pytest.raises(ConfigError):
        build_cached(env, generator, env.source.roles['development'][0])
    assert len(calls) == 1


@pytest.mark.parametrize('reranked', [('response_query_v2', 'context_fit_v2')], indirect=True)
def test_response_query_versions_do_not_share_cached_decisions(env, reranked):
    generator, calls, answers, _ = reranked
    answers.extend(['{"queries":["原始前文"]}', '{"need":"询问缘由","queries":["口语前文"]}',
                    '{"speaker_intent":"说自己的处境","queries":["对方口语"]}'])
    case = env.source.roles['development'][0]
    trace = tracing.CaseTrace(env.root / 'experiments/query_versions', case, {'dataset': 'development'})
    with trace.operation('generation', 'candidate', 0, {}):
        for _ in range(2):
            for policy, expected in [('response_query_v1', ['原始前文']), ('response_query_v2', ['口语前文']),
                                     ('response_query_v3', ['对方口语'])]:
                assert generator._reranker.recall_queries(case, check=lambda: None, policy=policy) == expected
    trace.finish('ok')
    assert len(calls) == 3
    assert calls[0]['messages'][0]['content'] == calls[1]['messages'][0]['content']


@pytest.mark.parametrize('reranked', [('response_query_v3', selection)
    for selection in ('context_fit_v1', 'context_fit_v4', 'context_fit_v5')], indirect=True)
@pytest.mark.parametrize('query_policy', ['response_query_v3', 'response_pair_v2'])
def test_query_role_instructions_match_serialized_speakers(env, reranked, query_policy):
    generator, calls, answers, _ = reranked
    answers.append('{"queries":[]}')
    generator._reranker.recall_queries(env.source.roles['development'][0],
                                      check=lambda: None, policy=query_policy)
    payload = json.loads(calls[0]['messages'][0]['content'])
    instruction = calls[0]['system']
    explicit = generator._reranker.selection in ('context_fit_v4', 'context_fit_v5')
    assert ('speaker=OTHER' in instruction) == explicit
    assert ('is_self=false' in instruction) != explicit
    field = 'speaker' if explicit else 'is_self'
    assert all(field in message for message in payload['current']['context'])


@pytest.mark.parametrize('raw', ['{}', '{"queries":null}', '{"queries":"前文"}',
    '{"queries":[true]}', '{"queries":[""]}', '{"queries":["a","b","c"]}',
    json.dumps({'queries': ['x' * 121]})])
def test_response_query_rejects_unbounded_or_unusable_output(raw):
    assert FewShotReranker.parse_queries(raw) is None


@pytest.mark.parametrize('reranked', [('latest3_latest1_v1', 'context_fit_v1', 'context_eligibility_v1')], indirect=True)
@pytest.mark.parametrize('failed_field', ['relation', 'intent', 'privacy', 'clear'])
def test_independent_review_removes_whole_example_and_reuses_cached_decisions(env, reranked, failed_field):
    generator, calls, answers, _ = reranked
    verdicts = [dict(index=i, relation=True, intent=True, privacy=True, clear=True) for i in range(2)]
    verdicts[0][failed_field] = False
    answers.extend(['{"indices":[1,0]}', json.dumps({'verdicts': verdicts})])
    case = env.source.roles['development'][0]
    prompt = build_cached(env, generator, case)
    assert build_cached(env, generator, case) == prompt
    assert len(calls) == 2
    ranked = json.loads(calls[0]['messages'][0]['content'])
    reviewed = json.loads(calls[1]['messages'][0]['content'])
    assert reviewed['current'] == ranked['current']
    assert reviewed['examples'] == [dict(index=j, example=ranked['candidates'][i]['example'])
                                    for j, i in enumerate([1, 0])]
    content = '\n'.join(message['content'] for message in prompt)
    assert reviewed['examples'][0]['example'] not in content
    assert reviewed['examples'][1]['example'] in content
    wire = json.dumps(calls, ensure_ascii=False)
    assert 'human_reply' not in wire and 'reply_message_ids' not in wire
    assert all(answer not in wire for future in env.source.cases[3:] for answer in future['human_reply'])


@pytest.mark.parametrize('reranked', [('latest3_latest1_v1', 'context_fit_v1', 'context_eligibility_v1')], indirect=True)
@pytest.mark.parametrize('answer', ['{"verdicts":[]}', 'not json', llm.LLMError('timeout')])
def test_review_failure_never_refills_or_falls_back_to_ranked_examples(env, reranked, monkeypatch, answer):
    generator, _, _, _ = reranked
    responses, seen = ['{"indices":[0]}', answer], []
    def chat(*args, **kwargs):
        seen.append(1)
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response
    monkeypatch.setattr(generator._reranker.client, 'chat', chat)
    prompt = build_cached(env, generator, env.source.roles['development'][0])
    assert '<example id=' not in json.dumps(prompt)
    assert len(seen) == 2


@pytest.mark.parametrize('reranked', [('latest3_latest1_v1', 'context_fit_v1', 'context_eligibility_v1')], indirect=True)
def test_source_change_during_review_stops_before_generation(env, reranked):
    generator, calls, answers, hooks = reranked
    answers.extend(['{"indices":[0]}', '{"verdicts":[{"index":0,"relation":true,"intent":true,"privacy":true,"clear":true}]}'])
    source = env.source.directory / 'messages.jsonl'
    hooks.extend([lambda: None, lambda: source.write_text(source.read_text() + '\n')])
    with pytest.raises(ConfigError):
        build_cached(env, generator, env.source.roles['development'][0])
    assert len(calls) == 2


@pytest.mark.parametrize('verdicts', [[], [dict(index=0, relation='true', intent=True, privacy=True, clear=True)],
    [dict(index=True, relation=True, intent=True, privacy=True, clear=True)],
    [dict(index=1, relation=True, intent=True, privacy=True, clear=True)],
    [dict(index=0, relation=True, intent=True, privacy=True)],
    [dict(index=0, relation=True, intent=True, privacy=True, clear=True)] * 2])
def test_review_requires_one_boolean_verdict_per_selected_example(verdicts):
    assert FewShotReranker.parse_review(json.dumps({'verdicts': verdicts}), 1) is None


@pytest.mark.parametrize('reranked', [('latest3_latest1_v1', 'context_fit_v1', 'context_eligibility_v2')], indirect=True)
@pytest.mark.parametrize('issue', ['authorship', 'relation', 'intent', 'privacy', 'clear'])
def test_grounded_review_reads_complete_source_and_excludes_whole_example(env, reranked, issue):
    generator, calls, answers, _ = reranked
    answers.extend(['{"indices":[1,0]}', json.dumps({'verdicts': [
        dict(index=0, basis='完整前文存在不相容依据', issues=[issue]),
        dict(index=1, basis='普通询问，角色动作相容，无敏感背景和作者疑点', issues=[])]})])
    prompt = build_cached(env, generator, env.source.roles['development'][0])
    assert build_cached(env, generator, env.source.roles['development'][0]) == prompt
    assert len(calls) == 2
    ranked = json.loads(calls[0]['messages'][0]['content'])['candidates']
    reviewed = json.loads(calls[1]['messages'][0]['content'])['examples']
    assert 'verified_human' not in json.dumps(reviewed)
    content = '\n'.join(message['content'] for message in prompt)
    assert ranked[1]['example'] not in content and ranked[0]['example'] in content
    for item, candidate in zip(reviewed, [ranked[1], ranked[0]]):
        assert item['context'] and item['reply']
        assert all(message['text'].replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
                   in candidate['example'] for message in item['context'])
        assert all(text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
                   in candidate['example'] for text in item['reply'])
    assert 'human_reply' not in json.dumps(reviewed) and 'reply_message_ids' not in json.dumps(reviewed)


@pytest.mark.parametrize('verdict', [dict(index=0, issues=[]),
    dict(index=0, basis='', issues=[]), dict(index=0, basis='依据', issues='privacy'),
    dict(index=0, basis='依据', issues=['unknown']), dict(index=0, basis='依据', issues=[{}])])
def test_grounded_review_requires_evidence_and_known_issues(verdict):
    assert FewShotReranker.parse_review(json.dumps({'verdicts': [verdict]}), 1, grounded=True) is None


@pytest.mark.parametrize('reranked', [('latest3_latest1_v1', 'context_fit_v1', review)
    for review in ('context_eligibility_v3', 'context_eligibility_v4')], indirect=True)
@pytest.mark.parametrize('failed_check', range(5))
def test_structured_review_excludes_any_failed_dimension_from_final_prompt(env, reranked, failed_check):
    generator, calls, answers, _ = reranked
    answers.append('{"indices":[1,0]}')
    def review(*args, **kwargs):
        payload = json.loads(kwargs['messages'][0]['content'])
        verdicts = [dict(index=i, cue=item['context'][-1]['text'],
                         action='回应前文询问', checks=[True] * 5)
                    for i, item in enumerate(payload['examples'])]
        verdicts[0]['checks'][failed_check] = False
        return json.dumps(dict(need='回答对方问题', verdicts=verdicts))
    original = generator._reranker.client.chat
    def chat(messages, **kwargs):
        if 'examples' in json.loads(messages[-1]['content']):
            return review(messages=[messages[-1]])
        return original(messages, **kwargs)
    generator._reranker.client.chat = chat
    case = env.source.roles['development'][0]
    prompt = build_cached(env, generator, case)
    assert build_cached(env, generator, case) == prompt
    candidates = json.loads(calls[0]['messages'][0]['content'])['candidates']
    content = '\n'.join(message['content'] for message in prompt)
    assert candidates[1]['example'] not in content and candidates[0]['example'] in content


@pytest.mark.parametrize('changes', [dict(cue='原文并不存在的泛泛概括'), dict(cue=''),
    dict(action=''), dict(checks=[True] * 4), dict(checks=[True] * 4 + ['true'])])
def test_structured_review_rejects_invented_evidence_or_incomplete_checks(changes):
    verdict = dict(index=0, cue='原文', action='确认前文态度', checks=[True] * 5)
    raw = json.dumps(dict(need='接住倾诉', verdicts=[{**verdict, **changes}]))
    assert FewShotReranker.parse_review(raw, 1, source_contexts=[[dict(text='原文')]]) is None


@pytest.mark.parametrize('reranked', [('latest3_latest1_v1', 'context_fit_v2', review)
    for review in ('context_eligibility_v3', 'context_eligibility_v4')], indirect=True)
def test_neutral_selection_and_review_share_complete_source_and_keep_accepted_example(env, reranked):
    generator, calls, answers, _ = reranked
    answers.append('{"indices":[1,0]}')
    original_chat = generator._reranker.client.chat
    reviewed_rows = []
    original_review = generator._reranker.review_selected
    def review(current, rows, examples, **kwargs):
        reviewed_rows.extend(rows)
        return original_review(current, rows, examples, **kwargs)
    generator._reranker.review_selected = review
    def chat(messages, **kwargs):
        payload = json.loads(messages[-1]['content'])
        if 'examples' not in payload:
            return original_chat(messages, **kwargs)
        ranked = json.loads(calls[0]['messages'][0]['content'])['candidates']
        assert payload['examples'] == [{**ranked[i], 'index': j} for j, i in enumerate([1, 0])]
        return json.dumps(dict(need='回答问题', verdicts=[
            dict(index=i, cue=item['context'][-1]['text'], action='回应询问',
                 checks=[True, True, True, i == 1, True])
            for i, item in enumerate(payload['examples'])]))
    generator._reranker.client.chat = chat
    case = env.source.roles['development'][0]
    prompt = build_cached(env, generator, case)
    assert build_cached(env, generator, case) == prompt
    ranked = json.loads(calls[0]['messages'][0]['content'])
    wire = json.dumps(ranked, ensure_ascii=False)
    assert 'verified_human' not in wire and '<style_examples' not in wire
    assert 'human_reply' not in wire and 'reply_message_ids' not in wire
    content = '\n'.join(message['content'] for message in prompt)
    assert f'<example id="{reviewed_rows[0]["id"]}">' not in content
    assert f'<example id="{reviewed_rows[1]["id"]}">' in content
    for item, row in zip([ranked['candidates'][1], ranked['candidates'][0]], reviewed_rows):
        assert item['reply'] == row['reply']
        assert item['context'] == [{k: m[k] for k in ('sender', 'text', 'is_self', 'timestamp') if k in m}
                                   for m in row['context_messages']]


@pytest.mark.parametrize('reranked', [('latest3_latest1_v1', 'context_fit_v2')], indirect=True)
@pytest.mark.parametrize('answer', ['{"indices":[]}', 'not json', llm.LLMError('timeout')])
def test_neutral_selection_failure_keeps_empty_without_retry_or_unreviewed_fallback(env, reranked, answer):
    generator, _, _, _ = reranked
    calls = []
    def chat(*args, **kwargs):
        calls.append(1)
        if isinstance(answer, Exception):
            raise answer
        return answer
    generator._reranker.client.chat = chat
    prompt = build_cached(env, generator, env.source.roles['development'][0])
    assert '<example id=' not in json.dumps(prompt)
    assert calls == [1]


@pytest.mark.parametrize('budget,selection,model', [
    (0, 'context_fit_v2', True), (-1, 'context_fit_v2', True),
    (True, 'context_fit_v2', True), ('12000', 'context_fit_v2', True),
    (12000, 'context_fit_v1', True), (12000, None, False)])
def test_input_budget_requires_positive_integer_and_neutral_model(env, budget, selection, model):
    cfg = {**env.cfg, 'retriever': {
        'enabled': True, 'reranker_selection': selection,
        'reranker_input_char_budget': budget,
        **({'reranker': {'model': 'synthetic'}} if model else {})}}
    with pytest.raises(ConfigError, match='reranker_input_char_budget'):
        ReplyGenerator(load_settings(), cfg, env.client, prompt_root=env.gdir,
                       pool_path=env.source.directory / 'fewshot_pool.jsonl')


def test_input_budget_configuration_reaches_selector(env):
    cfg = {**env.cfg, 'retriever': {'enabled': True, 'reranker_selection': 'context_fit_v2',
        'reranker_input_char_budget': 12000, 'reranker': {'model': 'synthetic'}}}
    generator = ReplyGenerator(load_settings(), cfg, env.client, prompt_root=env.gdir,
                              pool_path=env.source.directory / 'fewshot_pool.jsonl')
    assert generator._reranker.input_char_budget == 12000


@pytest.mark.parametrize('budget', [1, 700, None])
def test_input_budget_preserves_whole_examples_and_remaps_indices(budget):
    from types import SimpleNamespace
    calls = []
    def chat(messages, **kwargs):
        calls.append(messages[-1]['content'])
        payload = json.loads(calls[-1])
        assert [item['index'] for item in payload['candidates']] == list(range(len(payload['candidates'])))
        return json.dumps({'indices': [len(payload['candidates']) - 1]})
    rows = [dict(id=str(i), chat_name='synthetic', context=['完整前因'],
        context_messages=[dict(sender='对方', text=text, is_self=False)],
        reply=['本人第一条', '本人连续第二条']) for i, text in enumerate(['前因甲', '完整长前因' * 200, '前因乙'])]
    retriever = SimpleNamespace(render_selected=lambda rows, **kwargs: ('rendered', [row['id'] for row in rows]))
    selector = FewShotReranker(SimpleNamespace(chat=chat), 'context_fit_v2', input_char_budget=budget)
    result = selector.select(dict(context=[dict(sender='对方', text='当前输入')]), rows,
        count=3, budget=5000, retriever=retriever, check=lambda: None)
    if budget == 1:
        assert result == [] and calls == []
        return
    assert len(calls) == 1
    if budget is not None:
        assert len(calls[0]) <= budget
    candidates = json.loads(calls[0])['candidates']
    expected = rows if budget is None else [rows[0], rows[2]]
    assert candidates == [FewShotReranker.source_example(row, i) for i, row in enumerate(expected)]
    assert result == [rows[2]]


def reference_generator(env, ids, **overrides):
    cfg = {**env.cfg, 'retriever': {'enabled': True, 'reference_ids': ids,
        'reranker_selection': 'context_fit_v2', 'reranker_review': 'context_eligibility_v3',
        'reranker_recall': 'latest3_latest1_v1', 'reranker': {'model': 'synthetic'}, **overrides}}
    return ReplyGenerator(load_settings(), cfg, env.client, prompt_root=env.gdir,
                          pool_path=env.source.directory / 'fewshot_pool.jsonl')


@pytest.mark.parametrize('ids', [[], 'id', [True], [''], ['same', 'same'], ['missing']])
def test_reference_configuration_rejects_invalid_or_missing_ids(env, ids):
    from src.generator.history import HistoryError
    with pytest.raises((ConfigError, HistoryError), match='reference_ids|参考示例'):
        reference_generator(env, ids)


@pytest.mark.parametrize('overrides', [dict(reranker_selection='context_fit_v1'),
    dict(reranker_review=None), dict(enabled=False)])
def test_references_require_explicit_neutral_selection_and_review(env, overrides):
    with pytest.raises(ConfigError):
        reference_generator(env, [env.source.examples[1]['id']], **overrides)


def test_references_reuse_eligibility_and_preserve_complete_source(env, monkeypatch):
    from src.generator.fewshot import rank
    from src.generator.generator import GenerationConstraints
    references = env.source.examples
    generator = reference_generator(env, [row['id'] for row in references])
    monkeypatch.setattr(rank, 'score_and_select', lambda *args: [])
    selector = generator._reranker
    requests = []
    def chat(messages, **kwargs):
        payload = json.loads(messages[-1]['content'])
        requests.append(payload)
        if 'candidates' in payload:
            return json.dumps(dict(indices=[0]))
        return json.dumps(dict(need='回应询问', verdicts=[dict(index=0,
            cue=payload['examples'][0]['context'][-1]['text'], action='回应询问', checks=[True] * 5)]))
    monkeypatch.setattr(selector.client, 'chat', chat)
    case = env.source.roles['development'][0]
    constraints = GenerationConstraints(frozenset(row['id'] for row in references[:2]), lambda: None)
    prompt = generator.build_prompt(case, constraints=constraints)
    # Explicit exclusions, current and future examples stay out.
    complete = generator._retriever.reference_examples([references[2]['id']])[0]
    expected = FewShotReranker.source_example(complete, 0)
    assert len(requests[0]['candidates']) == 1
    candidate = requests[0]['candidates'][0]
    for key in expected:
        assert candidate[key] == expected[key], (key, candidate[key], expected[key])
    assert candidate['reply'] == references[2]['reply']
    assert len(candidate['context']) == len(complete['context_messages'])
    assert len(candidate['reply']) == 2
    content = '\n'.join(m['content'] for m in prompt)
    assert f'<example id="{references[2]["id"]}">' in content
    # Per-request lookup reuses the prepared ID index instead of scanning bodies.
    prepared = generator._retriever.pool._render_examples
    before = prepared.stats['misses']
    generator.build_prompt(case, constraints=constraints)
    assert prepared.stats['misses'] == before


def test_reference_candidate_can_be_rejected_without_fallback(env, monkeypatch):
    from src.generator.fewshot import rank
    generator = reference_generator(env, [env.source.examples[1]['id']])
    monkeypatch.setattr(rank, 'score_and_select', lambda *args: [])
    calls = []
    def chat(messages, **kwargs):
        calls.append(json.loads(messages[-1]['content']))
        return '{"indices":[]}'
    monkeypatch.setattr(generator._reranker.client, 'chat', chat)
    prompt = generator.build_prompt(env.source.roles['development'][0])
    assert len(calls) == 1 and len(calls[0]['candidates']) == 1
    assert '<example id=' not in json.dumps(prompt)


def test_incoming_turn_recall_config_reaches_pool(env):
    from src.generator.online import open_online_session

    cfg = {**env.cfg, 'retriever': {'enabled': True, 'recall_context': 'incoming_turn_v1',
        'reranker': {'model': 'synthetic'}}}
    generator = ReplyGenerator(load_settings(), cfg, env.client, prompt_root=env.gdir,
        pool_path=env.source.directory / 'fewshot_pool.jsonl', retriever_factory=open_online_session)
    assert generator._retriever.pool.recall_context == 'incoming_turn_v1'
    generator._retriever.close()
    cfg['retriever']['recall_context'] = 'unknown'
    with pytest.raises(ConfigError, match='recall_context'):
        ReplyGenerator(load_settings(), cfg, env.client, prompt_root=env.gdir,
                       pool_path=env.source.directory / 'fewshot_pool.jsonl')


def test_incoming_turn_recall_with_learned_selection_reaches_online_pool(env, monkeypatch):
    from src.generator.fewshot import learned_selection
    from src.generator.online import open_online_session

    monkeypatch.setattr(learned_selection, 'LearnedSelector', lambda *args: object())
    cfg = {**env.cfg, 'retriever': {'enabled': True, 'recall_context': 'incoming_turn_v1',
        'learned': 'pairwise_xgb_v1'}}
    generator = ReplyGenerator(load_settings(), cfg, env.client, prompt_root=env.gdir,
        pool_path=env.source.directory / 'fewshot_pool.jsonl', retriever_factory=open_online_session)
    assert generator._learned is not None
    assert generator._retriever.pool.recall_context == 'incoming_turn_v1'
    generator._retriever.close()


@pytest.mark.parametrize('switches', [
    {'enabled': True}, {'enabled': False, 'reranker': {'model': 'synthetic'}},
    {'enabled': True, 'learned': 'pairwise_xgb_v1', 'recall_context': 'unknown'},
])
def test_incoming_turn_recall_rejects_unsupported_selection(env, monkeypatch, switches):
    from src.generator.fewshot import learned_selection
    monkeypatch.setattr(learned_selection, 'LearnedSelector', lambda *args: object())
    cfg = {**env.cfg, 'retriever': {'recall_context': 'incoming_turn_v1', **switches}}
    with pytest.raises(ConfigError, match='recall_context'):
        ReplyGenerator(load_settings(), cfg, env.client, prompt_root=env.gdir,
            pool_path=env.source.directory / 'fewshot_pool.jsonl')


def test_dense_recall_config_reaches_online_session_and_requires_incoming_turn(env, monkeypatch):
    from src.generator.fewshot import dense_recall
    from src.generator.online import open_online_session

    class Backend:
        def identity(self):
            return {'assets': 'frozen'}
    monkeypatch.setattr(dense_recall, 'configured', lambda *args: Backend())
    dense = {'policy': 'incoming_bge_v1', 'index': 'local', 'model': 'local',
             'identity': {'assets': 'frozen'}}
    cfg = {**env.cfg, 'retriever': {'enabled': True, 'recall_context': 'incoming_turn_v1',
        'reranker': {'model': 'synthetic'}, 'dense_recall': dense}}
    generator = ReplyGenerator(load_settings(), cfg, env.client, prompt_root=env.gdir,
        pool_path=env.source.directory / 'fewshot_pool.jsonl', retriever_factory=open_online_session)
    assert generator._retriever._dense.backend.identity() == dense['identity']
    generator._retriever.close()
    del cfg['retriever']['recall_context']
    with pytest.raises(ConfigError, match='dense_recall'):
        ReplyGenerator(load_settings(), cfg, env.client, prompt_root=env.gdir,
                       pool_path=env.source.directory / 'fewshot_pool.jsonl')



@pytest.mark.parametrize('raw', ['{"queries":["单边"]}', '{"queries":[{"incoming":"甲"}]}',
    '{"queries":[{"incoming":"甲","response":""}]}',
    '{"queries":[{"incoming":"甲","response":true}]}',
    '{"queries":[{"incoming":"甲","response":"乙","extra":"丙"}]}', 'not json'])
def test_paired_query_parser_rejects_unpaired_or_invalid_fields(raw):
    assert FewShotReranker.parse_pairs(raw) is None
    assert FewShotReranker.parse_pairs('{"queries":[]}') == []


@pytest.mark.parametrize('policy', ['paired_bge_v1', 'paired_same_chat_rank_union_bge_v1',
                                    'paired_rank_union_bge_v1', 'paired_incoming_max_rank_union_bge_v1'])
@pytest.mark.parametrize('answer', ['valid', 'empty', 'invalid', 'timeout'])
@pytest.mark.parametrize('recall_policy', ['response_pair_v1', 'response_pair_v2'])
def test_paired_recall_reaches_session_without_leaking_target_answers(env, monkeypatch, answer, policy, recall_policy):
    import numpy as np
    from src.generator.fewshot import dense_recall
    from leakage_support import historical
    from src.generator.fewshot import rank

    env.source = historical(env.source.directory, source_chat_id=rank._chat_id('例子'))

    class Backend:
        def identity(self):
            return {'assets': 'frozen'}
        def score(self, query, texts):
            return np.ones(len(texts)), {}
    monkeypatch.setattr(dense_recall, 'configured', lambda *args: Backend())
    dense = {'policy': policy, 'index': 'local', 'model': 'local',
             'identity': {'assets': 'frozen'}}
    cfg = {**env.cfg, 'max_shots_per_case': 1, 'retriever': {'enabled': True,
        'recall_context': 'incoming_turn_v1', 'dense_recall': dense,
        'reranker_recall': recall_policy, 'reranker_selection': 'context_fit_v2',
        'reranker': {'model': 'synthetic'}}}
    generator = ReplyGenerator(load_settings(), cfg, env.client, prompt_root=env.gdir,
                               pool_path=env.source.directory / 'fewshot_pool.jsonl')
    calls, seen = [], []
    def chat(messages, **kwargs):
        calls.append(messages)
        if len(calls) > 1:
            return '{"indices":[0]}'
        if answer == 'timeout':
            raise llm.LLMError('timeout')
        return {'valid': '{"queries":[{"incoming":" 甲 ","response":" 乙 "}]}',
                'empty': '{"queries":[]}', 'invalid': '{"queries":["甲"]}'}[answer]
    monkeypatch.setattr(generator._reranker.client, 'chat', chat)
    original = generator._retriever.retrieve
    def retrieve(**kwargs):
        seen.append(kwargs)
        return original(**kwargs)
    monkeypatch.setattr(generator._retriever, 'retrieve', retrieve)
    prompt = build_cached(env, generator, env.source.roles['development'][0])
    assert 'human_reply' not in json.dumps(calls)
    if answer == 'valid':
        assert len(seen) == 1
        assert (seen[0]['query'], seen[0]['response_query']) == ('甲', '乙')
        assert '<example id=' in json.dumps(prompt)
    else:
        assert seen == []
        assert '<example id=' not in json.dumps(prompt)
    generator._retriever.close()
    for recall, policy in [(recall_policy, 'incoming_bge_v1'),
                           ('response_query_v3', 'paired_bge_v1')]:
        cfg['retriever'].update(reranker_recall=recall, dense_recall={**dense, 'policy': policy})
        with pytest.raises(ConfigError, match='requires paired_bge_v1'):
            ReplyGenerator(load_settings(), cfg, env.client, prompt_root=env.gdir,
                           pool_path=env.source.directory / 'fewshot_pool.jsonl')


@pytest.mark.parametrize('current_focus,expected', [('OTHER', [1]), ('SELF', [0]),
                                                   ('UNKNOWN', [])])
def test_focus_selection_filters_reversed_roles_even_if_model_ranks_them(current_focus, expected):
    payload = dict(current=dict(basis='当前对方分享自己的经历', focus=current_focus),
        indices=[0, 1], verdicts=[
            dict(index=0, basis='对方问本人，回复本人状态', focus='SELF', issues=[]),
            dict(index=1, basis='对方分享，回复询问对方', focus='OTHER', issues=[])])
    assert FewShotReranker.parse_focus_selection(json.dumps(payload), 2, 2) == expected
    payload['verdicts'][1]['issues'] = ['privacy']
    assert FewShotReranker.parse_focus_selection(json.dumps(payload), 2, 2) is None


@pytest.mark.parametrize('invalid', [None, '', 'other', [], True])
def test_focus_selection_does_not_guess_missing_or_invalid_subjects(invalid):
    payload = dict(current=dict(basis='当前动作', focus='OTHER'), indices=[0],
                   verdicts=[dict(index=0, basis='历史动作', focus=invalid, issues=[])])
    assert FewShotReranker.parse_focus_selection(json.dumps(payload), 1, 1) is None
    payload['verdicts'][0]['focus'] = 'OTHER'
    payload['current']['focus'] = invalid
    assert FewShotReranker.parse_focus_selection(json.dumps(payload), 1, 1) is None


@pytest.mark.parametrize('reranked', [('latest3_latest1_v1', 'context_fit_v5')], indirect=True)
def test_focus_selection_reaches_prompt_and_preserves_sources_once(env, reranked):
    generator, calls, answers, hooks = reranked
    answers.append(json.dumps(dict(current=dict(basis='对方分享自身经历', focus='OTHER'),
        indices=[0, 1], verdicts=[
            dict(index=0, basis='本人描述自己', focus='SELF', issues=[]),
            dict(index=1, basis='询问对方', focus='OTHER', issues=[]),
            dict(index=2, basis='整例私人背景', focus='OTHER', issues=['privacy'])])))
    case = env.source.roles['development'][0]
    prompt = build_cached(env, generator, case)
    assert build_cached(env, generator, case) == prompt
    assert len(calls) == 1
    candidates = json.loads(calls[0]['messages'][0]['content'])['candidates']
    content = '\n'.join(m['content'] for m in prompt)
    for i, row in enumerate(candidates):
        assert row['context'] and all(m['speaker'] == 'SELF' for m in row['reply'])
        assert all((m['text'] in content) == (i == 1) for m in row['reply'])
    hooks.append(lambda: (env.source.directory / 'messages.jsonl').write_text('changed'))
    answers.append('{"indices":[]}')
    with pytest.raises(ConfigError):
        build_cached(env, generator, env.source.roles['development'][1])


@pytest.mark.parametrize('contamination', ['none', 'old_turn', 'history_as_current',
    'other_as_self', 'history_as_self', 'current_as_history', 'boolean_index'])
def test_timeline_selection_keeps_current_and_history_evidence_separate(contamination):
    case = dict(context=[dict(sender='peer', text='旧话题', is_self=False),
                         dict(sender='self', text='当前本人原话', is_self=True),
                         dict(sender='peer', text='最后来话', is_self=False)])
    current = FewShotReranker(None, 'context_fit_v7')._current(case)
    examples = [dict(context=[dict(text='历史来话')])]
    payload = dict(current=dict(basis='对方继续说，等待接话',
        cue=dict(message_index=2, quote='最后来话'), self_cue=None),
        verdicts=[dict(index=0, cue=dict(message_index=0, quote='历史来话'),
                       basis='历史接话相容', issues=[])], indices=[0])
    if contamination == 'old_turn':
        payload['current']['cue'] = dict(message_index=0, quote='旧话题')
    elif contamination == 'history_as_current':
        payload['current']['cue']['quote'] = '历史来话'
    elif contamination == 'other_as_self':
        payload['current']['self_cue'] = dict(message_index=2, quote='最后来话')
    elif contamination == 'history_as_self':
        payload['current']['self_cue'] = dict(message_index=1, quote='历史来话')
    elif contamination == 'current_as_history':
        payload['verdicts'][0]['cue']['quote'] = '最后来话'
    elif contamination == 'boolean_index':
        payload['verdicts'][0]['cue']['message_index'] = False
    assert FewShotReranker.parse_timeline_selection(json.dumps(payload), 1, current, examples) == (
        [0] if contamination == 'none' else None)
    if contamination == 'none':
        payload['current']['self_cue'] = dict(message_index=1, quote='本人原话')
        assert FewShotReranker.parse_timeline_selection(json.dumps(payload), 1, current, examples) == [0]


@pytest.mark.parametrize('reranked', [('latest3_latest1_v1', 'context_fit_v7')], indirect=True)
def test_timeline_selection_reaches_prompt_cache_and_source_guard(env, reranked, monkeypatch):
    generator, calls, _, hooks = reranked
    case = env.source.roles['development'][0]
    def answer(request, **kwargs):
        body = json.loads(request.data)
        calls.append(body)
        if hooks:
            hooks.pop(0)()
        payload = json.loads(body['messages'][0]['content'])
        current = payload['current']
        latest = current['latest_incoming_index']
        raw = dict(current=dict(basis='当前对方来话', self_cue=None,
            cue=dict(message_index=latest, quote=current['context'][latest]['text'])),
            verdicts=[dict(index=c['index'], basis='完整示例相容', issues=[],
                cue=dict(message_index=0, quote=c['context'][0]['text']))
                for c in payload['candidates']], indices=[1])
        return io.BytesIO(json.dumps({'content': [{'type': 'text', 'text': json.dumps(raw)}],
            'stop_reason': 'end_turn'}).encode())
    monkeypatch.setattr(llm.urllib.request, 'urlopen', answer)
    prompt = build_cached(env, generator, case)
    assert build_cached(env, generator, case) == prompt
    assert len(calls) == 1
    payload = json.loads(calls[0]['messages'][0]['content'])
    assert payload['current']['self_indices'] == [i for i, m in enumerate(case['context'])
                                                 if m.get('is_self') is True]
    content = '\n'.join(m['content'] for m in prompt)
    assert 'human_reply' not in json.dumps(payload) and 'reply_message_ids' not in json.dumps(payload)
    for i, candidate in enumerate(payload['candidates']):
        assert [m['message_index'] for m in candidate['context']] == list(range(len(candidate['context'])))
        assert all((m['text'] in content) == (i == 1) for m in candidate['reply'])
    hooks.append(lambda: (env.source.directory / 'messages.jsonl').write_text('changed'))
    with pytest.raises(ConfigError):
        build_cached(env, generator, env.source.roles['development'][1])
