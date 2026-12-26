"""Optional Wiki turns, strict tool parsing, and final generation cache isolation."""
from copy import deepcopy
import json

import pytest

from src.generator.context import background, wiki_tools
from src.generator.context.identity import POLICY as IDENTITY
from src.generator.generator import ReplyGenerator
from src.infrastructure import cache, tracing
from src.infrastructure.config import ConfigError, load_settings
from src.share import versions as shares
from tests.share.test_wiki_runtime_library import library_case, admit_fixture, delivered_catalog
from tests.share.test_wiki_runtime_library import mixed_person, open_library, add_self_address
from src.share import library as freeze_library
from test_leakage_guards import env
from tests.data.test_sender_history import history
from tests.data.test_group_usage import usage


CALL = dict(tool_call=dict(name='search_wiki', arguments=dict(query='工程师', top_k=1)))
FINAL = dict(replies=['知道了'])


def native_call(name, arguments, id='call-1'):
    return dict(id=id, type='function', function=dict(name=name, arguments=json.dumps(arguments)))


class NativeClient:
    def __init__(self, *responses):
        self.responses, self.calls = list(responses), []

    def chat(self, messages, **kwargs):
        self.calls.append((deepcopy(messages), deepcopy(kwargs)))
        return self.responses.pop(0)


@pytest.fixture
def native(setup, history, monkeypatch):
    from types import SimpleNamespace
    _, f = setup
    cfg = config()
    cfg['background']['policy'] = wiki_tools.NATIVE_POLICY
    obj = wiki_tools.Background(cfg, dict(dir=f.path.parent.parent), f.sources)
    assert obj._web_tools is not None
    assert obj.binding['web_backend']['provider'] == 'dh-360-web-v1'
    assert [s['function']['name'] for s in obj._web_tools.schemas] == ['browse_url', 'web_search']
    monkeypatch.setattr(obj.library, 'case_binding', lambda case: {})
    monkeypatch.setattr(obj.library, 'identity_addresses',
                        lambda *a, **kw: dict(self=dict(records=[]), participants=dict(records=[])))
    schemas = [dict(type='function', function=dict(name=name, description=name,
        parameters=dict(type='object', properties={field: dict(type='string')}, required=[field])))
        for name, field in [('web_search', 'query'), ('browse_url', 'url')]]
    calls = []
    obj.bind_web_tools(SimpleNamespace(binding=dict(provider='rpa-test'), schemas=schemas,
        search=lambda query: calls.append(('search', query)) or dict(results=[dict(url='https://example.com')]),
        browse=lambda url: calls.append(('browse', url)) or dict(text='verified')))
    owner, value = history
    return obj, owner, owner.create(value), f.case, calls


def test_native_search_browse_and_final_use_matched_tool_turns(native):
    obj, owner, case, _, executions = native
    final = dict(role='assistant', content=json.dumps(FINAL))
    client = NativeClient(dict(role='assistant', content='', tool_calls=[
        native_call('web_search', dict(query='Python'))]),
        dict(role='assistant', content='', tool_calls=[
            native_call('browse_url', dict(url='https://example.com'), 'call-2')]), final)
    with owner.generation(case):
        messages = [obj.message(case, None)]
        original = deepcopy(messages)
        assert 'information_need' not in messages[0]['content']
        assert '"tool_call"' not in messages[0]['content']
        assert obj.generate(case, messages, client, True, lambda: None) == FINAL
    assert messages == original
    assert executions == [('search', 'Python'), ('browse', 'https://example.com')]
    assert client.calls[0][1]['tools'][1:] == obj._web_tools.schemas
    assert [kwargs['tool_choice'] for _, kwargs in client.calls] == ['auto', 'auto', 'none']
    assert client.calls[1][0][-1]['tool_call_id'] == 'call-1'
    assert client.calls[2][0][-1]['tool_call_id'] == 'call-2'
    assert json.loads(client.calls[2][0][-1]['content'])['text'] == 'verified'


def test_native_shared_budget_answers_every_call_and_stops_execution(native, monkeypatch):
    obj, owner, case, _, executions = native
    wiki = []
    monkeypatch.setattr(obj, 'search', lambda *a, **kw: wiki.append(kw) or dict(results=[]))
    calls = [native_call('search_wiki', dict(query='工程师', top_k=1), 'wiki'),
             native_call('web_search', dict(query='Python'), 'search'),
             native_call('browse_url', dict(url='https://example.com'), 'browse')]
    client = NativeClient(dict(role='assistant', content='', tool_calls=calls),
                          dict(role='assistant', content=json.dumps(FINAL)))
    with owner.generation(case):
        assert obj.generate(case, [], client, True, lambda: None) == FINAL
    turns, kwargs = client.calls[1]
    assert len(wiki) == 1 and executions == [('search', 'Python')]
    assert [t['tool_call_id'] for t in turns[1:]] == ['wiki', 'search', 'browse']
    assert json.loads(turns[-1]['content'])['error'] == 'tool_budget_exhausted'
    assert kwargs['tool_choice'] == 'none'


@pytest.mark.parametrize('call', [native_call('unknown', {}),
    native_call('web_search', dict(query='')), native_call('search_wiki', dict(query='工程师', top_k=True)),
    dict(id='bad-json', type='function', function=dict(name='web_search', arguments='bad'))])
def test_native_invalid_tools_return_errors_without_execution(native, call):
    obj, owner, case, _, executions = native
    client = NativeClient(dict(role='assistant', content='', tool_calls=[call]),
                          dict(role='assistant', content=json.dumps(FINAL)))
    with owner.generation(case):
        assert obj.generate(case, [], client, True, lambda: None) == FINAL
    assert executions == []
    assert json.loads(client.calls[1][0][-1]['content'])['error'] == 'invalid_or_unavailable_tool'


def test_native_historical_cases_have_only_wiki_and_no_web_execution(native):
    obj, _, _, historical, executions = native
    client = NativeClient(dict(role='assistant', content='', tool_calls=[
        native_call('web_search', dict(query='Python'))]),
        dict(role='assistant', content=json.dumps(FINAL)))
    assert obj.generate(historical, [], client, True, lambda: None) == FINAL
    assert executions == []
    assert [s['function']['name'] for s in client.calls[0][1]['tools']] == ['search_wiki']
    assert '历史评测禁止实时联网' in obj.message(historical, None)['content']


@pytest.mark.parametrize('first', [dict(role='assistant', content='{"replies":[]}'),
    dict(role='assistant', content='', tool_calls=[native_call('web_search', {}, 'same')] * 2)])
def test_native_semantic_and_call_id_validation_retry_once(native, first):
    obj, owner, case, _, executions = native
    client = NativeClient(first, dict(role='assistant', content=json.dumps(FINAL)))
    with owner.generation(case):
        assert obj.generate(case, [], client, True, lambda: None) == FINAL
    assert len(client.calls) == 2 and executions == []


def test_native_direct_final_needs_only_one_request(native):
    obj, owner, case, _, executions = native
    client = NativeClient(dict(role='assistant', content=json.dumps(FINAL)))
    with owner.generation(case):
        assert obj.generate(case, [], client, True, lambda: None) == FINAL
    assert len(client.calls) == 1 and executions == []


class Client:
    def __init__(self, *responses, hook=None):
        self.responses, self.calls, self.hook = list(responses), [], hook

    def cache_identity(self):
        return dict(model='synthetic-wiki')

    def chat(self, messages, **kwargs):
        self.calls.append(deepcopy(messages))
        assert kwargs == dict(json_mode=True)
        if self.hook:
            self.hook()
        value = self.responses.pop(0)
        return json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value


def config(account='self'):
    return dict(context_identity=IDENTITY, self_name='小王', share_sha256='share',
                background=dict(policy=wiki_tools.POLICY, self_account=account))


@pytest.fixture
def setup(library_case, monkeypatch):
    f = library_case
    monkeypatch.setattr(freeze_library, 'require_library', admit_fixture)
    obj = background.create_background(config(), dict(dir=f.path.parent.parent), f.sources)
    return obj, f


@pytest.mark.parametrize('calls', [0, 1, 2])
def test_optional_lookup_needs_no_planning_request(setup, calls):
    obj, f = setup
    client = Client(*([CALL] * calls), FINAL)
    messages = [obj.message(f.case, client), dict(role='user', content='聊聊工作')]
    assert client.calls == [] and 'search_wiki' in messages[0]['content']
    assert '<speaker_identity>' not in messages[0]['content']
    checks = []
    result = obj.generate(f.case, messages, client, True, lambda: checks.append(1))
    assert result == FINAL and len(client.calls) == calls + 1
    assert len(checks) == 2 * (calls + 1)
    assert len(messages) == 2  # Do not mutate the original cached prompt.
    assert 'SECRET_ANSWER' not in json.dumps(client.calls)
    if calls:
        result_turn = json.loads(client.calls[1][-1]['content'])['tool_result']
        assert result_turn['name'] == 'search_wiki'
        assert result_turn['result']['results'][0]['card']['facts'][0]['polarity'] == 'negated'


def test_legacy_policy_preserves_frozen_identity_prompt(setup):
    obj, f = setup
    legacy_cfg = config()
    legacy_cfg['background']['policy'] = wiki_tools.LEGACY_POLICY
    legacy = background.create_background(legacy_cfg, dict(dir=f.path.parent.parent), f.sources)
    assert legacy.message(f.case, None) == dict(
        role='system', content=legacy.identity.rule() + obj.message(f.case, None)['content'])
    assert cache.digest(legacy.cache_binding(f.case)) != cache.digest(obj.cache_binding(f.case))


def test_v5_sends_current_participant_names_with_distinct_cache(library_case, monkeypatch):
    from tests.share.test_quote_addresses import add_quote
    f = library_case
    add_quote(f, 'peer', '示例同事')
    monkeypatch.setattr(freeze_library, 'require_library', admit_fixture)
    cfg = config()
    cfg['background']['policy'] = wiki_tools.SELF_ADDRESSES_POLICY
    old = wiki_tools.Background(cfg, dict(dir=f.path.parent.parent), f.sources)
    cfg = deepcopy(cfg)
    cfg['background']['policy'] = wiki_tools.QUOTE_ADDRESSES_POLICY
    new = wiki_tools.Background(cfg, dict(dir=f.path.parent.parent), f.sources)
    assert old.message(f.case, None)['content'] == wiki_tools._TOOLS
    prompt = new.message(f.case, None)
    assert '示例同事' in prompt['content'] and '小李' in prompt['content']
    assert all(secret not in prompt['content'] for secret in ('original', '"message_id"', 'SECRET_ANSWER'))
    assert new.cache_binding(f.case) != old.cache_binding(f.case)
    client = Client(FINAL)
    new.generate(f.case, [prompt], client, True, lambda: None)
    assert client.calls[0][0] == prompt
    assert new.search(f.case, '工程师') == old.search(f.case, '工程师')


def test_v3_changes_actual_tool_result_only_with_separate_final_cache(library_case, monkeypatch):
    f = library_case
    mixed_person(f)
    open_library(f)
    monkeypatch.setattr(freeze_library, 'require_library', admit_fixture)
    baseline = wiki_tools.Background(config(), dict(dir=f.path.parent.parent), f.sources)
    cfg = config()
    cfg['background']['policy'] = wiki_tools.PRIOR_PEOPLE_POLICY
    candidate = wiki_tools.Background(cfg, dict(dir=f.path.parent.parent), f.sources)
    assert baseline.message(f.case, None) == candidate.message(f.case, None)
    assert baseline.cache_binding(f.case) != candidate.cache_binding(f.case)
    for obj, count in ((baseline, 0), (candidate, 1)):
        client = Client(CALL, FINAL)
        assert obj.generate(f.case, [], client, True, lambda: None) == FINAL
        result = json.loads(client.calls[1][-1]['content'])['tool_result']['result']
        assert len(result['results']) == count
        assert result == obj.search(f.case, **CALL['tool_call']['arguments'])


def test_v6_sends_brief_profiles_preserving_v5_names_and_search(library_case, monkeypatch):
    from tests.share.test_quote_addresses import add_quote
    f = library_case
    add_quote(f, 'peer', '示例同事')
    monkeypatch.setattr(freeze_library, 'require_library', admit_fixture)
    cfg = config()
    cfg['background']['policy'] = wiki_tools.QUOTE_ADDRESSES_POLICY
    old = wiki_tools.Background(cfg, dict(dir=f.path.parent.parent), f.sources)
    cfg = deepcopy(cfg)
    cfg['background']['policy'] = wiki_tools.PARTICIPANT_PROFILES_POLICY
    new = wiki_tools.Background(cfg, dict(dir=f.path.parent.parent), f.sources)
    prompt = new.message(f.case, None)
    prefix, suffix = prompt['content'].split(wiki_tools._PARTICIPANT_PROFILES)
    assert prefix + wiki_tools._TOOLS == old.message(f.case, None)['content']
    assert '示例同事' in prefix and '工程师' in suffix and 'negated' in suffix
    assert all(secret not in suffix for secret in ('"message_id"', 'SECRET_ANSWER'))
    assert old.cache_binding(f.case) != new.cache_binding(f.case)
    client = Client(FINAL)
    new.generate(f.case, [prompt], client, True, lambda: None)
    assert client.calls == [[prompt]]
    assert old.search(f.case, '工程师') == new.search(f.case, '工程师')


def test_sender_history_policy_delivers_only_data_owned_records(setup, history, monkeypatch):
    from src.data.online import OnlineCase
    obj, _ = setup
    owner, value = history
    owner._bot_messages.add('bot')
    case = owner.create(value)
    monkeypatch.setattr(obj.library, 'case_binding', lambda case: {})
    monkeypatch.setattr(obj.library, 'identity_addresses',
                        lambda *args, **kwargs: dict(self=dict(records=[]), participants=dict(records=[])))
    old = obj.message
    obj.policy = dict(policy=wiki_tools.SENDER_HISTORY_POLICY, self_account='self')
    with owner.generation(case):
        prompt = old(case, None)['content']
    assert isinstance(case, OnlineCase)
    assert '以前的话' in prompt and '旧昵称' in prompt and '同名' in prompt
    assert all(secret not in prompt for secret in
               ('同名不同人', '本人原回复', '同题本人答案', '未来的话', '机器人旧回复', 'message_id'))
    assert prompt.endswith(wiki_tools._TOOLS)


def test_group_usage_adds_only_prior_utterances_and_keeps_non_hits_identical(setup, usage, monkeypatch):
    obj, _ = setup
    owner, value = usage
    monkeypatch.setattr(obj.library, 'case_binding', lambda case: {})
    monkeypatch.setattr(obj.library, 'identity_addresses',
                        lambda *args, **kwargs: dict(self=dict(records=[]), participants=dict(records=[])))
    case = owner.create(value)
    with owner.generation(case):
        obj.policy = dict(policy=wiki_tools.SENDER_HISTORY_POLICY, self_account='self')
        baseline = obj.message(case, None)
        obj.policy['policy'] = wiki_tools.GROUP_USAGE_POLICY
        binding = obj.cache_binding(case)
        candidate = obj.message(case, None)
        assert binding['group_usage']['sources'][0]['message_id'] == 'old'
        assert '芊小微又上线了' in candidate['content']
        assert '不是已确认的人物事实' in candidate['content']
        assert all(secret not in candidate['content'] for secret in
                   ('机器人旧话', '本人说过的话', '当前上文', '同题本人答案', '未来的话', 'message_id'))
        assert candidate['content'].endswith(baseline['content'])
    value['context'][-1]['text'] = '完全无关新话题'
    case = owner.create(value)
    with owner.generation(case):
        assert obj.message(case, None) == baseline


def test_v9_sends_self_facts_without_changing_v5_names_or_tools(library_case, monkeypatch):
    from tests.share.test_participant_profiles import add_self_fact
    from tests.share.test_quote_addresses import add_quote
    f = library_case
    add_self_fact(f)
    add_quote(f, 'peer', '示例同事')
    open_library(f)
    monkeypatch.setattr(freeze_library, 'require_library', admit_fixture)
    cfg = config()
    cfg['background']['policy'] = wiki_tools.QUOTE_ADDRESSES_POLICY
    old = wiki_tools.Background(cfg, dict(dir=f.path.parent.parent), f.sources)
    cfg = deepcopy(cfg)
    cfg['background']['policy'] = wiki_tools.SELF_PROFILE_POLICY
    new = wiki_tools.Background(cfg, dict(dir=f.path.parent.parent), f.sources)
    prompt = new.message(f.case, None)
    prefix, suffix = prompt['content'].split(wiki_tools._SELF_PROFILE)
    assert prefix + wiki_tools._TOOLS == old.message(f.case, None)['content']
    assert '示例同事' in prefix and '设计师' in suffix and 'negated' in suffix
    assert all(secret not in suffix for secret in ('工程师', '"message_id"', 'SECRET_ANSWER'))
    assert new.cache_binding(f.case) != old.cache_binding(f.case)
    client = Client(FINAL)
    new.generate(f.case, [prompt], client, True, lambda: None)
    assert client.calls == [[prompt]]
    assert new.search(f.case, '工程师') == old.search(f.case, '工程师')
    excluded = dict(f.case, history_excluded_chat_ids=[f.case['source_span']['chat_id']])
    assert new.message(excluded, None) == old.message(excluded, None)


def test_v10_adds_only_curated_facts_and_old_policy_does_not_read_sidecar(library_case, monkeypatch):
    from tests.share.test_self_profile import write_profile
    from tests.share.test_participant_profiles import add_self_fact
    from tests.share.test_quote_addresses import add_quote
    f = library_case
    add_self_fact(f)
    add_quote(f, 'peer', '示例同事')
    open_library(f)
    monkeypatch.setattr(freeze_library, 'require_library', admit_fixture)
    f.path.with_name('self_profile.json').write_text('invalid sidecar ignored by v5')
    cfg = config()
    cfg['background']['policy'] = wiki_tools.QUOTE_ADDRESSES_POLICY
    old = wiki_tools.Background(cfg, dict(dir=f.path.parent.parent), f.sources)
    write_profile(f)
    cfg = deepcopy(cfg)
    cfg['background']['policy'] = wiki_tools.CURATED_SELF_PROFILE_POLICY
    new = wiki_tools.Background(cfg, dict(dir=f.path.parent.parent), f.sources)
    prompt = new.message(f.case, None)
    prefix, suffix = prompt['content'].split(wiki_tools._SELF_PROFILE)
    assert prefix + wiki_tools._TOOLS == old.message(f.case, None)['content']
    assert '示例同事' in prefix and '本科' in suffix and 'stable' in suffix
    assert all(text not in suffix for text in ('设计师', '工程师', '"message_id"', 'SECRET_ANSWER'))
    assert new.cache_binding(f.case) != old.cache_binding(f.case)
    client = Client(FINAL)
    new.generate(f.case, [prompt], client, True, lambda: None)
    assert client.calls == [[prompt]]
    assert new.search(f.case, '工程师') == old.search(f.case, '工程师')


def test_v4_delivers_self_nicknames_without_query_or_changing_v3(library_case, monkeypatch):
    f = library_case
    add_self_address(f)
    open_library(f)
    monkeypatch.setattr(freeze_library, 'require_library', admit_fixture)
    cfg = config()
    cfg['background']['policy'] = wiki_tools.PRIOR_PEOPLE_POLICY
    baseline = wiki_tools.Background(cfg, dict(dir=f.path.parent.parent), f.sources)
    cfg = deepcopy(cfg)
    cfg['background']['policy'] = wiki_tools.SELF_ADDRESSES_POLICY
    candidate = wiki_tools.Background(cfg, dict(dir=f.path.parent.parent), f.sources)
    assert baseline.message(f.case, None)['content'] == wiki_tools._TOOLS
    client = Client(FINAL)
    message = candidate.message(f.case, client)
    assert candidate.generate(f.case, [message], client, True, lambda: None) == FINAL
    assert len(client.calls) == 1 and '小王哥' in client.calls[0][0]['content']
    assert '称呼对象都是你' in message['content'] and '当时' in message['content']
    assert 'message_id' not in message['content'] and 'SECRET_ANSWER' not in message['content']
    assert candidate.cache_binding(f.case) != baseline.cache_binding(f.case)
    excluded = dict(f.case, history_excluded_chat_ids=[f.case['source_span']['chat_id']])
    assert candidate.message(excluded, None) == baseline.message(excluded, None)
    mixed_person(f)
    open_library(f)
    refreshed = wiki_tools.Background(cfg, dict(dir=f.path.parent.parent), f.sources)
    assert refreshed.search(f.case, '工程师')['results']  # Retains v3 tool admission.


@pytest.mark.parametrize('policy', ['named_self_wiki_tools_v7', 'named_self_wiki_tools_v8'])
def test_retired_topic_filter_requires_historical_runtime(policy):
    from src.infrastructure.config import ConfigError
    cfg = config()
    cfg['background']['policy'] = policy
    with pytest.raises(ConfigError, match='Topic-filtered Wiki policies are retired'):
        wiki_tools.validate_policy(cfg)


@pytest.mark.parametrize('value', [
    'not json', [], {'replies': []}, {'replies': ['']}, {'replies': ['ok'], 'extra': 1},
    dict(FINAL, **CALL), {'tool_call': dict(name='read_file', arguments={})},
    {'tool_call': dict(CALL['tool_call'], extra=1)},
    *[dict(tool_call=dict(name='search_wiki', arguments=args)) for args in (
        {'query': '工程师'}, {'query': '', 'top_k': 1}, {'query': '!!!', 'top_k': 1},
        {'query': 'a' * 121, 'top_k': 1}, {'query': '工程师', 'top_k': True},
        {'query': '工程师', 'top_k': 0}, {'query': '工程师', 'top_k': 6},
        {'query': '工程师', 'top_k': 1, 'path': '/private'})],
])
def test_malformed_actions_are_rejected(value):
    raw = value if isinstance(value, str) else json.dumps(value)
    assert wiki_tools.Background.parse(raw, True, True) is None


def test_tool_budget_and_format_retries_are_bounded(setup, monkeypatch):
    obj, f = setup
    searches = []
    monkeypatch.setattr(obj.library, 'search', lambda *args, **kw: searches.append(kw) or {})
    client = Client(CALL, CALL, CALL, CALL)
    with pytest.raises(RuntimeError, match='连续两次无效'):
        obj.generate(f.case, [obj.message(f.case, client)], client, True, lambda: None)
    assert len(searches) == 2 and len(client.calls) == 4
    assert '只返回 replies' in client.calls[-1][-1]['content']
    retry = Client('bad', FINAL)
    assert obj.generate(f.case, [], retry, True, lambda: None) == FINAL
    assert len(retry.calls) == 2


def test_mutation_during_request_is_rejected(setup):
    obj, f = setup
    client = Client(FINAL, hook=lambda: f.path.write_text('{}'))
    with pytest.raises(ConfigError, match='发生变化'):
        obj.generate(f.case, [], client, True, lambda: None)


@pytest.mark.parametrize('field,value', [
    ('input_cutoff', {'timestamp': 81}), ('reply_message_ids', ['past']),
    ('history_excluded_chat_ids', ['group:self:room']),
])
def test_cache_binding_includes_all_query_isolation(setup, field, value):
    obj, f = setup
    before = obj.cache_binding(f.case)
    changed = dict(f.case, **{field: value})
    assert cache.digest(obj.cache_binding(changed)) != cache.digest(before)


def test_cache_binding_includes_share_implementation_and_library(setup, monkeypatch):
    obj, f = setup
    before = obj.cache_binding(f.case)
    for key in ('share_sha256', 'implementation'):
        obj.binding[key] = 'different'
        assert cache.digest(obj.cache_binding(f.case)) != cache.digest(before)
        obj.binding[key] = before[key]
    f.payload['pages'][0]['knowledge']['attributes'][0]['value'] = '新事实'
    f.path.write_text(json.dumps(f.payload))
    changed = wiki_tools.Background(config(), dict(dir=f.path.parent.parent), f.sources)
    assert changed.cache_binding(f.case)['isolation']['library_sha256'] != before['isolation']['library_sha256']


def test_real_generator_caches_only_final_reply_and_checks_cache_hits(env, monkeypatch, tmp_path):
    from leakage_support import historical
    from src.data.history.sources import load
    from tests.share.test_wiki_prompt import knowledge
    account = 'self'
    fixture = historical(env.source.directory, self_account=account, chat_type='group')
    sources = load(fixture.directory)
    case = fixture.roles['development'][0]
    chat, message = next((chat, row) for chat, rows in sources.chats.items() for row in rows
                        if chat == case['source_span']['chat_id'] and row.is_self
                        and row.timestamp < case['input_cutoff']['timestamp'])
    source_hash = sources.hashes['messages.jsonl']
    data = knowledge(tmp_path)
    data['subject']['self_account'] = account
    data['coverage']['sha256'] = source_hash
    # Keep a sourced event and self nickname; delivery validates all projections.
    sender = (message.event or {})['sender_id']
    data['subject']['account'] = sender
    data['entities'] = [dict(entity, account=sender) for entity in data['entities']
                        if entity['id'] == data['subject']['entity_id']]
    data['addresses'] = [dict(data['addresses'][0], term='小王哥',
        speaker_id=data['subject']['entity_id'], target_id=data['subject']['entity_id'],
        chat_ids=[chat], usage='direct', mode='observed', polarity='affirmed')]
    data['events'][0]['description'] = '工程师行程'
    for evidence in data['evidence'].values():
        evidence.update(chat_id=chat, message_id=message.message_id,
            timestamp=message.timestamp, sender_id=(message.event or {}).get('sender_id'),
            is_self=message.is_self, sha256=source_hash)
    catalog = delivered_catalog(tmp_path / 'delivered', data=data)
    share_ref = freeze_library.freeze(catalog, account)['share_ref']
    cfg = {**env.cfg, **config(account), **shares.binding(share_ref)}
    client = Client(CALL, FINAL, FINAL)
    gen = ReplyGenerator(load_settings(), cfg, client, prompt_root=env.gdir,
                         pool_path=fixture.directory / 'fewshot_pool.jsonl')

    def run(name, model=gen):
        trace = tracing.CaseTrace(tmp_path / 'experiments' / name, case, {'dataset': 'development'})
        with trace.operation('generation', 'candidate', 0, {'forced_reply': True}) as operation:
            operation['result'] = model.generate(case)
        trace.finish('ok')
        return operation['result']

    assert run('first')['replies'] == FINAL['replies']
    assert len(client.calls) == 2
    baseline_cfg = {key: value for key, value in cfg.items()
                    if key not in ('background', 'share_ref', 'share_sha256')}
    baseline = ReplyGenerator(load_settings(), baseline_cfg, Client(FINAL),
                              prompt_root=env.gdir,
                              pool_path=fixture.directory / 'fewshot_pool.jsonl')
    baseline_prompt = baseline.build_prompt(case)
    wiki_prompt = client.calls[0]
    # Enabling Wiki leaves identity, history and selected examples byte-identical.
    assert wiki_prompt[:1] + wiki_prompt[2:] == baseline_prompt
    assert wiki_prompt[1] == dict(role='system', content=wiki_tools._TOOLS)
    assert '你就是小王' in baseline_prompt[0]['content']
    assert '<speaker_identity>' not in wiki_prompt[1]['content']
    result = json.loads(client.calls[1][-1]['content'])['tool_result']['result']
    assert any(fact.get('description') == '工程师行程'
               for row in result['results'] for fact in row['card']['facts'])
    assert run('resume')['replies'] == FINAL['replies']
    assert len(client.calls) == 2
    assert all(answer not in json.dumps(client.calls, ensure_ascii=False) for answer in case['human_reply'])
    # Same visible initial prompt, different isolation policy: final cannot replay.
    original_binding = gen._background.cache_binding
    monkeypatch.setattr(gen._background, 'cache_binding',
        lambda received: dict(original_binding(received), isolation_test='changed'))
    assert run('changed')['replies'] == FINAL['replies'] and len(client.calls) == 3

    # The actual generator sends the new nickname prompt and cannot reuse v2's
    # final reply. Its own unchanged second request can reuse the final cache.
    nickname_cfg = deepcopy(cfg)
    nickname_cfg['background']['policy'] = wiki_tools.SELF_ADDRESSES_POLICY
    nickname_client = Client(FINAL)
    nickname_gen = ReplyGenerator(load_settings(), nickname_cfg, nickname_client,
        prompt_root=env.gdir, pool_path=fixture.directory / 'fewshot_pool.jsonl')
    assert run('nicknames', nickname_gen)['replies'] == FINAL['replies']
    assert len(nickname_client.calls) == 1
    assert '小王哥' in nickname_client.calls[0][1]['content']
    assert nickname_client.calls[0][:1] + nickname_client.calls[0][2:] == baseline_prompt
    assert run('nicknames-resume', nickname_gen)['replies'] == FINAL['replies']
    assert len(nickname_client.calls) == 1

    quote_cfg = deepcopy(nickname_cfg)
    quote_cfg['background']['policy'] = wiki_tools.QUOTE_ADDRESSES_POLICY
    quote_client = Client(FINAL)
    quote_gen = ReplyGenerator(load_settings(), quote_cfg, quote_client,
        prompt_root=env.gdir, pool_path=fixture.directory / 'fewshot_pool.jsonl')
    assert run('quotes', quote_gen)['replies'] == FINAL['replies']
    assert len(quote_client.calls) == 1  # Never replay the v4 final reply.
    assert run('quotes-resume', quote_gen)['replies'] == FINAL['replies']
    assert len(quote_client.calls) == 1

    # A changed library is rejected even when the final generation already exists.
    library_path = gen._background.library.path
    library_path.chmod(0o644)
    library_path.write_text('{}')
    with pytest.raises(ConfigError, match='发生变化'):
        run('changed-resume')
    assert len(client.calls) == 3


def test_tool_policy_requires_explicit_identity_and_share(setup, monkeypatch):
    _, f = setup
    monkeypatch.setattr(shares, 'validate_binding', lambda _: {'dir': f.path.parent.parent})
    assert shares.require_runtime(config(), consumer='gen')
    for patch in ({'context_identity': None}, {'self_name': ''},
                  {'background': dict(policy=wiki_tools.POLICY, self_account='')}):
        with pytest.raises(ConfigError):
            shares.require_runtime(dict(config(), **patch), consumer='gen')
    monkeypatch.setattr(shares, 'validate_binding', lambda _: None)
    with pytest.raises(ConfigError, match='必须绑定'):
        shares.require_runtime(config(), consumer='gen')


def test_generator_rejects_handmade_share_without_delivery(library_case):
    f = library_case
    with pytest.raises(ConfigError, match='交付来源核验失败'):
        wiki_tools.Background(config(), dict(dir=f.path.parent.parent), f.sources)


@pytest.fixture(params=[wiki_tools.GROUNDED_POLICY, wiki_tools.KNOWLEDGE_POLICY,
                        wiki_tools.DIRECT_WEB_POLICY])
def grounded(setup, history, monkeypatch, request):
    _, f = setup
    cfg = config()
    cfg['background']['policy'] = request.param
    obj = wiki_tools.Background(cfg, dict(dir=f.path.parent.parent), f.sources)
    monkeypatch.setattr(obj.library, 'case_binding', lambda case: {})
    monkeypatch.setattr(obj.library, 'identity_addresses',
                        lambda *a, **kw: dict(self=dict(records=[]), participants=dict(records=[])))
    owner, value = history
    return obj, owner, owner.create(value), f.case


def test_grounded_online_turn_dispatches_search_then_browse(grounded, monkeypatch):
    from src.generator.context import web_tools
    obj, owner, case, _ = grounded
    url = 'https://example.com/roster'
    searches, browses = [], []
    monkeypatch.setattr(web_tools, 'search',
        lambda query: searches.append(query) or dict(results=[dict(url=url, title='Roster')]))
    monkeypatch.setattr(web_tools, 'browse', lambda url: browses.append(url) or dict(text='verified roster'))
    search = dict(tool_call=dict(name='web_search', arguments=dict(query='club roster')))
    browse = dict(tool_call=dict(name='browse_url', arguments=dict(url=url)))
    client = Client(search, browse, FINAL)
    with owner.generation(case):
        prompt = obj.message(case, client)
        assert obj.generate(case, [prompt], client, True, lambda: None) == FINAL
    assert searches == ['club roster'] and browses == [url] and len(client.calls) == 3
    result = json.loads(client.calls[2][-1]['content'])
    assert result['tool_result']['name'] == 'browse_url'
    assert result['tool_result']['result']['text'] == 'verified roster'
    assert result['tool_result']['result']['retrieved_at']
    assert result['remaining_calls'] == 0
    assert '以前的话' in prompt['content']
    if obj.policy['policy'] == wiki_tools.GROUNDED_POLICY:
        assert '自己' in prompt['content'] and '只有确实未知' in prompt['content']
        assert '不补造缺失的引用' in prompt['content']


def test_direct_public_browse_is_opt_in(grounded, monkeypatch):
    from src.generator.context import web_tools
    obj, owner, case, _ = grounded
    url = 'https://example.com/'
    browses = []
    monkeypatch.setattr(web_tools, 'browse', lambda url: browses.append(url) or dict(text='Official'))
    action = dict(tool_call=dict(name='browse_url', arguments=dict(url=url)))
    client = Client(action, FINAL)
    with owner.generation(case):
        prompt = obj.message(case, client)
        assert obj.generate(case, [prompt], client, True, lambda: None) == FINAL
    result = json.loads(client.calls[1][-1]['content'])['tool_result']['result']
    if obj.policy['policy'] == wiki_tools.DIRECT_WEB_POLICY:
        assert browses == [url] and result['text'] == 'Official'
        assert '可以直接打开已知官网' in prompt['content']
    else:
        assert browses == [] and result['error'] == 'browse_requires_current_search_result'
        assert wiki_tools._WEB_TOOLS in prompt['content']


def test_web_is_not_available_to_old_policies_or_historical_cases(grounded, monkeypatch):
    from src.generator.context import web_tools
    obj, _, _, historical = grounded
    def forbidden(*args):
        pytest.fail('historical cases must not access current web')
    monkeypatch.setattr(web_tools, 'execute', forbidden)
    action = dict(tool_call=dict(name='web_search', arguments=dict(query='club roster')))
    raw = json.dumps(action)
    assert wiki_tools.Background.parse(raw, True, True) is None
    assert wiki_tools.Background.parse(raw, True, False, allow_web=True) is None
    prompt = obj.message(historical, None)
    assert '历史评测禁止实时联网' in prompt['content'] and wiki_tools._WEB_TOOLS not in prompt['content']
    client = Client(action, FINAL)
    assert obj.generate(historical, [prompt], client, True, lambda: None) == FINAL
    assert len(client.calls) == 2


def test_web_budget_is_shared_with_wiki_and_not_required_for_direct_reply(grounded, monkeypatch):
    from src.generator.context import web_tools
    obj, owner, case, _ = grounded
    monkeypatch.setattr(obj, 'search', lambda *a, **kw: dict(results=[]))
    monkeypatch.setattr(web_tools, 'execute', lambda *a, **kw: dict(results=[]))
    action = dict(tool_call=dict(name='web_search', arguments=dict(query='club roster')))
    with owner.generation(case):
        direct = Client(FINAL)
        assert obj.generate(case, [], direct, True, lambda: None) == FINAL
        assert len(direct.calls) == 1
        client = Client(CALL, action, action, FINAL)
        assert obj.generate(case, [], client, True, lambda: None) == FINAL
        assert len(client.calls) == 4 and '只返回 replies' in client.calls[-1][-1]['content']


def test_injected_backend_is_bound_and_shares_the_two_call_budget(grounded, monkeypatch):
    from types import SimpleNamespace
    from src.generator.context import web_tools
    obj, owner, case, historical = grounded
    calls = []
    def search(query):
        calls.append(query)
        return dict(results=[])
    backend = SimpleNamespace(search=search, browse=search, binding=dict(provider='test-rpa'))
    obj.bind_web_tools(backend)
    monkeypatch.setattr(web_tools, 'search', lambda query: pytest.fail('must use injected backend'))
    action = dict(tool_call=dict(name='web_search', arguments=dict(query='club roster')))
    with owner.generation(case):
        assert obj.cache_binding(case)['web_backend'] == backend.binding
        client = Client(action, action, action, FINAL)
        assert obj.generate(case, [], client, True, lambda: None) == FINAL
    assert calls == ['club roster', 'club roster']
    assert '只返回 replies' in client.calls[-1][-1]['content']
    calls.clear()
    client = Client(action, FINAL)
    assert obj.generate(historical, [], client, True, lambda: None) == FINAL
    assert calls == []


@pytest.fixture
def lookup_decision(setup, history, monkeypatch):
    _, f = setup
    cfg = config()
    cfg['background']['policy'] = wiki_tools.LOOKUP_DECISION_POLICY
    obj = wiki_tools.Background(cfg, dict(dir=f.path.parent.parent), f.sources)
    monkeypatch.setattr(obj.library, 'case_binding', lambda case: {})
    monkeypatch.setattr(obj.library, 'identity_addresses',
                        lambda *a, **kw: dict(self=dict(records=[]), participants=dict(records=[])))
    owner, value = history
    return obj, owner, owner.create(value), f.case


@pytest.mark.parametrize('kind', ['none', 'personal', 'context'])
def test_decision_final_is_one_request_and_hides_metadata(lookup_decision, kind):
    obj, owner, case, _ = lookup_decision
    client = Client(dict(information_need=dict(kind=kind), **FINAL))
    with owner.generation(case):
        prompt = obj.message(case, client)
        assert obj.generate(case, [prompt], client, True, lambda: None) == FINAL
    assert len(client.calls) == 1 and 'information_need' in prompt['content']


def test_decision_public_uses_injected_search_then_browse(lookup_decision, monkeypatch):
    from types import SimpleNamespace
    from src.generator.context import web_tools
    obj, owner, case, _ = lookup_decision
    calls, url = [], 'https://example.com/roster'
    backend = SimpleNamespace(binding=dict(provider='test-rpa'),
        search=lambda query: calls.append(('search', query)) or dict(results=[dict(url=url)]),
        browse=lambda url: calls.append(('browse', url)) or dict(text='verified roster'))
    obj.bind_web_tools(backend)
    monkeypatch.setattr(web_tools, 'search', lambda *a: pytest.fail('must use injected backend'))
    client = Client(dict(information_need=dict(kind='public', query='club roster')),
        dict(tool_call=dict(name='browse_url', arguments=dict(url=url))),
        dict(information_need=dict(kind='none'), **FINAL))
    with owner.generation(case):
        assert obj.generate(case, [], client, True, lambda: None) == FINAL
    assert calls == [('search', 'club roster'), ('browse', url)] and len(client.calls) == 3
    result = json.loads(client.calls[2][-1]['content'])
    assert result['tool_result']['result']['text'] == 'verified roster'
    assert result['remaining_calls'] == 0


def test_decision_wiki_dispatches_with_default_top_k(lookup_decision):
    obj, _, _, historical = lookup_decision
    client = Client(dict(information_need=dict(kind='wiki', query='工程师')),
                    dict(information_need=dict(kind='none'), **FINAL))
    assert obj.generate(historical, [], client, True, lambda: None) == FINAL
    result = json.loads(client.calls[1][-1]['content'])['tool_result']
    assert result['name'] == 'search_wiki'
    assert result['result'] == obj.search(historical, '工程师', top_k=3)
    assert result['result']['results'][0]['card']['facts'][0]['polarity'] == 'negated'


@pytest.mark.parametrize('value', [FINAL,
    dict(information_need=dict(kind='unknown'), **FINAL),
    dict(information_need=dict(kind='public', query='club roster'), **FINAL),
    dict(information_need=dict(kind='wiki', query=''))])
def test_decision_rejects_missing_or_invalid_decision(lookup_decision, value):
    obj, owner, case, _ = lookup_decision
    client = Client(value, dict(information_need=dict(kind='none'), **FINAL))
    with owner.generation(case):
        assert obj.generate(case, [], client, True, lambda: None) == FINAL
    assert len(client.calls) == 2 and 'information_need' in client.calls[1][-1]['content']


def test_decision_preserves_history_and_shared_tool_budget(lookup_decision, monkeypatch):
    from src.generator.context import web_tools
    obj, owner, case, historical = lookup_decision
    calls = []
    monkeypatch.setattr(obj, 'search', lambda *a, **kw: calls.append('wiki') or dict(results=[]))
    monkeypatch.setattr(web_tools, 'execute', lambda *a, **kw: calls.append('web') or dict(results=[]))
    public = dict(information_need=dict(kind='public', query='club roster'))
    wiki = dict(information_need=dict(kind='wiki', query='工程师'))
    final = dict(information_need=dict(kind='none'), **FINAL)
    with owner.generation(case):
        client = Client(wiki, public, public, final)
        assert obj.generate(case, [], client, True, lambda: None) == FINAL
    assert calls == ['wiki', 'web'] and len(client.calls) == 4
    assert '查询次数已用完' in client.calls[-1][-1]['content']
    calls.clear()
    client = Client(public, final)
    assert obj.generate(historical, [], client, True, lambda: None) == FINAL
    assert calls == [] and len(client.calls) == 2


def test_history_tool_requires_opt_in_valid_query_and_budget():
    parse = wiki_tools.Background.parse
    call = dict(tool_call=dict(name='search_chat_history', arguments=dict(query='出发')))
    raw = json.dumps(call)
    assert parse(raw, False, True, allow_history=True) == call
    assert parse(raw, False, True) is None
    assert parse(raw, False, False, allow_history=True) is None
    for args in (None, {}, {'query': 1}, {'query': ' '}, {'query': 'a' * 101},
                 {'query': '地点', 'chat': 'other'}):
        call['tool_call']['arguments'] = args
        assert parse(json.dumps(call), False, True, allow_history=True) is None
