"""Offline draft acceptance with real source/material guards and fake transports."""
import copy
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from leakage_support import historical, mechanical
from src.data import history_build
from src.data.online import OnlineCase, validate_online
from src.data.sent_replies import BOT_SOURCE, POLICY as SOURCE_POLICY
from src.generator.context.reply_source import INSTRUCTION as SOURCE_INSTRUCTION
from src.generator import draft as draft_module
from src.generator.participation import GROUP_POLICY, GROUP_SYSTEM_POLICY, GROUP_CURRENT_LAST_POLICY, GROUP_KNOWLEDGE_POLICY, GROUP_INSTRUCTION, group_instruction
from src.generator.fewshot import open_session
from src.generator.fewshot import learned_selection
from src.generator.history import HistoryError, eligible, validate_case
from src.generator.online import open_online_session
from src.infrastructure.config import ConfigError, sha256_file
from src.infrastructure.storage import read_json, write_json
from src.iteration import datasets, versions
from src.iteration.materials import validation


@pytest.fixture
def env(tmp_path, monkeypatch):
    root = tmp_path / 'instances' / 'draft-test'
    monkeypatch.setenv('DH_INSTANCES_ROOT', str(root.parent))
    monkeypatch.setenv('DH_ENV_FILE', str(tmp_path / 'absent.env'))
    monkeypatch.setenv('DH_SETTINGS_FILE', str(Path(__file__).resolve().parents[2] /
                                              'config/settings-default.yaml'))
    for name in ('PRIVATE', 'DATA_ROOT', 'GEN_ROOT', 'JUDGE_ROOT', 'POINTERS_PATH'):
        monkeypatch.setattr(versions, name, getattr(versions, name))
    versions.switch_instance('draft-test')
    source = historical(root / 'data' / 'd-test')
    gdir = root / 'generators' / 'g-0001'
    mechanical(gdir)
    config = {'data_version': 'd-test', 'llm': {'model': 'offline-reply'},
              'retriever': {'enabled': True}}
    write_json(gdir / 'config.json', config)
    write_json(root / 'pointers.json', {'data': 'd-test', 'production_gen': 'g-0001'})
    client = SimpleNamespace(calls=[], replies=['offline draft'], error=None)

    class ReplyClient:
        def cache_identity(self):
            return {'model': 'offline-reply', 'offline': True}

        def chat(self, messages, **kwargs):
            client.calls.append(messages)
            if client.error is not None:
                raise client.error
            return json.dumps({'replies': client.replies})

    monkeypatch.setattr(draft_module, 'build_clients', lambda *args: ReplyClient())
    monkeypatch.setattr('src.data.online.time.time', lambda: 200000)
    return SimpleNamespace(root=root, source=source, gdir=gdir, config=config, client=client)


def payload(timestamp=145000, **changes):
    value = {'kind': 'messages', 'chat_type': 'private', 'chat_name': '例子',
             'source_chat_id': 'source-0',
             'context': [{'text': '问题', 'sender': '朋友', 'is_self': False,
                          'timestamp': timestamp}]}
    value.update(changes)
    return value


def original_message(row, **changes):
    value = {key: row[key] for key in ('text', 'sender', 'is_self', 'timestamp')}
    value.update(changes)
    return value


@pytest.fixture(params=['memory', 'indexed'])
def session(env, request):
    path = env.source.directory / 'fewshot_pool.jsonl'
    if request.param == 'indexed':
        initial = open_session(path, index_policy='build')
        initial.close()
    session = open_online_session(path=path,
                                  index_policy='build' if request.param == 'indexed' else 'use_if_present')
    expected = 'SqliteIndexedRecallEngine' if request.param == 'indexed' else 'InMemoryRecallEngine'
    assert type(session._engine.original).__name__ == expected
    try:
        yield session
    finally:
        session.close()


def test_confirmed_bot_reply_is_excluded_once_before_generation(session):
    inputs = session.online_inputs
    row = next(row for row in inputs.sources.chats['chat-0'] if row.is_self)
    inputs.bind_sent_replies([dict(source_chat_id='source-0', timestamp=row.timestamp, text=row.text),
                              dict(source_chat_id='another-group', timestamp=row.timestamp, text=row.text)])
    expected = {str(e['id']) for e in session.pool.rows
                if row.message_id in (*e['context_message_ids'], *e['reply_message_ids'])}
    assert inputs._bot_rows == expected
    assert inputs.sent_replies_binding['matched_messages'] == 1
    assert inputs.sent_replies_binding['excluded_examples'] == len(expected)
    with pytest.raises(HistoryError, match='绑定一次'):
        inputs.bind_sent_replies([])
    case = inputs.create(payload())
    with inputs.generation(case):
        assert expected <= set(inputs.excluded_ids(case))
        assert all(not inputs._eligible(case, e) for e in session.pool.rows if str(e['id']) in expected)



@pytest.mark.parametrize('kind', ['messages', 'observed'])
def test_bot_context_source_is_bound_to_group_account_text_and_time(session, kind):
    inputs = session.online_inputs
    evidence = [dict(source_chat_id='source-0', timestamp=144998, text='旧梗')]
    inputs.bind_sent_replies(evidence, context_policy=SOURCE_POLICY)
    value = payload(kind=kind, context=[
        dict(text='旧梗', sender='朋友', is_self=False, timestamp=144997),
        dict(text='旧梗', sender='自己', is_self=True, timestamp=144998),
        dict(text='旧梗', sender='自己', is_self=True, timestamp=144999),
        dict(text='问题', sender='朋友', is_self=False, timestamp=145000)])
    if kind == 'observed':
        for message in value['context']:
            message['time_basis'] = 'first_observed'
    frozen = copy.deepcopy(value)
    case = inputs.create(value)
    assert value == frozen
    assert [m.get('reply_source') for m in case['context']] == [None, BOT_SOURCE, None, None]
    assert case['context'][1]['is_self'] is True
    assert case['context'][1]['text'] == '旧梗'
    for other in (dict(source_chat_id='other-group'), dict(context=[
            dict(text='旧梗', sender='自己', is_self=True, timestamp=145599)])):
        candidate = {**value, **other}
        if kind == 'observed':
            for message in candidate['context']:
                message['time_basis'] = 'first_observed'
        assert all('reply_source' not in m for m in inputs.create(candidate)['context'])
    with pytest.raises(HistoryError, match='未受支持字段'):
        inputs.create({**value, 'context': [{**value['context'][0], 'reply_source': BOT_SOURCE}]})


def test_source_annotation_never_rescans_ledger_or_unrelated_texts(session):
    inputs = session.online_inputs
    evidence = [dict(source_chat_id='unrelated', timestamp=144000 + i, text=str(i))
                for i in range(1000)]
    evidence.append(dict(source_chat_id='source-0', timestamp=144999, text='旧梗'))
    inputs.bind_sent_replies(evidence, context_policy=SOURCE_POLICY)
    class LookupOnly(dict):
        def __iter__(self):
            raise AssertionError('must not scan all sends')
        def items(self):
            raise AssertionError('must not scan all texts')
        def values(self):
            raise AssertionError('must not scan all texts')
    inputs._sent_reply_index.sends = LookupOnly()
    inputs._sent_reply_index.by_text = LookupOnly(inputs._sent_reply_index.by_text)
    for timestamp in (145000, 145001):
        case = inputs.create(payload(context=[
            dict(text='旧梗', sender='自己', is_self=True, timestamp=144999),
            dict(text='问题', sender='朋友', is_self=False, timestamp=timestamp)]))
        assert case['context'][0]['reply_source'] == BOT_SOURCE


def test_incremental_sends_exclude_only_impacted_examples_without_old_scans(session):
    inputs = session.online_inputs
    row = next(row for row in inputs.sources.chats['chat-0'] if row.is_self)
    inputs.bind_sent_replies([], context_policy=SOURCE_POLICY)
    expected = {str(e['id']) for e in session.pool.rows
                if row.message_id in (*e['context_message_ids'], *e['reply_message_ids'])}
    class LookupOnly(dict):
        def __iter__(self):
            raise AssertionError('must not scan previous inputs')
        def items(self):
            raise AssertionError('must not scan previous inputs')
        def values(self):
            raise AssertionError('must not scan previous inputs')
    class AppendOnly(list):
        def __iter__(self):
            raise AssertionError('must not scan previous sends')
    inputs._rows = LookupOnly(inputs._rows)
    inputs._sent_reply_index.sends = AppendOnly()
    inputs._sent_reply_index.by_text = LookupOnly()
    inputs.update_sent_replies([dict(source_chat_id='source-0', timestamp=row.timestamp, text=row.text)])
    assert inputs._bot_rows == expected
    assert inputs.sent_replies_binding['sent_count'] == inputs.sent_replies_binding['matched_messages'] == 1
    assert inputs.sent_replies_binding['excluded_examples'] == len(expected)
    for source, label in (('source-0', BOT_SOURCE), ('another-group', None)):
        case = inputs.create(payload(source_chat_id=source, context=[
            dict(text=row.text, sender=row.sender, is_self=True, timestamp=row.timestamp),
            dict(text='问题', sender='朋友', is_self=False, timestamp=row.timestamp + 1)]))
        assert case['context'][0].get('reply_source') == label
        with inputs.generation(case):
            assert expected <= inputs.excluded_ids(case)
            assert all(not inputs._eligible(case, e) for e in session.pool.rows if str(e['id']) in expected)


def test_incremental_send_batch_is_atomic_and_empty_batch_is_unchanged(session):
    inputs = session.online_inputs
    row = next(row for row in inputs.sources.chats['chat-0'] if row.is_self)
    with pytest.raises(HistoryError, match='必须绑定'):
        inputs.update_sent_replies([])
    inputs.bind_sent_replies([], context_policy=SOURCE_POLICY)
    binding = copy.deepcopy(inputs.sent_replies_binding)
    inputs.update_sent_replies([])
    assert inputs.sent_replies_binding == binding
    with pytest.raises(HistoryError, match='字段不符'):
        inputs.update_sent_replies([
            dict(source_chat_id='source-0', timestamp=row.timestamp, text=row.text), {}])
    assert inputs.sent_replies_binding == binding
    assert not inputs._bot_rows and not inputs._bot_messages
    assert not inputs._sent_reply_index.sends and not inputs._sent_reply_index.by_text


def test_runtime_send_update_preserves_previous_draft_binding(env):
    write_json(env.gdir / 'config.json', {**env.config, 'context_reply_source': SOURCE_POLICY})
    request = dict(request_id='incremental', input=payload(context=[
        dict(text='旧梗', sender='自己', is_self=True, timestamp=144999),
        dict(text='问题', sender='朋友', is_self=False, timestamp=145000)]))
    runtime = draft_module.DraftRuntime('draft-test', sent_replies=[])
    try:
        first = runtime.draft(request)
        runtime.update_sent_replies([dict(source_chat_id='source-0', timestamp=144999, text='旧梗')])
        second = runtime.draft(request)
        assert first['binding']['sent_replies']['sent_count'] == 0
        assert second['binding']['sent_replies']['sent_count'] == 1
        assert '[机器人代发]' not in env.client.calls[0][-1]['content']
        assert '[机器人代发]' in env.client.calls[1][-1]['content']
    finally:
        runtime.close()


@pytest.mark.parametrize('identity', [None, 'explicit-self-v1', 'named-self-v1'])
@pytest.mark.parametrize('policy', [None, SOURCE_POLICY])
def test_selection_and_generation_share_bot_source_without_changing_identity(env, identity, policy):
    from src.generator.fewshot.reranker import FewShotReranker
    config = {**env.config, 'context_identity': identity, 'context_reply_source': policy}
    if identity == 'named-self-v1':
        config.update(self_name='小王', unread_identity='group-speaker-v1')
    write_json(env.gdir / 'config.json', config)
    calls = []
    class SelectionClient:
        def chat(self, messages, **kwargs):
            calls.append(messages)
            return '{"indices":[]}'
    runtime = draft_module.DraftRuntime('draft-test', sent_replies=[
        dict(source_chat_id='source-0', timestamp=144999, text='旧梗')])
    runtime.generator._reranker = FewShotReranker(SelectionClient(), 'context_fit_v6')
    try:
        response = runtime.draft({'request_id': 'reply-source', 'input': payload(
            kind='observed', chat_type='private', context=[
                dict(text='旧梗', sender='自己', is_self=True,
                     timestamp=144999, time_basis='recorded'),
                dict(text='[引用 自己：旧梗] 现在的问题', sender='朋友', is_self=False,
                     timestamp=145000, time_basis='first_observed')])})
        assert response['status'] == 'draft' and response['sent'] is False
        assert len(calls) == 1
        current = json.loads(calls[0][-1]['content'])['current']['context']
        prompt = env.client.calls[0][-1]['content']
        assert current[0]['speaker'] == 'SELF'
        assert current[0]['text'] == '旧梗'
        if policy:
            assert current[0]['reply_source'] == BOT_SOURCE
            assert SOURCE_INSTRUCTION in calls[0][0]['content']
            assert SOURCE_INSTRUCTION in prompt
            assert '[机器人代发] ' in prompt
            assert response['binding']['context_reply_source'] == {
                'id': SOURCE_POLICY, 'sha256': draft_module.digest(SOURCE_INSTRUCTION)}
            if identity == 'named-self-v1':
                assert '[机器人代发] [本人] 自己: 旧梗' in prompt
                assert '[引用 [机器人代发] [本人] 自己：旧梗]' in prompt
        else:
            assert 'reply_source' not in current[0]
            assert SOURCE_INSTRUCTION not in prompt
            assert SOURCE_INSTRUCTION not in calls[0][0]['content']
            assert 'context_reply_source' not in response['binding']
    finally:
        runtime.close()


@pytest.mark.parametrize('policy,sends,error', [
    (SOURCE_POLICY, None, '绑定发送记录'), ('unknown', [], '未知的机器人回复来源策略')])
def test_source_policy_requires_bound_evidence(env, policy, sends, error):
    write_json(env.gdir / 'config.json', {**env.config, 'context_reply_source': policy})
    with pytest.raises(HistoryError, match=error):
        draft_module.DraftRuntime('draft-test', sent_replies=sends)


def test_recall_and_review_receive_bot_source_instruction():
    from src.generator.fewshot.reranker import FewShotReranker
    calls = []
    class SelectionClient:
        def chat(self, messages, **kwargs):
            calls.append(messages)
            return '{"queries":["当前话头"]}' if len(calls) == 1 else '{"verdicts":[]}'
    ranker = FewShotReranker(SelectionClient(), 'context_fit_v6', review='context_eligibility_v4')
    case = dict(chat_type='group', context=[
        dict(sender='自己', text='旧梗', is_self=True, reply_source=BOT_SOURCE),
        dict(sender='朋友', text='当前话头', is_self=False)])
    ranker.recall_queries(case, check=lambda: None)
    ranker.review_selected(ranker._current(case), [], [], check=lambda: None)
    assert len(calls) == 2
    for messages in calls:
        assert SOURCE_INSTRUCTION in messages[0]['content']
        current = json.loads(messages[-1]['content'])['current']
        assert current['context'][0]['reply_source'] == BOT_SOURCE


def test_bot_in_context_is_excluded_without_banning_identical_manual_repeat(env, monkeypatch):
    examples = history_build.examples

    def repeated_burst(messages):
        first = messages[9]
        messages[10]['text'] = first['text']
        messages[20]['text'] = messages[21]['text'] = first['text']
        messages.insert(10, {**messages[8], 'text': '再说一次', 'timestamp': first['timestamp'] + .5})
        return examples(messages)

    with monkeypatch.context() as patch:
        patch.setattr(history_build, 'examples', repeated_burst)
        source = historical(env.source.directory)
    session = open_online_session(path=source.directory / 'fewshot_pool.jsonl')
    try:
        inputs = session.online_inputs
        first, manual = source.examples[:2]
        evidence = [dict(source_chat_id='source-0', timestamp=100009, text=first['reply'][0])]
        inputs.bind_sent_replies(evidence)
        assert {str(first['id']), str(manual['id'])} <= inputs._bot_rows
        assert set(first['reply_message_ids']) & set(manual['context_message_ids'])
        assert inputs.sent_replies_binding['matched_messages'] == 1
        case = inputs.create(payload())
        with inputs.generation(case):
            assert not inputs._eligible(case, manual)
            independent = source.examples[2]
            assert first['reply'][0] in independent['reply']
            assert inputs._eligible(case, independent)
    finally:
        session.close()


@pytest.mark.parametrize('index_policy', ['use_if_present', 'build'])
def test_self_account_isolation_preserves_manual_examples_and_bot_exclusions(env, monkeypatch, index_policy):
    examples = history_build.examples

    def mixed_accounts(messages):
        for i, message in enumerate(messages):
            chat = ('private:owner:friend', 'private:other:friend', 'legacy-chat')[(i // 11) % 3]
            message['chat_id'] = message['source_chat_id'] = chat
        return examples(messages)

    with monkeypatch.context() as patch:
        patch.setattr(history_build, 'examples', mixed_accounts)
        source = historical(env.root / 'data' / 'account-test')
    session = open_online_session(path=source.directory / 'fewshot_pool.jsonl',
                                  index_policy=index_policy)
    try:
        inputs = session.online_inputs
        inputs.bind_self_account('owner')
        with pytest.raises(HistoryError, match='绑定一次'):
            inputs.bind_self_account('other')
        bot = next(row for row in inputs.sources.chats['private:owner:friend'] if row.is_self)
        inputs.bind_sent_replies([dict(source_chat_id='private:owner:friend',
                                      timestamp=bot.timestamp, text=bot.text)])
        case = inputs.create(payload(source_chat_id='live'))
        with inputs.generation(case):
            excluded = inputs.excluded_ids(case)
            eligible_rows = [row for row in session.pool.rows if inputs.eligible(case, row)]
            assert eligible_rows
            assert all(row['source_span']['chat_id'] == 'private:owner:friend' for row in eligible_rows)
            assert inputs._bot_rows and inputs._bot_rows <= excluded
            for row in session.pool.rows:
                assert (str(row['id']) not in excluded) == inputs.eligible(case, row)
            foreign = {str(row['id']) for row in session.pool.rows
                       if row['source_span']['chat_id'] != 'private:owner:friend'}
            assert foreign == inputs._account_rows
            assert inputs.self_account_binding == {'account': 'owner', 'excluded_examples': len(foreign)}
        with pytest.raises(HistoryError, match='首次生成前'):
            inputs.bind_self_account('owner')
    finally:
        session.close()


def test_scoped_input_has_no_historical_answer_or_order_proof(session):
    case = session.online_inputs.create(payload())
    assert not {'source_span', 'reply_message_ids', 'human_reply'} & case.keys()
    assert case['input_cutoff'] == {'timestamp': 145000, 'order_verified': False}
    assert case._canonical_chat == 'chat-0'
    with pytest.raises(HistoryError):
        session.pool.history_sources.validate(case)
    with pytest.raises(HistoryError):
        session.online_inputs.feature_view(case)
    with session.online_inputs.generation(case):
        assert session.pool.history_sources.validate(case) is case
        assert validate_case(case) == case['input_cutoff']
        for value in (dict(case), json.loads(json.dumps(case))):
            with pytest.raises(HistoryError):
                session.pool.history_sources.validate(value)
        with pytest.raises(HistoryError):
            session.pool.history_sources.validate(session.online_inputs.feature_view(case))
        with pytest.raises(HistoryError):
            session.pool.history_sources.validate(case, example=True)
    with pytest.raises(HistoryError):
        validate_case(case)


@pytest.mark.parametrize('cache', ['missing', 'present'])
@pytest.mark.parametrize('shared_source_id', ['unrelated-source', 'source-0'])
def test_only_requested_source_chat_requires_unique_identity(env, cache, shared_source_id):
    messages = copy.deepcopy(env.source.messages)
    for number in range(2):
        message = {**messages[0], 'chat_id': f'ambiguous-chat-{number}',
                   'source_chat_id': shared_source_id}
        message['message_id'] = history_build.message_identity(message)
        messages.append(message)
    history_build.write_rows(env.source.directory / 'messages.jsonl', messages)
    if cache == 'present':
        initial = open_session(env.source.directory / 'fewshot_pool.jsonl', index_policy='build')
        initial.close()
    runtime = draft_module.DraftRuntime('draft-test')
    try:
        expected = 'SqliteIndexedRecallEngine' if cache == 'present' else 'InMemoryRecallEngine'
        assert type(runtime.generator._retriever._engine.original).__name__ == expected
        request = {'request_id': 'source-identity', 'input': payload()}
        if shared_source_id == 'source-0':
            with pytest.raises(HistoryError, match='原始聊天 ID 映射不唯一'):
                runtime.draft(request)
            assert not env.client.calls
        else:
            response = runtime.draft(request)
            assert response['replies'] == ['offline draft']
            assert response['sent'] is False
            assert runtime.inputs._issued._canonical_chat == 'chat-0'
            assert env.client.calls
    finally:
        runtime.close()


@pytest.mark.parametrize('field,value', [('is_self', 1), ('is_self', 'false'),
    ('timestamp', True), ('timestamp', 0), ('timestamp', float('nan')),
    ('timestamp', float('inf')), ('timestamp', 200001), ('timestamp', 1e50),
    ('sender', ''), ('text', ' '), ('reply', 'forged'), ('message_id', 'unverified')])
def test_invalid_message_is_rejected(env, field, value):
    session = open_online_session(path=env.source.directory / 'fewshot_pool.jsonl')
    try:
        value_input = payload()
        value_input['context'][0][field] = value
        with pytest.raises(HistoryError):
            session.online_inputs.create(value_input)
    finally:
        session.close()


@pytest.mark.parametrize('changes', [{'source_span': {}}, {'human_reply': []},
    {'context_projection': {}}, {'chat_type': 'group'}, {'chat_type': None},
    {'context': []}, {'kind': 'historical'}, {'source_chat_id': ''},
    {'context': [original_message({'text': 'a', 'sender': '朋友', 'is_self': False,
                                  'timestamp': 20}),
                 original_message({'text': 'b', 'sender': '朋友', 'is_self': False,
                                  'timestamp': 19})]}])
def test_invalid_input_shape_is_rejected(env, changes):
    session = open_online_session(path=env.source.directory / 'fewshot_pool.jsonl')
    try:
        with pytest.raises(HistoryError):
            session.online_inputs.create(payload(**changes))
    finally:
        session.close()


def test_composed_uses_receipt_time_and_unknown_source_stays_unverified(session):
    case = session.online_inputs.create({'kind': 'composed', 'chat_type': 'group',
        'chat_name': 'new group', 'source_chat_id': 'new-source', 'sender': 'other', 'text': 'hello'})
    assert case['context'][0]['timestamp'] == 200000
    assert case._canonical_chat is None
    assert case['context_message_ids'] == []
    with session.online_inputs.generation(case):
        assert session.pool.history_sources.validate(case) is case


def test_original_ids_are_verified_and_self_overlap_fails_closed(env, session):
    example = env.source.examples[0]
    first_reply = original_message(env.source.messages[9], message_id=example['reply_message_ids'][0])
    case = session.online_inputs.create(payload(context=[first_reply, payload()['context'][0]]))
    assert case['context_message_ids'] == [example['reply_message_ids'][0]]
    with session.online_inputs.generation(case, source_overlap=True):
        assert not eligible(example, case)
    with pytest.raises(HistoryError):
        session.online_inputs.create(payload(context=[dict(first_reply, text='not original',
                                                           message_id='claimed')]))


def test_unmatched_self_cannot_use_source_overlap(session):
    value = payload()
    value['context'][0]['is_self'] = True
    case = session.online_inputs.create(value)
    with pytest.raises(HistoryError):
        with session.online_inputs.generation(case, source_overlap=True):
            pass


@pytest.mark.parametrize('chat_type', ['private', 'group'])
def test_observed_input_excludes_visible_self_replies_without_claiming_source(env, session, chat_type):
    example = env.source.examples[0]
    value = {'kind': 'observed', 'chat_type': chat_type, 'chat_name': 'screenshot',
             'context': [dict(text=' '.join(example['reply'][0]), sender='自己', is_self=True,
                              timestamp=145000, time_basis='first_observed'),
                         dict(text='问题', sender='朋友', is_self=False,
                              timestamp=145000, time_basis='first_observed')]}
    case = session.online_inputs.create(value)
    assert case._canonical_chat is None and not case._verified_self
    assert case['context_message_ids'] == []
    assert case['source_chat_id'].startswith('observed-')
    assert case['input_kind'] == 'observed'
    with session.online_inputs.generation(case, source_overlap=True):
        assert not eligible(example, case)
        assert str(example['id']) in session.online_inputs.excluded_ids(case)
        rows = learned_selection.recall(session, case)
        assert example['id'] not in {row['id'] for row in rows}
        if chat_type == 'private':
            assert rows
        assert all(row['source_span']['end_timestamp'] < 145000 for row in rows)
    case._observed_self = frozenset()
    case._fingerprint = case.fingerprint()
    with pytest.raises(HistoryError):
        with session.online_inputs.generation(case, source_overlap=True):
            pass


@pytest.mark.parametrize('change', ['source_chat_id', 'message_id', 'time_basis', 'future', 'reverse'])
def test_observed_input_rejects_claimed_identity_and_invalid_time(session, change):
    value = {'kind': 'observed', 'chat_type': 'private', 'chat_name': 'screenshot',
             'context': [dict(text='问题', sender='朋友', is_self=False,
                              timestamp=145000, time_basis='first_observed')]}
    if change == 'source_chat_id':
        value['source_chat_id'] = ''
    elif change == 'message_id':
        value['context'][0]['message_id'] = 'claimed'
    elif change == 'time_basis':
        value['context'][0]['time_basis'] = 'sent'
    elif change == 'future':
        value['context'][0]['timestamp'] = 200001
    else:
        value['context'].append(dict(value['context'][0], timestamp=144999))
    with pytest.raises(HistoryError):
        session.online_inputs.create(value)


def test_observed_runtime_generates_with_visible_self_context(env):
    runtime = draft_module.DraftRuntime('draft-test')
    runtime.source_overlap = True
    try:
        response = runtime.draft({'request_id': 'observed', 'input': {
            'kind': 'observed', 'chat_type': 'group', 'chat_name': 'screenshot',
            'context': [dict(text='此前发言', sender='自己', is_self=True,
                             timestamp=145000, time_basis='recorded'),
                        dict(text='问题', sender='朋友', is_self=False,
                             timestamp=145001, time_basis='first_observed')]}})
        assert response['replies'] == ['offline draft']
        assert response['draft_only'] is True and response['sent'] is False
        assert env.client.calls
    finally:
        runtime.close()


@pytest.mark.parametrize('chat_type', ['private', 'group'])
@pytest.mark.parametrize('identity', [None, 'explicit-self-v1', 'named-self-v1'])
def test_online_prompt_preserves_message_time_and_unknown_send_time(env, chat_type, identity):
    config = {**env.config, 'context_identity': identity}
    if identity == 'named-self-v1':
        config.update(self_name='小王', unread_identity='group-speaker-v1')
    write_json(env.gdir / 'config.json', config)
    runtime = draft_module.DraftRuntime('draft-test')
    try:
        response = runtime.draft({'request_id': 'timeline', 'input': {
            'kind': 'observed', 'chat_type': chat_type, 'chat_name': 'screenshot',
            'context': [dict(text='旧计划\n第二行', sender='朋友', is_self=False,
                             timestamp=100000, time_basis='recorded'),
                        dict(text='[引用 朋友：旧计划] 现在的问题', sender='朋友', is_self=False,
                             timestamp=145000, time_basis='first_observed')]}})
        prompt = env.client.calls[0][-1]['content']
        assert '[记录时间 1970-01-02T03:46:40+00:00]' in prompt
        unknown = '[首次观察时间；发送时间未知 1970-01-02T16:16:40+00:00]'
        history, unread = prompt.split('<history>\n')[1].split('\n</history>\n<unread>\n')
        assert history.count(unknown) == 1
        assert unread.startswith(unknown)
        assert '旧计划\n第二行' in history
        assert '现在的问题' in unread
        assert draft_module.TIME_INSTRUCTION in prompt
        if identity is not None:
            assert '[其他人] 朋友:' in history
        if identity == 'named-self-v1':
            assert '小王' in env.client.calls[0][0]['content']
        assert response['binding']['context_time_policy'] == {
            'id': draft_module.TIME_POLICY, 'sha256': draft_module.digest(draft_module.TIME_INSTRUCTION)}
    finally:
        runtime.close()


@pytest.mark.parametrize('kind', ['messages', 'composed'])
def test_online_input_time_does_not_claim_event_time(env, kind):
    runtime = draft_module.DraftRuntime('draft-test')
    value = (payload() if kind == 'messages' else {
        'kind': 'composed', 'chat_type': 'private', 'chat_name': 'new',
        'source_chat_id': 'new-source', 'sender': '朋友', 'text': '问题'})
    try:
        runtime.draft({'request_id': 'input-time', 'input': value})
        prompt = env.client.calls[0][-1]['content']
        stamp = '1970-01-02T16:16:40+00:00' if kind == 'messages' else '1970-01-03T07:33:20+00:00'
        assert f'[输入时间 {stamp}]' in prompt
        assert '均不等于所述事件的发生时间' in prompt
    finally:
        runtime.close()

@pytest.mark.parametrize('kind', ['messages', 'observed'])
def test_current_window_keeps_full_input_overlap_protection(env, session, kind):
    old = original_message(env.source.messages[9])
    value = payload(195000)
    value['context'] = [old, dict(text='窗口边界内的澄清', sender='朋友', is_self=False,
                                  timestamp=108600), *value['context']]
    if kind == 'observed':
        value.pop('source_chat_id')
        value['kind'] = kind
        for message in value['context']:
            message['time_basis'] = 'recorded'
        value['context'][-1]['time_basis'] = 'first_observed'
    frozen = copy.deepcopy(value)
    case = session.online_inputs.create(value)
    assert value == frozen
    assert [row['text'] for row in case['context']] == ['窗口边界内的澄清', '问题']
    example = env.source.examples[0]
    if kind == 'messages':
        assert example['reply_message_ids'][0] in case['context_message_ids']
    with session.online_inputs.generation(case, source_overlap=True):
        assert not eligible(example, case)
        assert str(example['id']) in session.online_inputs.excluded_ids(case)
        assert session.online_inputs.feature_view(case)['context'] == case['context']


def test_aged_invalid_input_is_rejected_before_windowing(session):
    value = payload(195000)
    value['context'].insert(0, dict(text='旧内容', sender='朋友', is_self='false', timestamp=100000))
    with pytest.raises(HistoryError, match='严格布尔值'):
        session.online_inputs.create(value)


def test_selection_and_generation_share_current_window_and_unknown_time(env):
    from src.generator.fewshot.reranker import FewShotReranker
    selections = []
    class SelectionClient:
        def chat(self, messages, **kwargs):
            selections.append(json.loads(messages[-1]['content']))
            return '{"indices":[]}'
    runtime = draft_module.DraftRuntime('draft-test')
    runtime.generator._reranker = FewShotReranker(SelectionClient(), 'context_fit_v1')
    try:
        response = runtime.draft({'request_id': 'current-window', 'input': {
            'kind': 'observed', 'chat_type': 'private', 'chat_name': 'screenshot',
            'context': [dict(text='几个月前的无关安排', sender='朋友', is_self=False,
                             timestamp=10000, time_basis='recorded'),
                        dict(text='当前必要的前文', sender='自己', is_self=True,
                             timestamp=144999, time_basis='recorded'),
                        dict(text='本轮需要回应的问题', sender='朋友', is_self=False,
                             timestamp=145000, time_basis='first_observed')]}})
        assert response['status'] == 'draft'
        assert len(selections) == 1
        current = selections[0]['current']
        assert [row['text'] for row in current['context']] == ['当前必要的前文', '本轮需要回应的问题']
        assert [row['is_self'] for row in current['context']] == [True, False]
        assert '记录时间' in current['context'][0]['time']
        assert '首次观察时间；发送时间未知' in current['context'][1]['time']
        assert current['message_time'] == draft_module.TIME_INSTRUCTION
        history = env.client.calls[0][-1]['content'].split('<history>')[1].split('</history>')[0]
        assert '几个月前的无关安排' not in history
        assert all(row['text'] in history and row['time'] in history for row in current['context'])
    finally:
        runtime.close()


@pytest.mark.parametrize('mutation', ['text', 'cutoff', 'excluded', 'canonical', 'ids', 'self'])
def test_mutation_cannot_be_resealed(session, mutation):
    case = session.online_inputs.create(payload())
    if mutation == 'text':
        case['context'][0]['text'] = 'changed'
    elif mutation == 'cutoff':
        case['input_cutoff']['timestamp'] = 190000
    elif mutation == 'excluded':
        case['history_excluded_chat_ids'] = ['chat-0']
    elif mutation == 'canonical':
        case._canonical_chat = 'other-chat'
    elif mutation == 'ids':
        case._context_ids = frozenset({'other-id'})
    else:
        case._verified_self = False
    case._fingerprint = case.fingerprint()
    with pytest.raises(HistoryError):
        with session.online_inputs.generation(case):
            pass


@pytest.mark.parametrize('cached', [False, True])
@pytest.mark.parametrize('boundary', ['time', 'heldout', 'observed', 'context'])
def test_in_scope_mutation_cannot_relax_eligibility(session, cached, boundary, monkeypatch):
    inputs = session.online_inputs
    row = session.pool.rows[0]
    value = payload()
    if boundary == 'time':
        value = payload(row['source_span']['end_timestamp'])
    elif boundary == 'heldout':
        monkeypatch.setattr(inputs.sources, 'heldout', frozenset({'chat-0'}))
    elif boundary == 'observed':
        value = payload(kind='observed', context=[dict(text=row['reply'][0], sender='自己',
            is_self=True, timestamp=145000, time_basis='recorded')])
    else:
        value['context'].insert(0, original_message(inputs.sources.chats['chat-0'][9]._asdict()))
    case = inputs.create(value)
    with inputs.generation(case):
        assert not eligible(row, case)
        if cached:
            inputs.excluded_ids(case)
        if boundary == 'time':
            case['input_cutoff']['timestamp'] = 190000
        elif boundary == 'heldout':
            case['history_excluded_chat_ids'].clear()
        elif boundary == 'observed':
            case._observed_self = None
        else:
            case._context_ids = frozenset()
        assert not eligible(row, case)
        for operation in (inputs.feature_view, inputs.excluded_ids):
            with pytest.raises(HistoryError, match='已发生变化'):
                operation(case)


def test_copies_forgery_old_issuance_and_cross_source_are_rejected(env, session, tmp_path):
    inputs = session.online_inputs
    case = inputs.create(payload())
    forged = OnlineCase(dict(case), inputs, 'chat-0', (), True)
    for value in (copy.copy(case), forged):
        with pytest.raises(HistoryError):
            with inputs.generation(value):
                pass
    other = historical(tmp_path / 'other-data')
    second = open_online_session(path=other.directory / 'fewshot_pool.jsonl')
    try:
        with inputs.generation(case):
            with pytest.raises(HistoryError):
                validate_online(second.pool.history_sources, case)
        inputs.create(payload(150000))
        with pytest.raises(HistoryError):
            with inputs.generation(case):
                pass
    finally:
        second.close()


def test_recall_preserves_cutoff_and_rejects_forged_pool_rows(env, session):
    cutoff = env.source.examples[3]['source_span']['end_timestamp']
    case = session.online_inputs.create(payload(cutoff))
    with session.online_inputs.generation(case):
        rows = learned_selection.recall(session, case)
        assert rows
        assert all(row['source_span']['end_timestamp'] < cutoff for row in rows)
        assert not eligible(env.source.examples[3], case)
        assert not eligible(env.source.examples[4], case)
        forged = copy.deepcopy(env.source.examples[0])
        forged['reply'] = ['forged']
        with pytest.raises(HistoryError):
            eligible(forged, case)
    historical_case = env.source.roles['development'][0]
    assert session.pool.history_sources.validate(historical_case) is historical_case
    assert eligible(env.source.examples[0], historical_case)
    assert not eligible(env.source.examples[-1], historical_case)


@pytest.mark.parametrize('kind', ['messages', 'composed'])
def test_fractional_time_keeps_original_but_excludes_entire_same_second(env, session, monkeypatch, kind):
    end = env.source.examples[3]['source_span']['end_timestamp']
    received = end + 0.75
    monkeypatch.setattr('src.data.online.time.time', lambda: received)
    value = payload(end + 0.5) if kind == 'messages' else {
        'kind': 'composed', 'chat_type': 'private', 'chat_name': '例子',
        'source_chat_id': 'source-0', 'sender': '朋友', 'text': '问题'}
    case = session.online_inputs.create(value)
    assert case['context'][0]['timestamp'] == (end + 0.5 if kind == 'messages' else received)
    assert case['input_cutoff']['timestamp'] == end
    with session.online_inputs.generation(case):
        rows = learned_selection.recall(session, case)
        assert rows and all(row['source_span']['end_timestamp'] < end for row in rows)
        assert not eligible(env.source.examples[3], case)


def test_prepared_exclusions_match_row_checks_for_each_context(env, session, monkeypatch):
    inputs = session.online_inputs
    cutoff = env.source.examples[3]['source_span']['end_timestamp']
    requests = [payload(cutoff), payload(cutoff + 1),
        payload(context=[original_message(env.source.messages[42]), payload()['context'][0]]),
        {'kind': 'observed', 'chat_type': 'private', 'chat_name': 'screenshot',
         'context': [dict(text=' \n' + env.source.examples[0]['reply'][0] + '\t',
                          sender='自己', is_self=True, timestamp=140000, time_basis='recorded'),
                     dict(text='问题', sender='朋友', is_self=False, timestamp=145000,
                          time_basis='first_observed')]}]
    rows = session.pool.rows
    monkeypatch.setattr(type(session.pool), 'rows', property(
        lambda _: pytest.fail('Online exclusions must reuse startup preparation')))
    results = []
    for request in requests:
        case = inputs.create(request)
        with inputs.generation(case):
            expected = {str(row['id']) for row in rows if not inputs._eligible(case, row)}
            assert inputs.excluded_ids(case, {'explicit-first'}) == expected | {'explicit-first'}
            returned = inputs.excluded_ids(case)
            assert returned == expected
            returned.add('caller-mutation')
            assert inputs.excluded_ids(case, {'explicit-second'}) == expected | {'explicit-second'}
            results.append(expected)
    assert results[0] != results[1]
    assert str(env.source.examples[3]['id']) in results[2]
    assert str(env.source.examples[0]['id']) in results[3]


def test_reused_exclusions_reject_reissued_case(session):
    inputs = session.online_inputs
    case = inputs.create(payload())
    with inputs.generation(case):
        inputs.excluded_ids(case)
        inputs.create(payload(150000))
        with pytest.raises(HistoryError):
            inputs.excluded_ids(case)
    with pytest.raises(HistoryError):
        inputs.excluded_ids(case)


def test_heldout_chat_has_no_recall(env):
    purposes = read_json(env.source.directory / 'purposes.json')
    purposes['protocol']['unseen_chat_ids'] = ['chat-0']
    write_json(env.source.directory / 'purposes.json', purposes)
    session = open_online_session(path=env.source.directory / 'fewshot_pool.jsonl')
    try:
        case = session.online_inputs.create(payload())
        assert case['history_excluded_chat_ids'] == ['chat-0']
        with session.online_inputs.generation(case):
            assert learned_selection.recall(session, case) == []
    finally:
        session.close()


def test_serialized_online_input_cannot_be_a_training_role(env):
    session = open_online_session(path=env.source.directory / 'fewshot_pool.jsonl')
    case = session.online_inputs.create(payload())
    session.close()
    path = env.source.directory / datasets.ROLES['gen_learning'][1]
    history_build.write_rows(path, [dict(case)])
    purposes = read_json(env.source.directory / 'purposes.json')
    purposes['roles']['gen_learning']['sha256'] = sha256_file(path)
    write_json(env.source.directory / 'purposes.json', purposes)
    session = open_online_session(path=env.source.directory / 'fewshot_pool.jsonl')
    try:
        with pytest.raises(HistoryError):
            session.pool.history_sources.role('gen_learning')
    finally:
        session.close()


def test_source_change_is_detected(session, env):
    case = session.online_inputs.create(payload())
    with (env.source.directory / 'messages.jsonl').open('a') as stream:
        stream.write('\n')
    with pytest.raises(HistoryError):
        with session.online_inputs.generation(case):
            pass


def test_explicit_build_is_reused_by_default_online_session(env, monkeypatch):
    from src.generator.fewshot.prepare import PreparedPool

    path = env.source.directory / 'fewshot_pool.jsonl'
    first = open_online_session(path=path, index_policy='build')
    try:
        assert type(first._engine.original).__name__ == 'SqliteIndexedRecallEngine'
        case = first.online_inputs.create(payload())
        with first.online_inputs.generation(case):
            expected = learned_selection.recall(first, case)
        assert expected
    finally:
        first.close()

    def unexpected_load(self):
        pytest.fail('Existing authenticated index must avoid full pool preparation')

    monkeypatch.setattr(PreparedPool, '_load', unexpected_load)
    second = open_online_session(path=path)
    try:
        assert second.pool is not first.pool
        assert second.pool.history_sources.hashes == first.pool.history_sources.hashes
        case = second.online_inputs.create(payload())
        with second.online_inputs.generation(case):
            assert learned_selection.recall(second, case) == expected
    finally:
        second.close()


@pytest.mark.parametrize('replies', [['offline draft'], []])
@pytest.mark.parametrize('candidate', [False, True])
@pytest.mark.parametrize('chat_type', ['private', 'group'])
def test_draft_runtime_preserves_bindings_silence_and_pointers(env, replies, candidate, chat_type):
    env.client.replies = replies
    generator_ref = (versions.create_generator_version(
        {**env.config, 'context_identity': 'named-self-v1', 'self_name': 'Candidate',
         'group_participation': GROUP_POLICY}, 'd-test', source_dir=env.gdir)
        if candidate else None)
    pointers = (env.root / 'pointers.json').read_bytes()
    runtime = draft_module.DraftRuntime('draft-test', generator_ref=generator_ref)
    request_input = payload(chat_type=chat_type)
    if chat_type == 'group':
        request_input.pop('source_chat_id')
        request_input['kind'] = 'observed'
        request_input['context'][0]['time_basis'] = 'first_observed'
    try:
        response = runtime.draft({'request_id': 'offline-1', 'input': request_input})
        assert response['binding']['generator'] == (generator_ref or 'g-0001')
        assert response['binding']['config_sha256'] == draft_module.digest(
            read_json(versions.generator_dir(generator_ref or 'g-0001') / 'config.json'))
        assert response['replies'] == replies
        assert response['status'] == ('draft' if replies else 'silence')
        assert response['draft_only'] is True and response['sent'] is False
        assert response['binding'] == runtime.binding
        assert response['binding']['instance'] == 'draft-test'
        assert response['binding']['participation_policy'] == {
            'id': draft_module.POLICY, 'sha256': draft_module.digest(draft_module.INSTRUCTION)}
        if candidate:
            assert response['binding']['group_participation_policy'] == {
                'id': GROUP_POLICY, 'sha256': draft_module.digest(GROUP_INSTRUCTION)}
        else:
            assert 'group_participation_policy' not in response['binding']
        assert len(response['input_sha256']) == 64
        assert response['input_payload_sha256'] == draft_module.digest(request_input)
        assert len(env.client.calls) == 1
        expected_rule = GROUP_INSTRUCTION if candidate and chat_type == 'group' else draft_module.INSTRUCTION
        assert expected_rule in env.client.calls[0][-1]['content']
    finally:
        runtime.close()
    assert (env.root / 'pointers.json').read_bytes() == pointers


@pytest.mark.parametrize('generator_ref', ['../g-0001', '/tmp/g-0001', 'g-9999'])
def test_draft_rejects_invalid_generator_before_request(env, generator_ref):
    pointers = (env.root / 'pointers.json').read_bytes()
    with pytest.raises(ConfigError):
        draft_module.DraftRuntime('draft-test', generator_ref=generator_ref)
    assert not env.client.calls
    assert (env.root / 'pointers.json').read_bytes() == pointers


@pytest.mark.parametrize('chat_type', ['private', 'group'])
@pytest.mark.parametrize('group_policy', [None, GROUP_POLICY, GROUP_SYSTEM_POLICY, GROUP_CURRENT_LAST_POLICY, GROUP_KNOWLEDGE_POLICY])
def test_online_participation_keeps_forced_prompt_unchanged(tmp_path, chat_type, group_policy):
    from src.generator.context.persona import PersonaPromptBuilder

    (tmp_path / 'persona.md').write_text('original persona', encoding='utf-8')
    builder = PersonaPromptBuilder({}, tmp_path, group_participation=group_policy)
    case = {'chat_type': chat_type, 'context': [{'sender': '朋友', 'text': '问题'}]}
    prefix = ('<history>\n朋友: 问题\n</history>\n<unread>\n问题\n</unread>\n'
              '<style_examples>\nexample\n</style_examples>\n')
    suffix = '\n按 system 中的 output_schema 只输出一个合法 JSON 对象。'
    expected = [{'role': 'system', 'content': 'original persona'},
                {'role': 'user', 'content': prefix +
                 '\n<force_reply>评测模式：本题必须给出回复，不得输出空 replies。</force_reply>' + suffix}]
    assert builder.build_messages(case, 'example', forced_reply=True) == expected
    rule = group_instruction(group_policy) if chat_type == 'group' else draft_module.INSTRUCTION
    if group_policy in (GROUP_SYSTEM_POLICY, GROUP_CURRENT_LAST_POLICY, GROUP_KNOWLEDGE_POLICY) and chat_type == 'group':
        expected[0]['content'] += rule
        rule = ''
    if group_policy in (GROUP_CURRENT_LAST_POLICY, GROUP_KNOWLEDGE_POLICY) and chat_type == 'group':
        prefix = ('<style_examples>\nexample\n</style_examples>\n'
                  '<history>\n朋友: 问题\n</history>\n<unread>\n问题\n</unread>\n')
    expected[1]['content'] = prefix + rule + suffix
    assert builder.build_messages(case, 'example', forced_reply=False) == expected


@pytest.mark.parametrize('chat_type', ['private', 'group'])
@pytest.mark.parametrize('group_policy', [None, GROUP_POLICY, GROUP_SYSTEM_POLICY, GROUP_CURRENT_LAST_POLICY, GROUP_KNOWLEDGE_POLICY])
def test_knowledge_questions_replace_conflicting_group_decisions_only(tmp_path, chat_type, group_policy):
    from src.generator.context.persona import PersonaPromptBuilder

    (tmp_path / 'persona.md').write_text('original persona', encoding='utf-8')
    scenarios = tmp_path / 'scenarios'
    scenarios.mkdir()
    original = ('复读保留原句，有未明确的事实可以顺着问。'
                '直接回答、原句复读或追问眼前尚未明确的具体事实。'
                '复制段子无需硬接。正常的短句连发保留。')
    for name in ('group_chat.md', 'friend.md'):
        (scenarios / name).write_text(original, encoding='utf-8')
    builder = PersonaPromptBuilder({}, tmp_path, group_participation=group_policy)
    case = {'chat_type': chat_type, 'context': [{'sender': '朋友', 'text': '问题'}]}
    messages = builder.build_messages(case, 'example', forced_reply=False)
    if group_policy is not None and chat_type == 'group':
        text = '\n'.join(message['content'] for message in messages)
        assert '不清楚的事实可以直接问' not in text
        assert '有未明确的事实可以顺着问' not in text
        assert '追问眼前尚未明确的具体事实' not in text
        assert '客观知识先自行查询' in text
        assert '先用上文和群 Wiki' in text
        assert '个人情况、意图或主观侧重点' in text
        assert '复制段子无需硬接。正常的短句连发保留。' in text
    else:
        assert original in messages[1]['content']
    assert (scenarios / 'group_chat.md').read_text(encoding='utf-8') == original


def test_draft_restarts_reuse_prepared_sources_and_close_readers(env, monkeypatch):
    from src.data import online
    from src.data.history import sources
    from src.generator import disk_history, history_sources

    initializer = sources.HistorySources.__init__
    database = disk_history.database
    getitem = disk_history.Chat.__getitem__
    scan = online._source_chat_pairs
    identity = history_sources.message_identity
    scans, identities, prepared = [], [], []

    def counted_scan(source):
        scans.append(source.directory)
        return scan(source)

    def counted_identity(message):
        identities.append(message['message_id'])
        return identity(message)

    monkeypatch.setattr(online, '_source_chat_pairs', counted_scan)
    monkeypatch.setattr(history_sources, 'message_identity', counted_identity)
    for index in range(2):
        runtime = draft_module.DraftRuntime('draft-test')
        source = runtime.inputs.sources
        prepared.append(source)
        try:
            assert not source._disk_reader.closed
            assert runtime.draft({'request_id': str(index), 'input': payload()})['sent'] is False
            if index == 0:
                counts = len(scans), len(identities)
                assert counts == (1, len(env.source.messages))
            else:
                assert (len(scans), len(identities)) == counts
        finally:
            runtime.close()
        assert source._disk_reader.closed
        assert sources.HistorySources.__init__ is initializer
        assert disk_history.database is database
        assert disk_history.Chat.__getitem__ is getitem
        assert sources._load.cache_info().currsize == 0
    assert prepared[0] is not prepared[1]
    assert prepared[0].hashes == prepared[1].hashes


def test_source_mapping_keeps_all_aliases_and_rebinds_changed_history(env):
    messages = copy.deepcopy(env.source.messages)
    for number in range(2):
        message = {**messages[0], 'chat_id': 'mixed-chat',
                   'source_chat_id': f'alias-{number}'}
        message['message_id'] = history_build.message_identity(message)
        messages.append(message)
    path = env.source.directory / 'messages.jsonl'
    history_build.write_rows(path, messages)
    first = draft_module.DraftRuntime('draft-test')
    try:
        for alias in ('alias-0', 'alias-1'):
            case = first.inputs.create(payload(source_chat_id=alias))
            assert case._canonical_chat == 'mixed-chat'
        binding = first.binding
        message = {**messages[0], 'chat_id': 'another-chat', 'source_chat_id': 'alias-1'}
        message['message_id'] = history_build.message_identity(message)
        history_build.write_rows(path, [*messages, message])
        with pytest.raises(HistoryError, match='历史输入发生变化'):
            first.draft({'request_id': 'changed', 'input': payload()})
    finally:
        first.close()
    second = draft_module.DraftRuntime('draft-test')
    try:
        assert second.binding['sources_sha256'] != binding['sources_sha256']
        with pytest.raises(HistoryError, match='原始聊天 ID 映射不唯一'):
            second.inputs.create(payload(source_chat_id='alias-1'))
        assert second.inputs.create(payload(source_chat_id='alias-0'))._canonical_chat == 'mixed-chat'
    finally:
        second.close()


@pytest.mark.parametrize('damage', ['missing_manifest', 'checksum'])
def test_draft_rejects_damaged_source_mapping_and_restores_transport(env, damage):
    from src.data import online
    from src.data.history import sources
    from src.generator import fewshot

    runtime = draft_module.DraftRuntime('draft-test')
    source = runtime.inputs.sources
    binding = dict(kind='online_source_chats_v1', hashes=source.hashes,
                   source_code=sha256_file(Path(online.__file__)))
    target, manifest = fewshot.recall_engines.index_target(source.files[0], binding)
    runtime.close()
    initializer = sources.HistorySources.__init__
    if damage == 'missing_manifest':
        manifest.unlink()
    else:
        target.write_bytes(b'damaged')
    with pytest.raises(ValueError, match='index'):
        draft_module.DraftRuntime('draft-test')
    assert sources.HistorySources.__init__ is initializer
    assert sources._load.cache_info().currsize == 0


@pytest.mark.parametrize('changed', ['persona.md', '../g-0001-source.json'])
def test_draft_startups_reuse_receipt_and_reject_changed_material(env, monkeypatch, changed):
    from src.data.history import sources
    from src.iteration import runtime as material_runtime
    from src.iteration.materials import seals

    full = validation.require_materials
    calls, reads = [], []
    original_stamp = sources.stamp
    original_checks = seals.MaterialSeal.check, seals.RunSeal.check
    evidence = env.gdir.parent / 'g-0001-source.json'

    def counted(*args, **kwargs):
        calls.append(args)
        return full(*args, **kwargs)

    def read(path):
        reads.append(Path(path))
        return sha256_file(path)

    monkeypatch.setattr(validation, 'require_materials', counted)
    monkeypatch.setattr(material_runtime, 'sha256_file', read)
    bindings = []
    for index in range(2):
        runtime = draft_module.DraftRuntime('draft-test')
        assert reads.count(evidence) == index + 1
        assert material_runtime.sha256_file is read
        try:
            response = runtime.draft({'request_id': f'reuse-{index}', 'input': payload()})
            assert response['replies'] == ['offline draft']
            assert response['sent'] is False
            bindings.append(response['binding'])
        finally:
            runtime.close()
        assert validation.require_materials is counted
    assert len(calls) == 1
    assert bindings[0] == bindings[1]
    (env.gdir / changed).write_text('changed')
    with pytest.raises(ConfigError):
        draft_module.DraftRuntime('draft-test')
    assert validation.require_materials is counted
    assert material_runtime.sha256_file is read
    assert sources.stamp is original_stamp
    assert (seals.MaterialSeal.check, seals.RunSeal.check) == original_checks


def test_static_material_cutoff_and_transport_errors_do_not_fallback(env):
    runtime = draft_module.DraftRuntime('draft-test')
    try:
        runtime.generator._information_end = 145000
        with pytest.raises(HistoryError):
            runtime.draft({'request_id': 'material', 'input': payload()})
        assert not env.client.calls
        runtime.generator._information_end = 0
        env.client.error = RuntimeError('offline failure')
        with pytest.raises(RuntimeError, match='offline failure'):
            runtime.draft({'request_id': 'error', 'input': payload()})
    finally:
        runtime.close()


@pytest.mark.parametrize('kind', ['messages', 'composed'])
def test_fractional_input_cannot_use_static_material_from_same_second(env, monkeypatch, kind):
    monkeypatch.setattr('src.data.online.time.time', lambda: 145000.75)
    value = payload(145000.5) if kind == 'messages' else {
        'kind': 'composed', 'chat_type': 'private', 'chat_name': '例子',
        'source_chat_id': 'source-0', 'sender': '朋友', 'text': '问题'}
    runtime = draft_module.DraftRuntime('draft-test')
    try:
        runtime.generator._information_end = 145000
        with pytest.raises(HistoryError):
            runtime.draft({'request_id': 'same-second-material', 'input': value})
        assert not env.client.calls
    finally:
        runtime.close()


@pytest.mark.parametrize('key', ['context_projection', 'context_identity', 'share_ref'])
def test_unsupported_production_config_is_not_silently_removed(env, key):
    write_json(env.gdir / 'config.json', {**env.config, key: {}})
    with pytest.raises(HistoryError if key == 'context_projection' else ConfigError):
        draft_module.DraftRuntime('draft-test')
    assert not env.client.calls


def test_draft_uses_supported_identity_config(env):
    write_json(env.gdir / 'config.json', {**env.config, 'context_identity': 'explicit-self-v1'})
    runtime = draft_module.DraftRuntime('draft-test')
    try:
        response = runtime.draft({'request_id': 'identity', 'input': payload()})
        assert response['replies'] == ['offline draft'] and response['sent'] is False
        assert env.client.calls
    finally:
        runtime.close()


@pytest.mark.parametrize('kind', ['messages', 'composed'])
def test_real_learned_selection_with_fake_feature_transport(env, session, tmp_path, monkeypatch,
                                                          kind):
    import xgboost
    from threading import Event, Lock

    calls = []
    started, lock = Event(), Lock()

    class FeatureClient:
        def cache_identity(self):
            return {'model': 'offline-features'}

        def run(self, prompt, schema):
            with lock:
                calls.append(prompt)
                if len(calls) == 2:
                    started.set()
            assert started.wait(5), 'Independent online feature requests must overlap'
            return json.dumps({key: 'unknown' for key in schema['properties']})

    directory = tmp_path / 'test-selector'
    directory.mkdir()
    booster = xgboost.Booster(params={'num_feature': 1, 'base_score': 0, 'nthread': 1})
    write_json(directory / 'model.json', {'kind': 'fewshot_pairwise_xgboost_v1',
        'xgboost_version': xgboost.__version__, 'vocabulary': {'test_constant': 0},
        'feature_names': ['test_constant'], 'booster': json.loads(booster.save_raw(raw_format='json'))})
    write_json(directory / 'provenance.json', {'feature_config': {},
                                              'feature_identity': FeatureClient().cache_identity()})
    monkeypatch.setattr(learned_selection, 'CodexJudgeClient', lambda config: FeatureClient())
    monkeypatch.setattr('src.data.online.time.time', lambda: 200000.75)
    selector = learned_selection.LearnedSelector(directory, tmp_path / 'feature-cache')
    value = payload(145000.5) if kind == 'messages' else {
        'kind': 'composed', 'chat_type': 'private', 'chat_name': '例子',
        'source_chat_id': 'source-0', 'sender': '朋友', 'text': '问题'}
    case = session.online_inputs.create(value)
    original = copy.deepcopy(dict(case))
    with session.online_inputs.generation(case, source_overlap=True):
        view = session.online_inputs.feature_view(case)
        assert view['context'] == case['context']
        assert view['input_cutoff']['timestamp'] == case['context'][-1]['timestamp']
        assert case['input_cutoff']['timestamp'] == int(view['input_cutoff']['timestamp'])
        rows = learned_selection.recall(session, case,
                                        source_overlap_policy=learned_selection.SOURCE_OVERLAP_POLICY)
        def select(target):
            return selector.select(target, rows, count=3, budget=10000, retriever=session,
                                   check=lambda: validate_online(session.pool.history_sources, case))
        selected = select(case)
        assert selected and len(selected) <= 3
        assert all(eligible(row, case) for row in selected)
        block, ids = session.render_selected(selected, max_chars=10000)
        assert block and ids
        count = len(calls)
        assert select(view) == selected
        assert len(calls) == count
        assert dict(case) == original
    assert calls


@pytest.mark.parametrize('data_ref', [None, 'd-alternate'])
@pytest.mark.parametrize('candidate', [False, True])
@pytest.mark.parametrize('with_trace', [False, True])
def test_stdio_protocol_uses_real_offline_runtime(env, monkeypatch, capsys, candidate, with_trace, data_ref):
    path = Path(__file__).resolve().parents[2] / 'scripts/draft_stdio.py'
    spec = importlib.util.spec_from_file_location('offline_draft_stdio', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    invalid = {'request_id': 'bad', 'input': payload(context=[])}
    valid = {'request_id': 'good', 'input': payload()}
    generator_ref = (versions.create_generator_version(
        {**env.config, 'context_identity': 'named-self-v1', 'self_name': 'Candidate'}, 'd-test', source_dir=env.gdir)
        if candidate else None)
    pointers = (env.root / 'pointers.json').read_bytes()
    argv = [str(path), '--instance', 'draft-test']
    if generator_ref is not None:
        argv.extend(['--generator', generator_ref])
    if data_ref is not None:
        from src.data import online_history
        export, ledger = env.root / 'online.jsonl', env.root / 'sends.json'
        history_build.write_rows(export, [dict(chat_id='online-chat', source_chat_id='online-source',
            chat_type='private', chat_name='线上朋友', sender='朋友', is_self=False, text='问题',
            timestamp=180000, time_basis='recorded', event=dict(schema=1, id='online-1',
                kind='text', reply_eligible=True, context_boundary=False))])
        write_json(ledger, [])
        online_history.build(env.source.directory, export, ledger, env.root / 'data' / data_ref)
        argv.extend(['--data', data_ref])
    trace_dir = env.root / 'draft-traces'
    if with_trace:
        argv.extend(['--trace-dir', str(trace_dir)])
    monkeypatch.setattr(module.sys, 'argv', argv)
    monkeypatch.setattr(module.sys, 'stdin', SimpleNamespace(buffer=io.BytesIO(
        ('\n'.join(json.dumps(value) for value in (invalid, valid)) + '\n').encode())))
    assert module.main() == 0
    captured = capsys.readouterr()
    responses = [json.loads(line) for line in captured.out.splitlines()]
    assert 'HistoryError' in captured.err
    assert responses[0]['type'] == 'ready'
    assert responses[0]['binding']['generator'] == (generator_ref or 'g-0001')
    assert responses[0]['binding']['data'] == (data_ref or 'd-test')
    assert (env.root / 'pointers.json').read_bytes() == pointers
    assert responses[1]['status'] == 'error' and responses[1]['error'] == 'HistoryError'
    assert responses[2]['request_id'] == 'good' and responses[2]['status'] == 'draft'
    assert all(value.get('sent') is False for value in responses[1:])
    traces = [read_json(path) for path in (trace_dir / 'traces').glob('*.json')]
    if with_trace:
        by_id = {value['case_id']: value for value in traces}
        assert by_id['bad']['status'] == 'failed'
        assert by_id['good']['case']['request'] == valid
        operation = by_id['good']['operations'][0]
        assert operation['output'] == responses[2]
        assert any(event['kind'] == 'retrieval' for event in operation['events'])
    else:
        assert not traces


def test_draft_prompt_review_uses_the_same_prompt_once_and_protects_it(env, monkeypatch):
    runtime = draft_module.DraftRuntime('draft-test')
    built, reviewed = [], []
    original = runtime.generator.build_prompt
    def build(*args, **kwargs):
        result = original(*args, **kwargs)
        built.append(copy.deepcopy(result))
        return result
    def review(messages):
        assert not env.client.calls
        reviewed.append(copy.deepcopy(messages))
        messages.clear()
        return True
    monkeypatch.setattr(runtime.generator, 'build_prompt', build)
    try:
        result = runtime.draft({'request_id': 'review', 'input': payload()}, review_prompt=review)
        assert result['status'] == 'draft'
        assert built == reviewed == env.client.calls and len(built) == 1
        with pytest.raises(ConfigError, match='not approved'):
            runtime.draft({'request_id': 'reject', 'input': payload()}, review_prompt=lambda _: False)
        assert len(env.client.calls) == 1
    finally:
        runtime.close()


@pytest.mark.parametrize('decision', ['approve', 'reject', 'digest', 'request', 'eof', 'oversize'])
def test_stdio_review_ack_controls_real_generation(env, monkeypatch, capsys, decision):
    path = Path(__file__).resolve().parents[2] / 'scripts/draft_stdio.py'
    spec = importlib.util.spec_from_file_location('review_draft_stdio', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    request = {'request_id': 'review', 'input': payload()}
    pending = [json.dumps(request).encode() + b'\n']
    original = module.emit
    def emit(value, **kwargs):
        if value.get('type') == 'prompt_review':
            assert not env.client.calls
            ack = {'request_id': value['request_id'], 'prompt_sha256': value['prompt_sha256'],
                   'approve': decision == 'approve'}
            if decision == 'digest':
                ack.update(prompt_sha256='wrong', approve=True)
            if decision == 'request':
                ack.update(request_id='wrong', approve=True)
            if decision != 'eof':
                pending.append(b'x' * 4097 if decision == 'oversize'
                               else json.dumps(ack).encode() + b'\n')
        original(value, **kwargs)
    class Input:
        def readline(self, limit):
            value = pending.pop(0) if pending else b''
            assert len(value) <= limit
            return value
    monkeypatch.setattr(module, 'emit', emit)
    monkeypatch.setattr(module.sys, 'argv', [str(path), '--instance', 'draft-test', '--review-prompt'])
    monkeypatch.setattr(module.sys, 'stdin', SimpleNamespace(buffer=Input()))
    assert module.main() == 0
    responses = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert responses[1]['type'] == 'prompt_review'
    if decision == 'approve':
        assert responses[2]['status'] == 'draft'
        assert env.client.calls == [responses[1]['messages']]
    else:
        assert responses[2]['status'] == 'error'
        assert not env.client.calls


def test_unknown_group_participation_rejected_before_model(env):
    config = {**env.config, 'group_participation': 'unknown'}
    generator_ref = versions.create_generator_version(config, 'd-test', source_dir=env.gdir)
    with pytest.raises(ConfigError, match='group_participation'):
        draft_module.DraftRuntime('draft-test', generator_ref=generator_ref)
    assert not env.client.calls

def test_observed_group_phrase_spacing_uses_confirmed_turns_only(env):
    config = dict(prefixes=['哎呀', '哇哦'], cues=['明白了'], hint='直接回应本轮问题',
                  group_seconds=1800, group_turns=4, repeat_seconds=3600, recent_seconds=600, recent_turns=2)
    write_json(env.root / 'group-phrases.json', config)
    hints = dict(prefix=[], rules=[], fallback='平时的口吻示范', repeat='平时的口吻示范')
    write_json(env.gdir / 'config.json', dict(env.config, context_reply_source=SOURCE_POLICY, group_draft_hints=hints))
    runtime = draft_module.DraftRuntime('draft-test', sent_replies=[])
    def run(text, at, chat='group', source='observed-synthetic-group'):
        env.client.replies = text
        history = [dict(text='哎呀', sender='自己', is_self=True, timestamp=at-1, time_basis='recorded'),
                   dict(text='到了吗', sender='朋友', is_self=False, timestamp=at, time_basis='first_observed')]
        return runtime.draft(dict(request_id='request', input=payload(
            kind='observed', chat_type=chat, source_chat_id=source, context=history)))
    try:
        assert run(['哎呀 到了'], 145000)['replies'] == ['哎呀 到了']
        assert '平时的口吻示范' in str(env.client.calls[-1])
        assert run(['哎呀 到了'], 145001)['replies'] == ['哎呀 到了']
        runtime.update_sent_replies([dict(source_chat_id='observed-synthetic-group', timestamp=145002, text='哎呀 到了')])
        assert run(['哎呀！', '哇哦，到门口了', '你在哪'], 145003)['replies'] == ['到门口了', '你在哪']
        assert '平时的口吻示范' not in str(env.client.calls[-1])
        assert '直接回应本轮问题' in str(env.client.calls[-1])
        assert run(['哎呀'], 145004)['status'] == 'silence'
        assert run(['哇哦'], 145005, source='other-synthetic-group')['status'] == 'silence'
        assert run(['明白了'], 145006)['replies'] == ['明白了']
        assert run(['哎呀这个词怎么写', '“哎呀”是他原话'], 145007)['replies'] == ['哎呀这个词怎么写', '“哎呀”是他原话']
        assert run(['哎呀'], 145008, chat='private', source='source-0')['replies'] == ['哎呀']
        assert run(['哎呀，到了'], 146803)['replies'] == ['到了']
        assert '平时的口吻示范' in str(env.client.calls[-1])
        assert run(['哇哦 到了'], 146804)['replies'] == ['哇哦 到了']
        assert run(['哎呀'], 148602)['replies'] == ['哎呀']
        assert '平时的口吻示范' in str(env.client.calls[-1])
        assert len(env.client.calls) == 11
    finally:
        runtime.close()


def test_spacing_counts_turns_not_bubbles_and_expires():
    policy = draft_module.GroupPhrases(dict(prefixes=['哇哦', '哎呀'], cues=[], hint='简短回复',
        group_seconds=1800, group_turns=4, repeat_seconds=3600, recent_seconds=600, recent_turns=2))
    sends = [('a', 900, '哇哦'), ('a', 950, '一句'), ('a', 950, '两句'), ('a', 1100, '哎呀')]
    assert policy.blocked(sends, 'b', 1000) == {'哇哦','哎呀'}
    sends.append(('a', 970, '再聊'))
    assert policy.blocked(sends, 'b', 1000) == {'哇哦'}
    assert policy.blocked(sends, 'a', 1000) == {'哇哦','哎呀'}
    assert policy.blocked(sends, 'a', 4700) == set()
    assert policy.trim(['哇哦', '哎呀 到了'], set()) == ['哇哦', '到了']

def test_selected_reaction_only_drops_as_a_whole_bubble():
    policy = draft_module.GroupPhrases(dict(prefixes=['哇哦'], cues=['真棒', '收到'], standalone=['真棒'],
        hint='直接回应', group_seconds=900, group_turns=3, repeat_seconds=5400, recent_seconds=300, recent_turns=2))
    blocked = policy.blocked([('a', 100, '真棒！')], 'a', 101)
    assert policy.trim(['真棒！'], set()) == ['真棒！']
    assert policy.trim(['真棒！', '收到'], blocked) == ['收到']
    assert policy.trim(['哇哦 真棒！'], blocked) == []
    assert policy.trim(['哇哦 真棒，你哪天回来'], blocked) == ['真棒，你哪天回来']
    assert policy.trim(['这次真棒', '“真棒”'], blocked) == ['这次真棒', '“真棒”']
    assert policy.trim(['真棒'], policy.blocked([('a', 100, '真棒')], 'a', 5500)) == ['真棒']
