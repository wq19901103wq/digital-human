import json
from unittest.mock import Mock

import pytest

from src.review import DraftRejected, INFORMATION_PROMPT, review_information, revision_messages


def check(reply, source, quote, reason=''):
    return dict(reply=reply, evidence=[dict(source=source, quote=quote)], analysis='check',
                decision='revise' if reason else 'accept', reason=reason)


def test_information_sources_and_single_correction():
    case = dict(chat_type='group', context=[dict(text='有新计划吗')])
    rows = [check('有', 'context:0', '新计划'), check('已出发', 'tool:0', '打算出发', '计划不等于出发')]
    client = Mock()
    client.chat.return_value = json.dumps(dict(checks=rows))
    draft = dict(replies=[r['reply'] for r in rows])
    result = review_information(case, draft['replies'], client, remaining=1, web_enabled=True,
                                tool_results=[dict(result=dict(matches=[dict(text='打算出发')]))])
    assert result['decision'] == 'revise' and result['reason'] == '计划不等于出发'
    messages = client.chat.call_args.args[0]
    assert messages[0]['content'] == INFORMATION_PROMPT.read_text(encoding='utf-8')
    data = json.loads(messages[1]['content'])
    assert data['available_tools'] == ['search_chat_history', 'search_wiki', 'web_search', 'browse_url']
    assert data['tool_results'][0]['source_id'] == 'tool:0'
    assert data['conversation']['context'][0]['source_id'] == 'context:0'
    assert 'source_id' not in case['context'][0]
    previous, correction = revision_messages(draft, result, remaining=1, revisions=0)
    assert json.loads(previous['content']) == draft
    assert json.loads(correction['content'])['information_check'] == result
    with pytest.raises(DraftRejected):
        revision_messages(draft, result, remaining=1, revisions=1)


@pytest.mark.parametrize('source,quote', [('context:0', '到了'), ('tool:0', '出发'),
                                          ('previous_checks:0', '出发'), ('context:1', '出发')])
def test_invalid_evidence_stops_after_retry(source, quote):
    client = Mock()
    client.chat.return_value = json.dumps(dict(checks=[check('好', source, quote)]))
    with pytest.raises(RuntimeError, match='连续两次无效'):
        review_information(dict(context=[dict(text='出发')]), ['好'], client, remaining=0, web_enabled=False)
    assert client.chat.call_count == 2


def test_malformed_review_retries_original_bubbles_without_copying_broken_json():
    client = Mock()
    rows = [check('一', 'context:0', '问题'), check('二', 'context:0', '问题', '重复提问')]
    client.chat.side_effect = ['{"checks":[{},{}],"decision":"accept"},{}]}', json.dumps(dict(checks=rows))]
    result = review_information(dict(context=[dict(text='问题')]), ['一', '二'], client,
                                remaining=0, web_enabled=False, clean_retry=True)
    first, retry = [call.args[0] for call in client.chat.call_args_list]
    assert len(retry) == 2 and retry[1] == first[1] and '共 2 项' in retry[0]['content']
    assert result['decision'] == 'revise'


def test_frozen_prompt_and_background_provenance_survive_retry():
    client = Mock()
    rows = [check('一', 'background:0', '背景'), check('二', 'self_profile:0', '档案')]
    client.chat.side_effect = ['not JSON', json.dumps(dict(checks=rows))]
    result = review_information(dict(context=[]), ['一', '二'], client, remaining=0, web_enabled=True,
                                people_material=[dict(text='背景')], self_profile_material=[dict(value='档案')],
                                previous_checks=[dict(decision='revise')], prompt='frozen')
    messages = client.chat.call_args.args[0]
    assert len(messages) == 4 and messages[0]['content'].startswith('frozen\n')
    data = json.loads(messages[1]['content'])
    assert data['previous_checks'] == [dict(decision='revise')] and not data['available_tools']
    assert result['decision'] == 'accept' and result['checks'] == rows


@pytest.mark.parametrize('result,status', [
    (dict(matches=[]), 'no_matches'),
    (dict(matches=[], fallback=dict(query='站台')), 'no_matches'),
    (dict(matches=[], error='OperationalError'), 'unavailable'),
])
def test_history_without_messages_cannot_be_cited(result, status):
    empty = dict(name='search_chat_history', arguments=dict(query='站台'), result=result)
    hit = dict(name='search_chat_history', result=dict(matches=[dict(messages=[dict(text='三号站台')])]))
    client = Mock()
    bad = check('三号', 'tool:0', '"matches": []')
    good = check('三号', 'tool:1', '三号站台')
    client.chat.side_effect = [json.dumps(dict(checks=[row])) for row in (bad, good)]
    reviewed = review_information(dict(context=[dict(text='哪个站台')]), ['三号'], client,
                                  remaining=0, web_enabled=False, tool_results=[empty, hit])
    assert reviewed['checks'] == [good]
    turns = client.chat.call_args.args[0]
    tools = json.loads(turns[1]['content'])['tool_results']
    assert tools[0] == dict(name='search_chat_history', arguments=empty['arguments'], status=status)
    assert tools[1]['source_id'] == 'tool:1'
    assert '不可引用' in turns[0]['content'] and '不可引用' in turns[-1]['content']
    assert 'source_id' not in empty and empty['result'] == result


def test_empty_history_can_still_require_revision_from_context():
    client = Mock()
    client.chat.return_value = json.dumps(dict(checks=[check('已到', 'context:0', '打算去', '仅是计划')]))
    reviewed = review_information(dict(context=[dict(text='打算去')]), ['已到'], client,
                                  remaining=1, web_enabled=False,
                                  tool_results=[dict(name='search_chat_history', result=dict(matches=[]))])
    assert reviewed['decision'] == 'revise'
    assert client.chat.call_count == 1


@pytest.mark.parametrize('quote', ['"matches": []', '站台'])
def test_repeated_invalid_history_quote_rejects_only_this_draft(quote):
    client = Mock()
    rows = [check('好', 'context:0', '出发'), check('到了', 'tool:1', quote)]
    client.chat.return_value = json.dumps(dict(checks=rows))
    with pytest.raises(DraftRejected, match='连续两次无效'):
        review_information(dict(context=[dict(text='出发')]), ['好', '到了'], client, remaining=0,
                           web_enabled=False, tool_results=[dict(name='search_wiki', result={}),
                               dict(name='search_chat_history', result=dict(matches=[], fallback=dict(query='站台')))])
    assert client.chat.call_count == 2


def test_strict_json_rejects_duplicate_checks_key_and_retries_cleanly():
    good = json.dumps(dict(checks=[check('已到', 'context:0', '出发')]), ensure_ascii=False)
    bad = good[:-1] + ',"checks":[]}'
    calls = []
    def chat(turns):
        calls.append([t['role'] for t in turns])
        return bad if len(calls) == 1 else good
    reviewed = review_information(dict(context=[dict(text='出发')]), ['已到'], Mock(), remaining=0,
                                  web_enabled=False, chat=chat, clean_retry=True, strict_json=True)
    assert reviewed['decision'] == 'accept'
    assert len(calls) == 2 and calls[1] == ['system', 'user']


def test_strict_json_structure_failure_uses_clean_retry_without_bad_assistant():
    good = json.dumps(dict(checks=[check('已到', 'context:0', '出发'), check('好', 'context:0', '出发')]), ensure_ascii=False)
    calls = []
    def chat(turns):
        calls.append(turns)
        return json.dumps(dict(checks=[check('已到', 'context:0', '出发')]), ensure_ascii=False)
    case = dict(context=[dict(text='出发')])
    with pytest.raises(DraftRejected):
        review_information(case, ['已到', '好'], Mock(), remaining=0, web_enabled=False,
                           chat=chat, clean_retry=True, strict_json=True)
    assert len(calls) == 2 and all(t['role'] != 'assistant' for t in calls[1])


@pytest.mark.parametrize('target,expected_calls', [(None, 1), ('context:0', 2)])
def test_web_title_alone_is_not_evidence_for_bound_target(target, expected_calls):
    result = dict(title='开放通知', excerpt='周一开放', document='周一开放，分馆除外')
    case = dict(context=[dict(text='分馆呢')], target=target)
    client = Mock()
    client.chat.side_effect = [json.dumps(dict(checks=[check('分馆除外', 'tool:0', quote)]))
                               for quote in ('开放通知', '分馆除外')]
    reviewed = review_information(case, ['分馆除外'], client, remaining=0, web_enabled=False,
                                  tool_results=[dict(name='web', result=result)], strict_json=True)
    assert client.chat.call_count == expected_calls
    assert reviewed['decision'] == 'accept'
