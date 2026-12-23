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
