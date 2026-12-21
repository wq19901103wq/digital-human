"""Quote identity uses source IDs and both prior messages, never name similarity."""
from copy import deepcopy

import pytest

from src.data.history.sources import Message
from src.share.memory.wiki_library import WikiLibrary
from tests.share.test_wiki_runtime_library import library_case, admit_fixture  # noqa: F401


def add_quote(f, account='self', term='可靠昵称', *, suffix='', timestamp=90):
    chat = f.case['source_span']['chat_id']
    original = Message('小王' if account == 'self' else '小李', '原话' + suffix,
        account == 'self', timestamp - 20, 'original' + suffix, 'group', 'room', 'room',
        dict(sender_id=account, id='platform:123' + suffix, kind='text'))
    quote = Message('引用者', '[引用 ' + term + '：原话] 接话', False, timestamp,
        'quote' + suffix, 'group', 'room', 'room', dict(sender_id='quoter', kind='quote',
        quote=dict(replyToMessageId='123' + suffix, quotedSender=term, quotedContent=original.text)))
    f.sources.chats[chat].extend([original, quote])
    f.sources.chats[chat].sort(key=lambda row: row.timestamp)
    f.case['source_span']['reply_start'] = len(f.sources.chats[chat])
    return original, quote


def open_quotes(f):
    return WikiLibrary(admit_fixture(f.path), f.sources, 'self', include_quote_addresses=True)


def replace_message(f, message, **fields):
    rows = f.sources.chats[f.case['source_span']['chat_id']]
    rows[rows.index(message)] = message._replace(**fields)


def test_quote_id_resolves_owner_and_keeps_search_and_v4_unchanged(library_case):
    f = library_case
    add_quote(f)
    old = WikiLibrary(admit_fixture(f.path), f.sources, 'self')
    obj = open_quotes(f)
    assert old.self_addresses(f.case)['records'] == []
    result = obj.self_addresses(f.case)
    assert [row['term'] for row in result['records']] == ['可靠昵称']
    assert result['records'][0]['used_by'] == '引用者'
    assert {e['message_id'] for e in result['sources'][0]} == {'original', 'quote'}
    assert obj.search(f.case, '工程师') == old.search(f.case, '工程师')
    assert obj.search(f.case, '可靠昵称')['results'] == []


@pytest.mark.parametrize('reason', ['future', 'same_second', 'quote_answer', 'target_answer',
    'heldout', 'wrong_id', 'wrong_text', 'system_target', 'system_quote', 'wrong_self',
    'missing_sender', 'duplicate_id', 'other_chat', 'same_name_other_owner'])
def test_quote_admission_requires_both_exact_allowed_sources(library_case, reason):
    f = library_case
    original, quote = add_quote(f)
    event = deepcopy(quote.event)
    if reason in {'future', 'same_second'}:
        f.case['input_cutoff']['timestamp'] = 89 if reason == 'future' else 90
    elif reason in {'quote_answer', 'target_answer'}:
        f.case['reply_message_ids'].append('quote' if reason == 'quote_answer' else 'original')
    elif reason == 'heldout':
        f.case['history_excluded_chat_ids'].append(f.case['source_span']['chat_id'])
    elif reason == 'wrong_id':
        event['quote']['replyToMessageId'] = 'unseen'
    elif reason == 'wrong_text':
        event['quote']['quotedContent'] = '别人的话'
    elif reason == 'system_quote':
        event['kind'] = 'system'
    elif reason == 'missing_sender':
        event.pop('sender_id')
    elif reason == 'system_target':
        replace_message(f, original, event=dict(original.event, kind='system'))
    elif reason == 'wrong_self':
        replace_message(f, original, is_self=False)
    elif reason == 'duplicate_id':
        rows = f.sources.chats[f.case['source_span']['chat_id']]
        rows.insert(1, original._replace(message_id='duplicate', timestamp=75))
    elif reason == 'other_chat':
        rows = f.sources.chats[f.case['source_span']['chat_id']]
        rows.remove(original)
        f.sources.chats['group:self:another'] = [original]
    else:
        add_quote(f, 'peer', suffix='2', timestamp=95)
    replace_message(f, quote, event=event)
    assert open_quotes(f).self_addresses(f.case)['records'] == []


def test_later_duplicate_and_later_same_name_cannot_erase_prior_mapping(library_case):
    f = library_case
    original, _ = add_quote(f)
    expected = open_quotes(f).self_addresses(f.case)
    f.sources.chats[f.case['source_span']['chat_id']].append(
        original._replace(message_id='later-duplicate', timestamp=120))
    add_quote(f, 'peer', suffix='future', timestamp=140)
    assert open_quotes(f).self_addresses(f.case) == expected


def test_repeated_quotes_deduplicate_after_admission(library_case):
    f = library_case
    _, quote = add_quote(f)
    f.sources.chats[f.case['source_span']['chat_id']].append(
        quote._replace(message_id='repeat', timestamp=95))
    obj = open_quotes(f)
    result = obj.self_addresses(f.case)
    assert len(result['records']) == 1 and result['records'][0]['last_observed_at'] == 95
    result = obj.self_addresses(dict(f.case, input_cutoff=dict(timestamp=95)))
    assert result['records'][0]['last_observed_at'] == 90


def test_participant_names_are_current_other_accounts_not_the_quoter(library_case):
    f = library_case
    add_quote(f, 'peer', '示例同事')
    obj = open_quotes(f)
    result = obj.identity_addresses(f.case, include_participants=True)
    assert result['self']['records'] == []
    assert [(r['name_in_chat'], r['term'], r['role']) for r in result['participants']['records']] == [
        ('小李', '示例同事', '其他人')]
    assert obj.identity_addresses(f.case)['participants']['records'] == []
    # The current context contains only the quoting participant, not the owner.
    case = dict(f.case, source_span=dict(f.case['source_span'], start=2, reply_start=3))
    assert obj.identity_addresses(case, include_participants=True)['participants']['records'] == []


def test_participant_historical_names_keep_exclusion_and_ambiguous_names(library_case):
    f = library_case
    original, _ = add_quote(f, 'peer', '示例同事')
    excluded = dict(f.case, history_excluded_chat_ids=[f.case['source_span']['chat_id']])
    assert open_quotes(f).identity_addresses(excluded, include_participants=True)['participants']['records'] == []
    f.sources.chats[f.case['source_span']['chat_id']].append(original._replace(
        message_id='same-label', timestamp=96, event=dict(sender_id='different')))
    f.case['source_span']['reply_start'] += 1
    assert open_quotes(f).identity_addresses(f.case, include_participants=True)['participants']['records'] == []
