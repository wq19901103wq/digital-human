"""Account-bound brief profiles use the same historical admission as Wiki search."""
from copy import deepcopy

import pytest

from src.data.history.sources import Message
from src.share.knowledge_view import compact
from tests.share.test_wiki_runtime_library import (
    library_case, open_library, mixed_person, add_self_address,
)


def add_self_fact(f):
    add_self_address(f)
    fact = dict(f.data['attributes'][0], id='self-job', subject_id='self',
                value='设计师', evidence_refs=['own'])
    f.data['attributes'].append(fact)
    return fact


def test_self_profile_keeps_only_own_basic_facts_with_history(library_case):
    f = library_case
    fact = add_self_fact(f)
    f.data['attributes'].append(dict(fact, id='education', field='education',
                                    value='本科', polarity='affirmed'))
    result = open_library(f).self_profile(f.case)
    assert {r['value'] for r in result['records']} == {'设计师', '本科'}
    own = next(r for r in result['records'] if r['field'] == 'job')
    assert own['polarity'] == 'negated' and own['time_scope'] == '当时'
    assert own['first_observed_at'] == own['last_observed_at'] == 70
    assert {e['message_id'] for sources in result['sources'] for e in sources} == {'own'}
    assert '工程师' not in compact(result)


@pytest.mark.parametrize('reason', ['future', 'same_second', 'answer', 'heldout',
    'wrong_hash', 'wrong_sender', 'wrong_self', 'scope_case', 'ambiguous', 'other_subject', 'nonbasic'])
def test_self_profile_uses_existing_admission_without_identity_guessing(library_case, reason):
    f = library_case
    fact = add_self_fact(f)
    if reason in {'future', 'same_second'}:
        f.case['input_cutoff']['timestamp'] = 69 if reason == 'future' else 70
    elif reason == 'answer':
        f.case['reply_message_ids'].append('own')
    elif reason == 'heldout':
        f.case['history_excluded_chat_ids'].append(f.case['source_span']['chat_id'])
    elif reason.startswith('wrong_'):
        field = {'wrong_hash': 'sha256', 'wrong_sender': 'sender_id', 'wrong_self': 'is_self'}[reason]
        f.data['evidence']['own'][field] = False if reason == 'wrong_self' else 'different'
    elif reason == 'scope_case':
        fact['scope_case_id'] = 'c'
    elif reason == 'ambiguous':
        f.data['entities'][-1]['identity_status'] = 'unresolved'
    elif reason == 'other_subject':
        fact['subject_id'] = 'peer'
    elif reason == 'nonbasic':
        fact['field'] = 'communication_style'
    assert open_library(f).self_profile(f.case)['records'] == []


def test_self_profile_budget_and_future_observations_do_not_leak(library_case):
    f = library_case
    fact = add_self_fact(f)
    for index in range(10):
        f.data['attributes'].append(dict(fact, id=str(index), value=str(index) + '历史工作' * 100))
    before = open_library(f).self_profile(f.case)
    assert 1 < len(before['records']) < before['matched_facts']
    assert len(compact(before['records'])) <= 4000
    chat = f.case['source_span']['chat_id']
    f.sources.chats[chat].append(Message('未来称呼', '未来资料', True, 120, 'future-own',
        'group', 'room', 'room', {'sender_id': 'self'}))
    f.data['evidence']['late-own'] = dict(f.data['evidence']['own'], message_id='future-own', timestamp=120)
    f.data['entities'][-1].update(label='未来称呼', evidence_refs=['own', 'late-own'])
    f.data['attributes'].append(dict(fact, id='future', value='未来职业', evidence_refs=['late-own']))
    assert open_library(f).self_profile(f.case) == before


def test_profile_preserves_owner_negation_time_and_recovers_early_name(library_case):
    f = library_case
    mixed_person(f)
    result = open_library(f).participant_profiles(f.case)
    assert len(result['records']) == 1
    profile = result['records'][0]
    assert profile['name_in_chat'] == '小李' and profile['role'] == '其他人'
    fact = profile['facts'][0]
    assert (fact['field'], fact['value'], fact['polarity'], fact['mode'], fact['time_scope']) == (
        'job', '工程师', 'negated', 'self_report', '当时')
    assert fact['first_observed_at'] == fact['last_observed_at'] == 80
    assert {e['message_id'] for group in result['sources'] for sources in group for e in sources} == {'past'}
    assert all(text not in compact(result) for text in ('未来称呼', '未来别名', 'SECRET_ANSWER'))


@pytest.mark.parametrize('reason', ['future', 'same_second', 'answer', 'heldout',
    'wrong_hash', 'wrong_sender', 'wrong_self', 'scope_case', 'ambiguous', 'not_visible',
    'same_name', 'own_fact', 'other_subject', 'nonbasic'])
def test_profiles_do_not_bypass_admission_or_guess_identity(
        library_case, reason):
    f = library_case
    chat = f.case['source_span']['chat_id']
    f.sources.chats[chat][0] = f.sources.chats[chat][0]._replace(text='我的工作是工程师')
    evidence, fact, person = f.data['evidence']['e'], f.data['attributes'][0], f.data['entities'][0]
    if reason in {'future', 'same_second'}:
        f.case['input_cutoff']['timestamp'] = 79 if reason == 'future' else 80
    elif reason == 'answer':
        f.case['reply_message_ids'].append('past')
    elif reason == 'heldout':
        f.case['history_excluded_chat_ids'].append(f.case['source_span']['chat_id'])
    elif reason == 'wrong_hash':
        evidence['sha256'] = 'wrong'
    elif reason == 'wrong_sender':
        evidence['sender_id'] = 'someone_else'
    elif reason == 'wrong_self':
        evidence['is_self'] = True
    elif reason == 'scope_case':
        fact['scope_case_id'] = 'c'
    elif reason == 'ambiguous':
        person['identity_status'] = 'unresolved'
    elif reason == 'not_visible':
        f.case['source_span']['start'] = 1
    elif reason == 'same_name':
        f.sources.chats[f.case['source_span']['chat_id']].append(Message(
            '小李', '同名但不同账号', False, 90, 'another', 'group', 'room', 'room',
            {'sender_id': 'another'}))
        f.case['source_span']['reply_start'] = 2
    elif reason == 'own_fact':
        person['account'] = 'self'
    elif reason == 'other_subject':
        fact['subject_id'] = 'missing'
    elif reason == 'nonbasic':
        fact['field'] = 'communication_style'
    assert open_library(f).participant_profiles(f.case)['records'] == []


def test_profiles_are_bounded_and_future_data_cannot_change_selection(library_case):
    f = library_case
    initial = deepcopy(f.data['attributes'][0])
    for index, field in enumerate(('occupation', 'education', 'residence', 'age')):
        f.data['attributes'].append(dict(initial, id=str(index), field=field, value='有来源的资料' * 75))
    before = open_library(f).participant_profiles(f.case)
    assert 1 < len(before['records'][0]['facts']) <= 3
    assert len(compact(before['records'])) <= 4000 and before['omitted'] > 0
    mixed_person(f)
    f.data['attributes'].append(dict(initial, id='future', value='未来职业',
                                    evidence_refs=['late'], last_observed_at=100000))
    after = open_library(f).participant_profiles(f.case)
    assert after == before


def test_profiles_choose_latest_prior_observation_per_field(library_case):
    f = library_case
    chat = f.case['source_span']['chat_id']
    f.sources.chats[chat].append(Message('小李', '现在是工程师', False, 90, 'new',
                                       'group', 'room', 'room', {'sender_id': 'peer'}))
    f.data['evidence']['new'] = dict(f.data['evidence']['e'], message_id='new', timestamp=90)
    f.data['attributes'].append(dict(f.data['attributes'][0], id='new-job', polarity='affirmed',
                                    time_scope='后来', evidence_refs=['new']))
    result = open_library(f).participant_profiles(f.case)
    facts = result['records'][0]['facts']
    assert len(facts) == 1 and facts[0]['polarity'] == 'affirmed'
    assert facts[0]['last_observed_at'] == 90 and facts[0]['time_scope'] == '后来'


@pytest.mark.parametrize('text', [
    '我今天不加班', '我希望他去某公司', '小李和小张的公司怎么样', '没出发吧',
])
@pytest.mark.parametrize('changes', [
    {}, {'mode': 'reported'}, {'polarity': 'uncertain'},
    {'field': 'hometown', 'value': '居住在某小区附近'},
])
def test_admitted_profiles_are_not_removed_by_topic_or_word_rules(library_case, text, changes):
    f = library_case
    chat = f.case['source_span']['chat_id']
    f.sources.chats[chat].append(Message('小张', text, False, 90, 'turn',
        'group', 'room', 'room', {'sender_id': 'another'}))
    f.case['source_span']['reply_start'] = 2
    f.data['attributes'][0].update(changes)
    result = open_library(f).participant_profiles(f.case)
    profile, = result['records']
    fact, = profile['facts']
    assert profile['name_in_chat'] == '小李'
    for field in ('field', 'value', 'polarity', 'mode', 'time_scope'):
        assert fact[field] == f.data['attributes'][0][field]
