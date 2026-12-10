"""Content queries keep evidence symmetric, admitted and separate from verdicts."""
from collections import OrderedDict
from copy import deepcopy
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from src.infrastructure.config import ConfigError
from src.iteration import versions
from src.judge import codex_transport, wiki_search as search
from src.judge.features import response_role_features as role, wiki_search_features as channel
from src.judge.judge import build_judge
from src.judge.scoring import wiki_search_runtime as runtime
from tests.judge.test_identity_features import bundle, case, layout, make_layout, pair
from tests.judge.test_identity_background_features import background_pair
from tests.judge.test_gbdt_judge import document
from tests.judge.test_response_role_features import offline_clients, feature_observation
from tests.judge.test_wiki_conflict_features import config as wiki_config
from tests.share.test_wiki_runtime_library import library_case, admit_fixture


def config():
    return {**wiki_config(), 'feature_channel': channel.CHANNEL,
            'wiki_search': dict(policy=search.POLICY, share_ref='s-0006', share_sha256='c' * 64)}


def queries(a='山地马拉松', b=None):
    return {option: ([] if value is None else [dict(name='search_wiki',
             arguments=dict(query=value, top_k=3))])
            for option, value in zip(('option_A', 'option_B'), (a, b))}


@pytest.fixture
def search_pair(library_case, background_pair, monkeypatch):
    f = library_case
    f.data['events'] = [dict(id='race', event_type='比赛', description='山地马拉松完赛',
        participants=[dict(entity_id='peer', role='参与者')], mode='self_report',
        polarity='affirmed', time_scope='当时', evidence_refs=['e'])]
    f.path.write_text(json.dumps(f.payload))
    def initialize(self, cfg):
        self.policy, self.sources = cfg['background'], f.sources
    authenticated = []
    def background_query(self, case):
        authenticated.append(deepcopy(case))
        return deepcopy(background_pair[0]['background'])
    monkeypatch.setattr(search, '_sessions', OrderedDict())
    monkeypatch.setattr(search.Background, '__init__', initialize)
    monkeypatch.setattr(search.Background, 'check', lambda self: None)
    monkeypatch.setattr(search.Background, 'query', background_query)
    monkeypatch.setattr(search.shares, 'validate_binding', lambda cfg: {'dir': f.path.parent.parent})
    monkeypatch.setattr(search, 'require_library', admit_fixture)
    obj = search.SearchBackground(config())
    blind = deepcopy(background_pair[0])
    blind['background'] = obj.query(f.case)
    return SimpleNamespace(f=f, obj=obj, blind=blind, metadata=background_pair[1],
                           authenticated=authenticated)


def observations(blind, calls=None):
    return {**feature_observation(search.original_blind(blind)),
        'wiki_queries': calls or queries(None, None),
        'wiki_conflict': {'option_A': {'claims': []}, 'option_B': {'claims': []}}}


def test_event_query_needs_no_name_and_both_options_share_union(search_pair):
    p = search_pair
    result = search.search(p.blind, dict(query='山地马拉松', top_k=3))
    assert result['results'][0]['card']['facts'][0]['kind'] == 'event'
    assert p.authenticated == [p.f.case]  # Full case is authenticated before projection.
    assert 'human_reply' not in p.blind['background'][search.FIELD]['case']
    left = search.evidence_blind(p.blind, queries('山地马拉松', '工程师'))
    right = search.evidence_blind(p.blind, queries('工程师', '山地马拉松'))
    assert {f['ref'] for f in left['background']['facts']} == {f['ref'] for f in right['background']['facts']}
    assert {f['kind'] for f in left['background']['facts']} == {'event', 'attribute'}
    assert search.FIELD not in left['background']
    assert 'SECRET_ANSWER' not in json.dumps(left)


@pytest.mark.parametrize('boundary', ['future', 'same_second', 'answer', 'excluded'])
def test_content_search_respects_each_case_boundary(search_pair, boundary):
    p = search_pair
    case = deepcopy(p.f.case)
    if boundary in ('future', 'same_second'):
        case['input_cutoff']['timestamp'] = 79 if boundary == 'future' else 80
    elif boundary == 'answer':
        case['reply_message_ids'].append('past')
    else:
        case['history_excluded_chat_ids'].append(case['source_span']['chat_id'])
    allowed = search.search(p.blind, dict(query='山地马拉松', top_k=3))
    changed = {**p.blind, 'background': p.obj.query(case)}
    assert allowed['results']
    assert search.search(changed, dict(query='山地马拉松', top_k=3))['results'] == []
    assert channel.prompt_for(p.blind) != channel.prompt_for(changed)
    assert channel.observer_prompt(p.blind, search.original_blind(p.blind)) != channel.observer_prompt(
        changed, search.original_blind(changed))


def test_unknown_empty_queries_and_forged_handles_fail_closed(search_pair):
    p = search_pair
    assert search.search(p.blind, dict(query='未记载信息', top_k=3))['results'] == []
    assert search.evidence_blind(p.blind, queries(None, None)) == search.original_blind(p.blind)
    forged = deepcopy(p.blind)
    forged['background'][search.FIELD]['case']['input_cutoff']['timestamp'] += 1
    with pytest.raises(ConfigError):
        search.evidence_blind(forged, queries(None, None))
    search._sessions.clear()
    with pytest.raises(ConfigError):
        channel.parse_response(json.dumps(observations(p.blind)), p.blind)


def test_library_change_and_wrong_account_are_rejected(search_pair):
    p = search_pair
    bad = deepcopy(p.f.case)
    bad['source_span']['chat_id'] = 'group:other:room'
    with pytest.raises(ConfigError):
        p.obj.query(bad)
    search.search(p.blind, dict(query='山地马拉松', top_k=3))
    p.f.path.write_text(p.f.path.read_text() + ' ')
    with pytest.raises(ConfigError):
        search.search(p.blind, dict(query='山地马拉松', top_k=3))


def test_sessions_share_admission_and_survive_eviction_reentry(search_pair):
    p = search_pair
    other = search.SearchBackground(config())
    assert other.permits is p.obj.permits
    for n in range(9):
        search.SearchBackground({**config(), 'wiki_search': {**config()['wiki_search'],
            'share_sha256': f'{n:064x}'}})
    assert p.obj.session_id not in search._sessions
    fresh = search.SearchBackground(config())
    changed = {**p.f.case, 'case_id': 'another'}
    second = {**p.blind, 'background': fresh.query(changed)}
    p.obj.query(p.f.case)
    for blind in (p.blind, second):
        assert search.search(blind, dict(query='山地马拉松', top_k=3))['results']


def test_duplicate_local_ids_remain_separate_people(search_pair):
    p = search_pair
    other = deepcopy(p.f.data)
    other['entities'][0]['label'] = '另一名字'
    other['attributes'][0]['value'] = '设计师'
    p.f.payload['pages'].append(dict(id='another-page', knowledge=other))
    p.f.path.write_text(json.dumps(p.f.payload))
    obj = search.SearchBackground(config())
    blind = {**p.blind, 'background': obj.query(p.f.case)}
    evidence = search.evidence_blind(blind, queries('工程师', '设计师'))
    facts = evidence['background']['facts']
    assert len(facts) == 2 and len({f['ref'] for f in facts}) == 2
    assert len({f['subject_id'] for f in facts}) == 2
    identities = {x['id']: x for x in evidence['background']['identities']}
    assert {identities[f['subject_id']]['name'] for f in facts} == {'小李', '另一名字'}


def test_original_requests_prefix_and_hidden_metadata_are_preserved(search_pair):
    p = search_pair
    p.blind.update(human_option='SECRET_LABEL', human_reply=['SECRET_REPLY'], case_id='SECRET_CASE')
    features = observations(p.blind, queries())
    parts = channel.request_parts(p.blind, features)
    original = search.original_blind(p.blind)
    for name, part in role.request_parts(original, features).items():
        assert {k: v for k, v in parts[name].items() if k != 'parser'} == {
            k: v for k, v in part.items() if k != 'parser'}
    for part in parts.values():
        text = json.dumps({k: v for k, v in part.items() if k != 'parser'})
        assert all(s not in text for s in ('SECRET_LABEL', 'SECRET_REPLY', 'SECRET_CASE',
                                          'SECRET_ANSWER', 'reply_message_ids', '_wiki_search'))
    model = channel.load_layout(make_layout((p.blind, p.metadata)))
    before = role.option_vectors(model, {k: features[k] for k in ('base', 'response_role')}, original, p.metadata)
    after = channel.option_vectors(model, features, p.blind, p.metadata)
    for old, new in zip(before, after):
        np.testing.assert_array_equal(old, new[:-4])
        np.testing.assert_array_equal(new[-4:], [1, 0, 0, 0])


def test_extract_executes_four_observations_and_no_verdict(search_pair):
    p = search_pair
    features = observations(p.blind, queries())
    parts, calls = channel.request_parts(p.blind, features), []
    class Client:
        def run(self, prompt, schema):
            name = tuple(parts)[len(calls)]
            assert (prompt, schema) == (parts[name]['prompt'], parts[name]['schema'])
            calls.append(name)
            return json.dumps(features[name])
    assert channel.extract(Client(), p.blind) == features
    assert calls == ['base', 'response_role', 'wiki_queries', 'wiki_conflict']


@pytest.mark.parametrize('call', [dict(name='other', arguments=dict(query='事件', top_k=3)),
    dict(name='search_wiki', arguments=dict(query='', top_k=3)),
    dict(name='search_wiki', arguments=dict(query='事件', top_k=True)),
    dict(name='search_wiki', arguments=dict(query='事件', top_k=6))])
def test_planner_accepts_only_bounded_content_queries(call):
    with pytest.raises(ValueError):
        channel.parse_queries(json.dumps(dict(option_A=[call], option_B=[])))


def test_factory_has_only_gbdt_decision(bundle, layout, search_pair, case, monkeypatch):
    original, directory = bundle
    assets = {'prompt.md': channel.prompt_template().encode(),
        'base_layout.json': json.dumps(layout).encode(),
        'feature_channel.json': json.dumps(channel.channel_document(layout)).encode(),
        'scorer.json': json.dumps(document(len(layout['feature_names']) + 8)).encode()}
    cfg = {**config(), 'runtime_sha256': original['runtime_sha256'],
        'feature_llm': {'provider': 'codex_cli', 'model': 'test'},
        'prompt_sha256': hashlib.sha256(assets['prompt.md']).hexdigest(),
        'assets': {n: hashlib.sha256(v).hexdigest() for n, v in assets.items() if n != 'prompt.md'}}
    ref = versions.create_judge_version(cfg, {}, root=directory.parent, assets=assets)
    monkeypatch.setattr(search.shares, 'require_runtime', lambda *a, **kw: None)
    monkeypatch.setattr(codex_transport, 'install', lambda: None)
    monkeypatch.setattr(runtime, 'SearchBackground', lambda cfg: SimpleNamespace(
        check=lambda: None, query=lambda case: search_pair.blind['background']))
    monkeypatch.setattr(runtime, 'CodexJudgeClient', lambda cfg: SimpleNamespace(cache_identity=lambda: cfg))
    monkeypatch.setattr(channel, 'extract', lambda client, blind, guard: observations(blind))
    judge = build_judge({}, {'config': cfg, 'dir': directory.parent / ref})
    predictions = []
    monkeypatch.setattr(judge.scorer, 'probability_a', lambda a, b: predictions.append((a, b)) or np.array([.73]))
    judge.is_ai(case, ['生成的回复'])
    assert isinstance(judge, runtime.WikiSearchGBDTJudge)
    assert len(predictions) == 1 and not hasattr(judge, 'judge_client')
