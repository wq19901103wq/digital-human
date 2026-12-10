"""Saved content-search diagnostics reconstruct admission without model calls."""
from copy import deepcopy
import json

import pytest

from src.infrastructure.config import sha256_file
from src.judge import wiki_search as search
from src.judge.diagnostics.identity_report import SavedAttribution, build_report
from src.judge.features import response_role_features as role, wiki_search_features as channel
from tests.judge.test_identity_features import case, layout, pair
from tests.judge.test_identity_background_features import background_pair
from tests.judge.test_identity_report import no_model_requests, save_case, save_experiment
from tests.judge.test_gbdt_judge import document
from tests.judge.test_wiki_search_features import config, observations, queries, search_pair
from tests.share.test_wiki_runtime_library import library_case


@pytest.fixture
def saved_search(tmp_path, case, search_pair):
    directory = tmp_path / 'experiments' / 'exp'
    directory.mkdir(parents=True)
    source = {**case, **search_pair.f.case}
    row, trace, path = save_case(directory, source, 1, False, True)
    op = trace['operations'][1]
    blind = op['events'][0]['data']['blind_case']
    blind['background'] = search_pair.obj.query(trace['case'])
    parsed = observations(blind, queries('山地马拉松', '工程师'))
    prefix = {key: deepcopy(parsed[key]) for key in ('base', 'response_role')}
    op['events'] = [op['events'][0],
        dict(kind='features', data=dict(valid=True, parsed=deepcopy(parsed['base']))),
        dict(kind='features', data=dict(valid=True, channel=role.CHANNEL, parsed=prefix)),
        dict(kind='features', data=dict(valid=True, channel=channel.CHANNEL, parsed=parsed)),
        dict(kind='features', data=dict(valid=True, parsed=deepcopy(parsed))), op['events'][-1]]
    path.write_text(json.dumps(trace))
    save_experiment(directory, [row])
    judge = tmp_path / 'judges' / 'j-test'
    judge.mkdir(parents=True)
    (judge / 'config.json').write_text(json.dumps(config()))
    search._sessions.clear()
    return directory, trace, path, judge


@pytest.mark.parametrize('expanded_role', [False, True])
def test_cold_report_rebuilds_case_and_records_people_and_events(saved_search, search_pair, expanded_role):
    directory, trace, path, judge = saved_search
    if expanded_role:
        events = trace['operations'][1]['events']
        events[2]['data']['parsed'] = deepcopy(events[3]['data']['parsed'])
        path.write_text(json.dumps(trace))
    count = len(search_pair.authenticated)
    report = build_report(directory)
    assert report['coverage']['saved_feature_pairs'] == 1
    assert report['paired']['all']['improved'] == 1
    assert not report['evidence_gaps']
    assert report['model_requests'] == 0
    assert search_pair.authenticated[count:] == [trace['case']]
    assert report['search_evidence']['candidate'] == dict(judge='j-test',
        config_sha256=sha256_file(judge / 'config.json'))
    entry = report['entries'][0]
    assert entry['wiki_queries'] == queries('山地马拉松', '工程师')
    assert {fact['kind'] for fact in entry['wiki_evidence']['facts']} == {'event', 'attribute'}
    assert search.FIELD not in entry['wiki_evidence']
    assert entry['candidate_ownership'] == {'status': 'not_applicable'}
    assert entry['identity']['human']['wiki_conflict']['states'] == ['not_applicable']


@pytest.mark.parametrize('corruption', ['handle', 'background', 'binding', 'channel',
                                      'prefix', 'expanded_role', 'base_as_role', 'override', 'reference'])
def test_bad_saved_evidence_remains_gap_without_changing_outcome(saved_search, corruption):
    directory, trace, path, judge = saved_search
    events = trace['operations'][1]['events']
    background = events[0]['data']['blind_case']['background']
    if corruption == 'handle':
        background[search.FIELD]['case']['input_cutoff']['timestamp'] += 1
    elif corruption == 'background':
        background['self_identity']['name'] = '伪造称呼'
    elif corruption in ('binding', 'channel'):
        cfg = config()
        if corruption == 'binding':
            cfg['wiki_search']['share_sha256'] = 'd' * 64
        else:
            cfg['feature_channel'] = role.CHANNEL
        (judge / 'config.json').write_text(json.dumps(cfg))
    elif corruption == 'prefix':
        events[2]['data']['parsed']['response_role']['option_A']['state'] = 'not_applicable'
    elif corruption == 'expanded_role':
        events[2]['data']['parsed'] = deepcopy(events[3]['data']['parsed'])
        events[2]['data']['parsed']['wiki_queries'] = queries('不同事件', '不同人物')
    elif corruption == 'base_as_role':
        events[2]['data']['parsed'] = deepcopy(events[3]['data']['parsed']['base'])
    elif corruption == 'override':
        events.append(dict(kind='ownership_features', data={}))
    else:
        spec = directory / 'spec.json'
        value = json.loads(spec.read_text())
        value['candidate_ref'] = '../j-test'
        spec.write_text(json.dumps(value))
    path.write_text(json.dumps(trace))
    report = build_report(directory)
    assert report['paired']['all']['improved'] == 1
    assert report['coverage']['saved_feature_pairs'] == 0
    assert len(report['evidence_gaps']) == 1


def test_search_attribution_groups_and_matches_saved_score(tmp_path, layout, search_pair):
    p = search_pair
    parsed = observations(p.blind, queries())
    assets = {'base_layout.json': layout, 'feature_channel.json': channel.channel_document(layout)}
    assets['scorer.json'] = document(len(assets['feature_channel.json']['feature_names']))
    for name, value in assets.items():
        (tmp_path / name).write_text(json.dumps(value))
    (tmp_path / 'config.json').write_text(json.dumps({**config(),
        'assets': {name: sha256_file(tmp_path / name) for name in assets}}))
    scorer = SavedAttribution(tmp_path)
    left, right = channel.option_vectors(scorer.layout, parsed, p.blind, p.metadata)
    probability = float(scorer.scorer.probability_a(left[None], right[None])[0])
    record = dict(features=parsed, blind=p.blind, metadata=p.metadata,
                  probability_a=probability, human_option='A')
    explanation = scorer.explain([record])[0]
    assert explanation['status'] == 'ok'
    assert set(explanation['families']) == {'base', 'response_role', 'wiki_conflict'}
    assert explanation['probability_error'] < 1e-5
    assert explanation['additive_error'] < 1e-5
    assert explanation['human_logit'] == pytest.approx(sum(explanation[name] for name in
        ('base_logit', 'response_role_logit', 'wiki_conflict_logit', 'bias_logit')))
    assert scorer.explain([{**record, 'probability_a': .99}])[0]['status'] == 'gap'
