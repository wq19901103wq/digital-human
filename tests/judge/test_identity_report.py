from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from src.infrastructure.config import sha256_file
from src.judge import corrected
from src.judge.diagnostics.identity_report import SavedAttribution, build_report, write_report
from src.judge.features import identity_refined_features as joint
from src.judge.features import identity_background_features
from src.judge.features import identity_group_features
from src.judge.features import identity_ownership_features
from src.judge.features import response_role_features as role
from src.judge.features import utterance_attribution_features as utterance
from scripts.evaluate_judge import cmd_identity_report
from test_corrected_judge import bundle, case, features
from test_identity_features import layout, pair
from test_identity_refined_features import observations, saved
from test_identity_background_features import identity_config, saved_background
from test_identity_ownership_features import observations as ownership_observations, saved as saved_ownership
from test_response_role_features import feature_observation as role_observations
from test_utterance_attribution_features import observations as utterance_observations
from test_ownership_report import verified_observation
from test_gbdt_judge import document


@pytest.fixture(autouse=True)
def no_model_requests(monkeypatch):
    def refuse(*args, **kwargs):
        pytest.fail('saved diagnostics must not request a model')
    monkeypatch.setattr(corrected.CodexJudgeClient, 'run', refuse)


def operation(source, branch, human, correct):
    generated = 'B' if human == 'A' else 'A'
    options = {human: source['human_reply'], generated: source['ai_replies']}
    blind, metadata = corrected.blind_case(source, options['A'], options['B'])
    parsed = observations(blind) if branch == 'candidate' else dict(
        option_A=features(), option_B=features())
    probability_human = .8 if correct else .2
    probability_a = probability_human if human == 'A' else 1 - probability_human
    data = dict(parsed=parsed, valid=True)
    if branch == 'candidate':
        data['channel'] = joint.CHANNEL
    return dict(kind='judge', branch=branch, round=0, status='ok',
        result=dict(identified_ai=correct), events=[
            dict(kind='blind_mapping', data=dict(human_option=human, candidate_option=generated,
                blind_case=blind, context_metadata=metadata)),
            dict(kind='features', data=data),
            dict(kind='features', data=dict(parsed=deepcopy(parsed), valid=True)),
            dict(kind='correction', data=dict(small_model_probability_a=probability_a,
                decision_policy='gbdt_only', identified_ai=correct,
                human_option='A' if probability_a >= .5 else 'B'))])


def save_case(directory, source, index, baseline, candidate, chat_type='group'):
    source = {**source, 'case_id': f'case-{index}', 'ai_replies': ['九点'], 'chat_type': chat_type}
    reference = f'{index:032x}'
    trace = dict(case_id=source['case_id'], case=source, status='ok', operations=[
        operation(source, 'baseline', 'B', baseline), operation(source, 'candidate', 'A', candidate)])
    (directory / 'traces').mkdir(exist_ok=True)
    path = directory / 'traces' / (reference + '.json')
    path.write_text(json.dumps(trace), encoding='utf-8')
    return dict(case_id=source['case_id'], trace_ref=reference, status='ok',
                baseline_correct=baseline, candidate_correct=candidate), trace, path


def save_experiment(directory, rows, reference='j-test'):
    (directory / 'spec.json').write_text(json.dumps(dict(kind='judge_eval', candidate_ref=reference,
        protocol=dict(flip_extra_rounds=0))), encoding='utf-8')
    (directory / 'cases.jsonl').write_text('\n'.join(json.dumps(row) for row in rows), encoding='utf-8')


def test_final_records_population_cohorts_and_read_only_output(tmp_path, case):
    rows = [dict(case_id='case-1', status='failed')]
    for index, (baseline, candidate) in enumerate(((True, False), (False, True),
                                                  (True, True), (False, False)), 1):
        rows.append(save_case(tmp_path, case, index, baseline, candidate)[0])
    rows.append(save_case(tmp_path, case, 5, True, True, 'private')[0])
    rows.append(dict(case_id='failed', status='failed'))
    save_experiment(tmp_path, rows)
    paths = [tmp_path / 'spec.json', tmp_path / 'cases.jsonl', *(tmp_path / 'traces').glob('*.json')]
    before = {path: sha256_file(path) for path in paths}
    report = build_report(tmp_path)
    assert report['retries'] == 1 and report['failed_cases'] == 1
    assert report['successful_cases'] == report['coverage']['saved_feature_pairs'] == 5
    group = report['paired']['group']
    assert group['total'] == 4 and group['net'] == 0
    assert all(group[name] == 1 for name in ('regressed', 'improved', 'both_correct', 'both_wrong'))
    assert report['paired']['private']['total'] == 1
    assert report['summaries']['group']['regressed']['both_insufficient_cases'] == 1
    assert report['summaries']['group']['regressed']['human_adverse_state_cases'] == 0
    assert not report['evidence_gaps']
    assert report['model_requests'] == 0 and not report['evaluation_started']
    assert not report['training_started'] and not report['adoption_changed']
    write_report(report, tmp_path / 'output')
    assert json.loads((tmp_path / 'output' / 'report.json').read_text())['paired'] == report['paired']
    assert 'case-1' in (tmp_path / 'output' / 'report.md').read_text()
    assert before == {path: sha256_file(path) for path in paths}


def test_origin_mapping_not_predicted_option_and_base_alignment(tmp_path, case):
    row, trace, path = save_case(tmp_path, case, 1, True, False)
    baseline, candidate = trace['operations']
    baseline['events'][1]['data']['parsed']['option_B'] = features(1)
    baseline['events'][2]['data']['parsed']['option_B'] = features(1)
    candidate['events'][1]['data']['parsed']['base']['option_A'] = features(2)
    candidate['events'][2]['data']['parsed']['base']['option_A'] = features(2)
    path.write_text(json.dumps(trace))
    save_experiment(tmp_path, [row])
    entry = build_report(tmp_path)['entries'][0]
    assert entry['replies']['human'] == ['八点']
    assert entry['replies']['generated'] == ['九点']
    assert entry['baseline_probability_human'] == pytest.approx(.8)
    assert entry['candidate_probability_human'] == pytest.approx(.2)
    assert entry['base_changes']['human']
    assert not entry['base_changes']['generated']
    assert all(change == dict(baseline=1, candidate=2) for change in entry['base_changes']['human'].values())


def test_background_channel_saved_features_are_covered(tmp_path, case):
    row, trace, path = save_case(tmp_path, case, 1, False, True)
    trace['operations'][1]['events'][1]['data']['channel'] = identity_background_features.CHANNEL
    path.write_text(json.dumps(trace))
    save_experiment(tmp_path, [row])
    report = build_report(tmp_path)
    assert report['coverage']['saved_feature_pairs'] == 1
    assert report['paired']['all']['improved'] == 1
    assert not report['evidence_gaps']


def test_background_baseline_and_group_candidate_saved_features_are_covered(tmp_path, case):
    row, trace, path = save_case(tmp_path, case, 1, False, True)
    baseline, candidate = trace['operations']
    blind = baseline['events'][0]['data']['blind_case']
    parsed = observations(blind)
    parsed['base']['option_B'] = features(1)
    baseline['events'][1]['data'].update(parsed=parsed, channel=identity_background_features.CHANNEL)
    baseline['events'][2]['data']['parsed'] = deepcopy(parsed)
    candidate['events'][1]['data']['channel'] = identity_group_features.CHANNEL
    path.write_text(json.dumps(trace))
    save_experiment(tmp_path, [row])
    report = build_report(tmp_path)
    assert report['coverage']['saved_feature_pairs'] == 1
    assert report['paired']['all']['improved'] == 1
    assert report['entries'][0]['base_changes']['human']
    assert not report['evidence_gaps']


def test_background_attribution_matches_saved_probability(saved_background, pair):
    _, directory = saved_background
    blind, metadata = pair
    attribution = SavedAttribution(directory)
    parsed = observations(blind)
    vectors = identity_background_features.option_vectors(attribution.layout, parsed, blind, metadata)
    probability = float(attribution.scorer.probability_a(vectors[0][None], vectors[1][None])[0])
    explanation = attribution.explain([dict(features=parsed, blind=blind, metadata=metadata,
        probability_a=probability, human_option='A')])[0]
    assert attribution.evidence['feature_channel'] == identity_background_features.CHANNEL
    assert explanation['status'] == 'ok'
    assert explanation['probability_error'] < 1e-5


@pytest.mark.parametrize('human', ['A', 'B'])
def test_ownership_states_covered_without_inventing_adverse_metrics(tmp_path, case, human):
    rows = []
    for index, (baseline, candidate) in enumerate(((True, False), (False, True)), 1):
        row, trace, path = save_case(tmp_path, case, index, baseline, candidate)
        trace['operations'][1] = operation(trace['case'], 'candidate', human, candidate)
        events = trace['operations'][1]['events']
        parsed = ownership_observations(events[0]['data']['blind_case'])
        parsed['identity']['option_' + human]['experience_domain']['state'] = 'shared'
        events[1]['data'].update(parsed=parsed, channel=identity_ownership_features.CHANNEL)
        events[2]['data']['parsed'] = deepcopy(parsed)
        path.write_text(json.dumps(trace))
        rows.append(row)
    save_experiment(tmp_path, rows)
    report = build_report(tmp_path)
    assert report['coverage']['saved_feature_pairs'] == 2
    assert not report['evidence_gaps']
    assert report['model_requests'] == 0
    assert report['paired']['all']['improved'] == report['paired']['all']['regressed'] == 1
    for cohort in ('regressed', 'improved', 'both_correct'):
        summary = report['summaries']['group'][cohort]
        assert set(summary['states']['human']) == set(identity_ownership_features.FEATURES)
        assert summary['human_adverse_state_cases'] is None
        assert summary['both_insufficient_cases'] is None
        assert summary['states']['human']['experience_domain']['shared'] == (cohort != 'both_correct')
    assert all(entry['identity']['human']['experience_domain']['state'] == 'shared'
               and entry['identity']['generated']['experience_domain']['state'] == 'unknown'
               for entry in report['entries'])
    write_report(report, tmp_path / 'output')
    markdown = (tmp_path / 'output' / 'report.md').read_text()
    assert 'case-1' in markdown and 'null（不适用）' in markdown
    assert '新增33维' not in markdown


def test_ownership_attribution_matches_frozen_score_and_additive_logit(saved_ownership, pair):
    _, directory = saved_ownership
    blind, metadata = pair
    attribution = SavedAttribution(directory)
    parsed = ownership_observations(blind)
    parsed['base']['option_B'] = features(1)
    parsed['identity']['option_A']['experience_domain']['state'] = 'shared'
    vectors = identity_ownership_features.option_vectors(attribution.layout, parsed, blind, metadata)
    probability = float(attribution.scorer.probability_a(vectors[0][None], vectors[1][None])[0])
    records = [dict(features=parsed, blind=blind, metadata=metadata,
                    probability_a=probability, human_option=human) for human in ('A', 'B')]
    explanations = attribution.explain(records)
    assert attribution.evidence['feature_channel'] == identity_ownership_features.CHANNEL
    for explanation in explanations:
        assert explanation['status'] == 'ok'
        assert explanation['probability_error'] < 1e-5
        assert explanation['additive_error'] < 1e-5
        assert set(explanation['families']) == {'base', *(
            'identity:' + name for name in identity_ownership_features.FEATURES)}
        assert explanation['human_logit'] == pytest.approx(explanation['base_logit']
            + explanation['identity_logit'] + explanation['bias_logit'])
    assert explanations[0]['human_logit'] == pytest.approx(-explanations[1]['human_logit'])
    records[0]['probability_a'] = .99 if probability < .5 else .01
    assert attribution.explain(records)[0]['status'] == 'gap'


@pytest.mark.parametrize('human', ['A', 'B'])
def test_tie_probability_uses_original_a_priority(tmp_path, case, human):
    row, trace, path = save_case(tmp_path, case, 1, True, human == 'A')
    trace['operations'][1] = operation(trace['case'], 'candidate', human, human == 'A')
    trace['operations'][1]['events'][-1]['data']['small_model_probability_a'] = .5
    path.write_text(json.dumps(trace))
    save_experiment(tmp_path, [row])
    report = build_report(tmp_path)
    assert report['entries'][0]['candidate_probability_human'] == .5
    assert not report['evidence_gaps']


@pytest.mark.parametrize('corruption', ['missing', 'conflict', 'mapping', 'reply', 'decision', 'channel', 'trace'])
def test_evidence_gaps_not_absent_states_or_changed_paired_counts(tmp_path, case, corruption):
    row, trace, path = save_case(tmp_path, case, 1, True, False)
    events = trace['operations'][1]['events']
    if corruption == 'missing':
        trace['operations'][1]['events'] = [event for event in events if event['kind'] != 'features']
    elif corruption == 'conflict':
        events[2]['data']['parsed']['base']['option_A'] = features(1)
    elif corruption == 'mapping':
        events[0]['data']['candidate_option'] = 'A'
    elif corruption == 'reply':
        events[0]['data']['blind_case']['option_A'] = ['不同回复']
    elif corruption == 'decision':
        events[-1]['data']['identified_ai'] = True
    elif corruption == 'channel':
        events[1]['data']['channel'] = 'identity_joint_v1'
    else:
        trace['case_id'] = 'wrong-case'
    path.write_text(json.dumps(trace))
    save_experiment(tmp_path, [row])
    report = build_report(tmp_path)
    assert report['paired']['all']['regressed'] == 1
    assert report['coverage']['saved_feature_pairs'] == 0
    assert report['paired']['group']['total'] == (0 if corruption == 'trace' else 1)
    assert report['summaries']['group']['regressed']['both_insufficient_cases'] == 0
    assert len(report['evidence_gaps']) == 1


def test_attribution_matches_frozen_score_and_additive_logit(saved, pair):
    _, directory = saved
    blind, metadata = pair
    attribution = SavedAttribution(directory)
    parsed = observations(blind)
    parsed['base']['option_B'] = features(1)
    vectors = joint.option_vectors(attribution.layout, parsed, blind, metadata)
    probability = float(attribution.scorer.probability_a(vectors[0][None], vectors[1][None])[0])
    records = [dict(features=parsed, blind=blind, metadata=metadata, probability_a=probability,
                    human_option=human) for human in ('A', 'B')]
    explanations = attribution.explain(records)
    assert all(value['status'] == 'ok' and value['probability_error'] < 1e-5
               and value['additive_error'] < 1e-5 for value in explanations)
    assert explanations[0]['human_logit'] == pytest.approx(-explanations[1]['human_logit'])
    for value in explanations:
        assert value['human_logit'] == pytest.approx(value['base_logit'] + value['identity_logit'] + value['bias_logit'])
    records[0]['probability_a'] = .99 if probability < .5 else .01
    assert attribution.explain(records)[0]['status'] == 'gap'


def test_attribution_rejects_nonadditive_or_invalid_values(saved, pair, monkeypatch):
    _, directory = saved
    blind, metadata = pair
    attribution = SavedAttribution(directory)
    record = dict(features=observations(blind), blind=blind, metadata=metadata,
                  probability_a=.5, human_option='A')
    predict = attribution.scorer._booster.predict
    def nonadditive(matrix, **kwargs):
        value = predict(matrix, **kwargs)
        if kwargs.get('pred_contribs'):
            value[0, 0] += 1
        return value
    monkeypatch.setattr(attribution.scorer._booster, 'predict', nonadditive)
    assert attribution.explain([record])[0]['status'] == 'gap'
    monkeypatch.setattr(attribution.scorer._booster, 'predict', lambda *args, **kwargs: np.array([np.nan]))
    with pytest.raises(ValueError, match='TreeSHAP'):
        attribution.explain([record])


@pytest.mark.parametrize('asset', ['base_layout.json', 'feature_channel.json', 'scorer.json'])
def test_attribution_rejects_changed_frozen_assets(saved, asset, tmp_path):
    _, directory = saved
    altered = tmp_path / 'altered'
    altered.mkdir()
    for name in ('config.json', 'base_layout.json', 'feature_channel.json', 'scorer.json'):
        (altered / name).write_bytes((directory / name).read_bytes())
    path = altered / asset
    path.write_text(path.read_text() + ' ')
    with pytest.raises(ValueError, match='asset binding'):
        SavedAttribution(altered)


def test_attribution_gaps_are_in_report_coverage(tmp_path, case, monkeypatch):
    row, _, _ = save_case(tmp_path, case, 1, True, False)
    save_experiment(tmp_path, [row])
    class MissingAttribution:
        def __init__(self, directory):
            self.evidence = {}
        def explain(self, observations):
            return [dict(status='gap', reason='saved probability differs') for _ in observations]
    monkeypatch.setattr('src.judge.diagnostics.identity_report.SavedAttribution', MissingAttribution)
    report = build_report(tmp_path, judge_directory=tmp_path / 'j-test')
    assert report['summaries']['group']['regressed']['attribution']['covered'] == 0
    assert report['evidence_gaps'][0]['stage'] == 'attribution'
    with pytest.raises(ValueError, match='experimental candidate'):
        build_report(tmp_path, judge_directory=tmp_path / 'wrong')


@pytest.mark.parametrize('target', ['experiments/other', 'judges/j-test'])
def test_cli_never_writes_source_roots(tmp_path, monkeypatch, target):
    monkeypatch.setattr('scripts.evaluate_judge.versions.PRIVATE', tmp_path)
    with pytest.raises(SystemExit, match='不得写入'):
        cmd_identity_report(SimpleNamespace(experiment='exp', output=tmp_path / target, attribution=False))


@pytest.mark.parametrize('experiment', ['../other', '/absolute', '.', '..', ''])
def test_cli_rejects_experiment_paths(experiment, tmp_path):
    with pytest.raises(SystemExit, match='实验 ID'):
        cmd_identity_report(SimpleNamespace(experiment=experiment, output=tmp_path / 'out', attribution=False))


def layered_features(op, channel, parsed=None):
    blind = op['events'][0]['data']['blind_case']
    if parsed is None:
        parsed = (utterance_observations(blind) if channel is utterance else role_observations(blind))
    prefix = {name: parsed[name] for name in ('base', 'response_role')}
    events = [dict(kind='features', data=dict(valid=True, parsed=deepcopy(parsed['base']))),
              dict(kind='features', data=dict(valid=True, parsed=deepcopy(prefix), channel=role.CHANNEL))]
    if channel is utterance:
        events.append(dict(kind='features', data=dict(valid=True, parsed=deepcopy(parsed), channel=channel.CHANNEL)))
    events.append(dict(kind='features', data=dict(valid=True, parsed=deepcopy(parsed))))
    op['events'] = [op['events'][0], *events, op['events'][-1]]


@pytest.mark.parametrize('human', ['A', 'B'])
def test_utterance_nested_features_multihot_and_origin_alignment(tmp_path, case, human):
    row, trace, path = save_case(tmp_path, case, 1, False, True)
    candidate = operation(trace['case'], 'candidate', human, True)
    blind = candidate['events'][0]['data']['blind_case']
    parsed = utterance_observations(blind)
    context = joint.build_input(blind)['context'][0]
    item = dict(reply_span=blind['option_' + human][0], source_span=context['text'],
        context_message_refs=[context['ref']], attributed_role='other', source_kind='direct',
        reason='合成言论观察', alternative_reading='')
    parsed['utterance_attribution']['option_' + human]['mentions'] = [
        item, {**item, 'source_kind': 'quoted_or_reported'}]
    layered_features(candidate, utterance, parsed)
    trace['operations'][1] = candidate
    path.write_text(json.dumps(trace))
    save_experiment(tmp_path, [row])
    report = build_report(tmp_path)
    assert not report['evidence_gaps']
    entry = report['entries'][0]
    expected = {'unknown', 'quoted_or_reported', f'source_{context["role"]}_attributed_other'}
    assert set(entry['identity']['human']['utterance_attribution']['states']) == expected
    summary = report['summaries']['group']['improved']
    assert summary['states']['human']['utterance_attribution'] == dict.fromkeys(expected, 1)
    assert summary['states']['generated']['utterance_attribution'] == {'not_applicable': 1}
    assert summary['human_adverse_state_cases'] is None
    assert summary['baseline_ownership']['observed'] == 0
    assert summary['baseline_ownership']['statuses'] == {'not_recorded': 1}
    assert entry['candidate_ownership'] == {'status': 'not_applicable'}
    write_report(report, tmp_path / 'out')


@pytest.mark.parametrize('level', ['base', 'role', 'final', 'unknown_channel'])
def test_nested_feature_conflicts_remain_gaps(tmp_path, case, level):
    row, trace, path = save_case(tmp_path, case, 1, False, True)
    op = trace['operations'][1]
    layered_features(op, utterance)
    if level == 'base':
        op['events'][1]['data']['parsed']['option_A'] = features(2)
    elif level == 'role':
        op['events'][2]['data']['parsed']['response_role']['option_A']['state'] = 'not_applicable'
    elif level == 'final':
        op['events'][4]['data']['parsed']['base']['option_A'] = features(2)
    else:
        op['events'][2]['data']['channel'] = 'unsupported'
    path.write_text(json.dumps(trace))
    save_experiment(tmp_path, [row])
    report = build_report(tmp_path)
    assert report['paired']['all']['improved'] == 1
    assert report['coverage']['saved_feature_pairs'] == 0
    assert len(report['evidence_gaps']) == 1


@pytest.mark.parametrize('corruption', [None, 'missing', 'probability', 'stages'])
def test_response_role_baseline_separates_verified_override(tmp_path, case, corruption):
    row, trace, path = save_case(tmp_path, case, 1, False, True)
    baseline = verified_observation('confirmed')
    mapping = baseline['events'][0]['data']
    blind = mapping['blind_case']
    trace['case'].update(human_reply=blind['option_A'], ai_replies=blind['option_B'])
    mapping.update(candidate_option='B', context_metadata={'source_chat_id': trace['case']['source_chat_id']})
    final = baseline['events'][1]['data']['decision']['probability_a']
    ownership_events = baseline['events'][1:]
    baseline.update(kind='judge', branch='baseline', round=0, status='ok')
    baseline['events'] = [baseline['events'][0], dict(kind='correction', data=dict(
        decision_policy='gbdt_only', small_model_probability_a=final,
        human_option='A' if final >= .5 else 'B', identified_ai=False))]
    layered_features(baseline, role)
    baseline['events'].extend(ownership_events)
    if corruption == 'missing':
        baseline['events'] = [event for event in baseline['events'] if event['kind'] != 'ownership_features']
    elif corruption == 'probability':
        baseline['events'][4]['data']['small_model_probability_a'] = .1
    elif corruption == 'stages':
        baseline['events'].pop()
    candidate = operation(trace['case'], 'candidate', 'B', True)
    layered_features(candidate, utterance)
    trace['operations'] = [baseline, candidate]
    path.write_text(json.dumps(trace))
    save_experiment(tmp_path, [row])
    report = build_report(tmp_path)
    if corruption:
        assert report['coverage']['saved_feature_pairs'] == 0
        assert len(report['evidence_gaps']) == 1
    else:
        assert not report['evidence_gaps']
        saved = report['entries'][0]['baseline_ownership']
        assert saved['base_probability_human'] == .8
        assert saved['triggered'] and saved['harmed'] and not saved['helped']
        assert report['summaries']['group']['improved']['baseline_ownership']['harmed'] == 1


@pytest.mark.parametrize('channel', [role, utterance])
def test_role_and_utterance_attribution_grouping(tmp_path, layout, pair, channel):
    blind, metadata = pair
    parsed = (utterance_observations(blind) if channel is utterance else role_observations(blind))
    parsed['base']['option_B'] = features(1)
    assets = {'base_layout.json': layout, 'feature_channel.json': channel.channel_document(layout)}
    assets['scorer.json'] = document(len(assets['feature_channel.json']['feature_names']))
    for name, value in assets.items():
        (tmp_path / name).write_text(json.dumps(value))
    (tmp_path / 'config.json').write_text(json.dumps(dict(feature_channel=channel.CHANNEL,
        decision_policy='gbdt_only', assets={name: sha256_file(tmp_path / name) for name in assets})))
    attribution = SavedAttribution(tmp_path)
    left, right = channel.option_vectors(attribution.layout, parsed, blind, metadata)
    probability = float(attribution.scorer.probability_a(left[None], right[None])[0])
    explanation = attribution.explain([dict(features=parsed, blind=blind, metadata=metadata,
        probability_a=probability, human_option='A')])[0]
    assert explanation['status'] == 'ok'
    assert set(explanation['families']) == {'base', 'response_role', *(
        ['utterance_attribution'] if channel is utterance else [])}
    assert explanation['identity_logit'] == 0
    assert explanation['human_logit'] == pytest.approx(sum(explanation[name] for name in (
        'base_logit', 'identity_logit', 'response_role_logit', 'utterance_attribution_logit', 'bias_logit')))
