from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from src.infrastructure.config import ConfigError, sha256_file
from src.infrastructure.storage import read_json, write_json
from src.iteration import feature_drift as drift, identity_ablation as ablation, versions
from src.judge.gbdt import GBDTScorer
from src.judge.scoring import ownership
from scripts.evaluate_judge import cmd_feature_drift
from test_identity_ablation import prepared, refined_study, study, case, layout, pair
from test_gbdt_judge import document


@pytest.fixture
def saved_cross(prepared, monkeypatch):
    judge = versions.PRIVATE / 'judges' / 'j-0035'
    correction = dict(selected_model_name='symmetric_logistic_refined_boolean_crosses',
        feature_system=dict(context_schema=prepared.layout['context_schema']),
        final_model=dict(model='LogisticRegression', fit_intercept=False,
            feature_names=prepared.layout['feature_names'], coefficients=[0.] * 352, input_feature_count=352))
    write_json(judge / 'correction.json', correction)
    write_json(judge / 'scorer.json', document(352))
    write_json(judge / 'config.json', dict(decision_policy='gbdt_only',
        assets={name: sha256_file(judge / name) for name in ('correction.json', 'scorer.json')}))
    for path in (prepared.directory / 'traces').glob('*.json'):
        trace = read_json(path)
        trace['operations'][0]['events'][-1]['data']['small_model_probability_a'] = .5
        write_json(path, trace)
    inputs = ablation.Inputs()
    for path in (prepared.directory / 'spec.json', prepared.directory / 'state.json',
                 versions.PRIVATE / 'judges/j-0039/base_layout.json'):
        inputs.capture(path)
    base = GBDTScorer(document(352))
    entries, _ = ablation.compare_saved(prepared.directory, prepared.packed_rows,
        inputs, prepared.saved, base, list(range(352)))
    output = versions.PRIVATE / 'analysis' / 'ablation'
    write_json(output / 'base_scorer.json', document(352))
    write_json(output / 'report.json', dict(kind='saved_identity_ablation_v1',
        experiment=prepared.directory.name, candidate_ref='j-0039', original_baseline_ref='j-0035',
        dimensions=dict(base=352, full=385), entries=entries, evidence=inputs.evidence()))
    monkeypatch.setattr(ablation, '_refit', lambda *args: pytest.fail('cross-score must not fit'))
    from src.judge import corrected
    monkeypatch.setattr(corrected.CodexJudgeClient, 'run',
        lambda *args, **kwargs: pytest.fail('cross-score must not request a model'))
    return SimpleNamespace(prepared=prepared, ablation=output, judge=judge)


def test_existing_assets_cross_score_without_fitting_or_source_changes(saved_cross):
    source = saved_cross.prepared.directory
    paths = [*source.rglob('*.json'), source / 'cases.jsonl', *saved_cross.ablation.glob('*.json'),
             *saved_cross.judge.glob('*.json')]
    before = {path: sha256_file(path) for path in paths}
    output = versions.PRIVATE / 'analysis' / 'cross'
    result = drift.run(source, saved_cross.ablation, output)
    assert result['reproduction'] == dict(old_old=0., new_new=0.)
    assert result['populations']['all']['correct'] == dict(baseline_final=0, old_old=0,
        old_new=1, new_old=0, new_new=1)
    assert result['populations']['all']['probability_ties']['old_old'] == 2
    assert result['populations']['group']['contrasts']['total']['net'] == 1
    assert result['populations']['private']['contrasts']['total']['net'] == 0
    assert result['model_requests'] == 0 and not result['training_started']
    assert not result['promotion_eligible'] and not result['adoption_changed']
    assert before == {path: sha256_file(path) for path in paths}
    assert read_json(output / 'report.json')['populations'] == result['populations']


@pytest.mark.parametrize('probability,human,correct', [(.5, 'A', True), (.5, 'B', False),
    (.4, 'B', True), (.4, 'A', False)])
def test_predictions_keep_original_blind_order_and_tie_direction(probability, human, correct):
    assert drift._prediction(probability, human)['correct'] is correct


def test_saved_baseline_probability_must_reproduce_with_bound_scorer(saved_cross):
    source = saved_cross.prepared.directory
    path = source / 'traces' / f'{1:032x}.json'
    trace = read_json(path)
    trace['operations'][0]['events'][-1]['data']['small_model_probability_a'] = .6
    write_json(path, trace)
    report_path = saved_cross.ablation / 'report.json'
    report = read_json(report_path)
    report['evidence'][str(path.resolve())] = sha256_file(path)
    write_json(report_path, report)
    with pytest.raises(ConfigError, match=r'old_old / .*概率 0.5000000000 != 0.6000000000'):
        drift.run(source, saved_cross.ablation, versions.PRIVATE / 'analysis' / 'cross')


@pytest.mark.parametrize('damage', [None, 'raw_probability', 'decision'])
def test_verified_ownership_is_replayed_separately_from_nonzero_gbdt_score(saved_cross, damage):
    source = saved_cross.prepared.directory
    path = source / 'traces' / f'{1:032x}.json'
    trace = read_json(path)
    operation = trace['operations'][0]
    for event in operation['events']:
        if event['kind'] == 'features' and event['data'].get('valid'):
            event['data']['parsed']['option_A']['context_fit'] = 3
    scorer = GBDTScorer(read_json(saved_cross.judge / 'scorer.json'))
    left, right = np.zeros((1, 352)), np.zeros((1, 352))
    left[0, 0] = 1
    base = float(scorer.probability_a(left, right)[0])
    assert .5 < base < 1
    proposed = dict(option_A=dict(attribution_checks=[dict(claim_mode='self_continuation',
        context_owner='other', alignment='owner_shift', context_refs=['context:0:0'])]),
        option_B=dict(attribution_checks=[]))
    payload = dict(context=[dict(ref='context:0:0', role='other')])
    verified = deepcopy(proposed)
    probability, decision = ownership.decide_verified(base, proposed, verified, payload)
    operation['events'].insert(-1, dict(kind='ownership_features', data=dict(input=payload,
        parsed=proposed, verified=verified, decision=decision)))
    operation['events'][-1]['data'].update(small_model_probability_a=probability, identified_ai=True)
    operation['result']['identified_ai'] = True
    if damage == 'raw_probability':
        decision['base_probability_a'] += .01
    elif damage == 'decision':
        decision['triggered'] = False
    write_json(path, trace)
    records = source / 'cases.jsonl'
    text = records.read_text().replace('"baseline_correct": false', '"baseline_correct": true', 1)
    records.write_text(text)
    report_path = saved_cross.ablation / 'report.json'
    report = read_json(report_path)
    report['entries'][0]['original_baseline_correct'] = True
    for changed in (path, records):
        report['evidence'][str(changed.resolve())] = sha256_file(changed)
    write_json(report_path, report)
    config = read_json(saved_cross.judge / 'config.json')
    config['ownership_correction'] = ownership.VERIFIED_POLICY
    write_json(saved_cross.judge / 'config.json', config)
    second = source / 'traces' / f'{2:032x}.json'
    trace = read_json(second)
    empty = dict(option_A=dict(attribution_checks=[]), option_B=dict(attribution_checks=[]))
    _, unchanged = ownership.decide_verified(.5, empty, None, payload)
    trace['operations'][0]['events'].insert(-1, dict(kind='ownership_features',
        data=dict(input=payload, parsed=empty, verified=None, decision=unchanged)))
    write_json(second, trace)
    report['evidence'][str(second.resolve())] = sha256_file(second)
    write_json(report_path, report)
    output = versions.PRIVATE / 'analysis' / 'cross'
    if damage:
        with pytest.raises(ConfigError, match='归属纠正无法'):
            drift.run(source, saved_cross.ablation, output)
        assert not output.exists()
    else:
        result = drift.run(source, saved_cross.ablation, output)
        population = result['populations']['all']
        assert population['correct']['baseline_final'] == 1
        assert population['correct']['old_old'] == 0
        assert population['ownership_corrections'] == 1
        assert population['contrasts']['correction_removed']['net'] == -1
        assert result['reproduction']['old_old'] < 1e-5


def test_pairwise_paths_do_not_double_count_interactions():
    rows = [dict(cells={name: dict(correct=correct, probability_human=.6 if correct else .4)
        for name, correct in zip(drift.CELLS, values)}, base_changes=dict(human={}, generated={}))
        for values in ((True, True, False, True, False), (True, True, True, False, True),
                       (False, False, False, False, True))]
    population = drift._population(rows)
    pairs = population['contrasts']
    assert pairs['total']['net'] == 0
    assert pairs['extraction_old_weights']['net'] == -1
    assert pairs['weights_new_extraction']['net'] == 1
    assert pairs['weights_old_extraction']['net'] == -1
    assert pairs['extraction_new_weights']['net'] == 1
    assert population['interaction_net'] == 2


@pytest.mark.parametrize('change', ['trace', 'model', 'layout', 'ablation_probability', 'spec'])
def test_changed_evidence_or_incompatible_layout_is_not_silently_scored(saved_cross, change):
    source, output = saved_cross.prepared.directory, versions.PRIVATE / 'analysis' / 'cross'
    if change == 'trace':
        path = source / 'traces' / f'{1:032x}.json'
        trace = read_json(path)
        trace['case']['human_reply'] = ['changed']
        write_json(path, trace)
    elif change == 'model':
        write_json(saved_cross.judge / 'scorer.json', {})
    elif change == 'layout':
        path = saved_cross.judge / 'correction.json'
        correction = read_json(path)
        correction['final_model']['feature_names'].reverse()
        write_json(path, correction)
        config = read_json(saved_cross.judge / 'config.json')
        config['assets']['correction.json'] = sha256_file(path)
        write_json(saved_cross.judge / 'config.json', config)
    elif change == 'ablation_probability':
        path = saved_cross.ablation / 'report.json'
        report = read_json(path)
        report['entries'][0]['base_probability_a'] = .6
        write_json(path, report)
    else:
        path = source / 'spec.json'
        spec = read_json(path)
        spec['baseline_ref'] = 'other'
        write_json(path, spec)
    with pytest.raises(ConfigError):
        drift.run(source, saved_cross.ablation, output)
    assert not output.exists()


@pytest.mark.parametrize('name', ['judges/cross', 'analysis', 'analysis/ablation/nested', 'analysis/ablation'])
def test_output_does_not_overwrite_source_or_prior_ablation(saved_cross, name):
    with pytest.raises(ConfigError, match='analysis'):
        drift.run(saved_cross.prepared.directory, saved_cross.ablation, versions.PRIVATE / name)


def test_cli_only_uses_existing_experiment_and_ablation(saved_cross):
    output = versions.PRIVATE / 'analysis' / 'cross-cli'
    cmd_feature_drift(SimpleNamespace(experiment=saved_cross.prepared.directory.name,
        ablation=saved_cross.ablation, output=output))
    assert read_json(output / 'report.json')['model_requests'] == 0
