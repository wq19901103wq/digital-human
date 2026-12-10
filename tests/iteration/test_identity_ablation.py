from copy import deepcopy
from types import SimpleNamespace
import json

import numpy as np
import pytest

from src.infrastructure.config import ConfigError, sha256_file
from src.infrastructure.storage import read_json, write_json
from src.iteration import identity_ablation as ablation, identity_training_evidence as proof, versions
from src.judge import corrected
from src.judge.diagnostics.identity_report import SavedAttribution
from src.judge.gbdt import GBDTScorer
from src.judge.features import response_role_features as role, utterance_attribution_features as utterance
from src.judge.features import wiki_conflict_features as wiki
from scripts.evaluate_judge import cmd_identity_ablation
from test_identity_training import study, refined_study
from test_identity_features import bundle, layout, pair
from test_identity_background_features import background_pair
from test_response_role_training import inherited_study, offline_clients
from test_utterance_attribution_training import additive_study
from test_utterance_attribution_features import observations as utterance_observations
from test_wiki_conflict_training import wiki_study
from test_wiki_conflict_features import observations as wiki_observations
from test_corrected_judge import case
from test_identity_report import save_case, operation


@pytest.fixture(autouse=True)
def no_requests(monkeypatch):
    monkeypatch.setattr(corrected.CodexJudgeClient, 'run',
        lambda *args, **kwargs: pytest.fail('offline ablation requested a model'))


@pytest.fixture
def prepared(refined_study, case, monkeypatch):
    return prepare(refined_study, case, monkeypatch)


@pytest.fixture
def prepared_utterance(additive_study, case, monkeypatch):
    return prepare(additive_study[:5], case, monkeypatch)


@pytest.fixture
def prepared_wiki(wiki_study, case, monkeypatch):
    return prepare(wiki_study[:5], case, monkeypatch)


def prepare(study_values, case, monkeypatch):
    study_dir, spec, rows, entries, layout = study_values
    spec.update(recipe=proof.RECIPE, training_total=len(rows), evaluation_used_for_fit=False)
    write_json(study_dir / 'spec.json', spec)
    full = proof._refit(spec['recipe'], *proof.matrices(rows, entries, layout, spec['feature_channel']))
    write_json(study_dir / 'scorer.json', full)
    write_json(study_dir / 'fit_receipt.json', proof.receipt(study_dir, spec, rows, entries, layout))
    judge = versions.PRIVATE / 'judges' / 'j-0039'
    for name in ('base_layout.json', 'feature_channel.json', 'scorer.json'):
        write_json(judge / name, read_json(study_dir / name))
    write_json(judge / 'source_judge.json', dict(origin=spec['kind'], study=study_dir.name))
    config = dict(feature_channel=spec['feature_channel'], decision_policy='gbdt_only',
        assets={name: sha256_file(judge / name)
                for name in ('base_layout.json', 'feature_channel.json', 'scorer.json')})
    write_json(judge / 'config.json', config)
    saved = SavedAttribution(judge)
    experiment = versions.PRIVATE / 'experiments' / 'ablation'
    experiment.mkdir(parents=True)
    packed_rows, records = [], []
    for index, human in enumerate(('A', 'B'), 1):
        record, trace, path = save_case(experiment, case, index, False, human == 'A',
                                      'group' if index == 1 else 'private')
        trace['operations'][1] = operation(trace['case'], 'candidate', human, human == 'A')
        observation = trace['operations'][1]['events'][0]['data']
        parsed = trace['operations'][1]['events'][1]['data']['parsed']
        if saved.channel in (utterance, wiki):
            if saved.channel is wiki:
                observation['blind_case']['background'] = deepcopy(rows[0]['blind']['background'])
            observe = wiki_observations if saved.channel is wiki else utterance_observations
            parsed = observe(observation['blind_case'])
            events = trace['operations'][1]['events']
            events[1]['data'].update(parsed=parsed, channel=saved.channel.CHANNEL)
            events[2]['data'].update(parsed={key: deepcopy(parsed[key])
                for key in ('base', 'response_role')}, channel=role.CHANNEL)
        left, right = saved.channel.option_vectors(saved.layout, parsed,
            observation['blind_case'], observation['context_metadata'])
        probability = float(saved.scorer.probability_a(left[None], right[None])[0])
        assert probability == .5
        trace['operations'][1]['events'][-1]['data']['small_model_probability_a'] = probability
        write_json(path, trace)
        packed_rows.append(trace['case'])
        if record['baseline_correct'] != record['candidate_correct']:
            record.update(flip_verified=True, baseline_votes=[record['baseline_correct']],
                candidate_votes=[record['candidate_correct']],
                baseline_identified_final=record['baseline_correct'],
                candidate_identified_final=record['candidate_correct'])
        records.append(record)
    (experiment / 'cases.jsonl').write_text('\n'.join(json.dumps(row) for row in records) + '\n')
    pack_path = versions.PRIVATE / 'judge_eval' / 'pack' / 'pack.json'
    write_json(pack_path, dict(rows=packed_rows))
    write_json(experiment / 'spec.json', dict(id=experiment.name, kind='judge_eval', dataset='development',
        candidate_ref=judge.name, baseline_ref='j-0035', pack_ref='pack',
        pack_sha256=sha256_file(pack_path), protocol=dict(flip_extra_rounds=0)))
    write_json(experiment / 'state.json', dict(status='finished', metrics=dict(attempted=2,
        pairs=2, failures=0, identified_baseline=0, identified_candidate=1, failure_rate=0)))
    verified = []
    monkeypatch.setattr(ablation.gates, 'verify_learning',
        lambda spec, **kwargs: verified.append((spec, kwargs)))
    return SimpleNamespace(study=study_dir, spec=spec, rows=rows, entries=entries, layout=layout,
        saved=saved, directory=experiment, packed_rows=packed_rows, verified=verified)


def test_fit_removes_only_identity_dimensions_and_keeps_training_recipe_order(prepared, monkeypatch):
    calls = []
    original = ablation._refit
    def fit(recipe, left, right, labels):
        calls.append((deepcopy(recipe), left.copy(), right.copy(), labels.copy()))
        return original(recipe, left, right, labels)
    monkeypatch.setattr(ablation, '_refit', fit)
    document, indices, evidence = ablation.fit_base(prepared.study, ablation.Inputs(), prepared.saved)
    assert document['dimensions'] == 352
    assert len(indices) == 352 and len(evidence['removed_feature_names']) == 33
    assert len(calls) == 1 and calls[0][0] == proof.RECIPE
    left, right, labels = proof.matrices(prepared.rows, prepared.entries, prepared.layout,
                                       prepared.spec['feature_channel'])
    assert np.array_equal(calls[0][1], left[:, indices])
    assert np.array_equal(calls[0][2], right[:, indices])
    assert np.array_equal(calls[0][3], labels)
    assert evidence['training_case_ids'] == [row['case_id'] for row in prepared.rows]
    assert not evidence['evaluation_used_for_fit']


def test_complete_offline_run_statistics_evidence_and_no_source_changes(prepared):
    paths = [*prepared.directory.rglob('*.json'), prepared.directory / 'cases.jsonl',
             *prepared.study.rglob('*.json')]
    before = {path: sha256_file(path) for path in paths}
    pointers = versions.PRIVATE / 'pointers.json'
    write_json(pointers, dict(production_judge='j-0028', judge_baseline='j-0035'))
    pointer_bytes = pointers.read_bytes()
    output = versions.PRIVATE / 'analysis' / 'role-ablation'
    result = ablation.run(prepared.directory, output)
    assert result['paired']['all']['total'] == 2
    assert result['paired']['group']['candidate_correct'] == 1
    assert result['paired']['private']['candidate_correct'] == 0
    assert result['paired']['all']['ties'] == 2
    assert result['reproduction']['saved_probability_max_error'] == 0
    assert result['dimensions'] == dict(base=352, full=385)
    assert result['model_requests'] == 0 and not result['promotion_eligible']
    assert len(prepared.verified) == 1
    assert prepared.verified[0][1]['historical_directory'] == prepared.directory
    assert before == {path: sha256_file(path) for path in paths}
    assert pointers.read_bytes() == pointer_bytes
    assert (output / 'base_scorer.json').exists()
    assert read_json(output / 'report.json')['paired'] == result['paired']
    assert '开发诊断' in (output / 'report.md').read_text()


def test_comparison_reports_wins_losses_and_tie_direction(prepared):
    class Base:
        def probability_a(self, left, right):
            return np.asarray([.4, .4])
    indices = list(range(352))
    entries, _ = ablation.compare_saved(prepared.directory, prepared.packed_rows,
        ablation.Inputs(), prepared.saved, Base(), indices)
    result = ablation._summary(entries)
    assert result['improved'] == result['regressed'] == 1
    assert result['net'] == 0 and result['ties'] == 0
    assert [row['cohort'] for row in entries] == ['improved', 'regressed']


def sealed_failure(prepared):
    path = prepared.directory / 'cases.jsonl'
    records = [json.loads(line) for line in path.read_text().splitlines()]
    records[0].update(status='failed', reason='invalid source span')
    path.write_text('\n'.join(json.dumps(row) for row in records) + '\n')
    trace_path = prepared.directory / 'traces' / f'{1:032x}.json'
    trace = read_json(trace_path)
    trace['status'] = 'failed'
    write_json(trace_path, trace)
    write_json(prepared.directory / 'state.json', dict(status='finished', metrics=dict(
        attempted=2, pairs=1, failures=1, identified_baseline=0, identified_candidate=0,
        failure_rate=.5)))
    return trace_path


def test_completed_failure_retains_population_and_reports_bounds_without_fabricated_scores(prepared):
    sealed_failure(prepared)
    output = versions.PRIVATE / 'analysis' / 'failed-ablation'
    result = ablation.run(prepared.directory, output)
    assert result['coverage']['all'] == dict(population=2, successful=1, failed=1,
        all_successful=False, net_lower=-1, net_upper=1, direction_with_missing='inconclusive')
    assert result['paired']['all']['total'] == result['paired']['all']['ties'] == 1
    assert result['coverage']['group']['population'] == 1
    assert result['paired']['group']['total'] == 0
    assert result['coverage']['private']['failed'] == 0
    assert result['failed_entries'] == [dict(case_id='case-1', trace_ref=f'{1:032x}',
        chat_type='group', reason='invalid source span')]
    assert [row['case_id'] for row in result['entries']] == ['case-2']
    assert result['model_requests'] == 0 and not result['promotion_eligible']
    assert '失败题不计为平局' in (output / 'report.md').read_text()


@pytest.mark.parametrize('change', ['missing_trace', 'status', 'source', 'case_id', 'metrics', 'missing_record'])
def test_completion_does_not_allow_corrupt_or_missing_failure_evidence(prepared, change):
    path = sealed_failure(prepared)
    if change == 'missing_trace':
        path.unlink()
    elif change == 'metrics':
        state = read_json(prepared.directory / 'state.json')
        state['metrics']['failures'] = 0
        write_json(prepared.directory / 'state.json', state)
    elif change == 'missing_record':
        path = prepared.directory / 'cases.jsonl'
        path.write_text(path.read_text().splitlines()[1] + '\n')
    else:
        trace = read_json(path)
        if change == 'source':
            trace['case']['human_reply'] = ['different']
        else:
            trace[change] = 'ok' if change == 'status' else 'wrong'
        write_json(path, trace)
    with pytest.raises((ConfigError, OSError)):
        ablation.run(prepared.directory, versions.PRIVATE / 'analysis' / 'failed-ablation')


def test_successful_retry_is_not_reported_as_a_remaining_failure(prepared):
    path = prepared.directory / 'cases.jsonl'
    previous = dict(case_id='case-1', status='failed', reason='earlier failure')
    path.write_text(json.dumps(previous) + '\n' + path.read_text())
    result = ablation.run(prepared.directory, versions.PRIVATE / 'analysis' / 'retried-ablation')
    assert result['reproduction']['retries'] == 1
    assert result['coverage']['all']['successful'] == 2
    assert result['coverage']['all']['all_successful']
    assert result['failed_entries'] == []


@pytest.mark.parametrize('net,failures,bounds,direction', [
    (3, 1, (2, 4), 'positive'), (-3, 1, (-4, -2), 'negative'), (1, 1, (0, 2), 'inconclusive')])
def test_missing_outcome_bounds_do_not_imply_statistical_confidence(net, failures, bounds, direction):
    result = ablation._coverage(dict(total=9, net=net), [{}] * failures)
    assert (result['net_lower'], result['net_upper']) == bounds
    assert result['direction_with_missing'] == direction


@pytest.mark.parametrize('change', ['missing_trace', 'failed', 'probability', 'source', 'channel'])
def test_incomplete_or_inconsistent_saved_evidence_stops_without_shrinking(prepared, change):
    path = prepared.directory / 'traces' / f'{1:032x}.json'
    if change == 'missing_trace':
        path.unlink()
    elif change == 'failed':
        records = [json.loads(line) for line in (prepared.directory / 'cases.jsonl').read_text().splitlines()]
        records[0]['status'] = 'failed'
        (prepared.directory / 'cases.jsonl').write_text('\n'.join(json.dumps(row) for row in records))
    else:
        trace = read_json(path)
        if change == 'probability':
            trace['operations'][1]['events'][-1]['data']['small_model_probability_a'] = .6
        elif change == 'source':
            trace['case']['human_reply'] = ['different']
        else:
            trace['operations'][1]['events'][1]['data']['channel'] = 'identity_self_background_v1'
        write_json(path, trace)
    with pytest.raises((ValueError, ConfigError, OSError)):
        ablation.compare_saved(prepared.directory, prepared.packed_rows, ablation.Inputs(),
            prepared.saved, GBDTScorer(read_json(prepared.study / 'scorer.json')), list(range(352)))


@pytest.mark.parametrize('name', ['judges/ablation', 'experiments/ablation', 'judge_training/ablation', 'analysis'])
def test_output_cannot_overwrite_source_artifacts(prepared, name):
    with pytest.raises(ConfigError, match='analysis'):
        ablation.run(prepared.directory, versions.PRIVATE / name)


def test_cli_uses_existing_experiment_and_analysis_output(prepared):
    output = versions.PRIVATE / 'analysis' / 'cli'
    cmd_identity_ablation(SimpleNamespace(experiment=prepared.directory.name, output=output))
    assert read_json(output / 'report.json')['experiment'] == prepared.directory.name
    with pytest.raises(ConfigError):
        cmd_identity_ablation(SimpleNamespace(experiment='../escape', output=output))


def test_layout_and_training_recipe_changes_are_rejected(prepared):
    with pytest.raises(ConfigError, match='布局'):
        ablation._indices(['identity:x', 'base'], ['base'], ['identity:x'])
    prepared.spec['recipe'] = {**prepared.spec['recipe'], 'max_depth': 3}
    write_json(prepared.study / 'spec.json', prepared.spec)
    with pytest.raises(ConfigError, match='配方'):
        ablation.fit_base(prepared.study, ablation.Inputs(), prepared.saved)


def test_utterance_ablation_retains_role_and_reproduces_predecessor(prepared_utterance):
    prepared = prepared_utterance
    output = versions.PRIVATE / 'analysis' / 'utterance-ablation'
    report = ablation.run(prepared.directory, output)
    assert report['dimensions'] == dict(base=356, full=364)
    assert report['fit']['removed_feature_names'] == list(utterance.FEATURE_NAMES)
    assert report['fit']['base_feature_names'][-4:] == list(role.FEATURE_NAMES)
    predecessor = report['fit']['matched_predecessor']
    assert predecessor['judge_ref'] == prepared.spec['inherited']['judge_ref']
    assert predecessor['training_matrix_identical'] and predecessor['refitted_scorer_identical']
    assert report['reproduction']['saved_probability_max_error'] == 0
    assert report['paired']['all']['total'] == 2
    assert report['paired']['all']['ties'] == 2
    assert report['model_requests'] == 0 and not report['promotion_eligible']
    assert all(entry['identity']['human']['utterance_attribution']['states'] == ['not_applicable']
               for entry in report['entries'])
    assert '单变量消融' in report['limitation']
    assert '不是新增维度的单变量收益' in (output / 'report.md').read_text()


def test_wiki_ablation_removes_only_wiki_and_reproduces_predecessor(prepared_wiki):
    prepared = prepared_wiki
    pointers = versions.PRIVATE / 'pointers.json'
    write_json(pointers, dict(production_judge=prepared.spec['inherited']['judge_ref']))
    before = pointers.read_bytes()
    output = versions.PRIVATE / 'analysis' / 'wiki-ablation'
    report = ablation.run(prepared.directory, output)
    assert report['dimensions'] == dict(base=356, full=360)
    assert report['fit']['removed_feature_names'] == list(wiki.FEATURE_NAMES)
    assert report['fit']['base_feature_names'][-4:] == list(role.FEATURE_NAMES)
    predecessor = report['fit']['matched_predecessor']
    assert predecessor['training_matrix_identical'] and predecessor['refitted_scorer_identical']
    assert report['reproduction']['saved_probability_max_error'] == 0
    assert report['paired']['all']['total'] == 2
    assert report['model_requests'] == 0 and not report['promotion_eligible']
    assert all(entry['identity']['human']['wiki_conflict']['states'] == ['not_applicable']
               for entry in report['entries'])
    assert '新增4维Wiki事实对照' in report['limitation']
    assert pointers.read_bytes() == before


@pytest.mark.parametrize('change', ['matrix', 'scorer'])
def test_utterance_ablation_rejects_different_predecessor(prepared_utterance, change):
    prepared = prepared_utterance
    predecessor = versions.PRIVATE / 'judge_training' / prepared.spec['inherited']['source_study']
    if change == 'matrix':
        path = predecessor / 'features.json'
        value = read_json(path)
        first = value['entries'][prepared.rows[0]['case_id']]['features']['base']['option_A']
        first[next(iter(first))] = 2
        write_json(path, value)
        expected = '训练抽取不同'
    else:
        path = predecessor / 'scorer.json'
        value = read_json(path)
        write_json(path, {**value, 'dimensions': value['dimensions'] + 1})
        expected = '前驱GBDT'
    with pytest.raises(ConfigError, match=expected):
        ablation.fit_base(prepared.study, ablation.Inputs(), prepared.saved)


def test_candidate_training_control_reports_valid_drift_without_weakening_default(prepared_utterance):
    prepared = prepared_utterance
    path = prepared.study / 'features.json'
    value = read_json(path)
    entry = value['entries'][prepared.rows[0]['case_id']]
    features = entry['features']['base']['option_A']
    features[next(iter(features))] = 2
    entry['features_sha256'] = ablation.digest(entry['features'])
    write_json(path, value)
    full = proof._refit(proof.RECIPE, *proof.matrices(prepared.rows, value['entries'],
        prepared.layout, prepared.spec['feature_channel']))
    write_json(prepared.study / 'scorer.json', full)
    write_json(prepared.study / 'fit_receipt.json', proof.receipt(prepared.study,
        prepared.spec, prepared.rows, value['entries'], prepared.layout))
    judge = versions.PRIVATE / 'judges' / 'j-0039'
    write_json(judge / 'scorer.json', full)
    config = read_json(judge / 'config.json')
    config['assets']['scorer.json'] = sha256_file(judge / 'scorer.json')
    write_json(judge / 'config.json', config)
    saved = SavedAttribution(judge)
    with pytest.raises(ConfigError, match='训练抽取不同'):
        ablation.fit_base(prepared.study, ablation.Inputs(), saved)
    output = versions.PRIVATE / 'analysis' / 'candidate-control'
    cmd_identity_ablation(SimpleNamespace(experiment=prepared.directory.name,
        output=output, control='candidate-training'))
    report = read_json(output / 'report.json')
    predecessor = report['fit']['matched_predecessor']
    assert report['fit']['control'] == 'candidate-training'
    assert predecessor['training_matrix_identical'] is False
    assert predecessor['changed_training_pairs'] == 1
    assert predecessor['changed_values'] > 0
    assert predecessor['training_changes'][0]['case_id'] == prepared.rows[0]['case_id']
    assert predecessor['predecessor_scorer_reproduced'] is True
    assert report['model_requests'] == 0 and not report['promotion_eligible']
    assert '仅条件于这份候选训练抽取' in report['limitation']
    assert '完全一致' not in (output / 'report.md').read_text()


@pytest.mark.parametrize('change', ['receipt', 'scorer'])
def test_candidate_training_control_still_authenticates_predecessor(prepared_utterance, change):
    prepared = prepared_utterance
    prior = versions.PRIVATE / 'judge_training' / prepared.spec['inherited']['source_study']
    path = prior / ('fit_receipt.json' if change == 'receipt' else 'scorer.json')
    write_json(path, {**read_json(path), 'corrupt': True})
    with pytest.raises(ConfigError, match='前驱GBDT'):
        ablation.fit_base(prepared.study, ablation.Inputs(), prepared.saved, control='candidate-training')
