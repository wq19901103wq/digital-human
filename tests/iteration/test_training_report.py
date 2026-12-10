"""Training metrics must preserve serving orientation and never imply a holdout."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from src.infrastructure.config import ConfigError, sha256_file
from src.infrastructure.storage import read_json, write_json
from src.iteration import citation_training as training, training_report as report, versions
from src.iteration.materials.seals import RunSeal
from test_citation_supplement import (supplemented, prepared_utterance, no_requests,
    additive_study, case, inherited_study, offline_clients, study, bundle, layout,
    pair, background_pair)


def test_probabilities_follow_serving_a_positive_and_tie_selects_a():
    result = report.paired_metrics([1, 0, 1, 0], [.5, .7, .4, .2], [.7, .4, .3, .8])
    assert (result['wins'], result['losses'], result['both_correct'], result['both_wrong']) == (1, 1, 1, 1)
    assert result['net'] == 0 and result['human_a'] == result['human_b'] == 2


def test_completed_model_report_reuse_checks_data_but_not_code_provenance(tmp_path, monkeypatch):
    from src.infrastructure.cache import digest
    monkeypatch.setattr(versions, 'PRIVATE', tmp_path)
    candidate, baseline = tmp_path / 'judge_training' / 'sol', tmp_path / 'judge_training' / 'luna'
    evidence = {}
    for study in (candidate, baseline):
        for name in ('spec.json', 'training.json', 'base_layout.json', 'features.json',
                     'feature_channel.json', 'scorer.json', 'fit_receipt.json'):
            source = study / name
            write_json(source, {'unchanged': True})
            evidence[str(source)] = sha256_file(source)
    evidence['/retired/reporting.py'] = 'historical-code-provenance'
    output = tmp_path / 'analysis' / 'model-report'
    plan = dict(studies=dict(baseline='luna', candidate='sol'))
    write_json(output / 'plan.json', plan)
    result = dict(kind='ownership_extractor_model_chat_holdout_v1', studies=plan['studies'],
                  plan_sha256=digest(plan), evidence=evidence, outcome='ready_for_formal_candidate')
    write_json(output / 'report.json', result)
    assert report.load_or_run_model_report(candidate, baseline, output) == result
    write_json(candidate / 'features.json', {'changed': True})
    with pytest.raises(ConfigError, match='输入已改变'):
        report.load_or_run_model_report(candidate, baseline, output)


def test_partial_model_report_resumes_through_original_owner(tmp_path, monkeypatch):
    monkeypatch.setattr(versions, 'PRIVATE', tmp_path)
    directory = tmp_path / 'judge_training' / 'sol'
    write_json(directory / 'spec.json', {'frozen': True})
    output = tmp_path / 'analysis' / 'partial'
    write_json(output / 'plan.json', {'partial': True})
    calls = []
    monkeypatch.setattr(report, 'model_holdout_comparison', lambda *a: calls.append(a) or {'complete': True})
    assert report.load_or_run_model_report(directory, tmp_path / 'luna', output) == {'complete': True}
    assert len(calls) == 1 and calls[0][3] == {'frozen': True}


@pytest.mark.parametrize('ownership_only', [False, True])
def test_extractor_model_comparison_isolates_channels_and_fits_only_frozen_train(
        tmp_path, monkeypatch, ownership_only):
    from src.iteration import identity_training_evidence as proof
    baseline, candidate = (tmp_path / 'judge_training' / name for name in ('luna', 'sol'))
    output = tmp_path / 'analysis' / 'channels'
    monkeypatch.setattr(versions, 'PRIVATE', tmp_path)
    rows = [dict(case_id=f'case-{i}', human_option='A' if i % 2 else 'B',
        blind=dict(relationship='group' if i % 2 else 'private')) for i in range(8)]
    split = dict(train=[0, 1, 2, 3], test=[4, 5, 6, 7])
    recipe = {**proof.RECIPE, 'n_estimators': 2}
    layout = dict(feature_names=['base-1', 'base-2'])
    labels = np.arange(8) % 2
    original = np.arange(32, dtype=float).reshape(8, 4) / 32
    matrices = dict(luna=(original, original[::-1], labels),
                    sol=(original + 10, original[::-1] + 20, labels))
    fit = proof._refit
    specs = {}
    for study in (baseline, candidate):
        spec = dict(kind=proof.FACTOR_KIND,
            proposal=dict(source_study='source', source_arm='arm',
                          feature_examples='examples.json', feature_examples_sha256='frozen'),
            feature_config=dict(model=study.name, reasoning_effort='low'),
            feature_channel='channel', internal_holdout=split,
            internal_criteria=proof.FACTOR_COMPARISON, recipe=recipe)
        specs[study.name] = spec
        for name, value in {'spec.json': spec, 'training.json': dict(rows=rows),
                'base_layout.json': layout, 'feature_channel.json': {},
                'features.json': dict(entries=dict(arm=study.name)),
                'scorer.json': fit(recipe, *matrices[study.name]),
                'fit_receipt.json': dict(arm=study.name)}.items():
            write_json(study / name, value)
    verified = []
    monkeypatch.setattr(proof, 'verify_training', lambda study, *a, **kw: verified.append(study.name))
    monkeypatch.setattr(proof, 'matrices', lambda rows, entries, *a: matrices[entries['arm']])
    monkeypatch.setattr(proof, 'receipt', lambda study, *a: dict(arm=study.name))
    expected = matrices['sol']
    if ownership_only:
        expected = tuple(np.column_stack((base[:, :2], other[:, 2:]))
            for base, other in zip(matrices['luna'][:2], matrices['sol'][:2])) + (labels,)
    refits = []
    def refit(actual_recipe, left, right, actual_labels):
        if len(left) == len(split['train']):
            plan = read_json(output / 'plan.json')
            assert plan['split'] == split and plan['criteria'] == proof.FACTOR_COMPARISON
            reference = matrices['luna'] if not refits else expected
            for actual, full in zip((left, right, actual_labels), reference):
                np.testing.assert_array_equal(actual, full[split['train']])
            refits.append(True)
        return fit(actual_recipe, left, right, actual_labels)
    monkeypatch.setattr(proof, '_refit', refit)
    result = report.run(candidate, output, baseline_study=baseline, ownership_only=ownership_only)
    assert verified == ['luna', 'sol'] and len(refits) == 2
    assert result['validation']['strata']['all']['total'] == 4
    assert result['model_requests'] == 0 and not result['adoption_changed']
    assert result['formal_experiment_started'] is False
    if ownership_only:
        assert result['base_dimensions'] == 2
        assert result['feature_sources']['candidate'] == dict(base='luna', ownership_factors='sol')
        assert result['matrix_sha256']['candidate'] == report.digest(dict(
            case_ids=[row['case_id'] for row in rows], left=expected[0].tolist(),
            right=expected[1].tolist(), labels=labels.tolist()))
        assert '只替换候选的归属抽取' in (output / 'report.md').read_text()
    assert report.load_or_run_model_report(candidate, baseline, output,
                                           ownership_only=ownership_only) == result
    with pytest.raises(ConfigError, match='不一致'):
        report.load_or_run_model_report(candidate, baseline, output, ownership_only=not ownership_only)


def test_ownership_only_requires_baseline_before_reading_or_fitting(tmp_path):
    with pytest.raises(ConfigError, match='指定基线训练'):
        report.run(tmp_path / 'study', tmp_path / 'analysis', ownership_only=True)


def test_training_report_cli_selects_ownership_only(tmp_path, monkeypatch):
    from scripts import evaluate_judge as cli
    monkeypatch.setattr(versions, 'PRIVATE', tmp_path)
    calls = []
    def run(directory, output, **kwargs):
        calls.append((directory, kwargs))
        return dict(training=dict(refit_train=dict(all={})), validation=dict(strata=dict(all={})))
    monkeypatch.setattr(report, 'run', run)
    monkeypatch.setattr(sys, 'argv', ['evaluate_judge.py', 'training-report', '--study', 'sol',
        '--baseline-study', 'luna', '--ownership-only', '--output', str(tmp_path / 'analysis')])
    cli.main()
    assert calls == [(tmp_path / 'judge_training' / 'sol',
        dict(baseline_study=tmp_path / 'judge_training' / 'luna', ownership_only=True))]


def test_auc_and_log_loss_use_probabilities_without_hard_thresholding():
    result = report.paired_metrics([0, 0, 1, 1], [.1, .4, .35, .8], [.2, .3, .6, .9])
    assert result['baseline']['roc_auc'] == .75
    assert result['candidate']['roc_auc'] == 1
    assert result['candidate']['log_loss'] == pytest.approx(-np.log([.8, .7, .6, .9]).mean())


@pytest.mark.parametrize('labels,probabilities,reason', [([], [], 'empty'), ([1, 1], [.9, .7], 'single_class')])
def test_unavailable_auc_stays_null(labels, probabilities, reason):
    result = report.paired_metrics(labels, probabilities, probabilities)
    assert result['candidate']['roc_auc'] is None and result['candidate']['auc_reason'] == reason
    if not labels:
        assert result['candidate']['accuracy'] is result['candidate']['log_loss'] is None


@pytest.mark.parametrize('labels,baseline,candidate', [
    ([2], [.5], [.5]), ([np.nan], [.5], [.5]), ([1], [np.nan], [.5]),
    ([1], [.5], [1.1]), ([1], [.5], [-.1]), ([1], [], [.5]),
    ([[1]], [[.5]], [[.5]]),
])
def test_invalid_metrics_inputs_are_rejected(labels, baseline, candidate):
    with pytest.raises(ConfigError, match='标签或配对概率'):
        report.paired_metrics(labels, baseline, candidate)


def test_empty_target_support_is_reported_without_inventing_target_labels():
    rows = [dict(blind={'relationship': chat}) for chat in ('group', 'private', 'group')]
    feature = 'wiki_conflict=contradicted'
    metrics, support = report.summaries(rows, (np.zeros((3, 1)), np.zeros((3, 1)),
        np.asarray([1, 0, 1])), 2, [feature], [feature], np.array([.6, .2, .8]), np.array([.7, .3, .9]))
    assert metrics['original']['group']['total'] == metrics['original']['private']['total'] == 1
    assert metrics['supplement']['private']['total'] == 0
    assert metrics['all']['feature:' + feature]['total'] == 0
    assert metrics['all']['feature:' + feature]['candidate']['roc_auc'] is None
    assert support['all'][feature] == dict(human=0, generated=0)


@pytest.mark.parametrize('mode', ['target', 'missing', 'different', 'source_rejected'])
def test_capture_uses_returned_certified_fit_without_new_archive_helpers(monkeypatch, mode):
    recipe = {'id': 'frozen'}
    original, supplement = np.zeros((2, 1)), np.ones((3, 1))
    document = {'model': 'target'}
    def refit(recipe, left, right, labels):
        return document if left is supplement else {'model': 'parent'}
    joint = SimpleNamespace(_refit=refit)
    def verified_fit(directory):
        joint._refit(recipe, original, original, np.zeros(2))
        if mode == 'source_rejected':
            raise ConfigError('source rejected')
        if mode != 'missing':
            joint._refit(recipe, supplement, supplement, np.ones(3))
        return {'recipe': recipe}, dict(document) if mode == 'different' else document, {}
    # Old archives do not expose fitting_matrices; do not require or recreate it.
    from src.iteration import citation_recipe
    monkeypatch.setattr(citation_recipe, 'training', SimpleNamespace(joint=joint, verified_fit=verified_fit))
    if mode == 'target':
        _, model, _, matrices = report.certified_matrices('study')
        assert model is document and matrices[0] is supplement
        assert matrices[2].tolist() == [1, 1, 1]
    else:
        with pytest.raises(ConfigError, match='source rejected|未捕获'):
            report.certified_matrices('study')
    assert joint._refit is refit


def test_certified_report_is_offline_train_only_and_does_not_modify_inputs(supplemented, monkeypatch):
    fixture, directory, spec, rows, entries = supplemented
    write_json(directory / 'base_layout.json', fixture.layout)
    document, receipt = training.fit(directory, spec, rows, entries)
    write_json(directory / 'scorer.json', document)
    write_json(directory / 'fit_receipt.json', receipt)
    calls = []
    def verify(*args, **kwargs):
        calls.append(kwargs)
        return RunSeal()
    monkeypatch.setattr(training, 'verify_training', verify)
    matrix_calls = []
    assemble = training.fitting_matrices
    def matrices(*args):
        matrix_calls.append(True)
        return assemble(*args)
    monkeypatch.setattr(training, 'fitting_matrices', matrices)
    paths = [study / name for study in (directory, fixture.study)
             for name in ('spec.json', 'training.json', 'features.json', 'base_layout.json',
                          'scorer.json', 'fit_receipt.json')]
    before = {str(path): sha256_file(path) for path in paths}
    output = versions.PRIVATE / 'analysis' / 'metrics'
    result = report.run(directory, output)
    assert calls == [dict(complete=True)]
    assert len(matrix_calls) == 1
    assert result['training']['all']['all']['total'] == len(rows) + len(fixture.rows)
    assert result['training']['original']['all']['total'] == len(fixture.rows)
    assert result['training']['supplement']['all']['total'] == len(rows)
    assert result['validation'] == dict(status='not_evaluated', reason='no_predetermined_isolated_holdout')
    assert result['target_repair']['status'] == 'not_evaluated'
    assert result['baseline_scope'] == 'same_recipe_original_training'
    assert result['model_requests'] == 0 and not result['adoption_changed']
    assert result['models']['candidate_sha256'] == receipt['scorer_content_sha256']
    assert {str(path): sha256_file(path) for path in paths} == before
    assert all(result['evidence'][key] == value for key, value in before.items())
    assert read_json(output / 'report.json') == result
    assert '独立验证：未评估' in (output / 'report.md').read_text()
    monkeypatch.setattr(training, 'verified_fit', lambda *a: pytest.fail('existing reports must be reused'))
    with pytest.raises(ConfigError, match='复用'):
        report.run(directory, output)


def test_reports_cannot_be_written_into_training_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(versions, 'PRIVATE', tmp_path)
    monkeypatch.setattr(training, 'verified_fit', lambda *a: pytest.fail('check output before fitting'))
    with pytest.raises(ConfigError):
        report.run(tmp_path / 'judge_training' / 'study', tmp_path / 'judge_training' / 'study' / 'report')


def test_training_report_cli_dispatches_without_experiment(tmp_path, monkeypatch, capsys):
    from scripts import evaluate_judge as cli
    monkeypatch.setattr(versions, 'PRIVATE', tmp_path)
    calls = []
    def run(directory, output):
        calls.append((directory, output))
        return {'training': {'all': {'all': {'total': 8}}}}
    monkeypatch.setattr(report, 'run', run)
    output = tmp_path / 'analysis' / 'metrics'
    monkeypatch.setattr(sys, 'argv', ['evaluate_judge.py', 'training-report', '--study', 'study',
                                    '--output', str(output)])
    cli.main()
    assert calls == [(tmp_path / 'judge_training' / 'study', output)]
    assert '独立验证未评估' in capsys.readouterr().out


@pytest.mark.parametrize('frozen_study,expected', [('study', 75), ('other', 2)])
def test_training_report_frozen_cli_binds_selected_study(tmp_path, monkeypatch, frozen_study, expected):
    from scripts import evaluate_judge as cli
    from src.iteration import study_transport
    calls = []
    monkeypatch.setattr(study_transport, 'launch', lambda *args: calls.append(args) or 75)
    monkeypatch.setattr(report, 'run', lambda *a: pytest.fail('must execute inside authenticated archive'))
    output = tmp_path / 'analysis' / 'metrics'
    monkeypatch.setattr(sys, 'argv', ['evaluate_judge.py', 'training-report', '--study', 'study',
        '--frozen-study', frozen_study, '--output', str(output)])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == expected
    assert calls == ([('study', 'training-report', {'output': str(output)})] if expected == 75 else [])


@pytest.mark.parametrize('ownership', [False, True, 'text'])
def test_holdout_freezes_before_refits_and_never_fits_test(tmp_path, monkeypatch, ownership):
    from src.data import judge_holdout
    from src.judge.features import contribution_crosses as crosses
    if ownership == 'text':
        from src.judge.features import ownership_text_crosses as crosses
    elif ownership:
        from src.judge.features import ownership_crosses as crosses
    parent, directory = tmp_path / 'parent', tmp_path / 'supplement'
    rows, entries = [], {}
    for i in range(30):
        case_id = f'case-{i}'
        rows.append(dict(case_id=case_id, source_case_id=case_id, source_chat_id=f'chat-{i//3}',
            human_option='A' if i % 2 else 'B', blind=dict(relationship='group' if i < 15 else 'private',
                context_original=['hello'], option_A=['yes'], option_B=['yes again'])))
        entries[case_id] = dict(features=dict(base={option: dict(context_fit=3,
            specificity=1, over_explanation_signal=2, repeats_context_needlessly=option == 'option_B',
            reply_action='confirm', length_band='short', unsupported_fact_signal=3,
            depends_on_unstated_fact=True, addressee_fit=1) for option in ('option_A', 'option_B')},
            response_role={option: dict(state='shifted' if option == 'option_B' else 'unknown',
                context_proposition='对方想出门', response_proposition='本人想出门' if i % 2 else '请对方出门')
                           for option in ('option_A', 'option_B')}))
    write_json(parent / 'features.json', dict(entries=entries))
    write_json(directory / 'features.json', dict(entries={}))
    output = tmp_path / 'analysis'
    matrices = (np.arange(60, dtype=float).reshape(30, 2) / 60,
                np.zeros((30, 2)), np.arange(30) % 2)
    refits = []
    refit = report.training.joint._refit
    def fit(recipe, left, right, labels):
        plan = read_json(output / 'plan.json')
        indices = plan['split']['train']
        np.testing.assert_array_equal(left[:, :2], matrices[0][indices])
        np.testing.assert_array_equal(right[:, :2], matrices[1][indices])
        np.testing.assert_array_equal(labels, matrices[2][indices])
        refits.append(left.shape)
        return refit(recipe, left, right, labels)
    monkeypatch.setattr(report.training.joint, '_refit', fit)
    result = report.holdout_comparison(directory, output,
        dict(recipe={**report.training.joint.RECIPE, 'n_estimators': 2}), {}, matrices,
        rows, parent, report.reporting.Inputs(), (judge_holdout, crosses), 0, ownership=ownership)
    assert refits == [(24, 2), (24, 2 + len(crosses.FEATURE_NAMES))]
    assert result['validation']['strata']['all']['total'] == 6
    assert result['training']['refit_train']['all']['total'] == 24
    assert result['outcome'] == 'insufficient_target_support'
    assert not result['formal_experiment_started'] and result['model_requests'] == 0
    assert result['target_repair']['status'] == 'not_evaluated'
    plan = read_json(output / 'plan.json')
    assert plan['criteria']['target_proxy'] == ('generated_shifted_proxy' if ownership
                                               else 'generated_repeat_proxy')
    if ownership == 'text':
        assert plan['encoding'] == crosses.ENCODING
    models = read_json(output / 'models.json')
    assert models['candidate']['dimensions'] == 2 + len(crosses.FEATURE_NAMES)
    assert {key + '_sha256': report.digest(value) for key, value in models.items()} == result['models']
    assert all(set(row) == {'case_id', 'chat_type', 'context', 'option_A', 'option_B'}
               for row in read_json(output / 'blind_review.json')['cases'])


@pytest.mark.parametrize('kind', ['contribution', 'ownership', 'ownership_text', 'implicit_attribution', 'unsupported', 'continuation', 'clarification', 'repetition'])
def test_holdout_cli_forwards_flag_to_frozen_study(tmp_path, monkeypatch, kind):
    from scripts import evaluate_judge as cli
    from src.iteration import study_transport
    calls = []
    monkeypatch.setattr(study_transport, 'launch', lambda *a: calls.append(a) or 0)
    output = tmp_path / 'analysis'
    monkeypatch.setattr(sys, 'argv', ['evaluate_judge.py', 'training-report', '--study', 'study',
        '--frozen-study', 'study', f'--{kind.replace("_", "-")}-holdout', '--output', str(output)])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 0
    assert calls == [('study', 'training-report', {'output': str(output), f'{kind}_holdout': True})]


@pytest.mark.parametrize('flags', [dict(contribution_holdout=True, ownership_holdout=True),
    dict(ownership_holdout=True, ownership_text_holdout=True),
    dict(contribution_holdout=True, ownership_text_holdout=True),
    dict(implicit_attribution_holdout=True, contribution_holdout=True),
    dict(implicit_attribution_holdout=True, candidate_max_depth=3),
    dict(unsupported_holdout=True, implicit_attribution_holdout=True),
    dict(unsupported_holdout=True, candidate_max_depth=3),
    dict(continuation_holdout=True, unsupported_holdout=True),
    dict(continuation_holdout=True, candidate_max_depth=3),
    dict(clarification_holdout=True, continuation_holdout=True),
    dict(clarification_holdout=True, candidate_max_depth=3),
    dict(repetition_holdout=True, clarification_holdout=True),
    dict(repetition_holdout=True, candidate_max_depth=3)])
def test_holdout_options_are_mutually_exclusive_before_any_fitting(tmp_path, monkeypatch, flags):
    monkeypatch.setattr(training, 'verified_fit', lambda *a: pytest.fail('must reject before fitting'))
    with pytest.raises(ConfigError, match='一种'):
        report.run(tmp_path / 'study', tmp_path / 'analysis', **flags)


def test_proposition_text_inputs_are_fixed_independent_and_do_not_use_verdicts_or_labels():
    from src.judge.features import ownership_text_crosses as text
    roles = dict(option_A=dict(state='shifted', context_proposition='本人说明经历',
                              response_proposition='请对方说明经历'),
                 option_B=dict(state='aligned', context_proposition='', response_proposition=''))
    features = dict(response_role=roles, human_option='A')
    left, right = text.option_additions(features)
    assert len(left) == len(text.FEATURE_NAMES) == 512
    assert np.isfinite(left).all() and (left >= 0).all() and np.count_nonzero(left) > 0
    assert left[:256].sum() == pytest.approx(1) and left[256:].sum() == pytest.approx(1)
    np.testing.assert_array_equal(right, np.zeros(512))
    # Preserve field positions and A/B symmetry, without fitting a vocabulary.
    np.testing.assert_array_equal(left[:256], text.text_vector('本人 说明 经历'))
    swapped = dict(response_role=dict(option_A=roles['option_B'], option_B=roles['option_A']))
    np.testing.assert_array_equal(text.option_additions(swapped)[1], left)
    roles['option_A'].update(state='unknown', reason='opposite verdict', alternative_reading='new guess')
    features['human_option'] = 'B'
    np.testing.assert_array_equal(text.option_additions(features)[0], left)


@pytest.mark.parametrize('state', ['unknown', 'aligned', 'not_applicable'])
def test_ownership_crosses_preserve_unknown_and_aligned_roles_and_side_symmetry(state):
    from src.judge.features import ownership_crosses as crosses
    base = dict(unsupported_fact_signal=3, depends_on_unstated_fact=True,
                context_fit=1, addressee_fit=1)
    features = dict(base=dict(option_A=base, option_B=base),
        response_role=dict(option_A=dict(state='shifted'), option_B=dict(state=state)))
    left, right = crosses.option_additions(features)
    np.testing.assert_allclose(left, [1, 1, 2/3, 2/3])
    np.testing.assert_array_equal(right, np.zeros(4))
    swapped = {name: dict(option_A=value['option_B'], option_B=value['option_A'])
               for name, value in features.items()}
    np.testing.assert_array_equal(crosses.option_additions(swapped)[1], left)
    assert len(left) == len(crosses.FEATURE_NAMES)


def test_ownership_strata_follow_human_side_without_turning_proxies_into_labels():
    from src.judge.features import ownership_crosses
    features = [dict(response_role=dict(option_A=dict(state='shifted'),
                                        option_B=dict(state='unknown')))] * 2
    profile = report.comparison_profile(features, [0, 1],
        [dict(blind=dict(relationship='private'))] * 2, ownership_crosses, ownership=True)
    assert profile['masks']['generated_shifted_proxy'].tolist() == [True, False]
    assert profile['masks']['human_unknown_proxy'].tolist() == [True, False]
    assert profile['masks']['human_shifted_proxy'].tolist() == [False, True]


def test_chat_holdout_keeps_events_together_and_is_label_blind():
    from src.data.judge_holdout import chat_holdout
    rows = [dict(case_id=str(i), source_case_id=f'source-{i}', source_chat_id=f'chat-{i//2}')
            for i in range(20)]
    split = chat_holdout(rows)
    assert {rows[i]['source_chat_id'] for i in split['train']}.isdisjoint(
           {rows[i]['source_chat_id'] for i in split['test']})
    changed = chat_holdout([{**row, 'human_option': 'B'} for row in reversed(rows)])
    assert set(split['groups']) == set(changed['groups'])
    assert {chat: value['split'] for chat, value in split['groups'].items()} == {
           chat: value['split'] for chat, value in changed['groups'].items()}
    with pytest.raises(ConfigError, match='不同来源聊天'):
        chat_holdout([rows[0], {**rows[1], 'source_case_id': rows[0]['source_case_id'],
                               'source_chat_id': 'another-chat'}])


def test_contribution_crosses_are_side_symmetric_and_have_no_final_decision():
    from src.judge.features import contribution_crosses as crosses
    repeated = dict(repeats_context_needlessly=True, context_fit=3, specificity=0,
                    over_explanation_signal=3, reply_action='confirm')
    normal = {**repeated, 'repeats_context_needlessly': False}
    left, right = crosses.option_additions(dict(base=dict(option_A=repeated, option_B=normal)))
    np.testing.assert_array_equal(left, [0, 1, 1, 0])
    np.testing.assert_array_equal(right, [0, 0, 0, 0])
    swapped = crosses.option_additions(dict(base=dict(option_A=normal, option_B=repeated)))
    np.testing.assert_array_equal(left, swapped[1])
    assert len(left) == len(crosses.FEATURE_NAMES)


@pytest.mark.parametrize('improves', [True, False])
def test_depth_comparison_changes_only_recipe_and_never_fits_test(tmp_path, monkeypatch, improves):
    from src.data import judge_holdout
    rows = [dict(case_id=f'case-{i}', source_case_id=f'case-{i}', source_chat_id=f'chat-{i//2}',
        human_option='A' if i % 2 else 'B',
        blind=dict(relationship='group' if i % 2 else 'private')) for i in range(20)]
    split = judge_holdout.chat_holdout(rows)
    matrices = (np.arange(40).reshape(20, 2), np.zeros((20, 2)), np.arange(20) % 2)
    baseline = np.where(matrices[2], .9, .1)
    candidate = baseline.copy()
    baseline[split['test'][0]] = 1-baseline[split['test'][0]]
    if not improves:
        candidate = baseline.copy()
    output = tmp_path / 'analysis'
    recipe = dict(report.training.joint.RECIPE)
    refits = []
    def fit(actual_recipe, left, right, labels):
        plan = read_json(output / 'plan.json')
        assert plan['recipes'] == dict(baseline=recipe, candidate={**recipe, 'max_depth': 3})
        assert plan['split'] == split
        for actual, original in zip((left, right, labels), matrices):
            np.testing.assert_array_equal(actual, original[split['train']])
        refits.append(dict(actual_recipe))
        return dict(depth=actual_recipe['max_depth'])
    def scorer(document):
        def predict(left, right):
            np.testing.assert_array_equal(left, matrices[0])
            np.testing.assert_array_equal(right, matrices[1])
            return baseline if document['depth'] == 2 else candidate
        return SimpleNamespace(probability_a=predict)
    monkeypatch.setattr(report.training.joint, '_refit', fit)
    monkeypatch.setattr(report, 'GBDTScorer', scorer)
    result = report.recipe_holdout_comparison(tmp_path / 'study', output,
        dict(recipe=recipe), {}, matrices, rows, report.reporting.Inputs(), judge_holdout, 0, 3)
    assert refits == [recipe, {**recipe, 'max_depth': 3}]
    assert result['dimensions'] == dict(baseline=2, candidate=2)
    assert result['validation']['strata']['all']['total'] == len(split['test'])
    assert result['validation']['strata']['all']['net'] == int(improves)
    assert result['outcome'] == ('ready_for_formal_candidate' if improves
                                 else 'does_not_meet_prefrozen_criteria')
    assert not result['formal_experiment_started'] and result['model_requests'] == 0


@pytest.mark.parametrize('frozen', [True, False])
def test_depth_cli_forwards_value_without_scoring_override(tmp_path, monkeypatch, frozen):
    from scripts import evaluate_judge as cli
    from src.iteration import study_transport
    calls = []
    monkeypatch.setattr(versions, 'PRIVATE', tmp_path)
    monkeypatch.setattr(study_transport, 'launch', lambda *a: calls.append(a) or 0)
    def run(directory, output, **kwargs):
        calls.append((directory, output, kwargs))
        return dict(training=dict(refit_train=dict(all={})), validation=dict(strata=dict(all={})))
    monkeypatch.setattr(report, 'run', run)
    output = tmp_path / 'analysis'
    argv = ['evaluate_judge.py', 'training-report', '--study', 'study',
            '--candidate-max-depth', '3', '--output', str(output)]
    monkeypatch.setattr(sys, 'argv', argv + (['--frozen-study', 'study'] if frozen else []))
    if frozen:
        with pytest.raises(SystemExit) as error:
            cli.main()
        assert error.value.code == 0
        assert calls == [('study', 'training-report', dict(output=str(output), candidate_max_depth=3))]
    else:
        cli.main()
        assert calls == [(tmp_path / 'judge_training' / 'study', output, dict(candidate_max_depth=3))]


@pytest.mark.parametrize('flags', [dict(candidate_max_depth=3, contribution_holdout=True),
    dict(candidate_max_depth=3, ownership_holdout=True), dict(candidate_max_depth=0),
    dict(candidate_max_depth=True), dict(candidate_max_depth=2.5)])
def test_invalid_depth_report_options_reject_before_certification(tmp_path, monkeypatch, flags):
    monkeypatch.setattr(report, 'certified_matrices', lambda *a: pytest.fail('must reject before fitting'))
    with pytest.raises(ConfigError):
        report.run(tmp_path / 'study', tmp_path / 'analysis', **flags)


@pytest.mark.parametrize('kind', ['implicit_attribution', 'unsupported', 'continuation', 'clarification', 'repetition'])
def test_cached_addition_freezes_columns_and_split_before_train_only_refits(tmp_path, monkeypatch, kind):
    import importlib
    from src.data import judge_holdout
    crosses = importlib.import_module(f'src.judge.features.{kind}_crosses')
    parent, directory = tmp_path / 'parent', tmp_path / 'supplement'
    rows, entries = [], {}
    for i in range(30):
        case_id = f'case-{i}'
        rows.append(dict(case_id=case_id, source_case_id=case_id, source_chat_id=f'chat-{i//3}',
            human_option='A' if i % 2 else 'B', blind=dict(relationship='group' if i % 2 else 'private',
                option_A=['明天不还要看房嘛'], option_B=['明天不还要看房嘛'],
                context_original=['<conversation_history><message role="self">明天看房</message>'
                    '<message role="other">后来插话</message></conversation_history>'])))
        if kind == 'repetition':
            rows[-1]['blind']['context_original'][0] = (
                '<conversation_history><message role="self">明天不还要看房嘛</message>'
                '<message role="other">后来插话</message></conversation_history>')
        base_value = dict(unsupported_fact_signal=2, specificity=3, context_fit=3,
                          conversational_naturalness=3, depends_on_unstated_fact=True)
        entries[case_id] = dict(features=dict(base={option: dict(base_value)
            for option in ('option_A', 'option_B')}, utterance_attribution={option: dict(mentions=[dict(
            reply_span='明天不还要看房嘛', source_span='明天看房', source_kind='direct',
            attributed_role='self' if option == 'option_A' else 'other')])
            for option in ('option_A', 'option_B')}, response_role={option: dict(
                state='shifted' if option == 'option_A' else 'aligned',
                context_subject='北区公寓', response_subject='新北区公寓',
                context_message_refs=['context:0:0', 'context:0:1'])
                for option in ('option_A', 'option_B')}))
    write_json(parent / 'features.json', dict(entries=entries))
    write_json(directory / 'features.json', dict(entries={}))
    output = tmp_path / 'analysis'
    matrices = (np.arange(60, dtype=float).reshape(30, 2) / 60,
                np.zeros((30, 2)), np.arange(30) % 2)
    recipe = {**report.training.joint.RECIPE, 'n_estimators': 2}
    refit = report.training.joint._refit
    calls = []
    def fit(actual_recipe, left, right, labels):
        plan = read_json(output / 'plan.json')
        indices = plan['split']['train']
        assert actual_recipe == recipe
        assert plan['recipes'] == dict(baseline=recipe, candidate=recipe)
        assert plan['added_features'] == list(crosses.FEATURE_NAMES)
        assert 'target_proxy' not in plan['criteria']
        for actual, original in zip((left[:, :2], right[:, :2], labels), matrices):
            np.testing.assert_array_equal(actual, original[indices])
        calls.append(left.shape)
        return refit(actual_recipe, left, right, labels)
    monkeypatch.setattr(report.training.joint, '_refit', fit)
    result = report.implicit_holdout_comparison(directory, output, dict(recipe=recipe),
        dict(feature_names=['base1', 'base2']), matrices, rows, parent,
        report.reporting.Inputs(), (judge_holdout, crosses), 0)
    added_count = len(crosses.FEATURE_NAMES)
    assert calls == [(24, 2), (24, 2 + added_count)]
    assert result['dimensions'] == dict(baseline=2, candidate=2 + added_count)
    assert result['validation']['strata']['all']['total'] == 6
    supported = 3 if kind == 'implicit_attribution' else 6
    assert result['feature_support']['test'][crosses.FEATURE_NAMES[0]] == dict(human=supported, generated=supported)
    assert set(result['added_split_counts']) == set(crosses.FEATURE_NAMES)
    assert all(len(row['added_A']) == len(row['added_B']) == added_count for row in result['rows'])
    if kind in ('unsupported', 'continuation', 'clarification', 'repetition'):
        assert read_json(output / 'plan.json')['added_feature_encoding'] == crosses.ENCODING
        markdown = (output / 'report.md').read_text()
        assert crosses.TITLE in markdown and '无显式引用承接' not in markdown
    assert not result['formal_experiment_started'] and result['model_requests'] == 0
