"""Source-bound examples, independent requests and train-only model comparison."""
import copy
import json
import sys

import numpy as np
import pytest

from src.data import judge_holdout
from src.infrastructure.config import ConfigError
from src.infrastructure.storage import read_json, write_json
from src.iteration import identity_training_evidence as proof, training_report as report, versions
from src.iteration import training_evidence as audit
from src.iteration.materials.seals import RunSeal
from tests.judge.test_ownership_factor_features import channel, example_rows, observations
from tests.judge.test_ownership_semantic_factors import blind
from tests.judge.test_identity_features import case, pair, layout


def test_model_override_preserves_parent_config_and_freezes_example_split(tmp_path, monkeypatch, blind, layout):
    monkeypatch.setattr(versions, 'PRIVATE', tmp_path)
    rows, reviews = example_rows(blind)
    examples = tmp_path / 'examples.json'
    write_json(examples, reviews)
    parent = dict(data_ref='d-test', generator_ref='g-test', information_end=1, inputs={},
                  feature_configs={'inherited': dict(model='luna', reasoning_effort='low', timeout=360)})
    write_json(tmp_path / 'judge_training' / 'parent' / 'spec.json', parent)
    from src.infrastructure.config import sha256_file
    value = dict(kind=proof.FACTOR_KIND, source_study='parent', source_arm='inherited', change='model',
        feature_examples=str(examples), feature_examples_sha256=sha256_file(examples), feature_model='sol')
    monkeypatch.setattr(proof, 'packages', lambda: {})
    spec = proof.specification(tmp_path / 'candidate', value, parent, rows,
        layout,
        dict(context_render='speaker_roster_v1'))
    assert spec['feature_config'] == dict(parent['feature_configs']['inherited'], model='sol')
    assert parent['feature_configs']['inherited']['model'] == 'luna'
    assert spec['internal_criteria'] == proof.FACTOR_COMPARISON
    assert 0 in spec['internal_holdout']['train']


@pytest.mark.parametrize('missing', [None, 'base', 'ownership_factors'])
def test_both_independent_requests_require_actual_evidence(tmp_path, monkeypatch, channel, blind, missing):
    monkeypatch.setattr(versions, 'PRIVATE', tmp_path)
    from src.infrastructure import cache
    cache.get_store(tmp_path / '.cache')
    value, events = observations(blind), []
    config = dict(provider='codex_cli', model='test', reasoning_effort='low', codex_cli_version='test')
    for name, part in channel.request_parts(blind, value).items():
        if name == missing:
            continue
        events.append(dict(kind='feature_part', request={'part': name}, status='ok',
                           response={'parsed': part['expected']}))
        if part['developer'] is not None:
            events.append(dict(kind='judge_instructions', data=part['developer']))
        events.append(dict(kind='codex', status='ok', request=dict(prompt=part['prompt'],
            schema=part['schema'], config=config), response={'text': json.dumps(part['expected'])}))
    evidence = audit.Evidence()
    try:
        if missing:
            with pytest.raises(ConfigError):
                evidence.feature_request(dict(round=0, events=events), 'case', blind, value,
                                         config, channel=channel.document)
        else:
            evidence.feature_request(dict(round=0, events=events), 'case', blind, value,
                                     config, channel=channel.document)
            assert evidence.counts['feature_requests_verified'] == 1
    finally:
        evidence.store.db.close()


@pytest.mark.parametrize('mismatch', [False, True])
def test_model_report_certifies_once_then_refits_only_frozen_train(tmp_path, monkeypatch, mismatch):
    monkeypatch.setattr(versions, 'PRIVATE', tmp_path)
    rows = [dict(case_id=f'c{i}', source_case_id=f's{i}', source_chat_id=f'chat{i//3}',
        human_option='A' if i % 2 else 'B', blind=dict(relationship='group' if i < 15 else 'private'))
        for i in range(30)]
    split = judge_holdout.chat_holdout(rows)
    spec = dict(kind=proof.FACTOR_KIND, proposal=dict(source_study='parent', source_arm='arm',
        feature_examples='/examples', feature_examples_sha256='hash'), feature_config=dict(model='luna'),
        internal_holdout=split, internal_criteria=proof.FACTOR_COMPARISON, feature_channel={},
        recipe=dict(proof.RECIPE, n_estimators=2))
    matrix = (np.arange(60, dtype=float).reshape(30, 2)/60, np.zeros((30, 2)), np.arange(30)%2)
    refit = proof._refit
    scorer = refit(spec['recipe'], *matrix)
    baseline, candidate = tmp_path / 'baseline', tmp_path / 'candidate'
    for directory, model in ((baseline, 'luna'), (candidate, 'sol')):
        item = copy.deepcopy(spec)
        item['feature_config']['model'] = model
        if mismatch and model == 'sol':
            item['internal_holdout']['train'] = list(reversed(split['train']))
        for name, value in dict(spec=item, training={'rows': rows}, base_layout={},
            features={'entries': {}}, feature_channel={}, scorer=scorer, fit_receipt={}).items():
            write_json(directory / (name + '.json'), value)
    verified, refits = [], []
    monkeypatch.setattr(proof, 'verify_training', lambda *a, **k: verified.append(k) or RunSeal())
    monkeypatch.setattr(proof, 'matrices', lambda *a: matrix)
    monkeypatch.setattr(proof, 'receipt', lambda *a: {})
    output = tmp_path / 'analysis' / 'comparison'

    def fit(recipe, *values):
        if len(values[0]) < len(rows):
            plan = read_json(output / 'plan.json')
            assert plan['split'] == split
            for actual, original in zip(values, matrix):
                np.testing.assert_array_equal(actual, original[split['train']])
            refits.append(len(values[0]))
        return refit(recipe, *values)

    monkeypatch.setattr(proof, '_refit', fit)
    if mismatch:
        with pytest.raises(ConfigError, match='预冻结留出'):
            report.run(candidate, output, baseline_study=baseline)
        assert verified == refits == []
    else:
        result = report.run(candidate, output, baseline_study=baseline)
        assert verified == [dict(complete=True), dict(complete=True)]
        assert refits == [len(split['train'])] * 2
        assert result['validation']['strata']['all']['total'] == len(split['test'])
        assert result['model_requests'] == 0 and not result['adoption_changed']


@pytest.mark.parametrize('frozen', [False, True])
def test_model_report_cli_routes_baseline_or_rejects_archive(tmp_path, monkeypatch, frozen):
    from scripts import evaluate_judge as cli
    monkeypatch.setattr(versions, 'PRIVATE', tmp_path)
    calls = []
    monkeypatch.setattr(report, 'run', lambda *a, **k: calls.append((a, k)) or
        dict(training={'refit_train': {'all': {'total': 8}}},
             validation={'status': 'controlled_internal_chat_holdout', 'strata': {'all': {'total': 6}}}))
    argv = ['evaluate_judge.py', 'training-report', '--study', 'candidate', '--baseline-study', 'baseline',
            '--output', str(tmp_path / 'analysis')]
    monkeypatch.setattr(sys, 'argv', argv + (['--frozen-study', 'candidate'] if frozen else []))
    if frozen:
        with pytest.raises(SystemExit) as error:
            cli.main()
        assert error.value.code == 2 and calls == []
    else:
        cli.main()
        assert calls[0][1]['baseline_study'] == tmp_path / 'judge_training' / 'baseline'
