from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from src.infrastructure.config import ConfigError, sha256_file
from src.infrastructure.storage import read_json, write_json
from src.iteration import citation_ablation as probe, identity_ablation as ablation, versions
from src.judge.features import citation_cues as cues
from scripts.evaluate_judge import cmd_citation_ablation
from test_identity_ablation import (prepared_utterance, no_requests, additive_study, case,
    inherited_study, offline_clients, study, bundle, layout, pair, background_pair, sealed_failure)


def test_zero_request_run_preserves_sources_and_uses_only_training_rows(prepared_utterance, monkeypatch):
    fixture = prepared_utterance
    pointers = versions.PRIVATE / 'pointers.json'
    write_json(pointers, dict(production_judge='j-0041'))
    before = {path: sha256_file(path) for path in [pointers, *fixture.study.rglob('*.json'),
        *fixture.directory.rglob('*.json'), fixture.directory / 'cases.jsonl']}
    calls = []
    original = probe._refit
    def fit(recipe, left, right, labels):
        calls.append((deepcopy(recipe), left.copy(), right.copy(), labels.copy()))
        return original(recipe, left, right, labels)
    monkeypatch.setattr(probe, '_refit', fit)
    output = versions.PRIVATE / 'analysis' / 'citation'
    result = probe.run(fixture.directory, output)
    assert len(calls) == 1
    assert calls[0][0] == fixture.spec['recipe']
    assert len(calls[0][1]) == len(fixture.rows)
    assert calls[0][1].shape[1] == result['dimensions']['full']
    assert result['dimensions']['full'] - result['dimensions']['base'] == 16
    assert not result['addition_fit']['evaluation_used_for_fit']
    assert len(result['added_split_counts']) == 16
    assert result['reproduction']['saved_probability_max_error'] == 0
    assert result['paired']['all']['ties'] == 2
    assert not result['promotion_eligible'] and not result['adoption_changed']
    assert result['model_requests'] == 0
    assert all(sha256_file(path) == value for path, value in before.items())
    assert len(fixture.verified) == 1
    with pytest.raises(ConfigError, match='已有诊断结果'):
        probe.run(fixture.directory, output)


def test_failure_remains_in_complete_population_and_is_never_a_tie(prepared_utterance):
    sealed_failure(prepared_utterance)
    result = probe.run(prepared_utterance.directory, versions.PRIVATE / 'analysis' / 'failed')
    assert result['paired']['all']['total'] == 1
    assert result['coverage']['all']['population'] == 2
    assert result['coverage']['all']['failed'] == 1
    assert result['coverage']['all']['net_lower'] == -1
    assert len(result['failed_entries']) == 1


def test_increment_cannot_change_base_matrix_or_use_evaluation_rows(prepared_utterance):
    fixture = prepared_utterance
    inputs = ablation.Inputs()
    _, indices, fit = ablation.fit_base(fixture.study, inputs, fixture.saved, control='candidate-training')
    fit['matrix_sha256'] = 'changed'
    with pytest.raises(ConfigError, match='基础训练矩阵或标签'):
        probe.fit_addition(fixture.study, inputs, fixture.saved, indices, fit)


def test_saved_probability_mismatch_stops_probe(prepared_utterance):
    path = prepared_utterance.directory / 'traces' / f'{1:032x}.json'
    trace = read_json(path)
    trace['operations'][1]['events'][-1]['data']['small_model_probability_a'] = .6
    write_json(path, trace)
    with pytest.raises(ConfigError, match='无法复现'):
        probe.run(prepared_utterance.directory, versions.PRIVATE / 'analysis' / 'corrupt')


def test_cli_uses_saved_experiment_and_reports_zero_requests(prepared_utterance, capsys):
    cmd_citation_ablation(SimpleNamespace(experiment=prepared_utterance.directory.name,
        output=versions.PRIVATE / 'analysis' / 'cli'))
    assert '零模型请求' in capsys.readouterr().out
