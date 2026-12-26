from __future__ import annotations

import json

import pytest

from src.infrastructure.config import ConfigError
from src.infrastructure.storage import read_json, write_json
from src.iteration import experiment, gates, protocol, record_contract, runner
from tests.iteration.test_single_draw_judge import priv, _small_settings, _mock_gen_components
from test_pointwise import production
from leakage_support import isolated_legacy_provenance


def _pipeline(decision='allow'):
    return {'decision': decision}


def test_pipeline_metrics_use_joint_generation_success_denominator():
    records = [
        {'status': 'ok', 'generation_success': True,
         'baseline_replies': ['b'], 'candidate_replies': ['c'],
         'baseline_pipeline': _pipeline(), 'candidate_pipeline': _pipeline()},
        {'status': 'silence', 'generation_success': True,
         'baseline_replies': [], 'candidate_replies': ['c'],
         'baseline_pipeline': _pipeline('silence'), 'candidate_pipeline': _pipeline()},
        {'status': 'failed', 'generation_success': False},
    ]

    metrics = protocol.reply_metrics(records)

    assert metrics['generation_successes'] == 2
    assert metrics['reply_rate_baseline'] == 0.5
    assert metrics['reply_rate_candidate'] == 1.0
    assert metrics['silences'] == 1
    assert metrics['silent_baseline'] == 1


def test_pipeline_with_zero_pairs_cannot_pass_a_gate():
    metrics = {'reply_pipeline': 1, 'pairs': 0, 'net_win_confirmed': 0,
               'failures': 0, 'attempted': 3, 'failure_rate': 0.0}

    result = protocol.decide(metrics, 'development', {'reply_pipeline': 1})

    assert result['verdict'] == 'reject'


def test_record_contract_accepts_only_well_formed_pipeline_silence():
    spec = {'kind': 'gen_ab', 'protocol': {'reply_pipeline': 1}}
    silence = {'case_id': 'x', 'status': 'silence', 'generation_success': True,
               'baseline_replies': [], 'candidate_replies': ['reply'],
               'baseline_pipeline': _pipeline('block'), 'candidate_pipeline': _pipeline()}

    record_contract.validate_case(silence, spec, {'x'})
    with pytest.raises(ConfigError):
        record_contract.validate_case({**silence, 'baseline_pipeline': None}, spec, {'x'})
    with pytest.raises(ConfigError):
        record_contract.validate_case({**silence, 'baseline_pipeline': _pipeline()}, spec, {'x'})
    with pytest.raises(ConfigError):
        record_contract.validate_case({**silence, 'identified_baseline': True}, spec, {'x'})
    with pytest.raises(ConfigError):
        record_contract.validate_case(silence, {'kind': 'gen_ab', 'protocol': {}}, {'x'})


def test_confirmed_pipeline_metrics_exclude_silence_from_pairs(tmp_path):
    paired = {'case_id': 'p', 'status': 'ok', 'generation_success': True,
              'baseline_replies': ['b'], 'candidate_replies': ['c'],
              'baseline_pipeline': _pipeline(), 'candidate_pipeline': _pipeline(),
              'identified_baseline': True, 'identified_candidate': False}
    silence = {'case_id': 's', 'status': 'silence', 'generation_success': True,
               'baseline_replies': [], 'candidate_replies': ['c'],
               'baseline_pipeline': _pipeline('silence'), 'candidate_pipeline': _pipeline()}
    (tmp_path / 'cases.jsonl').write_text('\n'.join(json.dumps(row) for row in (paired, silence)) + '\n')
    spec = {'kind': 'gen_ab', 'protocol': {'reply_pipeline': 1,
            'flip_extra_rounds': 0, 'max_failure_rate': 0.5}}

    metrics = gates.confirmed_metrics(tmp_path, [{'case_id': 'p'}, {'case_id': 's'}], spec)

    assert metrics['pairs'] == 1
    assert metrics['silences'] == 1
    assert metrics['identified_baseline'] == 1
    assert metrics['reply_rate_baseline'] == 0.5
    assert protocol.decide(metrics, 'fixed_test', dict(
        spec['protocol'], formal_min_net_win_rate=1.0))['verdict'] == 'adopt'


@pytest.mark.usefixtures('isolated_legacy_provenance')
@pytest.mark.parametrize('empty', [False, True])
def test_runner_pairs_forced_drafts_with_legacy_baseline(priv, monkeypatch, empty):
    from src.generator.reply_policy import require_candidate
    _small_settings(monkeypatch, extra_rounds=0)
    with monkeypatch.context() as setup:
        production(priv, setup)
    judge = dict(ref='j-local', **read_json(priv / 'send-review.json')['j-local'])
    changes = dict(llm=dict(model='m2'), retriever=dict(enabled=True),
                   reply_pipeline=dict(schema=1, edit_chats=[], judge=judge))
    directory = experiment.create_gen_experiment('development', 'compare drafts', changes, exp_id='drafts')
    spec = experiment.spec_of(directory)
    assert spec['protocol']['reply_pipeline'] == 2 and spec['protocol']['force_reply'] is True
    require_candidate(spec)
    calls = _mock_gen_components(monkeypatch)

    def generate(self, case, *, forced_reply):
        assert forced_reply is True
        calls['gen'] += 1
        skip = empty and self.model == 'm2' and case['case_id'] == 'd1'
        return dict(replies=[] if skip else [self.model], latency_ms=1)

    monkeypatch.setattr(runner.ReplyGenerator, 'generate', generate)
    runner.run_gen_experiment(directory)
    state = experiment.state_of(directory)
    assert calls == {'gen': 12, 'judge': 12 - 2 * empty}
    assert state['metrics']['wins_confirmed'] == 6 - empty
    assert state['metrics']['failures'] == int(empty)
    assert 'silences' not in state['metrics']
    assert state['verdict'] == ('experiment_incomplete' if empty else 'merge_to_iteration_baseline')


@pytest.mark.usefixtures('isolated_legacy_provenance')
def test_runner_skips_empty_pairs_and_counts_both_sides(priv, monkeypatch):
    from src.generator.reply_policy import freeze
    _small_settings(monkeypatch, extra_rounds=0)
    with monkeypatch.context() as setup:
        production(priv, setup)
    path = priv / 'generators/g-0001/config.json'
    judge = dict(ref='j-local', **read_json(priv / 'send-review.json')['j-local'])
    config = dict(read_json(path), retriever=dict(enabled=True),
                  reply_pipeline=dict(schema=1, edit_chats=[], judge=judge))
    write_json(path, freeze(config))
    snapshot = experiment._protocol_snapshot
    monkeypatch.setattr(experiment, '_protocol_snapshot', lambda settings: dict(
        snapshot(settings), reply_pipeline=1, force_reply=False))
    directory = experiment.create_gen_experiment('development', 'compare final replies',
        {'llm': {'model': 'm2'}}, exp_id='reply-pairs')
    calls = _mock_gen_components(monkeypatch)

    def generate(self, case, *, forced_reply):
        assert forced_reply is False
        calls['gen'] += 1
        skip = case['case_id'] in (('d0', 'd1') if self.model == 'm1' else ('d1', 'd2', 'd3'))
        decision = ('block' if self.model == 'm2' else 'silence') if skip else 'allow'
        return dict(replies=[] if skip else [self.model], latency_ms=1, pipeline=_pipeline(decision))

    monkeypatch.setattr(runner.ReplyGenerator, 'generate', generate)
    runner.run_gen_experiment(directory)
    state = experiment.state_of(directory)
    assert calls == {'gen': 12, 'judge': 4}
    assert state['verdict'] == 'merge_to_iteration_baseline'
    metrics = state['metrics']
    assert metrics['pairs'] == metrics['net_win_confirmed'] == 2
    assert metrics['failures'] == 0 and metrics['silences'] == 4
    assert metrics['blocked_candidate'] == 3 and metrics['silent_baseline'] == 2
    assert metrics['reply_rate_baseline'] == .6667 and metrics['reply_rate_candidate'] == .5
