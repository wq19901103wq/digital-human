from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from scripts.evaluate_judge import cmd_saved_comparison
from src.infrastructure.config import ConfigError, sha256_file
from src.judge import corrected
from src.judge.diagnostics.saved_comparison import build_probe_report, build_report, write_report
from test_corrected_judge import case
from test_identity_report import operation, save_case, save_experiment


@pytest.fixture(autouse=True)
def no_model_requests(monkeypatch):
    def refuse(*args, **kwargs):
        pytest.fail('saved comparison must not request a model')
    monkeypatch.setattr(corrected.CodexJudgeClient, 'run', refuse)


def source(directory, case, outcomes):
    directory.mkdir()
    rows = []
    for index, (baseline, candidate) in enumerate(outcomes, 1):
        row, trace, path = save_case(directory, case, index, baseline, candidate,
                                     'private' if index == 4 else 'group')
        trace['versions'] = dict(kind='judge_eval', dataset='development', data_ref='d-test',
            pack_ref='pack-test', baseline_ref='j-base', candidate_ref='j-candidate')
        path.write_text(json.dumps(trace))
        rows.append(row)
    save_experiment(directory, rows, 'j-candidate')
    spec = dict(kind='judge_eval', dataset='development', data_ref='d-test', pack_ref='pack-test',
        pack_sha256='f' * 64, protocol=dict(flip_extra_rounds=0),
        baseline_ref='j-base', candidate_ref='j-candidate')
    (directory / 'spec.json').write_text(json.dumps(spec))
    return directory


def test_saved_direct_comparison_not_sum_and_read_only(tmp_path, case):
    baseline = source(tmp_path / 'old', case, [(True, True), (False, False), (True, False), (False, True)])
    candidate = source(tmp_path / 'new', case, [(False, False), (True, True), (False, True), (True, False)])
    paths = [path for directory in (baseline, candidate) for path in directory.rglob('*') if path.is_file()]
    before = {path: sha256_file(path) for path in paths}
    report = build_report(baseline, candidate)
    row = report['paired']['all']
    assert (row['improved'], row['regressed'], row['both_correct'], row['both_wrong']) == (1, 1, 1, 1)
    assert row['net'] == 0 and row['sign_p'] == 1
    assert report['paired']['private']['total'] == 1
    assert not report['excluded'] and not report['evidence_gaps']
    assert report['sources']['baseline']['judge_ref'] == 'j-base'
    assert report['model_requests'] == 0 and not report['evaluation_started']
    assert not report['training_started'] and not report['adoption_changed']
    write_report(report, tmp_path / 'report')
    assert json.loads((tmp_path / 'report' / 'report.json').read_text())['paired'] == report['paired']
    assert 'j-base' in (tmp_path / 'report' / 'report.md').read_text()
    assert before == {path: sha256_file(path) for path in paths}


@pytest.mark.parametrize('field', ['dataset', 'data_ref', 'pack_ref', 'pack_sha256', 'protocol'])
def test_rejects_changed_conditions(tmp_path, case, field):
    baseline = source(tmp_path / 'old', case, [(True, True)])
    candidate = source(tmp_path / 'new', case, [(True, True)])
    path = candidate / 'spec.json'
    spec = json.loads(path.read_text())
    spec[field] = dict(flip_extra_rounds=0, force_reply=False) if field == 'protocol' else 'changed'
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match='conditions differ: ' + field):
        build_report(baseline, candidate)


@pytest.mark.parametrize('field', ['context', 'human_reply', 'ai_replies', 'source_chat_id'])
def test_same_case_id_does_not_hide_changed_content(tmp_path, case, field):
    baseline = source(tmp_path / 'old', case, [(True, True)])
    candidate = source(tmp_path / 'new', case, [(True, True)])
    path = next((candidate / 'traces').glob('*.json'))
    trace = json.loads(path.read_text())
    trace['case'][field] = 'other' if field == 'source_chat_id' else []
    path.write_text(json.dumps(trace))
    report = build_report(baseline, candidate)
    assert report['paired']['all']['total'] == 0
    assert len(report['evidence_gaps']) == 1


def test_failure_missing_retries_and_conflict_remain_visible(tmp_path, case):
    baseline = source(tmp_path / 'old', case, [(True, True)] * 4)
    candidate = source(tmp_path / 'new', case, [(True, True)] * 3)
    path = candidate / 'cases.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows.insert(0, dict(case_id='case-1', status='failed'))
    rows.append(dict(case_id='case-2', status='failed'))
    path.write_text('\n'.join(json.dumps(row) for row in rows))
    trace_path = candidate / 'traces' / (rows[3]['trace_ref'] + '.json')
    trace = json.loads(trace_path.read_text())
    trace['operations'][1]['result']['identified_ai'] = False
    trace_path.write_text(json.dumps(trace))
    report = build_report(baseline, candidate)
    assert report['sources']['candidate']['retries'] == 2
    assert report['population'] == dict(union_cases=4, compared_cases=1, excluded_cases=2, evidence_gap_cases=1)
    assert report['excluded'] == [dict(case_id='case-2', unavailable=dict(candidate='failed')),
                                  dict(case_id='case-4', unavailable=dict(candidate='missing'))]
    assert report['evidence_gaps'][0]['case_id'] == 'case-3'


def test_each_saved_vote_uses_own_blind_mapping(tmp_path, case):
    baseline = source(tmp_path / 'old', case, [(True, True)])
    candidate = source(tmp_path / 'new', case, [(True, True)])
    path = next((candidate / 'traces').glob('*.json'))
    trace = json.loads(path.read_text())
    trace['operations'][1] = operation(deepcopy(trace['case']), 'candidate', 'B', True)
    path.write_text(json.dumps(trace))
    report = build_report(baseline, candidate)
    assert not report['evidence_gaps']
    assert report['paired']['all']['both_correct'] == 1
    assert report['entries'][0]['candidate']['probability_human'] == pytest.approx(.8)


def test_saved_final_vote_accepts_independent_feature_parts(tmp_path, case):
    baseline = source(tmp_path / 'old', case, [(False, False)])
    candidate = source(tmp_path / 'new', case, [(True, True)])
    path = next((candidate / 'traces').glob('*.json'))
    trace = json.loads(path.read_text())
    operation = trace['operations'][1]
    base = deepcopy(operation['events'][1]['data']['parsed']['base'])
    combined = dict(base=base, response_role=dict(option_A=dict(state='aligned'),
                                                 option_B=dict(state='shifted')))
    operation['events'][1]['data'] = dict(parsed=base, valid=True)
    operation['events'][2]['data'] = dict(parsed=combined, valid=True, channel='response_role_v1')
    operation['events'].append(dict(kind='ownership_features', data=dict(
        decision=dict(base_probability_a=.2, probability_a=1., triggered=True))))
    operation['events'][3]['data']['small_model_probability_a'] = 1.
    path.write_text(json.dumps(trace))
    report = build_report(baseline, candidate)
    assert not report['evidence_gaps']
    assert report['paired']['all']['improved'] == 1
    assert report['entries'][0]['candidate']['probability_human'] == 1.
    assert report['model_requests'] == 0


@pytest.mark.parametrize('change', ['mapping', 'score', 'prediction', 'duplicate_score'])
def test_independent_features_do_not_hide_invalid_vote_evidence(tmp_path, case, change):
    baseline = source(tmp_path / 'old', case, [(True, True)])
    candidate = source(tmp_path / 'new', case, [(True, True)])
    path = next((candidate / 'traces').glob('*.json'))
    trace = json.loads(path.read_text())
    events = trace['operations'][1]['events']
    if change == 'mapping':
        events[0]['data']['blind_case']['option_A'] = ['other reply']
    elif change == 'score':
        events[3]['data']['small_model_probability_a'] = .2
    elif change == 'prediction':
        events[3]['data']['human_option'] = 'B'
    else:
        score = deepcopy(events[3])
        score['data']['small_model_probability_a'] = .9
        events.append(score)
    path.write_text(json.dumps(trace))
    report = build_report(baseline, candidate)
    assert report['population']['compared_cases'] == 0
    assert report['population']['evidence_gap_cases'] == 1


@pytest.mark.parametrize('target', ['experiments/old', 'judges/j-base'])
def test_cli_never_writes_sources(tmp_path, monkeypatch, target):
    monkeypatch.setattr('scripts.evaluate_judge.versions.PRIVATE', tmp_path)
    with pytest.raises(SystemExit, match='不得写入'):
        cmd_saved_comparison(SimpleNamespace(baseline_experiment='old', experiment='new', output=tmp_path / target))


@pytest.mark.parametrize('name', ['../old', '/absolute', '.', '..', ''])
def test_cli_rejects_experiment_paths(tmp_path, name):
    with pytest.raises(ConfigError):
        cmd_saved_comparison(SimpleNamespace(baseline_experiment=name, experiment='new', output=tmp_path / 'out'))


@pytest.fixture
def saved_probe(tmp_path, case):
    directory = source(tmp_path / 'original', case,
                       [(True, False), (False, True), (True, True), (False, False)])
    path = directory / 'spec.json'
    spec = json.loads(path.read_text())
    spec['protocol'].update(gate_schema=3, dev_min_net_win_rate=0., max_failure_rate=.3)
    path.write_text(json.dumps(spec))
    (directory / 'state.json').write_text(json.dumps(dict(status='finished')))
    rows, failed = [], []
    records = [json.loads(line) for line in (directory / 'cases.jsonl').read_text().splitlines()]
    record, trace, path = save_case(directory, case, 5, True, True)
    record.update(status='failed', reason='saved extraction failed')
    trace['status'] = 'failed'
    path.write_text(json.dumps(trace))
    records.append(record)
    (directory / 'cases.jsonl').write_text('\n'.join(json.dumps(row) for row in records))
    for record in records:
        trace = json.loads((directory / 'traces' / (record['trace_ref'] + '.json')).read_text())
        row = dict(case_id=record['case_id'], trace_ref=record['trace_ref'],
                   chat_type=trace['case']['chat_type'])
        if record['status'] == 'failed':
            failed.append(dict(row, reason=record['reason']))
            continue
        correct = record['candidate_correct']
        probability = .8 if correct else .2
        rows.append(dict(row, context=trace['case']['context'],
            replies=dict(human=trace['case']['human_reply'], generated=trace['case']['ai_replies']),
            human_option='A', original_baseline_correct=record['baseline_correct'],
            baseline_correct=not record['baseline_correct'], candidate_correct=correct,
            full_probability_a=probability, full_probability_human=probability))
    probe = dict(schema=1, kind='saved_citation_addition_v1', experiment=directory.name,
        original_baseline_ref='j-base', original_candidate_ref='j-candidate',
        fit=dict(evaluation_used_for_fit=False), dimensions=dict(base=376, full=392),
        feature_encoding='citation_cues_v1', entries=rows, failed_entries=failed,
        evidence={str(path): sha256_file(path) for path in directory.rglob('*') if path.is_file()})
    output = tmp_path / 'probe'
    output.mkdir()
    (output / 'report.json').write_text(json.dumps(probe))
    return directory, output, probe


def test_probe_direct_comparison_uses_original_baseline_and_retains_failures(saved_probe, tmp_path, monkeypatch):
    from src.iteration import citation_ablation
    monkeypatch.setattr(citation_ablation, '_refit', lambda *a, **kw: pytest.fail('must not retrain'))
    directory, probe, _ = saved_probe
    paths = [path for root in (directory, probe) for path in root.rglob('*') if path.is_file()]
    before = {path: sha256_file(path) for path in paths}
    report = build_probe_report(directory, probe)
    assert report['paired']['all']['improved'] == report['paired']['all']['regressed'] == 1
    assert report['paired']['all']['ties'] == 2
    assert report['paired']['private']['total'] == 1
    assert report['coverage']['all']['population'] == 5
    assert report['coverage']['all']['failed'] == 1
    assert report['full_population_net_bounds'] == [-1, 1]
    assert report['diagnostic_gate']['verdict'] == 'observe'
    assert not report['promotion_eligible'] and not report['adoption_changed']
    assert not report['training_started'] and report['model_requests'] == 0
    assert report['sources']['baseline']['judge_ref'] == 'j-base'
    assert report['sources']['candidate']['judge_ref'] is None
    write_report(report, tmp_path / 'report')
    assert '未注册版本' in (tmp_path / 'report' / 'report.md').read_text()
    assert before == {path: sha256_file(path) for path in paths}


@pytest.mark.parametrize('change', ['duplicate', 'missing', 'baseline', 'context', 'mapping',
                                   'prediction', 'probability', 'failed_status', 'trace', 'spec'])
def test_probe_changed_binding_or_prediction_cannot_create_comparison(saved_probe, change):
    directory, output, probe = saved_probe
    row = probe['entries'][0]
    if change == 'duplicate':
        probe['entries'].append(deepcopy(row))
    elif change == 'missing':
        probe['failed_entries'] = []
    elif change == 'baseline':
        row['original_baseline_correct'] = False
    elif change == 'context':
        row['context'] = []
    elif change == 'mapping':
        row['human_option'] = 'B'
    elif change == 'prediction':
        row['candidate_correct'] = not row['candidate_correct']
    elif change == 'probability':
        row['full_probability_a'] = float('nan')
    elif change == 'failed_status':
        probe['entries'].append(probe['failed_entries'].pop())
    else:
        path = (directory / 'spec.json' if change == 'spec' else
                directory / 'traces' / (row['trace_ref'] + '.json'))
        path.write_text(path.read_text() + ' ')
    (output / 'report.json').write_text(json.dumps(probe))
    with pytest.raises((ValueError, ConfigError)):
        build_probe_report(directory, output)


def test_probe_uses_frozen_failure_limit_before_quality_decision(saved_probe):
    directory, output, probe = saved_probe
    path = directory / 'spec.json'
    spec = json.loads(path.read_text())
    spec['protocol']['max_failure_rate'] = .01
    path.write_text(json.dumps(spec))
    probe['evidence'][str(path)] = sha256_file(path)
    (output / 'report.json').write_text(json.dumps(probe))
    report = build_probe_report(directory, output)
    assert report['diagnostic_gate']['verdict'] == 'experiment_incomplete'
    assert report['diagnostic_outcome'] == 'insufficient_evidence'


def test_probe_cli_writes_only_new_analysis_and_preserves_probe(saved_probe, tmp_path, monkeypatch, capsys):
    directory, probe, _ = saved_probe
    monkeypatch.setattr('scripts.evaluate_judge.versions.PRIVATE', tmp_path)
    # The fixture source is outside experiments; the builder still receives the bound directory.
    original = build_probe_report
    monkeypatch.setattr('src.judge.diagnostics.saved_comparison.build_probe_report',
                        lambda expected, saved: original(directory, saved))
    args = SimpleNamespace(baseline_experiment=directory.name, probe=probe,
                           output=tmp_path / 'analysis' / 'direct')
    cmd_saved_comparison(args)
    assert '零模型请求' in capsys.readouterr().out
    with pytest.raises(SystemExit, match='已有直接比较'):
        cmd_saved_comparison(args)
