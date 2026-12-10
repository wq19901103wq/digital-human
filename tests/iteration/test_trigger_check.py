import hashlib
import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from src.infrastructure.config import ConfigError
from src.iteration import experiment, pack_transport, trigger_check


@pytest.fixture(autouse=True)
def no_instance_policy(monkeypatch):
    monkeypatch.setattr(trigger_check.control, 'check', lambda: None)


def cases():
    return [dict(case_id=str(index), chat_type='group' if index < 8 else 'private',
                 context=[str(index)], human_reply='not a trigger selection input')
            for index in range(12)]


def generator(changed=(), *, failure=None):
    visited = []

    def prompt(case):
        visited.append(case['case_id'])
        if failure:
            raise failure
        return [case['context'], case['case_id'] in changed]

    return SimpleNamespace(build_prompt=prompt, visited=visited)


def test_narrow_change_outside_first_six_is_checked_without_reordering_cases():
    rows = cases()
    original = json.dumps(rows)
    baseline, candidate = generator(), generator({'5'})
    result = trigger_check.verify(baseline, candidate, ['retriever.policy'], rows)
    assert result['triggered'] and result['case_id'] == '5'
    assert result['checked'] == 9 and result['sample_size'] == 6
    assert baseline.visited == candidate.visited == ['0', '1', '2', '8', '9', '10', '3', '4', '5']
    assert result['baseline_prompt_sha256'] != result['candidate_prompt_sha256']
    assert json.dumps(rows) == original


def test_fast_path_stops_after_actual_difference():
    baseline, candidate = generator(), generator({'0'})
    experiment._verify_trigger(baseline, candidate, ['prompt'], cases())
    assert baseline.visited == candidate.visited == ['0']


@pytest.mark.parametrize('chat_type', ['group', 'private', 'unknown'])
def test_zero_coverage_requires_all_frozen_inputs_once(chat_type):
    rows = [{**row, 'chat_type': chat_type} for row in cases()]
    baseline, candidate = generator(), generator()
    evidence = {}
    with pytest.raises(ConfigError, match='全部 12 条冻结题目'):
        trigger_check.verify(baseline, candidate, ['prompt'], rows, observation=evidence)
    assert baseline.visited == candidate.visited == [str(index) for index in range(12)]
    assert evidence['checked'] == 12 and not evidence['triggered']


def test_llm_only_remains_exempt_and_empty_non_llm_fails_closed():
    baseline, candidate = generator(), generator()
    result = trigger_check.verify(baseline, candidate, ['llm.model'], cases())
    assert result['skipped'] == 'llm_only'
    assert not baseline.visited and not candidate.visited
    with pytest.raises(ConfigError, match='全部 0 条冻结题目'):
        trigger_check.verify(baseline, candidate, ['prompt'], [])


@pytest.mark.parametrize('query,changed', [('工程师', True), ('工程师', False), ('!!!', True)])
def test_tool_preflight_requires_real_result_difference_with_equal_visible_queries(query, changed):
    calls = [[], []]
    pair = []
    for side in range(2):
        def search(case, *, query, top_k, side=side):
            calls[side].append((query, top_k))
            return dict(results=[{'fact': 'prior'}] if changed and side else [])
        pair.append(SimpleNamespace(build_prompt=lambda case: ['unchanged'],
            _background=SimpleNamespace(tool_mode=True, search=search)))
    row = dict(case_id='c', chat_type='group', context=[{'text': query}],
               human_reply=['SECRET'], candidate_reply=['DO_NOT_QUERY'])
    observation = {}
    if changed and query == '工程师':
        result = trigger_check.verify(*pair, ['background.policy'], [row], observation=observation)
        assert result['trigger_kind'] == 'tool_response'
        assert result['baseline_result_count'] == 0 and result['candidate_result_count'] == 1
        assert not result['model_tool_call_observed']
        row['human_reply'] = ['DIFFERENT_SECRET']
        assert trigger_check.verify(*pair, ['background.policy'], [row]) == result
    else:
        with pytest.raises(ConfigError, match='feature 未触发'):
            trigger_check.verify(*pair, ['background.policy'], [row], observation=observation)
        assert not observation['triggered']
    assert calls[0] == calls[1]
    assert all(args == ('工程师', 3) for args in calls[0])
    assert bool(calls[0]) == (query == '工程师')


def test_tool_preflight_propagates_source_failure():
    def failed(*args, **kwargs):
        raise ConfigError('source changed')
    gen = SimpleNamespace(build_prompt=lambda case: [],
        _background=SimpleNamespace(tool_mode=True, search=failed))
    with pytest.raises(ConfigError, match='source changed'):
        trigger_check.verify(gen, gen, ['background.policy'],
                             [dict(case_id='c', context=[{'text': '工程师'}])])


def test_guard_failure_and_cancellation_propagate_without_searching_further(monkeypatch):
    baseline, candidate = generator(), generator(failure=ConfigError('source changed'))
    with pytest.raises(ConfigError, match='source changed'):
        trigger_check.verify(baseline, candidate, ['prompt'], cases())
    assert baseline.visited == candidate.visited == ['0']

    def stopped():
        raise trigger_check.control.StopRequested('cancelled')

    monkeypatch.setattr(trigger_check.control, 'check', stopped)
    baseline = generator()
    with pytest.raises(trigger_check.control.StopRequested, match='cancelled'):
        trigger_check.verify(baseline, generator(), ['prompt'], cases())
    assert not baseline.visited


def archive(tmp_path, monkeypatch):
    snapshot = tmp_path / 'snapshot'
    path = snapshot / 'src/iteration/experiment.py'
    path.parent.mkdir(parents=True)
    path.write_text('authenticated archive module\n')
    (snapshot / 'manifest.json').write_text(json.dumps({'files': {
        'src/iteration/experiment.py': hashlib.sha256(path.read_bytes()).hexdigest()}}))
    monkeypatch.setattr(experiment, '__file__', str(path))
    directory = tmp_path / 'experiment'
    directory.mkdir()
    (directory / 'spec.json').write_text(json.dumps({'kind': 'gen_ab'}))
    return snapshot, directory, path


@pytest.mark.parametrize('changed', [True, False])
def test_archive_transport_records_evidence_and_restores(tmp_path, monkeypatch, changed):
    snapshot, directory, path = archive(tmp_path, monkeypatch)
    original = experiment._verify_trigger
    with trigger_check.archived(snapshot, directory):
        if changed:
            experiment._verify_trigger(generator(), generator({'5'}), ['prompt'], cases())
        else:
            with pytest.raises(ConfigError, match='全部 12 条'):
                experiment._verify_trigger(generator(), generator(), ['prompt'], cases())
    assert experiment._verify_trigger is original
    receipt, = (directory / 'trigger_transports').glob('*.json')
    saved = json.loads(receipt.read_text())
    assert saved['triggered'] is changed
    assert saved['checked'] == (9 if changed else 12)
    assert saved['archive_experiment_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert saved['spec_sha256'] == hashlib.sha256((directory / 'spec.json').read_bytes()).hexdigest()
    assert not (directory / 'cases.jsonl').exists()


@pytest.mark.parametrize('failure', ['bytes', 'location', 'symlink'])
def test_archive_transport_rejects_unbound_module(tmp_path, monkeypatch, failure):
    snapshot, directory, path = archive(tmp_path, monkeypatch)
    original = experiment._verify_trigger
    if failure == 'bytes':
        path.write_text('changed\n')
    elif failure == 'location':
        monkeypatch.setattr(experiment, '__file__', __file__)
    else:
        target = tmp_path / 'outside.py'
        path.rename(target)
        path.symlink_to(target)
    with pytest.raises(ConfigError, match='authenticated archive'):
        with trigger_check.archived(snapshot, directory):
            pytest.fail('must reject before running')
    assert experiment._verify_trigger is original


def test_dispatch_transport_uses_shared_checker_only_for_gen_comparison(tmp_path, monkeypatch):
    snapshot, directory, _ = archive(tmp_path, monkeypatch)
    original = experiment._verify_trigger
    with pack_transport.trigger_transport(SimpleNamespace(kind='experiment'), snapshot, directory):
        assert experiment._verify_trigger is not original
        experiment._verify_trigger(generator(), generator({'5'}), ['prompt'], cases())
    assert experiment._verify_trigger is original
    for spec in ({'kind': 'judge_eval'}, {'kind': 'gen_ab', 'smoke': True}):
        (directory / 'spec.json').write_text(json.dumps(spec))
        with pack_transport.trigger_transport(SimpleNamespace(kind='experiment'), snapshot, directory):
            assert experiment._verify_trigger is original
    with pack_transport.trigger_transport(SimpleNamespace(kind='pack'), snapshot, directory):
        assert experiment._verify_trigger is original


@pytest.mark.parametrize('failure', [None, ConfigError('source changed'),
                                     trigger_check.control.StopRequested('cancelled')])
def test_dispatch_installs_checker_and_restores_after_worker_exit(tmp_path, monkeypatch, failure):
    snapshot, directory, _ = archive(tmp_path, monkeypatch)
    original = experiment._verify_trigger

    def run(*args):
        assert experiment._verify_trigger is not original
        experiment._verify_trigger(generator(), generator({'5'}, failure=failure), ['prompt'], cases())
        return 'completed'

    driver = SimpleNamespace(_run_modern=run)
    original_load = pack_transport.load_external_module
    monkeypatch.setattr(pack_transport, 'load_external_module', lambda name, path:
        driver if name == '_digital_human_authenticated_transport' else original_load(name, path))
    monkeypatch.setattr(pack_transport, 'install_judge_transport', lambda *args: None)
    monkeypatch.setattr(pack_transport, 'install_modern_recall_transport', lambda *args: None)
    for name in ('training_connection_transport', 'preflight_transport', 'generation_routes',
                 'history_queue_transport'):
        monkeypatch.setattr(pack_transport, name, lambda *args: nullcontext())
    args = SimpleNamespace(kind='experiment', timeout_seconds=360)
    if failure:
        with pytest.raises(type(failure), match=str(failure)):
            pack_transport.dispatch_worker(args, snapshot, directory, 'fewshot')
    else:
        assert pack_transport.dispatch_worker(args, snapshot, directory, 'fewshot') == 'completed'
    assert experiment._verify_trigger is original
    receipt, = (directory / 'trigger_transports').glob('*.json')
    saved = json.loads(receipt.read_text())
    assert saved['triggered'] is (failure is None)
    assert saved['checked'] == (0 if failure else 9)
