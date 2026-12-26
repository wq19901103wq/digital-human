"""Budget stops are scheduling decisions, never completed experiments."""
import json

import pytest

from src.infrastructure.storage import read_json, write_json
from src.iteration import branches, control, pack_transport, runner, versions


@pytest.fixture
def trial(tmp_path, monkeypatch):
    monkeypatch.setattr(versions, 'PRIVATE', tmp_path)
    branch = tmp_path / 'branches' / 'demo'
    record = dict(name='demo', id='r-0001', revision='v-0001', phase='development')
    write_json(branch / 'state.json', dict(paused=False, rounds=['r-0001'], revision='v-0001'))
    write_json(branch / 'rounds/r-0001.json', record)
    directory = tmp_path / 'experiments' / branches._trial_id(record, 'development')
    write_json(directory / 'spec.json', dict(kind='gen_ab', dataset='development',
        branch_round='demo/r-0001', branch_stage='development', protocol={'flip_extra_rounds': 0},
        record_contract={'case_ids': list(range(1000))}))
    return directory, branch / 'state.json'


def pair(index, net=0):
    return dict(case_id=str(index), status='ok', identified_baseline=net > 0,
                identified_candidate=net < 0, flip_verified=None if not net else
                dict(baseline_identified_final=net > 0, candidate_identified_final=net < 0))


def save(directory, rows):
    with (directory / 'cases.jsonl').open('a') as stream:
        for row in rows:
            stream.write(json.dumps(row) + '\n')
            stream.flush()


@pytest.mark.parametrize('net,workers', [(0, 1), (-1, 4), (1, 4)])
def test_checkpoint_drains_before_next_admission(trial, net, workers):
    directory, state = trial
    saved = [dict(pair(i), development_source='old') for i in range(198)]
    save(directory, [dict(case_id='0', status='failed'), *saved])
    called = []
    original = runner.completed_map

    def evaluate(index):
        called.append(index)
        if index == 198:
            return dict(case_id='198', status='failed')
        return pair(index, net if index == 199 else 0)

    def run():
        with control.job(directory), pack_transport.development_budget(directory), \
                pack_transport.case_time_slice(600):
            save(directory, runner.completed_map(evaluate, range(198, 208), workers))

    if net > 0:
        run()
        assert sorted(called) == list(range(198, 208))
    else:
        with pytest.raises(control.StopRequested, match='development_nonpositive_at_200'):
            run()
        assert sorted(called) == [198, 199, 200]
        assert read_json(directory / 'state.json')['status'] == 'needs_attention'
        assert len(runner._final_records(directory / 'cases.jsonl')[0]) == 201
    assert read_json(state)['paused'] == (net <= 0)
    assert runner.completed_map is original


@pytest.mark.parametrize('count', [199, 200, 201])
def test_resume_only_checks_at_boundary_and_never_pauses_a_new_revision(trial, count):
    directory, state = trial
    save(directory, [pair(i) for i in range(count)])
    write_json(state, {**read_json(state), 'revision': 'v-0002'})
    with pack_transport.development_budget(directory):
        if count == 200:
            with pytest.raises(control.StopRequested):
                list(runner.completed_map(lambda _: pytest.fail('unexpected work'), [200]))
        else:
            assert list(runner.completed_map(pair, [] if count < 200 else [201])) == (
                [] if count < 200 else [pair(201)])
    assert not read_json(state)['paused']


@pytest.mark.parametrize('enabled,expected', [('0', ['a', 'b', 'c']), ('1', ['b', 'c'])])
def test_resume_can_keep_refusals_without_counting_them_as_success(trial, monkeypatch, enabled, expected):
    directory, _ = trial
    monkeypatch.setenv('DH_RETAIN_REFUSALS', enabled)
    save(directory, [pair(i) for i in range(201)])
    for cid, error in [('a', 'LLMRefusal'), ('b', 'LLMError')]:
        save(directory, [dict(case_id=cid, status='failed', trace_ref=cid)])
        write_json(directory / 'traces' / (cid + '.json'), dict(operations=[dict(error=dict(type=error))]))
    items = list(enumerate([dict(case_id=cid) for cid in 'abc']))
    with pack_transport.development_budget(directory), pack_transport.case_time_slice(600):
        save(directory, runner.completed_map(lambda item: pair(item[1]['case_id']), items))
    rows, _ = runner._final_records(directory / 'cases.jsonl')
    assert [cid for cid in 'abc' if rows[cid]['status'] == 'ok'] == expected


@pytest.mark.parametrize('other', [
    dict(dataset='fixed_test'), dict(kind='judge_eval'), dict(smoke=True), dict(branch_round=None),
    dict(branch_stage='entry'), dict(protocol={'flip_extra_rounds': 2}),
    dict(record_contract={'case_ids': list(range(200))}),
])
def test_unaffected_jobs_keep_the_original_pool(trial, other):
    directory, _ = trial
    spec = directory / 'spec.json'
    write_json(spec, {**read_json(spec), **other})
    original = runner.completed_map
    with pack_transport.development_budget(directory):
        assert runner.completed_map is original
