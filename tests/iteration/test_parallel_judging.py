"""Paired Judge scheduling: overlap, cache identity, trace ownership and recovery."""
import json
from contextvars import ContextVar
from threading import Barrier, Event, get_ident

import pytest

from src.infrastructure import cache, tracing
from src.infrastructure.storage import write_json
from src.iteration import control, experiment, runner
from src.iteration.progress import RunProgress
from tests.iteration.test_single_draw_judge import priv, _small_settings, _mock_gen_components
from leakage_support import isolated_legacy_provenance


@pytest.fixture
def progress(tmp_path):
    directory = tmp_path / 'experiments' / 'paired'
    write_json(directory / 'spec.json', {'kind': 'gen_ab', 'dataset': 'development'})
    write_json(directory / 'state.json', {'status': 'running'})
    progress = RunProgress(directory)
    progress.start_case({'case_id': 'one', 'human_reply': ['human'], 'context': []})
    # Preserve the normal runner's operation numbering and both generation traces.
    for branch in ('baseline', 'candidate'):
        with progress.trace.operation('generation', branch, 0, {}):
            pass
    return progress


@pytest.mark.parametrize('same_reply', [False, True])
def test_pair_overlaps_preserves_context_cache_and_trace(progress, monkeypatch, same_reply):
    case = progress.trace.value['case']
    owner = get_ident()
    barrier = Barrier(2)
    request_context = ContextVar('paired_request_context', default=None)
    produced, observed, live = [], [], []
    save = progress.trace.save

    def save_on_owner():
        assert get_ident() == owner
        live.extend(op for op in progress.trace.value['operations']
                    if op['kind'] == 'judge' and op['events'] and op['status'] == 'running')
        save()

    monkeypatch.setattr(progress.trace, 'save', save_on_owner)

    class Scorer:
        mode = 'test'

        def __init__(self, branch):
            self.branch = branch
            self.on_progress = object()

        def is_ai(self, received_case, replies):
            assert received_case is case
            assert request_context.get() == 'instructions'
            assert control.job_directory() == progress.exp_dir.resolve()
            scope = cache._scope.get()['context']
            assert scope['branch'] == self.branch
            assert scope['operation_index'] == (2 if self.branch == 'baseline' else 3)
            assert scope['round'] == 0
            barrier.wait(timeout=5)  # A serial implementation cannot pass.
            observed.append((self.branch, replies))

            def produce():
                produced.append(list(replies))
                with tracing.step('request', {'replies': replies}) as event:
                    event['response'] = {'identified_ai': replies == ['baseline']}
                return replies == ['baseline']

            self.last_verdict = cache.memo('judge', {'replies': replies}, produce)
            return self.last_verdict

    scorers = [Scorer(branch) for branch in ('baseline', 'candidate')]
    callbacks = [scorer.on_progress for scorer in scorers]
    replies = (['baseline'], ['baseline' if same_reply else 'candidate'])
    token = request_context.set('instructions')
    job_token = control._job_directory.set(progress.exp_dir)
    try:
        assert progress.judge_pair(scorers, case, replies) == [True, same_reply]
    finally:
        control._job_directory.reset(job_token)
        request_context.reset(token)
    assert len(produced) == (1 if same_reply else 2)
    assert sorted(observed) == [('baseline', replies[0]), ('candidate', replies[1])]
    assert [scorer.last_verdict for scorer in scorers] == [True, same_reply]
    assert [scorer.on_progress for scorer in scorers] == callbacks
    assert cache._scope.get() is None and tracing._sink.get() is None
    assert live  # Updates reach disk while the calls are still in progress.
    doc = json.loads(progress.trace.path.read_text())
    ops = doc['operations'][2:]
    assert [op['branch'] for op in ops] == ['baseline', 'candidate']
    assert all(op['status'] == 'ok' for op in ops)
    assert [op['result']['identified_ai'] for op in ops] == [True, same_reply]
    assert max(op['started_at'] for op in ops) < min(op['ended_at'] for op in ops)
    store = cache.get_store(progress.exp_dir.parent.parent / '.cache')
    history = [row for row in store.history(experiment_id='paired')
               if row['layer'] == 'judge']
    assert sorted((row['operation_index'], row['branch']) for row in history) == [
        (2, 'baseline'), (3, 'candidate')]
    # Existing serial callers reuse the exact same entries and keep their scopes.
    for reply in replies:
        with progress.trace.operation('judge', 'baseline', 0, {}):
            assert cache.memo('judge', {'replies': reply}, lambda: pytest.fail('cache miss')) == (
                reply == ['baseline'])


@pytest.mark.parametrize('failed_side', [0, 1])
@pytest.mark.parametrize('error', [ValueError, KeyboardInterrupt])
def test_pair_failure_drains_workers_and_next_case_is_clean(progress, failed_side, error):
    barrier = Barrier(2)
    finished = [Event(), Event()]
    fail = True

    class Scorer:
        def __init__(self, side):
            self.side = side
            self.on_progress = object()

        def is_ai(self, case, replies):
            try:
                barrier.wait(timeout=5)
                with tracing.step('request', {'side': self.side}):
                    if fail and self.side == failed_side:
                        raise error('side failed')
                return self.side == 0
            finally:
                finished[self.side].set()

    scorers = [Scorer(side) for side in (0, 1)]
    callbacks = [scorer.on_progress for scorer in scorers]
    case = progress.trace.value['case']
    with pytest.raises(error, match='side failed'):
        progress.judge_pair(scorers, case, (['baseline'], ['candidate']))
    assert all(event.is_set() for event in finished)
    assert [scorer.on_progress for scorer in scorers] == callbacks
    ops = json.loads(progress.trace.path.read_text())['operations'][2:]
    assert ops[failed_side]['status'] == 'failed'
    assert ops[1 - failed_side]['status'] == 'ok'
    assert cache._scope.get() is None and tracing._sink.get() is None
    fail = False
    assert progress.judge_pair(scorers, case, (['baseline'], ['candidate'])) == [True, False]


@pytest.mark.usefixtures('isolated_legacy_provenance')
@pytest.mark.parametrize('workers', [1, 2])
def test_runner_overlaps_single_votes_and_reuses_scorers(priv, monkeypatch, workers):
    _small_settings(monkeypatch, extra_rounds=0)
    directory = experiment.create_gen_experiment(
        'development', 'paired judge scheduling', {'llm': {'model': 'm2'}}, exp_id='paired-run')
    _mock_gen_components(monkeypatch)
    barriers = {f'd{i}': Barrier(2) for i in range(6)}
    instances, seen = [], []

    class Scorer:
        def __init__(self):
            self.busy = False
            instances.append(self)

        def is_ai(self, case, replies):
            assert not self.busy
            self.busy = True
            try:
                barriers[case['case_id']].wait(timeout=5)
                seen.append((case['case_id'], replies[0], id(self)))
                return replies == ['m1']
            finally:
                self.busy = False

    monkeypatch.setattr(runner, 'build_judge', lambda *args: Scorer())
    runner.run_gen_experiment(directory, workers=workers)
    assert len(instances) == (2 if workers == 1 else 2 * (workers + 1))
    assert len(seen) == 12
    assert len({item[2] for item in seen}) == 2 * workers
    rows, _ = runner._final_records(directory / 'cases.jsonl')
    assert len(rows) == 6 and all(row['status'] == 'ok' for row in rows.values())
    assert all(row['identified_baseline'] and not row['identified_candidate'] for row in rows.values())
    assert experiment.state_of(directory)['metrics']['net_win_confirmed'] == 6
