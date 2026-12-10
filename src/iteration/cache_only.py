"""Resume an ordinary Judge comparison using only its exact request cache."""
from __future__ import annotations

from contextlib import contextmanager
from threading import local
import time
import uuid


@contextmanager
def comparison(directory):
    from src import llm
    from src.infrastructure import cache
    from src.infrastructure.config import ConfigError
    from src.infrastructure.storage import write_json
    from src.iteration import control, experiment, progress, runner

    spec = experiment.spec_of(directory)
    if (spec['kind'] != experiment.KIND_JUDGE_EVAL
            or spec.get('comparison') or spec.get('saved_draw_replay') or spec.get('lr_retrain')):
        raise control.StopRequested('cache_only_requires_ordinary_judge_comparison')
    report_path = directory / 'cache_only_runs' / (uuid.uuid4().hex + '.json')
    report = dict(schema=1, policy='exact_request_cache_only_v1', experiment_id=spec['id'],
                  data_ref=spec['data_ref'], dataset=spec['dataset'], pack_ref=spec['pack_ref'],
                  pack_sha256=spec.get('pack_sha256'), baseline_ref=spec['baseline_ref'],
                  candidate_ref=spec['candidate_ref'], real_requests=0, cases=[],
                  started_at=time.time(), status='running')
    original_memo = cache.memo
    original_request = control.request
    original_llm_request = llm.request
    original_completed = runner.completed_map
    original_build = runner.build_judge
    original_judges = {kind: kind.judge for kind in (progress.RunProgress, progress.ParallelCaseProgress)}
    worker = local()

    class MissingRequest(BaseException):
        def __init__(self, layer, identity=None):
            context = (cache._scope.get() or {}).get('context')
            self.details = dict(layer=layer)
            if context:
                self.details.update(case_id=context['case_id'], branch=context['branch'],
                                    round=context['round'],
                                    key=cache.memo_key(layer, identity, context) if identity is not None else None)
            super().__init__('cached request unavailable; model calls are disabled')

    def memo(layer, identity, produce, **kwargs):
        if layer == 'llm_request':
            def blocked():
                raise MissingRequest(layer, identity)
            produce = blocked
        return original_memo(layer, identity, produce, **kwargs)

    @contextmanager
    def request():
        raise MissingRequest('unscoped_request')
        yield

    def build(settings, info):
        scorer = original_build(settings, info)
        if info['dir'].name == spec['candidate_ref']:
            worker.candidate = scorer
        return scorer

    def judged(original):
        def unavailable(error, branch, round):
            if isinstance(error, MissingRequest):
                return dict(status='missing_request', **error.details)
            return dict(status='configuration_error', branch=branch, round=round,
                        error=dict(type=type(error).__name__, message=str(error)))

        def judge(current, scorer, case, replies, branch, round=0):
            worker.progress = current
            try:
                result = original(current, scorer, case, replies, branch, round)
            except (MissingRequest, ConfigError) as failure:
                worker.observation['sides'][branch] = unavailable(failure, branch, round)
                if branch == 'baseline' and round == 0:
                    candidate = getattr(worker, 'candidate', None)
                    if candidate is None:
                        raise control.StopRequested('cache_only_candidate_not_initialized')
                    try:
                        result = original(current, candidate, case, replies, 'candidate', round)
                    except (MissingRequest, ConfigError) as candidate_failure:
                        worker.observation['sides']['candidate'] = unavailable(
                            candidate_failure, 'candidate', round)
                    else:
                        worker.observation['sides']['candidate'] = dict(
                            status='completed_without_requests', round=round, identified_ai=bool(result))
                raise
            worker.observation['sides'][branch] = dict(
                status='completed_without_requests', round=round, identified_ai=bool(result))
            return result
        return judge

    def completed(function, items, workers=1):
        observations = []

        def evaluate(item):
            worker.observation = dict(case_id=str(item[1]['case_id']), sides={})
            worker.progress = None
            try:
                record = function(item)
            except (MissingRequest, ConfigError) as failure:
                blocked = any(side['status'] == 'configuration_error'
                              for side in worker.observation['sides'].values())
                if isinstance(failure, ConfigError) and not blocked:
                    raise
                if worker.progress is not None:
                    worker.progress.finish_case(dict(status='configuration_error' if blocked else 'cache_missing'))
                worker.observation['status'] = 'blocked' if blocked else 'pending'
                record = None
            else:
                worker.observation['status'] = record['status']
            return record, worker.observation

        for record, observation in original_completed(evaluate, items, workers):
            observations.append(observation)
            report['cases'] = observations
            if record is not None:
                yield record
        if any(observation['status'] == 'blocked' for observation in observations):
            report['status'] = 'cache_only_blocked'
            raise control.StopRequested('cache_only_configuration_error')
        if any(observation['status'] == 'pending' for observation in observations):
            report['status'] = 'cache_only_incomplete'
            raise control.StopRequested('cache_only_incomplete')
        report['status'] = 'completed'

    try:
        cache.memo = memo
        control.request = llm.request = request
        runner.completed_map = completed
        runner.build_judge = build
        for kind, original in original_judges.items():
            kind.judge = judged(original)
        yield
    finally:
        cache.memo = original_memo
        control.request = original_request
        llm.request = original_llm_request
        runner.completed_map = original_completed
        runner.build_judge = original_build
        for kind, original in original_judges.items():
            kind.judge = original
        report['ended_at'] = time.time()
        if report['status'] == 'running':
            report['status'] = 'interrupted'
        write_json(report_path, report)
        print(f'Cache-only resume: {report_path}; real model requests=0', flush=True)
