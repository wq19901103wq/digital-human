"""Overlap independent Judge work without changing frozen requests or scoring."""
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar, copy_context
from functools import wraps


def install(judge):
    if getattr(judge, '_parallel_proposal_transport', False):
        return judge
    if getattr(judge, 'config', {}).get('feature_channel') != 'response_role_v1':
        return judge
    from src.infrastructure import cache, tracing
    from src.judge import codex_transport
    from src.judge.scoring.response_role_runtime import ResponseRoleJudge

    # Only this channel has three independent requests before scoring.
    if type(judge) is not ResponseRoleJudge:
        return judge
    background = judge.probability_a.__func__.__globals__['background_features']
    original_ai = judge.is_ai
    original_features = judge.extract_features
    role = original_features.__func__.__globals__['role']
    original_stage = judge._extract_stage
    active = ContextVar('judge_parallel_proposal', default=None)

    def flush(state, task):
        # Keep CaseTrace writes on its owning thread. Worker events retain their
        # actual timestamps. Each task owns its buffer until it has finished.
        if state['sink']:
            for event in task['events']:
                state['sink'](event)
        task['events'].clear()

    def run(state, task, function, args):
        def capture(event):
            if event is not None:
                task['events'].append(event)

        token = tracing._sink.set(capture if state['sink'] else None)
        try:
            return function(*args)
        finally:
            tracing._sink.reset(token)

    def submit(state, function, *args):
        task = {'events': []}
        state['tasks'].append(task)
        task['future'] = state['pool'].submit(copy_context().run, run, state, task, function, args)
        return task

    def result(state, task):
        try:
            return task['future'].result()
        finally:
            flush(state, task)

    def propose(payload):
        return original_stage('proposal', judge.ownership_client, payload,
            background.VERSION, lambda: background.extract(judge.ownership_client, payload))

    def base_features(blind):
        with tracing.step('feature_part', {'part': 'base'}) as event:
            original = role.lr_retrain.extract(judge.feature_client, blind, judge._check_sources)
            event['response'] = {'parsed': original}
        return original

    @wraps(original_features)
    def extract_features(blind):
        state = active.get()
        if state is None:
            return original_features(blind)
        if 'proposal' not in state:
            payload = background.build_input(blind, blind.get('background',
                                               {'identities': [], 'facts': []}))
            state['proposal'] = submit(state, propose, payload)
        pending_base = submit(state, base_features, blind)
        # Reuse the frozen builders/parsers and the original base extractor,
        # including its retries; only their scheduling changes.
        parser = lambda raw: role.parse_role_response(raw, blind)
        with tracing.step('feature_part', {'part': 'response_role'}) as event:
            judge._check_sources()
            with codex_transport.instructions(role.developer_for(blind)), cache.validation(parser):
                raw = judge.feature_client.run(role.prompt_for(blind), role.response_schema(blind))
            judge._check_sources()
            response_role = parser(raw)
            event['response'] = {'parsed': response_role}
        features = {'base': result(state, pending_base), 'response_role': response_role}
        tracing.note('features', {'valid': True, 'parsed': features, 'channel': role.CHANNEL})
        return features

    @wraps(original_stage)
    def extract_stage(stage, client, payload, protocol, extract):
        state = active.get()
        pending = state.pop('proposal', None) if state is not None and stage == 'proposal' else None
        if pending is None:
            return original_stage(stage, client, payload, protocol, extract)
        return result(state, pending)

    @wraps(original_ai)
    def is_ai(*args, **kwargs):
        state = {'tasks': [], 'sink': tracing._sink.get()}
        token = active.set(state)
        try:
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix='judge-features') as pool:
                state['pool'] = pool
                return original_ai(*args, **kwargs)
        finally:
            try:
                for task in state['tasks']:
                    flush(state, task)
            finally:
                active.reset(token)

    judge.extract_features = extract_features
    judge._extract_stage = extract_stage
    judge.is_ai = is_ai
    judge._parallel_proposal_transport = True
    return judge


def install_builder(module):
    """Use the live scheduler after an archived builder validates its own assets."""
    name = '_build_judge' if hasattr(module, '_build_judge') else 'build_judge'
    original = getattr(module, name)
    if getattr(original, '_parallel_proposal_transport', False):
        return

    @wraps(original)
    def build(*args, **kwargs):
        return install(original(*args, **kwargs))

    build._parallel_proposal_transport = True
    setattr(module, name, build)
