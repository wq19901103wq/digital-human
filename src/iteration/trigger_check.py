"""Find an actual generator input change within the frozen evaluation cases."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import time
import uuid

from src.infrastructure.config import ConfigError
from src.infrastructure.storage import write_once_json
from src.iteration import control


MODE = 'stratified_then_remaining_prompt_or_wiki_result_v2'


def _wiki_trigger(baseline_gen, candidate_gen, case, result):
    """Offline potential coverage, not evidence that the model chose to query."""
    from src.share.memory.wiki_library import valid_arguments
    backgrounds = [getattr(gen, '_background', None) for gen in (baseline_gen, candidate_gen)]
    if not all(getattr(bg, 'tool_mode', False) and callable(getattr(bg, 'search', None))
               for bg in backgrounds):
        return False
    # Queries depend only on visible input, never the answer or either output.
    queries = dict.fromkeys(message.get('text', '').strip()[:120]
                            for message in case.get('context', [])[-3:])
    for query in queries:
        args = dict(query=query, top_k=3)
        if not valid_arguments(args):
            continue
        control.check()
        outputs = [bg.search(case, **args) for bg in backgrounds]
        serialized = [json.dumps(value, sort_keys=True, ensure_ascii=False) for value in outputs]
        result['tool_queries_checked'] = result.get('tool_queries_checked', 0) + 1
        if serialized[0] != serialized[1]:
            result.update(triggered=True, trigger_kind='tool_response', case_id=str(case['case_id']),
                tool_name='search_wiki', tool_arguments=args,
                baseline_tool_sha256=hashlib.sha256(serialized[0].encode()).hexdigest(),
                candidate_tool_sha256=hashlib.sha256(serialized[1].encode()).hexdigest(),
                baseline_result_count=len(outputs[0]['results']),
                candidate_result_count=len(outputs[1]['results']),
                model_tool_call_observed=False)
            return True
    return False


def verify(baseline_gen, candidate_gen, diff, cases, *, observation=None):
    """Require a changed prompt or real optional-tool result on frozen input."""
    result = observation if observation is not None else {}
    result.update(policy=MODE, total=len(cases), checked=0, triggered=False)
    if not any(not key.startswith('llm.') for key in diff):
        result['skipped'] = 'llm_only'
        return result
    sample = []
    for chat_type in ('group', 'private'):
        sample.extend([index for index, case in enumerate(cases)
                       if case.get('chat_type') == chat_type][:3])
    sample = sample[:6] or list(range(min(3, len(cases))))
    sampled = set(sample)
    result['sample_size'] = len(sample)
    order = sample + [index for index in range(len(cases)) if index not in sampled]
    for index in order:
        control.check()
        case = cases[index]
        pair = (baseline_gen, candidate_gen)
        options = {'forced_reply': False} if any(getattr(g, 'pipeline', None) for g in pair) else {}
        baseline, candidate = [json.dumps(g.build_prompt(case, **options), sort_keys=True,
                                          ensure_ascii=False) for g in pair]
        result['checked'] += 1
        if baseline != candidate:
            result.update(triggered=True, trigger_kind='prompt', case_id=str(case['case_id']),
                baseline_prompt_sha256=hashlib.sha256(baseline.encode()).hexdigest(),
                candidate_prompt_sha256=hashlib.sha256(candidate.encode()).hexdigest())
            print(f"Trigger preflight: changed input found after {result['checked']}/{len(cases)} cases",
                  flush=True)
            return result
        if options:
            kind = case['chat_type']
            policies = [getattr(g.pipeline, 'policy', {}) for g in pair]
            applicable = [{k: v for k, v in p.items() if k in (kind, 'judge', 'edit_chats')
                           or (k == 'phrases' and kind == 'group')} for p in policies]
            if applicable[0] != applicable[1]:
                result.update(triggered=True, trigger_kind='reply_policy', case_id=str(case['case_id']),
                              model_tool_call_observed=False)
                return result
        if _wiki_trigger(baseline_gen, candidate_gen, case, result):
            print(f"Trigger preflight: changed Wiki result after {result['checked']}/{len(cases)} cases "
                  '(offline query; model usage remains to be measured)', flush=True)
            return result
        if result['checked'] == len(sample) or result['checked'] % 10 == 0:
            print(f"Trigger preflight: {result['checked']}/{len(cases)} inputs unchanged; "
                  'continuing within frozen cases', flush=True)
    raise ConfigError(f'触发预检失败：全部 {len(cases)} 条冻结题目输入相同，feature 未触发。先修实验。')


@contextmanager
def archived(snapshot, directory):
    """Use the same trigger search in an authenticated worker, recording evidence."""
    from src.iteration import experiment

    snapshot, directory = Path(snapshot).resolve(), Path(directory)
    relative = 'src/iteration/experiment.py'
    target = snapshot / relative
    manifest = json.loads((snapshot / 'manifest.json').read_text())
    if (Path(experiment.__file__).resolve() != target or target.is_symlink()
            or hashlib.sha256(target.read_bytes()).hexdigest() != manifest['files'].get(relative)):
        raise ConfigError('trigger transport requires authenticated archive experiment module')
    original = experiment._verify_trigger
    provenance = dict(schema=1, policy=MODE, runtime_ref=snapshot.name,
        archive_experiment_sha256=manifest['files'][relative],
        implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        spec_sha256=hashlib.sha256((directory / 'spec.json').read_bytes()).hexdigest())

    def checked(baseline_gen, candidate_gen, diff, cases):
        result = {}
        started = time.monotonic()
        try:
            return verify(baseline_gen, candidate_gen, diff, cases, observation=result)
        finally:
            write_once_json(directory / 'trigger_transports' / (uuid.uuid4().hex + '.json'),
                {**provenance, **result, 'elapsed_seconds': time.monotonic() - started,
                 'created_at': time.time()})

    experiment._verify_trigger = checked
    try:
        yield
    finally:
        experiment._verify_trigger = original
