"""Replay saved recall queries through the online session, without model requests."""
import json
from pathlib import Path

from src.data.history.sources import require
from src.generator.draft import DraftRuntime
from src.generator.fewshot.learned_selection import recall
from src.generator.fewshot.prepare import thaw_value
from src.infrastructure import tracing
from src.infrastructure.config import sha256_file


def inspect(instance, generator, source_trace, example_ids, trace_dir, *,
            saved_inputs=None, case_id=None, data_ref=None, sent_replies=None):
    require((source_trace is None) != (saved_inputs is None), '提供 trace 或保存输入之一')
    path = Path(source_trace or saved_inputs)
    if saved_inputs is None:
        require(case_id is None, 'case-id 仅适用于保存输入')
        source = json.loads(path.read_text())
        request = source['case']['request']
        queries = [event['data']['queries'] for operation in source['operations']
                   for event in operation['events'] if event['kind'] == 'fewshot_query']
        require(len(queries) == 1, '召回诊断要求唯一的已保存检索语句')
        queries = queries[0]
    else:
        require(isinstance(case_id, str) and bool(case_id), '保存输入要求 case-id')
        matches = [row for line in path.read_text().splitlines() if line.strip()
                   for row in [json.loads(line)] if row['id'] == case_id]
        require(len(matches) == 1, '保存输入要求唯一匹配的 case-id')
        request = {'request_id': case_id, 'input': matches[0]['input']}
        queries = None
    source_hash = sha256_file(path)
    evidence = json.loads(Path(sent_replies).read_text()) if sent_replies is not None else None
    trace = tracing.CaseTrace(Path(trace_dir), {'case_id': request['request_id']},
                              {'kind': 'offline-recall-diagnostic', 'cache': {'enabled': False}})
    runtime = None
    try:
        runtime = DraftRuntime(instance, generator_ref=generator, data_ref=data_ref, sent_replies=evidence)
        session = runtime.generator._retriever
        case = runtime.inputs.create(request['input'])

        class DiagnosticSession:
            def retrieve(self, **options):
                return session.retrieve(**options, diagnostic_ids=tuple(example_ids))

        with trace.operation('recall', 'diagnostic', 0,
                {('source_trace_sha256' if saved_inputs is None else 'saved_inputs_sha256'): source_hash}), \
                runtime.inputs.generation(case, source_overlap=runtime.source_overlap):
            rows = recall(DiagnosticSession(), case, queries=queries,
                same_sender_recall=runtime.generator._cfg.get('retriever', {}).get('same_sender_recall'),
                source_overlap_policy=runtime.generator._cfg.get('retriever', {}).get('source_overlap_policy'))
        trace.finish('ok')
        examples = {str(row['id']): row for row in session.pool.rows if str(row['id']) in example_ids}
        return {'binding': runtime.binding,
                ('source_trace_sha256' if saved_inputs is None else 'saved_inputs_sha256'): source_hash,
                'queries': queries, 'trace_path': str(trace.path),
                'recalled_ids': [row['id'] for row in rows],
                'examples': {key: {'reply': list(row['reply']),
                    'incoming': list(session.pool.incoming_turn_texts(row)),
                    'context_messages': thaw_value(row['context_messages']),
                    'source_span': thaw_value(row['source_span']),
                    'source_provenance': row.get('source_provenance')}
                    for key, row in examples.items()},
                'diagnostics': [event for event in trace.value['operations'][0]['events']
                                if event['kind'].endswith('_diagnostics')]}
    except BaseException:
        trace.finish('failed')
        raise
    finally:
        if runtime is not None:
            runtime.close()
