"""Resumable Wiki pair material production; no fit, verdict or serving change."""
from collections import Counter
from pathlib import Path
from threading import local
import json
import time

from src.data import wiki_pairs as material
from src.data.history.sources import load, stamp
from src.infrastructure import cache, tracing
from src.infrastructure.config import ConfigError, sha256_file, valid_name
from src.infrastructure.storage import file_lock, read_json, write_json, write_once_json
from src.judge.corrected import CodexJudgeClient
from src.share.library import require_library
from src.share.memory import wiki_library
from src.share.memory.wiki_library import WikiLibrary
from . import datasets, versions
from .materials.seals import InputSeal
from .parallel import completed_map


def reusable_claims(previous, old_spec, cases, feature_config):
    """Reuse dialogue extraction only with the exact saved request and response.

    Evidence/proposals are not reused across changed retrieval. Source/role
    admission is owned by prepare(); these are only request-identity checks.
    """
    path = previous / 'proposals.json'
    if not path.exists():
        return {}, {}, []
    value = read_json(path)
    if value['identity'] != cache.digest(old_spec):
        raise ConfigError('复用断言的材料检查点绑定不符')
    claims, prior, paths = {}, {}, [path]
    for case in cases:
        key = case['case_id']
        entry = value['entries'].get(key, {})
        if entry.get('input_sha256') != cache.digest(case) or 'claim' not in entry:
            continue
        trace_path = previous / 'traces' / (valid_name(entry['trace_ref']) + '.json')
        if not trace_path.exists():
            continue
        trace = read_json(trace_path)
        paths.append(trace_path)
        if trace.get('case_id') != key:
            raise ConfigError('复用断言的请求记录题目不符')
        expected = dict(prompt=material.claim_prompt(case), schema=material.claim_schema(),
                        config=feature_config)
        for operation in trace.get('operations', []):
            if operation.get('kind') != 'wiki_claim' or operation.get('status') != 'ok':
                continue
            for event in operation.get('events', []):
                if (event.get('kind') == 'codex' and event.get('status') == 'ok'
                        and event.get('request') == expected):
                    claim = material.parse_claim(event['response']['text'], case)
                    if claim != entry['claim']:
                        raise ConfigError('复用断言与原始模型响应不符')
                    claims[key] = claim
        if key in claims and 'evidence' in entry:
            prior[key] = dict(matched_facts=entry['evidence']['matched_facts'],
                returned_facts=len(entry['evidence']['facts']))
    return claims, prior, paths


def prepare(directory, data_ref, share_ref, baseline_ref, limit, selection_from=None,
            claims_from=()):
    history = load(versions.data_version_dir(valid_name(data_ref)))
    baseline = versions.judge_dir(valid_name(baseline_ref))
    origin_path = baseline['dir'] / 'source_judge.json'
    origin = read_json(origin_path)
    # Existing citation supplement supplies extra occupied training events. The
    # source rows are independently authenticated by HistorySources, not trusted
    # merely because they were stored beside a model.
    if origin.get('origin') != 'citation_supplement_gbdt_v1':
        raise ConfigError('本材料策略需要现用引用补样基线')
    parent = versions.PRIVATE / 'judge_training' / valid_name(origin['study'])
    source_path = parent / 'sources.json'
    extra = read_json(source_path)['train']
    library_path = versions.PRIVATE / 'share' / valid_name(share_ref) / 'content' / 'library.json'
    admission = require_library(library_path)
    account = baseline['config']['background']['self_account']
    library = WikiLibrary(admission, history, account)
    reuse, previous_batches, selection_inputs = None, {}, []
    for name in dict.fromkeys(([selection_from] if selection_from else []) + list(claims_from)):
        previous = versions.PRIVATE / 'judge_materials' / valid_name(name)
        if previous == directory:
            raise ConfigError('复用材料需要独立的新批次')
        paths = [previous / 'spec.json', previous / 'sources.json']
        selection_inputs.extend(paths)
        old_spec, old_sources = map(read_json, paths)
        if (any(old_spec.get(key) != value for key, value in dict(data_ref=data_ref,
                share_ref=share_ref, baseline_ref=baseline_ref).items())
                or old_spec.get('cases_sha256') != cache.digest(old_sources['cases'])):
            raise ConfigError('复用选样的数据、Wiki、基线或题目绑定不符')
        previous_batches[name] = previous, old_spec
        if name == selection_from:
            reuse = old_sources['cases']
    index = material.source_index(library)
    cases, selection = material.select(history, limit, extra, reuse=reuse)
    claims, prior, claim_inputs, claim_origins = {}, {}, [], {}
    # Source order is explicit and frozen. Reuse does not choose the queue or
    # cherry-pick among responses; the first matching saved request wins.
    for name, (previous, old_spec) in previous_batches.items():
        found, retrieval, paths = reusable_claims(previous, old_spec,
            [case for case in cases if case['case_id'] not in claims],
            baseline['config']['feature_llm'])
        claims.update(found)
        prior.update(retrieval)
        claim_inputs.extend(paths)
        claim_origins.update(dict.fromkeys(found, name))
    inputs = [*history.files, *(datasets.case_path(versions.data_version_dir(data_ref), role)
        for role in ('judge_training', 'judge_development', 'fixed_test', 'gen_learning')),
        origin_path, baseline['dir'] / 'config.json', source_path, library_path,
        Path(__file__), Path(material.__file__), Path(wiki_library.__file__),
        *selection_inputs, *claim_inputs]
    spec = dict(schema=1, kind=material.POLICY, data_ref=data_ref, share_ref=share_ref,
        baseline_ref=baseline_ref, limit=limit, cases_sha256=cache.digest(cases),
        feature_config=baseline['config']['feature_llm'],
        library_sha256=library.digest, selection=selection, selection_from=selection_from,
        claims_from=list(claims_from), claim_origins=claim_origins,
        reused_claims=claims, prior_retrieval=prior,
        inputs={str(path.resolve()): sha256_file(path) for path in inputs},
        adopted=False, certified_for_training=False)
    # Entry validation hashes direct inputs once; per-case checks only watch
    # their captured stamps. Share and HistorySources own provenance checks.
    seal = InputSeal({Path(path): stamp(Path(path)) for path in spec['inputs']})
    for name, value in (('spec.json', spec), ('sources.json', {'cases': cases})):
        path = directory / name
        write_once_json(path, value)
    seal.check()
    return spec, cases, library, index, seal


def diagnose_claims(spec, cases, library, index, seal):
    """Trace existing exact-request claims through retrieval, without a client.

    Missing claims remain missing. Counts describe mechanical retrieval stages,
    not assertion truth, semantic coverage or certified training pairs.
    """
    entries, counts = [], Counter()
    for case in cases:
        saved = spec.get('reused_claims', {}).get(case['case_id'])
        if saved is None:
            counts['missing_claim'] += 1
            continue
        # prepare() already parsed and authenticated this exact saved response.
        # No per-case checkpoint is written; check input stamps before publishing.
        claim = saved
        entry = dict(case_id=case['case_id'], claim=claim)
        if claim['status'] == 'rejected':
            category = 'no_assertion'
        else:
            diagnostics = {}
            context = material.evidence(library, case, index, query=claim['query'],
                                        diagnostics=diagnostics)
            entry.update(retrieval=diagnostics, evidence=context)
            category = ('no_admitted_record' if not diagnostics['admitted_records'] else
                'no_query_match' if not diagnostics['query_matched_records'] else
                'material_filter' if not context['matched_facts'] else
                'retrieval_budget' if not context['facts'] else 'facts_returned_unreviewed')
        entries.append(dict(entry, category=category))
        counts[category] += 1
    seal.check()
    return dict(mode='offline_retrieval_diagnosis', identity=cache.digest(spec),
        total=len(cases), counts=dict(counts), entries=entries,
        model_requests=0, adopted=False, certified_for_training=False,
        formal_comparison_started=False, absence_is_not_evidence=True)


def run(name, data_ref, share_ref, baseline_ref, *, limit=120, workers=4, preflight=0,
        selection_from=None, claims_from=(), diagnose_only=False):
    if type(workers) is not int or not 1 <= workers <= 4:
        raise ConfigError('Wiki 材料并发须为 1–4')
    if type(preflight) is not int or not 0 <= preflight <= limit:
        raise ConfigError('Wiki 材料预检须为 0–limit')
    directory = versions.PRIVATE / 'judge_materials' / valid_name(name)
    with file_lock(directory / '.lock', blocking=False):
        started = time.monotonic()
        spec, cases, library, index, seal = prepare(
            directory, data_ref, share_ref, baseline_ref, limit, selection_from, claims_from)
        if diagnose_only:
            report = diagnose_claims(spec, cases[:preflight] if preflight else cases,
                                     library, index, seal)
            write_json(directory / 'diagnostics.json', report)
            return report
        path = directory / 'proposals.json'
        value = read_json(path) if path.exists() else dict(identity=cache.digest(spec), entries={})
        if value['identity'] != cache.digest(spec):
            raise ConfigError('Wiki 材料检查点绑定变化')
        by_id = {case['case_id']: case for case in cases}
        for key, entry in value['entries'].items():
            if key not in by_id or entry['input_sha256'] != cache.digest(by_id[key]):
                raise ConfigError('Wiki 材料检查点来源变化')
            if entry['status'] == 'ok':
                claim = material.parse_claim(json.dumps(entry['claim']), by_id[key])
                context = material.evidence(library, by_id[key], index, query=claim['query'])
                if (entry['evidence'] != context
                        or entry['pair'] != material.pair(by_id[key], context, entry['proposal'], claim)):
                    raise ConfigError('Wiki 材料检查点事实或配对变化')
        pending = [case for case in (cases[:preflight] if preflight else cases)
                   if value['entries'].get(case['case_id'], {}).get('status') != 'ok']
        tls = local()
        prepared = time.monotonic()

        def one(case):
            seal.check()
            trace = tracing.CaseTrace(directory, case, spec)
            entry = dict(input_sha256=cache.digest(case), trace_ref=trace.ref)
            try:
                saved_claim = value['entries'].get(case['case_id'], {}).get('claim',
                    spec.get('reused_claims', {}).get(case['case_id']))
                if saved_claim is not None:
                    claim = material.parse_claim(json.dumps(saved_claim), case)
                    entry['claim_reused'] = True
                else:
                    if not hasattr(tls, 'client'):
                        tls.client = CodexJudgeClient(spec['feature_config'])
                    parser = lambda raw: material.parse_claim(raw, case)
                    with trace.operation('wiki_claim', 'training_material', 0,
                                         {'claim_source': 'dialogue_only'}):
                        with cache.validation(parser):
                            raw = tls.client.run(material.claim_prompt(case),
                                                 material.claim_schema())
                        claim = parser(raw)
                entry['claim'] = claim
                diagnostics = {}
                context = material.evidence(library, case, index, query=claim['query'],
                                            diagnostics=diagnostics)
                entry['evidence'] = context
                entry['retrieval'] = diagnostics
                if not context['facts']:
                    proposal = {key: '' for key in material.FIELDS}
                    proposal.update(status='rejected', reply_index=-1, reason=(claim['reason']
                        if claim['status'] == 'rejected' else
                        '合格候选事实超出返回预算' if context['matched_facts'] else
                        '断言查询没有时序合格的可用事实'))
                else:
                    if not hasattr(tls, 'client'):
                        tls.client = CodexJudgeClient(spec['feature_config'])
                    parser = lambda raw: material.parse(raw, case, context, claim)
                    with trace.operation('wiki_material', 'training_material', 0,
                                         {'evidence_sha256': cache.digest(context)}):
                        with cache.validation(parser):
                            raw = tls.client.run(material.prompt(case, context, claim), material.response_schema())
                        proposal = parser(raw)
                entry.update(status='ok', proposal=proposal,
                             pair=material.pair(case, context, proposal, claim))
            except ConfigError:
                trace.finish('interrupted')
                raise
            except Exception as exc:
                entry.update(status='failed', error=f'{type(exc).__name__}: {exc}'[:1200])
            except BaseException:
                trace.finish('interrupted')
                raise
            seal.check()
            trace.finish(entry['status'])
            return case['case_id'], entry

        for key, entry in completed_map(one, pending, workers):
            seal.check()
            value['entries'][key] = entry
            write_json(path, value)
            print(json.dumps(dict(completed=len(value['entries']), total=len(cases),
                status=entry['status'], proposed=bool(entry.get('pair')))), flush=True)
        counts = Counter(entry['proposal']['status'] if entry['status'] == 'ok' else 'failed'
                         for entry in value['entries'].values())
        rejected = [dict(case_id=key, reason=entry['proposal']['reason'],
            category=('no_assertion' if entry['claim']['status'] == 'rejected' else
                'retrieval_budget' if (not entry['evidence']['facts']
                    and entry['evidence']['matched_facts']) else
                'no_admitted_fact' if not entry['evidence']['facts'] else 'no_grounded_pair'))
            for key, entry in value['entries'].items()
            if entry['status'] == 'ok' and entry['proposal']['status'] == 'rejected']
        report = dict(material=directory.name, counts=dict(counts), total=len(cases),
            pending=len(cases) - len(value['entries']), seconds=time.monotonic() - started,
            initialization_seconds=prepared - started, material_seconds=time.monotonic() - prepared,
            claim_counts=dict(Counter(entry['claim']['status'] for entry in value['entries'].values()
                                      if 'claim' in entry)),
            claims_reused=sum(bool(entry.get('claim_reused')) for entry in value['entries'].values()),
            retrieval=[dict(case_id=key, previous=spec.get('prior_retrieval', {}).get(key),
                            current=entry.get('retrieval', {}))
                       for key, entry in value['entries'].items() if entry.get('retrieval')],
            rejected=rejected, selection=spec.get('selection', {}),
            workers=workers, baseline=baseline_ref, adopted=False, certified_for_training=False,
            formal_comparison_started=False)
        write_json(directory / 'report.json', report)
        return report
