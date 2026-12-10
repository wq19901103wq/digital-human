"""Offline candidate-coverage diagnostic; never install in a serving session.

Reuse the authenticated PreparedPool, query eligibility and archived rule scorer.
Only the heuristic group/situation/sparse candidate buckets are bypassed. This
does not run the learned selector or establish answer-quality improvement.
"""
from contextlib import contextmanager
from copy import copy
import hashlib
import json
import sys
import time
from unittest.mock import patch


def _digest(identities):
    return hashlib.sha256(json.dumps(sorted(identities), separators=(',', ':')).encode()).hexdigest()


@contextmanager
def candidate_scope(package, *, full_history, observations):
    """Wrap outside candidate_terms so its postings cover the expanded candidates."""
    rank = package.rank
    original_score, original_sort = rank.score_and_select, rank._ranked_candidates
    sorting = []

    def ordered(scored, key):
        started = time.perf_counter()
        result = original_sort(scored, key)
        sorting.append(dict(rows=len(scored), seconds=time.perf_counter() - started))
        return result

    def score(pool, q, candidates, indexed_features=None, *args, **kwargs):
        if pool.history_policy != 'complete_before_input_v1' or q.history_case is None:
            raise ValueError('full-history diagnostic requires guarded historical query eligibility')
        if pool.prefer_same_chat_after_situation or pool.prefer_same_chat_after_exact_move:
            raise ValueError('full-history diagnostic does not support precise-bucket chat priority')
        started = time.perf_counter()
        excluded = set(q.exclude_ids or ())
        candidates = tuple(row for row in candidates if str(row['id']) not in excluded)
        original_ids = {str(row['id']) for row in candidates}
        query = copy(q)
        precise = q.precise_situation
        if full_history:
            candidates = tuple(row for row in pool.rows if str(row['id']) not in excluded)
            # The archived scorer treats this as a candidate-bucket-wide match.
            # With both chat-priority flags off it affects trace only, not score
            # or order. Clear it and report actual per-row membership below.
            query.precise_situation = ''
            for name in ('candidate_pool_situation_filtered', 'candidate_pool_precise_situation',
                         'candidate_pool_exhaustion_fallback', 'candidate_pool_sparse_portable'):
                setattr(query, name, False)
        preparation = time.perf_counter() - started
        sort_start = len(sorting)
        started = time.perf_counter()
        selected = original_score(pool, query, candidates, indexed_features, *args, **kwargs)
        scoring = time.perf_counter() - started
        selected_ids = [str(row['id']) for row in selected]
        if excluded.intersection(selected_ids):
            raise ValueError('full-history scorer returned an excluded historical example')
        if full_history:
            precise_ids = {str(row['id']) for group in (True, False)
                           for row in pool._rows_by_group_precise_situation.get((group, precise), ())} if precise else set()
            selected = [dict(row, retrieval_features={**row['retrieval_features'],
                        'production_precise_situation_match': str(row['id']) in precise_ids})
                        for row in selected]
        observations.append(dict(
            full_history=full_history, total_history_rows=len(pool.rows),
            original_candidates=len(original_ids), original_candidates_sha256=_digest(original_ids),
            candidates=len(candidates), excluded=len(excluded), exclusions_sha256=_digest(excluded),
            query_precise_situation=precise,
            original_buckets={name: getattr(q, name) for name in (
                'candidate_pool_situation_filtered', 'candidate_pool_precise_situation',
                'candidate_pool_exhaustion_fallback', 'candidate_pool_sparse_portable')},
            selected_outside_original_candidates=[i for i in selected_ids if i not in original_ids],
            candidate_preparation_seconds=preparation, scoring_and_sort_seconds=scoring,
            sorting=sorting[sort_start:]))
        return selected

    with patch.object(rank, '_ranked_candidates', ordered), patch.object(rank, 'score_and_select', score):
        yield


def compare(sessions, package, adapter, drive, cases):
    """Alternate two independent cold session caches; share prepared immutable inputs."""
    samples, route_results = [], []
    for position, case in enumerate(cases):
        outputs, seconds, observations = {}, {}, {}
        order = ('current', 'full_history') if position % 2 == 0 else ('full_history', 'current')
        for name in order:
            print(f'[full history] case {position + 1}/{len(cases)} {name}: started',
                  file=sys.stderr, flush=True)
            observations[name] = []
            # This nesting is intentional: expand before CandidateTerms.prepare.
            with adapter.candidate_terms(package), candidate_scope(
                    package, full_history=name == 'full_history', observations=observations[name]):
                started = time.perf_counter()
                outputs[name] = drive(sessions[name], case)
                seconds[name] = time.perf_counter() - started
            print(f'[full history] case {position + 1}/{len(cases)} {name}: {seconds[name]:.3f}s',
                  file=sys.stderr, flush=True)
        if any(len(observations[name]) != 2 for name in order):
            raise ValueError('full-history diagnostic requires exactly two observed retrieval routes')
        for index, route in enumerate(('recent3', 'recent1')):
            before, after = (observations[name][index] for name in ('current', 'full_history'))
            for field in ('exclusions_sha256', 'excluded', 'original_candidates_sha256'):
                if before[field] != after[field]:
                    raise ValueError(f'full-history comparison changed {field}')
            current = outputs['current'][route]
            full = outputs['full_history'][route]
            current_ids, full_ids = set(current['ids']), set(full['ids'])
            current_scores = {row['id']: row['retrieval_features']['production_final_score']
                              for row in current['rows']}
            for row in full['rows']:
                if row['id'] in current_scores and current_scores[row['id']] != row['retrieval_features']['production_final_score']:
                    raise ValueError('expanding candidates changed a common example score')
            route_results.append(dict(case_id=case['case_id'], route=route,
                full_topk=len(full_ids), retained=len(current_ids & full_ids),
                new_ids=[i for i in full['ids'] if i not in current_ids],
                removed_ids=[i for i in current['ids'] if i not in full_ids],
                outside_original_candidates=after['selected_outside_original_candidates'],
                observations={name: observations[name][index] for name in order}))
        samples.append(dict(case_id=case['case_id'], chat_type=case.get('chat_type'),
                            order=order, seconds=seconds, outputs=outputs))
    if not samples:
        raise ValueError('full-history diagnostic requires existing frozen cases')
    slots = sum(item['full_topk'] for item in route_results)
    retained = sum(item['retained'] for item in route_results)
    return dict(schema=1, scope='upstream_rule_ranking_coverage_not_learned_selection_or_answer_quality',
        model_calls=0, experiment_results_written=False, cases=len(cases),
        selection='first_existing_frozen_cases_no_new_draw',
        pool_flags=dict(sessions['current'].pool.flags),
        isolation='unchanged_archived_history_validation_and_engine_exclusions',
        cache_policy='independent_cold_sessions_shared_prepared_reader_alternating_order',
        heuristic_filters_removed=['chat_type', 'situation', 'precise_situation', 'sparse_portability'],
        precise_trace='actual_per_row_membership_no_bucket_wide_match',
        full_topk_slots=slots, retained_slots=retained,
        current_coverage_of_full_topk=retained / slots if slots else None,
        outside_original_candidate_slots=sum(len(r['outside_original_candidates']) for r in route_results),
        changed_routes=sum(bool(r['new_ids'] or r['removed_ids']) for r in route_results),
        total_seconds={name: sum(s['seconds'][name] for s in samples) for name in sessions},
        routes=route_results, samples=samples)
