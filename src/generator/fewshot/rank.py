"""Source-qualified lexical recall without hand-written conversation classifiers.

Learned selection may rerank these candidates. Historical heuristic policies
remain reproducible through their frozen runtime.
"""
import hashlib
import re


def _chat_id(chat_name: str) -> str:
    return f"chat_{hashlib.sha256(chat_name.encode('utf-8')).hexdigest()[:10]}"


def _terms(text: str) -> list[str]:
    normalized = re.sub(r"\s+", "", text.lower())
    chars = [char for char in normalized if char.isalnum() or "\u4e00" <= char <= "\u9fff"]
    singles = chars if len(chars) <= 12 else chars[:12]
    return singles + ["".join(chars[i:i + 2]) for i in range(max(0, len(chars) - 1))]


def _ranked_candidates(scored, key):
    scored.sort(key=key)
    return iter(scored)


def score_and_select(pool, q, candidates, indexed_features=None, row_caches=None,
                     latest_profile_cache=None) -> list[dict]:
    """Rank by query overlap, then length distance and stable ID.

    Legacy cache arguments and trace columns remain for archived callers.
    No situation, reply-shape, relationship or keyword rule filters candidates.
    """
    if q.limit <= 0:
        return []
    query_terms = q.query_terms
    query_term_count = max(1, sum(query_terms.values()))
    query_length = len(q.query)
    scored = []
    for row in candidates:
        identity = str(row["id"])
        if q.exclude_ids and identity in q.exclude_ids:
            continue
        if indexed_features is None:
            sample_terms = pool._terms_by_id[identity]
            overlap = sum(min(count, sample_terms.get(term, 0))
                          for term, count in query_terms.items())
            context_length = (pool._recall_lengths_by_id[identity] if pool.recall_context
                              else len(" ".join(row["context"])))
        else:
            overlap, context_length = indexed_features.get(identity, (0, 0))
        distance = abs(query_length - context_length)
        scored.append((overlap / query_term_count, distance, identity, row, overlap))
    selected = []
    for position, (score, distance, _, row, overlap) in enumerate(
            _ranked_candidates(scored, lambda item: (-item[0], item[1], item[2])), 1):
        if q.include_retrieval_features:
            # Frozen learned feature schemas still expect these columns.
            # Retired heuristic columns are neutral and never used as filters.
            trace = {
                "production_final_score": float(score),
                "production_lexical_score": float(score),
                "production_lexical_overlap_count": float(overlap),
                "production_length_similarity": 1.0 / (1.0 + distance / 20.0),
                "production_semantic_similarity": 0.0,
                "production_semantic_embedding_available": False,
                "production_semantic_gate_rejected": False,
                "production_semantic_score_weight": 0.0,
                "production_profile_compatibility": 0.0,
                "production_situation_overlap_count": 0.0,
                "production_situation_overlap_any": False,
                "production_precise_situation_match": False,
                "production_same_chat": bool(q.current_chat_id and row.get("chat_id") == q.current_chat_id),
                "production_same_relationship": bool(q.relationship and row.get("relationship") == q.relationship),
                "production_response_move_rank": 1.0,
                "production_response_move_exact_match": False,
                "production_latest_turn_form_comparable": False,
                "production_latest_turn_form_match": False,
                "production_group_participant_match_count": 0.0,
                "production_multi_message_reply_coverage": False,
                "production_candidate_pool_situation_filtered": False,
                "production_candidate_pool_precise_situation": False,
                "production_candidate_pool_exhaustion_fallback": False,
                "production_candidate_pool_sparse_portable": False,
                "production_semantic_gate_fallback_used": False,
                "production_pre_diversity_rank": float(position),
                "production_final_rank": float(position),
                "production_sort_response_move_priority": False,
                "production_sort_same_chat_priority": False,
                "production_diversity_filter_active": False,
                "production_diversity_skips_before_selection": 0.0,
            }
            row = dict(row, retrieval_features=trace)
        selected.append(row)
        if len(selected) >= q.limit:
            break
    return selected
