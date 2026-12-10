"""Opt-in semantic recall of incoming turns using frozen local text vectors."""
from types import MappingProxyType

import numpy as np

from src.infrastructure import tracing
from src.infrastructure.config import ConfigError
from src.share.memory.memory_dense import configured


class IncomingDenseRecall:
    def __init__(self, pool, config):
        if (pool.recall_context != 'incoming_turn_v1'
                or not isinstance(config, dict)
                or set(config) != {'policy', 'index', 'model', 'identity'}
                or config['policy'] not in ('incoming_bge_v1', 'paired_bge_v1', 'paired_same_chat_bge_v1',
                                            'paired_same_chat_rank_union_bge_v1', 'paired_rank_union_bge_v1',
                                            'paired_incoming_max_rank_union_bge_v1')):
            raise ConfigError('dense_recall requires a supported BGE policy with frozen assets and incoming_turn_v1')
        self.policy = config['policy']
        self.backend = configured(config['index'], config['model'])
        if self.backend.identity() != config['identity']:
            raise ConfigError('dense_recall assets differ from the frozen configuration')
        # PreparedPool owns source qualification. Materialize text views once.
        self.turns = MappingProxyType({str(row['id']): pool.incoming_turn_texts(row)
                                      for row in pool.rows})
        self.replies = MappingProxyType({str(row['id']): tuple(row['reply']) for row in pool.rows})

    def select(self, candidates, query, *, diagnostic_ids=()):
        union = self.policy in ('paired_same_chat_rank_union_bge_v1', 'paired_rank_union_bge_v1',
                               'paired_incoming_max_rank_union_bge_v1')
        incoming_max = self.policy == 'paired_incoming_max_rank_union_bge_v1'
        paired = union or self.policy in ('paired_bge_v1', 'paired_same_chat_bge_v1')
        if paired != (query.response_query is not None):
            raise ConfigError('paired_bge_v1 requires a paired response_query; incoming_bge_v1 rejects it')
        if query.limit <= 0:
            return []
        rows = [row for row in candidates if str(row['id']) not in query.exclude_ids
                and self.turns[str(row['id'])]
                and (self.policy not in ('paired_same_chat_bge_v1', 'paired_same_chat_rank_union_bge_v1')
                     or (query.current_chat_id and row.get('chat_id') == query.current_chat_id))]
        texts = [text for row in rows for text in self.turns[str(row['id'])]]
        if not texts:
            return []
        scores, coverage = self.backend.score(query.query, texts)
        reply_scores, reply_coverage = (self.backend.score(query.response_query,
            [text for row in rows for text in self.replies[str(row['id'])]]) if paired else (None, None))
        scored, offset, reply_offset = [], 0, 0
        diagnostics, channel_scores = {}, {}
        for row in rows:
            count = len(self.turns[str(row['id'])])
            values = scores[offset:offset + count]
            offset += count
            tracked = str(row['id']) in diagnostic_ids
            detail = {'incoming_covered': bool(np.isfinite(values).all())} if tracked else None
            # Missing text vectors must not silently become lexical matches.
            if paired:
                reply_count = len(self.replies[str(row['id'])])
                reply_values = reply_scores[reply_offset:reply_offset + reply_count]
                reply_offset += reply_count
                if tracked:
                    detail['reply_covered'] = bool(reply_count and np.isfinite(reply_values).all())
                    diagnostics[str(row['id'])] = detail
                if not reply_count or not np.isfinite(reply_values).all():
                    continue
                incoming_score = (np.max(values) if np.isfinite(values).all() else np.nan) if incoming_max else np.mean(values)
                values = np.array([incoming_score, np.mean(reply_values)])
            if np.isfinite(values).all():
                scored.append((float(np.mean(values)), str(row['id']), row))
                if union:
                    channel_scores[str(row['id'])] = tuple(values)
            if tracked:
                diagnostics[str(row['id'])] = detail
        if union:
            ranks = [{key: position for position, key in enumerate(sorted(
                channel_scores, key=lambda key: (-channel_scores[key][channel], key)), 1)}
                for channel in (0, 1)]
            scored.sort(key=lambda item: (min(rank[item[1]] for rank in ranks),
                                         sum(rank[item[1]] for rank in ranks), item[1]))
            scored = [(1.0 / min(rank[key] for rank in ranks), key, row)
                      for _, key, row in scored]
        else:
            scored.sort(key=lambda item: (-item[0], item[1]))
        if diagnostic_ids:
            for position, (score, key, _) in enumerate(scored, 1):
                if key in diagnostics:
                    diagnostics[key].update(rank=position, score=score,
                                            within_limit=position <= query.limit)
            tracing.note('fewshot_dense_diagnostics', diagnostics)
        tracing.note('fewshot_dense_recall', {'policy': self.policy,
            'eligible_examples': len(rows), 'covered_examples': len(scored),
            'text_coverage': coverage, 'reply_text_coverage': reply_coverage,
            'aggregation': ('best_incoming_message_and_reply_mean_rank_union' if incoming_max else
                            'best_channel_rank_then_rank_sum' if union else
                            'mean_incoming_and_reply_means' if paired else 'mean_all_incoming_messages'),
            'selected': [{'id': key, 'score': score} for score, key, _ in scored[:query.limit]]})
        selected = []
        for position, (score, _, row) in enumerate(scored[:query.limit], 1):
            if query.include_retrieval_features:
                row = dict(row, retrieval_features={
                    'production_semantic_similarity': score,
                    'production_semantic_embedding_available': True,
                    'production_final_score': score, 'production_final_rank': float(position)})
            selected.append(row)
        return selected
