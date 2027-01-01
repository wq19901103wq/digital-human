"""Rerank eligible prior replies using a local single-draft logic model."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from src.infrastructure.config import ConfigError, sha256_file
from src.infrastructure.json_worker import JsonWorker
from src.infrastructure.storage import read_json
from src.judge.scoring.jev.adapter import clean


def messages(context):
    speakers = {}
    return [dict(speaker='self' if m['is_self'] else speakers.setdefault(
        m['sender'], f'p{len(speakers)+1}'), text=clean(m['text'])) for m in context[-8:]]


def context_text(context):
    return '\n'.join(('我' if m['speaker'] == 'self' else m['speaker']) + '：' + m['text']
                     for m in messages(context))


class ContextLogic:
    def __init__(self, pool, profile, backend):
        from tokenizers import Tokenizer
        if pool.history_policy != 'complete_before_input_v1' or not pool.history_sources:
            raise ConfigError('上下文向量召回需要已验证的历史池')
        for name in ('bank', 'ids', 'worker'):
            if sha256_file(Path(profile[name]['path'])) != profile[name]['sha256']:
                raise ConfigError(f'逻辑排序依赖发生变化: {name}')
        if any(profile[k] != backend.hashes[k] for k in ('model', 'tokenizer')):
            raise ConfigError('Few-shot 编码器与上下文索引不一致')
        self.rows = read_json(Path(profile['ids']['path']))[pool.examples_sha256]
        self.bank = np.load(profile['bank']['path'], mmap_mode='r', allow_pickle=False)
        if self.bank.ndim != 2 or self.bank.shape[1] != 512 or len(self.rows) != len(pool.rows):
            raise ConfigError('上下文向量与示例池不匹配')
        self.backend = backend
        self.tokenizer = Tokenizer.from_file(str(backend.assets['tokenizer']))
        self.command = [profile['python'], '-I', '-B', profile['worker']['path'],
                        profile['adapter'], profile['question']]
        self.worker = JsonWorker(timeout=100)

    scene_examples_before = None

    def encode(self, query):
        self.backend.check()
        self.backend._load()
        tokens = self.tokenizer.encode(query, add_special_tokens=False).ids
        if not tokens:
            raise ConfigError('示例查询缺少有效文本')
        combined = np.zeros(512, dtype=np.float32)
        for i in range(0, len(tokens), 510):
            chunk = tokens[i:i+510]
            ids = np.array([[101, *chunk, 102]], dtype=np.int64)
            inputs = dict(input_ids=ids, attention_mask=np.ones_like(ids))
            combined += self.backend.encoder.session.run(None, inputs)[0][0, 0, :] * len(chunk)
        return combined / np.linalg.norm(combined)

    def recall(self, candidates, query):
        if not candidates:
            return []
        indices = [self.rows[str(row['id'])] for row in candidates]
        scores = (self.bank @ self.encode(query.query))[indices]
        if not np.isfinite(scores).all():
            raise ConfigError('示例向量相似度异常')
        result, seen = [], set()
        for i in np.argsort(-scores, kind='stable'):
            row = candidates[i]
            if self.scene_examples_before and (
                    row['source_provenance'] != 'before_automation_cutoff' or
                    row['source_span']['end_timestamp'] >= self.scene_examples_before or not row['context_messages']):
                continue
            draft = tuple(clean(s) for s in row['reply'] if clean(s))
            if not draft or draft in seen:
                continue
            seen.add(draft)
            result.append(dict(row, retrieval_features=dict(cosine=float(scores[i]))))
            if len(result) == query.limit:
                break
        return result

    def rank(self, context, rows, count, *, chat_id=None, group=False):
        if not rows:
            return [], []
        current = messages(context)
        states = {str(i): dict(messages=current, draft=[clean(t) for t in row['reply'] if clean(t)])
                  for i, row in enumerate(rows)}
        values, = self.worker.request(self.command, states)
        if (not isinstance(values, dict) or values.keys() != states.keys()
                or not all(type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1 for v in values.values())):
            raise ConfigError('逻辑 JEV 结果缺失或无效')
        def weight(row):
            if not chat_id or row['source_chat_id'] != chat_id:
                return 1
            previous = row['context_messages'][-1]
            same_name = not previous['is_self'] and previous['sender'] and previous['sender'] == context[-1]['sender']
            return 3 if not group or same_name else 2

        weights = [weight(row) for row in rows]
        order = sorted(range(len(rows)), key=lambda i: -values[str(i)] * weights[i])
        trace = [dict(recall_rank=i+1, cosine=rows[i]['retrieval_features']['cosine'],
                      logic=values[str(i)], id=rows[i]['id'], reply=list(rows[i]['reply'])) for i in order]
        if chat_id:
            for item, i in zip(trace, order):
                item.update(weight=weights[i], weighted=item['logic'] * weights[i],
                            end=rows[i]['source_span']['end_timestamp'], source=rows[i]['source_provenance'])
        return [{k: v for k, v in rows[i].items() if k != 'retrieval_features'} for i in order[:count]], trace
