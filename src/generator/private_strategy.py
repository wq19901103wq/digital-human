"""Single-variable private-chat strategy: same-contact history retrieval rewrite.

Candidates are evaluated in relative PointwiseReview standalone score against
the Base draft (no uncalibrated absolute group threshold). Base silence is never
turned into speech. Offline replay and DraftRuntime share this module.
"""
from __future__ import annotations

import json
import time

from src.llm import LLMError


def compact(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def _clean_bubbles(value, *, max_bubbles=3, max_chars=300):
    if not isinstance(value, list) or not 1 <= len(value) <= max_bubbles:
        return None
    if any(not isinstance(s, str) or not s.strip() or len(s.strip()) > max_chars for s in value):
        return None
    return [s.strip() for s in value]


def valid_rewrite(value, context):
    """Accept plain replies or structured keep/replies contract; reject context copy."""
    if not isinstance(value, dict) or value.get('keep') is True:
        return None
    bubbles = _clean_bubbles(value.get('replies'))
    if bubbles is None:
        return None
    ctx_text = '\n'.join(m.get('text', '') for m in context if m.get('text'))
    # Reject drafts that are verbatim single-line copies of an other-speaker context message.
    if len(bubbles) == 1 and len(bubbles[0]) >= 8 and bubbles[0] in ctx_text and not any(m.get('is_self') for m in context if m.get('text') == bubbles[0]):
        return None
    return bubbles


class PrivateStrategyRunner:
    """Single-variable private rewrite with relative 9B standalone selection."""

    def __init__(self, cfg: dict, *, chat_fn, score_fn, history_fn):
        self.cfg = cfg
        self.prompt = cfg['rewrite_prompt']
        self.model_cfg = cfg['model']
        self.chat_fn = chat_fn
        self.score_fn = score_fn
        self.history_fn = history_fn
        self._self_name = cfg.get('self_name', '本人')

    def score(self, row, replies):
        if not replies:
            return None
        timeout_s = float(self.cfg.get('score_timeout_seconds', 150))
        return self.score_fn(row, replies, timeout_s)

    def run_one(self, row, base_replies):
        t0 = time.perf_counter()
        if not base_replies:
            return dict(replies=base_replies, route='keep_silence', changed=False, seconds=round(time.perf_counter() - t0, 3))
        context = row['context']
        hctx = self.history_fn(row)
        payload = dict(self_name=self._self_name, context=context, base_replies=base_replies, history=hctx)
        turns = [dict(role='system', content=self.prompt), dict(role='user', content=compact(payload))]
        cand = None
        last_err = None
        timeout_s = float(self.model_cfg.get('timeout_seconds', 60))
        for attempt in range(2):
            try:
                raw = self.chat_fn(turns, timeout_s)
            except LLMError as exc:
                last_err = type(exc).__name__
                if not exc.retryable or attempt == 1:
                    break
                time.sleep(min(4.0, 1.0 * (2 ** attempt)))
                continue
            try:
                val = json.loads(raw)
            except ValueError:
                val = None
            cand = valid_rewrite(val, context)
            if cand is not None:
                break
            turns = [*turns, dict(role='user', content='只返回 JSON 对象 {"replies":["..."]}，1 至 3 条非空文字气泡。')]
        if cand is None:
            return dict(replies=base_replies, route='keep_error', changed=False, error=last_err or 'invalid_format',
                        seconds=round(time.perf_counter() - t0, 3))
        if cand == list(base_replies):
            return dict(replies=base_replies, route='same', changed=False,
                        seconds=round(time.perf_counter() - t0, 3))
        s_base = self.score(row, list(base_replies))
        s_cand = self.score(row, cand)
        margin_min = float(self.cfg.get('score_advantage_min', 0.0))
        chosen, route = list(base_replies), 'keep_score'
        if s_base is not None and s_cand is not None and s_cand - s_base > margin_min:
            chosen, route = cand, 'replace_score'
        return dict(replies=chosen, route=route, changed=chosen != list(base_replies),
                    base_score=s_base, cand_score=s_cand,
                    seconds=round(time.perf_counter() - t0, 3))


