"""Single-variable private-chat strategy: same-contact history retrieval rewrite.

Candidates are evaluated in relative PointwiseReview standalone score against
the Base draft (no uncalibrated absolute group threshold). Base silence is never
turned into speech. Offline replay and DraftRuntime share this module.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
from types import SimpleNamespace
import threading
import time

from src.data.history.sources import digest
from src.generator.context.wiki_tools import Background
from src.infrastructure.config import load_settings, sha256_file
from src.infrastructure.storage import read_json
from src.llm import ChatClient, LLMError
from src.review.pointwise import PointwiseReview
from src.share.memory.memory_search import SearchMemory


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
    if not isinstance(value, dict) or set(value) < {'replies'}:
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

    def __init__(self, cfg: dict, *, chat_fn=None, score_fn=None, history_fn=None):
        self.cfg = cfg
        self.prompt = cfg['rewrite_prompt']
        self.model_cfg = cfg['model']
        self.base_gen_cfg = None
        self.chat_fn = chat_fn
        self.score_fn = score_fn
        self.history_fn = history_fn
        self._lock = threading.Lock()
        self._clients = {}
        self._settings = None
        self._heavy_ready = False
        self._scorer = None
        self._backend = None
        self._self_name = cfg.get('self_name', '本人')

    def _ensure_heavy(self):
        with self._lock:
            if self._heavy_ready:
                return
            from src.iteration import versions
            from src.share.memory.memory_dense import configured
            self.base_gen_cfg = versions.load_generator(self.cfg['base_gen_ref'])['config']
            self._self_name = self.base_gen_cfg.get('self_name', self._self_name)
            self._backend = configured(self.cfg['memory']['index_path'], self.cfg['memory']['model_path'])
            judge_dir = Path(versions.judge_dir(self.cfg['judge_ref'])['dir'])
            fp = sha256_file(judge_dir / 'config.json')
            if fp != self.cfg['judge_config_sha256']:
                raise RuntimeError('private strategy judge sha256 mismatch')
            self._scorer = PointwiseReview(judge_dir, fp, 0.5)
            self._heavy_ready = True

    def _client(self, timeout_s):
        key = max(5, int(timeout_s))
        with self._lock:
            if key not in self._clients:
                if self._settings is None:
                    s = load_settings()
                    self._settings = dict(s, llm=dict(s['llm'], max_retries=0))
                self._clients[key] = ChatClient(self._settings, dict(self.model_cfg, timeout_seconds=key))
            return self._clients[key]

    def history_context(self, row):
        """Prior messages strictly before context window start (no same-window leakage)."""
        if self.history_fn is not None:
            return self.history_fn(row)
        self._ensure_heavy()
        src = str(row['source_chat_id']).split(':')[-1]
        keys = list(dict.fromkeys([str(row['source_chat_id']), src, *self.cfg['memory'].get('chat_aliases', {}).get(src, [])]))
        ph = ','.join('?' * len(keys))
        before = row['context'][0]['timestamp']
        cut = min(float(row['input_cutoff']['timestamp']), float(before) - 300.0)
        db = sqlite3_connect_ro(self.cfg['memory']['history_db'])
        try:
            rows = db.execute(
                f"select m.id,m.wxid,m.sender_display_name,m.content,m.create_time,m.is_self "
                f"from messages m join chatrooms c on m.chatroom_id=c.id "
                f"where c.chatroom_id in ({ph}) and coalesce(m.is_revoked,0)=0 "
                f"and m.create_time>=1600000000 and m.create_time<? order by m.create_time desc,m.id desc limit 4000",
                (*keys, cut)).fetchall()
        finally:
            db.close()
        msgs = [SimpleNamespace(message_id='m' + str(x[0]), sender=(x[2] or '对方'), text=(x[3] or ''),
                                timestamp=x[4], is_self=bool(x[5]),
                                event=None if x[5] else {'sender_id': x[1]}) for x in reversed(rows)]
        chat_key = f"private:{self.cfg['memory']['account']}:{src}"
        mem = _PrivateMem(self._backend, chat_key, self.cfg['memory']['account'], msgs, cut)
        last_other = next((m['text'] for m in reversed(row['context']) if not m.get('is_self') and m.get('text')), '')
        q = re.sub(r'\s+', ' ', last_other).strip()[:40] or '我们'
        hist = mem.search(q, top_k=5)['history'] if re.search(r'\w', q) else []
        windows = []
        for w in hist:
            windows.append([dict(speaker=m['sender'], role=m['role'], time=m['timestamp'], text=m['text'])
                            for m in w['messages'] if m['timestamp'] < cut])
        windows = [w for w in windows if w]
        # Self utterances with this contact (prior real replies, oldest context style).
        self_lines = [dict(role='self', time=m.timestamp, text=m.text[:160])
                      for m in msgs if m.timestamp < cut and m.is_self and m.text.strip()][-12:]
        return dict(related_windows=windows, self_recent_messages=self_lines, cutoff=cut)

    def score(self, row, replies):
        if not replies:
            return None
        timeout_s = float(self.cfg.get('score_timeout_seconds', 150))
        if self.score_fn is not None:
            return self.score_fn(row, replies, timeout_s)
        self._ensure_heavy()
        with self._lock:
            self._scorer.worker.timeout = timeout_s
            try:
                z = self.scorer_review(row, replies)
            except Exception:
                return None
        return float(z['score']) if z and isinstance(z.get('score'), (int, float)) else None

    def scorer_review(self, row, replies):
        return self._scorer.review(row, replies)

    def run_one(self, row, base_replies):
        t0 = time.perf_counter()
        if not base_replies:
            return dict(replies=base_replies, route='keep_silence', changed=False, seconds=round(time.perf_counter() - t0, 3))
        context = [dict(sender=m.get('sender') or '', text=m.get('text') or '',
                        is_self=bool(m.get('is_self')), timestamp=m.get('timestamp', 0))
                   for m in row['context'] if isinstance(m.get('timestamp'), (int, float))]
        hctx = self.history_context(row)
        payload = dict(self_name=self._self_name, context=context, base_replies=base_replies, history=hctx)
        turns = [dict(role='system', content=self.prompt), dict(role='user', content=compact(payload))]
        cand = None
        last_err = None
        timeout_s = float(self.model_cfg.get('timeout_seconds', 60))
        for attempt in range(2):
            try:
                if self.chat_fn is not None:
                    raw = self.chat_fn(turns, timeout_s)
                else:
                    raw = self._client(timeout_s).chat(turns, json_mode=True)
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


class _PrivateMem(SearchMemory):
    def __init__(self, backend, chat_key, account, messages, cutoff):
        self.backend = backend
        self.sources = SimpleNamespace(chats={chat_key: messages}, heldout=set(),
                                       hashes={'private_live': 'chat_history.db'}, check=lambda: None)
        self.case = None
        self.background = {'identities': [], 'facts': []}
        self.blocked_ids = set()
        self.cutoff = cutoff
        self.chat = chat_key
        self.excluded = set()
        self.account = account

    def identity(self):
        return {'scope': 'private_same_contact_v1', 'chat': self.chat, 'cutoff': self.cutoff,
                'n': len(self.sources.chats[self.chat]), 'backend': self.backend.identity()}


def sqlite3_connect_ro(path):
    import sqlite3
    return sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)


_CONFIG_CACHE = {}
_RUNNERS = {}


def _runner_for(instance_private: Path):
    path = Path(instance_private) / 'private_strategy.json'
    if not path.is_file():
        return None, None
    mtime = path.stat().st_mtime_ns
    key = (str(path), mtime)
    if key not in _CONFIG_CACHE:
        _CONFIG_CACHE.clear()
        cfg = read_json(path)
        _CONFIG_CACHE[key] = cfg
        _RUNNERS[key] = PrivateStrategyRunner(cfg)
    return _CONFIG_CACHE[key], _RUNNERS[key]


def generate_private_draft(runtime, case, review_prompt=None):
    """DraftRuntime private hook: only active when private_strategy.json enabled."""
    from src.iteration import versions
    cfg, runner = _runner_for(versions.PRIVATE)
    base_result = runtime.generator.generate(case, forced_reply=False, review_prompt=review_prompt)
    if not cfg or not cfg.get('enabled') or case.get('chat_type') != 'private':
        return base_result
    cut = case.get('input_cutoff')
    cut_ts = cut.get('timestamp') if isinstance(cut, dict) else cut
    context = [dict(sender=m.get('sender') or '', text=m.get('text') or '',
                    is_self=bool(m.get('is_self')), timestamp=m.get('timestamp', 0))
               for m in case.get('context', []) if isinstance(m.get('timestamp'), (int, float))]
    row = dict(case_id=str(case.get('case_id') or ''), chat_type='private',
               source_chat_id=str(case.get('source_chat_id') or ''), context=context,
               input_cutoff=dict(timestamp=cut_ts or (context[-1]['timestamp'] if context else 0)))
    try:
        r = runner.run_one(row, base_result['replies'])
        chosen = r['replies']
        if chosen and Background.parse(compact(dict(replies=chosen)), True, False) is None:
            chosen = base_result['replies']
            r['route'] = 'keep_parse_guard'
        log_path = cfg.get('log_path')
        if log_path:
            try:
                p = Path(log_path)
                p.parent.mkdir(parents=True, exist_ok=True)
                rec = {k: v for k, v in r.items() if k != 'replies'}
                rec.update(ts=round(time.time(), 3), group_hash=hashlib.sha256(row['source_chat_id'].encode()).hexdigest()[:12],
                           changed=chosen != base_result['replies'])
                fd = os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                try:
                    os.write(fd, (json.dumps(rec, ensure_ascii=False) + '\n').encode())
                finally:
                    os.close(fd)
            except OSError:
                pass
        return {**base_result, 'replies': chosen, 'latency_ms': round(base_result.get('latency_ms', 0) + r['seconds'] * 1000, 3)}
    except Exception:
        return base_result
