"""Offline context retrieval, example admission and whole-draft reranking."""
from collections import Counter
import copy
import json
import math
from pathlib import Path
import re
import time
from xml.etree import ElementTree as ET

import numpy as np

from src.data.history.sources import require
from src.generator.fewshot.prepare import thaw_value
from src.generator.fewshot.rendering import apply_example_instruction
from src.generator.generator import ReplyGenerator
from src.generator.history import eligible
from src.infrastructure import tracing
from src.infrastructure.config import sha256_file
from src.infrastructure.storage import read_json
from src.iteration.materials.seals import RunSeal
from src.judge.scoring.jev.adapter import clean

from .context_scores import Scorer, STYLE

CONTEXT_POLICIES = ('context_jev_v1', 'context_jev_v2')
MIXED_LOGIT_FLOOR = -math.log(4)
SEMANTIC_LIMIT = 20


def supplemental_recall(policy):
    if 'supplemental_recall' not in policy:
        return None
    extra = policy['supplemental_recall']
    require(isinstance(extra, dict) and extra.keys() == {'peer', 'recent', 'days'}
            and all(type(n) is int and n >= 0 for n in extra.values())
            and (extra['peer'] or extra['recent']) and (not extra['recent'] or extra['days'])
            and not policy.get('peer_recent_days'), 'Invalid supplemental recall settings')
    return extra


def coverage_options(policy):
    if 'third_coverage' not in policy:
        return None
    options = policy['third_coverage']
    require(policy['mode'] == 'three' and isinstance(options, dict)
            and options.keys() == {'skip_terms', 'skip_initial', 'skip_final'}
            and all(isinstance(s, str) for s in options.values()),
            'Third example coverage requires three examples and token filters')
    return options


def coverage_rank(context, ranked, options):
    """Keep the top two, breaking coverage ties in the original ranking order."""
    ignored = set(options['skip_terms'].split())

    def terms(text):
        text = re.sub(r'https?://\S+|@\S+|\[[^]]*\]|[\w.]+@openim:', ' ', text.lower())
        words = re.findall(r'[\u4e00-\u9fa5a-z0-9]+', text)
        pairs = {w[i:i+2] for w in words for i in range(len(w)-1)
                 if not w[i:i+2].isdigit() and w[i] not in options['skip_initial']
                 and w[i+1] not in options['skip_final']}
        return (pairs - ignored) | set(re.findall(r'[\u4e00-\u9fa5][0-9]{1,3}(?![0-9])', text))

    def recent(msgs):
        return set().union(*(terms(m['text']) for m in msgs[-8:]))

    query = recent(context)
    hits = [query & (recent(r['context_messages']) | set().union(*map(terms, r['reply'])))
            for _, r in ranked]
    counts = Counter(t for row in hits for t in row)
    covered = hits[0] | hits[1]

    def gain(i):
        return sum(counts[t] <= 6 or (len(t) >= 3 and t[-1].isdigit()) for t in hits[i] - covered)

    return max(range(2, min(5, len(hits))), key=gain)


def messages(context):
    speakers = {}
    return [dict(speaker='self' if m['is_self'] else speakers.setdefault(m['sender'], f'p{len(speakers)+1}'),
                 text=clean(m['text'])) for m in context[-8:]]


def same_peer(case, row):
    chat = case.get('source_span', {}).get('chat_id')
    if not chat or row['source_span']['chat_id'] != chat:
        return False
    if case['chat_type'] == 'private':
        return True
    if not case.get('context') or not row.get('context_messages'):
        return False
    current, past = case['context'][-1], row['context_messages'][-1]
    return bool(not current['is_self'] and not past['is_self'] and
                current['sender'] and current['sender'] == past['sender'])


def peer_bonus(case, row, window):
    age = case['input_cutoff']['timestamp'] - row['source_span']['end_timestamp']
    return .25 * same_peer(case, row) + .15 * max(0., 1 - age / window)


def admission(mode, logits):
    if mode in ('one', 'two', 'three'):
        return min(len(logits), ('one', 'two', 'three').index(mode) + 1)
    threshold = 0 if mode.endswith('50') else math.log(4)
    mode = mode.removesuffix('50')
    require(mode in ('dynamic', 'gate', 'first'), 'Unknown context admission rule')
    if not logits or (mode != 'dynamic' and logits[0] < threshold):
        return 0
    return 2 if mode != 'first' and len(logits) > 1 and logits[1] >= threshold else 1


def select(mode, logits, style):
    if mode == 'logical':
        return max(range(len(logits)), key=logits.__getitem__)
    require(mode == 'mixed' and len(style) == len(logits), 'Unsupported draft selector')
    accepted = [i for i, value in enumerate(logits) if value >= MIXED_LOGIT_FLOOR]
    return max(accepted, key=style.__getitem__) if accepted else 0


def followup(history, row, cutoff, blocked):
    span = row['source_span']
    chat = history.chats[span['chat_id']]
    previous = span['end_timestamp']
    for m in chat[span['end']:min(len(chat), span['end'] + 4)]:
        if (m.timestamp >= cutoff or m.message_id in blocked or
                m.timestamp - previous > history.segmentation['context_gap_seconds']):
            break
        yield m._asdict()
        previous = m.timestamp


def compact(block):
    def replace(match):
        sender, role, text = match.groups()
        return '[' + role + ']' + (' ' + sender if sender else '') + ': ' + text.replace('\n', '\n  ')
    return re.sub(r'<message(?: sender="([^"\n]*)")? identity="(本人|其他人)">(.*?)</message>',
                  replace, block, flags=re.S)


def mask_example_numbers(block):
    block = re.sub(r'(?<!\d)[1-9]\d{5}(?:18|19|20)\d{9}[\dXx](?!\d)', '[证件号]', block)
    return re.sub(r'(?<!\d)(?:\+?86[ -]?)?1[3-9]\d[ -]?\d{4}[ -]?\d{4}(?!\d)', '[手机号]', block)


def render(gen, rows, tails, group):
    identity = gen._builder.identity
    while rows:
        block, ids = gen._retriever.render_selected(rows, max_chars=gen._budget)
        if ids == [r['id'] for r in rows] and len(block) <= gen._budget:
            block = identity.examples(block, rows, ids)
            if group and gen._example_instruction:
                block = apply_example_instruction(block, gen._example_instruction)
            if gen.focus_reply:
                block = block.replace('<response>', '<response focus="selected">重点参考以下本人回复的表达，不沿用事实：')
            parts = block.split('</example>')
            require(len(parts) == len(rows) + 1, 'Invalid example boundaries')
            for i, row in enumerate(rows):
                tail = tails[row['id']]
                if not tail:
                    continue
                previous = list(row['context_messages']) + [
                    dict(sender=gen._cfg['self_name'], text=s, is_self=True) for s in row['reply']]
                parts[i] += '<historical_followup>\n'
                for m in tail:
                    node = ET.Element('message', sender=m['sender'], identity=identity.role(m))
                    node.text = identity.text(m['text'], previous)
                    parts[i] += ET.tostring(node, encoding='unicode', short_empty_elements=False) + '\n'
                    previous.append(m)
                parts[i] += '</historical_followup>\n'
            result = compact('</example>'.join(parts))
            if len(result) <= gen._budget:
                return result, ids
        rows = rows[:-1]
    return '(无)', []


class ContextIndex:
    def __init__(self, resources):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        files = resources['files']
        paths = {k: Path(v[0]) for k, v in files.items()}
        self.seal = RunSeal(files=paths.values())
        require(all(sha256_file(p) == files[k][1] for k, p in paths.items()), 'Context index changed')
        self.before = resources['before']
        self.pool = resources['pool']
        data = read_json(paths['index'])
        self.ids = data['ids']
        self.ends = np.array(data['ends'])
        self.kinds = np.array(data['kinds'])
        self.chats = np.array(data['chats'], dtype=object)
        self.bank = np.load(paths['vectors'], allow_pickle=False)
        require(self.bank.shape == (len(self.ids), 512) and np.isfinite(self.bank).all() and
                len(set(self.ids)) == len(self.ends) == len(self.kinds) == len(self.chats) == len(self.ids),
                'Invalid context index')
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.add_session_config_entry('session.intra_op.allow_spinning', '0')
        self.net = ort.InferenceSession(str(paths['encoder']), options, providers=['CPUExecutionProvider'])
        self.tokenizer = Tokenizer.from_file(str(paths['tokenizer']))
        self.seal.check()

    def encode(self, context):
        text = '\n'.join(('我' if m['speaker'] == 'self' else m['speaker']) + '：' + m['text'] for m in context)
        tokens = self.tokenizer.encode(text, add_special_tokens=False).ids
        result = np.zeros(512, np.float32)
        for start in range(0, max(1, len(tokens)), 510):
            ids = np.array([[101, *tokens[start:start + 510], 102]], np.int64)
            data = dict(input_ids=ids, attention_mask=np.ones_like(ids))
            result += self.net.run(['last_hidden_state'], data)[0][0, 0] * max(1, ids.size - 2)
        return result / max(1e-9, np.linalg.norm(result))

    def retrieve(self, gen, case, context, blocked, cutoff, excluded):
        self.seal.check()
        retriever = gen._retriever
        require(self.pool == gen._history_sources.hashes['fewshot_pool.jsonl'], 'Context index pool mismatch')
        mask = (self.kinds == case['chat_type']) & (self.ends < cutoff)
        if case.get('history_excluded_chat_ids'):
            mask &= ~np.isin(self.chats, case['history_excluded_chat_ids'])
        scores = self.bank @ self.encode(context)
        order = np.argsort(-scores, kind='stable')
        order = order[mask[order]]
        rows, states, seen = [], [], set()

        def take(positions, limit, peer=False):
            for pos in positions:
                if len(rows) >= limit:
                    break
                key = self.ids[pos]
                if key in excluded:
                    continue
                ref = retriever.reference_examples([key])[0]
                if peer and not same_peer(case, ref):
                    continue
                row = thaw_value(ref)
                span = row['source_span']
                if (row['relationship'] != case['chat_type'] or span['end_timestamp'] >= cutoff
                        or row['source_provenance'] != 'before_automation_cutoff' or not eligible(row, case)
                        or blocked.intersection(row['context_message_ids'] + row['reply_message_ids'])):
                    continue
                draft = tuple(s for s in map(clean, row['reply']) if s)
                identity = draft if gen.policy == 'context_jev_v1' else key
                if not draft or identity in seen:
                    continue
                block, ids = retriever.render_selected([row], max_chars=gen._budget)
                if ids != [key] or len(block) > gen._budget:
                    continue
                seen.add(identity)
                rows.append(row)
                states.append(dict(messages=context, draft=list(draft)))

        if getattr(gen, 'peer_window', 0):
            start = case['input_cutoff']['timestamp'] - gen.peer_window
            take(order[self.chats[order] == case['source_span']['chat_id']], 2, peer=True)
            # One example can cover both quotas. Unused slots return to semantic recall.
            old = sum(r['source_span']['end_timestamp'] < start for r in rows)
            take(order[self.ends[order] >= start], old + 2)
        take(order, SEMANTIC_LIMIT)
        extra = getattr(gen, 'supplemental', None)
        if extra:
            # Keep the original batch intact. A shared hit consumes one slot only.
            initial = len(rows)
            if extra['peer']:
                same_chat = self.chats[order] == case['source_span']['chat_id']
                take(order[same_chat], initial + extra['peer'], peer=True)
            split = len(rows)
            if extra['recent']:
                start = case['input_cutoff']['timestamp'] - extra['days'] * 86400
                take(order[self.ends[order] >= start], split + extra['recent'])
            tracing.note('supplemental_recall', dict(
                semantic=[r['id'] for r in rows[:initial]],
                peer=[r['id'] for r in rows[initial:split]],
                recent=[r['id'] for r in rows[split:]]))
        self.seal.check()
        return rows, states


class ContextGenerator(ReplyGenerator):
    peer_window = 0
    focus_reply = False
    third_coverage = None
    _shared_ranking = None

    def __init__(self, settings, config, llm, *, index, scorer, **kwargs):
        switches = dict(config['retriever'])
        policy = switches.pop('candidate_scope')
        self.policy = policy['policy']
        require(self.policy in CONTEXT_POLICIES, 'Unknown context ranking policy')
        super().__init__(settings, dict(config, retriever=switches), llm, **kwargs)
        require(self._history_sources and self._retriever and self._builder.identity,
                'Requires approved replay history and named speakers')
        self.index, self.scorer, self.mode = index, scorer, policy['mode']
        self.mask_numbers = policy.get('mask_example_numbers', False)
        days = policy.get('peer_recent_days', 0)
        self.focus_reply = policy.get('focus_reply', False)
        require(type(days) is int and days >= 0 and type(self.focus_reply) is bool,
                'Invalid context example options')
        self.peer_window = days * 86400
        self.supplemental = supplemental_recall(policy)
        self.third_coverage = coverage_options(policy)

    def _rank_examples(self, case, blocked, cutoff, excluded):
        shared = self._shared_ranking
        if shared:
            self.index.seal.check()
            self.scorer.seal.check()
            return shared['ranking']
        rows, inputs = self.index.retrieve(self, case, messages(case['context']), blocked, cutoff, excluded)
        # The existing score cache is keyed by the complete batch.
        scores = self.scorer.score(inputs[:SEMANTIC_LIMIT])
        if len(inputs) > SEMANTIC_LIMIT:
            scores = scores + self.scorer.score(inputs[SEMANTIC_LIMIT:])
        bonuses = {r['id']: peer_bonus(case, r, self.peer_window) for r in rows} if self.peer_window else {}
        ranked = sorted(zip(scores, rows), key=lambda pair: (
            -(pair[0] + bonuses.get(pair[1]['id'], 0)), pair[1]['id']))
        if shared is not None:
            shared['ranking'] = ranked, bonuses
        return ranked, bonuses

    def _style_block(self, case, *, constraints=None):
        if self.mode == 'base':
            return super()._style_block(case, constraints=constraints)
        from src.data.online import OnlineCase
        require(not isinstance(case, OnlineCase), 'Context ranking is offline only')
        blocked = set(case['context_message_ids'] + case['reply_message_ids'])
        excluded = {str(case['case_id'])}
        if constraints is not None:
            excluded.update(constraints.excluded_ids)
        cutoff = min(self.index.before, case['input_cutoff']['timestamp'])
        ranked, bonuses = self._rank_examples(case, blocked, cutoff, excluded)
        count = admission('one' if self.mode in ('mixed', 'logical') else self.mode,
                          [score for score, _ in ranked])
        selected = [row for _, row in ranked[:count]]
        tails = {r['id']: [] if self.focus_reply else list(followup(self._history_sources, r, cutoff, blocked))
                 for r in selected}
        group = case['chat_type'] == 'group'
        block, ids = render(self, selected, tails, group)
        if group and self.third_coverage and len(ids) == 3 and len(ranked) > 3:
            pos = coverage_rank(case['context'], ranked, self.third_coverage)
            if pos != 2:
                alt = ranked[pos][1]
                tails[alt['id']] = ([] if self.focus_reply else
                                    list(followup(self._history_sources, alt, cutoff, blocked)))
                trial, shown = render(self, selected[:2] + [alt], tails, group)
                if len(shown) == 3:
                    block, ids = trial, shown
        if self.mask_numbers:
            block = mask_example_numbers(block)
        tracing.note('retrieval', dict(enabled=True, selected_ids=ids, rendered=block,
                     mode=self.mode, policy=self.policy, ranked=[(r['id'], s) for s, r in ranked],
                     **({'bonuses': bonuses} if bonuses else {}),
                     followups={key: [m['message_id'] for m in tails[key]] for key in ids}))
        return block

    def generate(self, case, forced_reply=True, *, constraints=None, review_prompt=None):
        options = dict(constraints=constraints, review_prompt=review_prompt)
        if self.mode not in ('logical', 'mixed'):
            return super().generate(case, forced_reply, **options)
        require(forced_reply, 'Draft comparison requires forced replies')
        started = time.perf_counter()
        drafts = []
        shared = {}
        for mode in ('base', 'one', 'dynamic'):
            branch = copy.copy(self)
            branch.mode = mode
            branch._shared_ranking = shared
            item = branch.generate(case, forced_reply, **options)
            if item['replies'] not in drafts:
                drafts.append(item['replies'])
        context = messages(case['context'])
        inputs = [dict(messages=context, draft=[s for s in map(clean, draft) if s]) for draft in drafts]
        logits = self.scorer.score(inputs)
        style = self.scorer.score(inputs, STYLE) if self.mode == 'mixed' else []
        chosen = select(self.mode, logits, style)
        self._check_request_sources(constraints)
        tracing.note('draft_selection', dict(mode=self.mode, drafts=drafts, logits=logits,
                                              style=style, chosen=chosen,
                                              logic_floor=MIXED_LOGIT_FLOOR if style else None))
        return dict(replies=drafts[chosen], latency_ms=round(1000 * (time.perf_counter() - started), 3))


def offline_factory(config, judge_dir, cache_dir):
    policy = config.get('retriever', {}).get('candidate_scope')
    if not isinstance(policy, dict):
        return ReplyGenerator
    from functools import partial
    require(policy.get('policy') in CONTEXT_POLICIES and
            policy.get('mode') in ('one', 'two', 'three', 'first', 'gate', 'dynamic', 'first50', 'gate50', 'dynamic50',
                                   'logical', 'mixed'),
            'Unknown offline generation policy')
    resources = policy['resources']
    require(policy.keys() <= {'policy', 'mode', 'resources', 'mask_example_numbers', 'peer_recent_days',
                              'focus_reply', 'supplemental_recall', 'third_coverage'}
            and resources.keys() == {'release', 'before', 'pool', 'files'}
            and resources['files'].keys() == {'encoder', 'index', 'tokenizer', 'vectors'},
            'Context ranking supports the base JEV release only. Unexpected options or assets')
    coverage_options(policy)
    runtime = read_json(judge_dir / 'config.json')['runtime']
    return partial(ContextGenerator, index=ContextIndex(resources),
                   scorer=Scorer(runtime, resources['release'], cache_dir / 'context-jev'))
