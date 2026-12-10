"""Frozen learned few-shot selection using independent, shared feature caches."""
from pathlib import Path

from src.infrastructure.storage import read_json
from src.judge.corrected import CodexJudgeClient
from src.generator.history import eligible
from src.data.history.sources import digest
from src.data.history.sources import require
from src.generator.fewshot import extraction
from src.generator.fewshot import crosses
from src.generator.fewshot import identity_crosses
from src.generator.fewshot.features import combine
from src.generator.fewshot.features import context_local
from src.generator.fewshot.features import reply_local

POLICY = 'pairwise_xgb_v1'
SOURCE_OVERLAP_POLICY = 'exclude_reply_in_context_v1'
SAME_SENDER_RECALL = 'same_chat_latest_sender_v1'
SAME_SENDER_SELECTION = 'one_same_chat_latest_sender_v1'
SAME_CHAT_SELECTION = 'one_same_sender_then_same_chat_v1'


class _CheckedFeatureClient:
    def __init__(self, client, check):
        self._client = client
        self._check = check

    def cache_identity(self):
        return self._client.cache_identity()

    def run(self, prompt, schema=None):
        self._check()
        try:
            return self._client.run(prompt, schema)
        finally:
            self._check()


def validate_source_overlap_policy(policy):
    require(policy is None or policy == SOURCE_OVERLAP_POLICY,
            f'Unsupported learned source overlap policy: {policy!r}')


def validate_same_sender_recall(policy):
    require(policy is None or policy == SAME_SENDER_RECALL,
            f'Unsupported learned same sender recall: {policy!r}')


def validate_same_sender_selection(policy):
    require(policy in (None, SAME_SENDER_SELECTION, SAME_CHAT_SELECTION),
            f'Unsupported learned same sender selection: {policy!r}')


def _same_sender_scope(case):
    messages = case.get('context', [])
    chat = getattr(case, '_canonical_chat', None) or case.get('source_span', {}).get('chat_id')
    latest = messages[-1] if messages else {}
    if (case.get('chat_type') in ('group', 'private') and chat
            and latest.get('is_self') is False and latest.get('sender')):
        return chat, latest['sender']


def recall(retriever, case, *, source_overlap_policy=None, same_sender_recall=None, queries=None):
    """The training recall routes, without its eight-candidate sampling step."""
    validate_source_overlap_policy(source_overlap_policy)
    validate_same_sender_recall(same_sender_recall)
    messages = case.get('context', [])
    scopes = [None]
    sender_scope = _same_sender_scope(case)
    if same_sender_recall == SAME_SENDER_RECALL and sender_scope is not None:
        scopes.append(sender_scope)
    options = dict(chat_name=str(case.get('chat_name', '')),
        is_group=case.get('chat_type') == 'group', limit=12,
        exclude_ids={str(case.get('case_id', ''))},
        current_context_messages=[{'sender': str(m.get('sender', '')), 'text': str(m.get('text', ''))}
                                  for m in messages], history_case=case)
    candidates = {}
    if queries is None:
        queries = ['\n'.join(str(m.get('text', '')) for m in messages[-size:]) for size in (3, 1)]
    for query, scope in ((query, scope) for scope in scopes for query in queries):
        route = ({'query': query['incoming'], 'response_query': query['response']}
                 if isinstance(query, dict) else {'query': query})
        if scope is not None:
            route['sender_scope'] = scope
        for rank, row in enumerate(retriever.retrieve(**route, **options), 1):
            require(eligible(row, case), 'Learned selector received an ineligible example')
            if row['source_span']['end_timestamp'] >= case['input_cutoff']['timestamp']:
                continue  # Frozen training features require strictly positive history age.
            key = str(row['id'])
            if key in candidates:
                require(candidates[key][1] == row, 'Conflicting recalled example identity')
                candidates[key] = (min(rank, candidates[key][0]), row)
            else:
                candidates[key] = (rank, row)
    rows = [item[1] for _, item in sorted(candidates.items(), key=lambda p: (p[1][0], p[0]))]
    if source_overlap_policy == SOURCE_OVERLAP_POLICY:
        # Its reply is already visible in the target context, regardless of route.
        visible = set(case['context_message_ids'])
        rows = [row for row in rows if not visible.intersection(row['reply_message_ids'])]
    return rows


def feature_rows(case, rows, refs, values, *, transform=None):
    if (transform or {}).get('local') is not None:
        from . import local_features
        require(transform == {'local': local_features.VERSION},
                'Unsupported local feature transform')
        target = local_features.context(case)
        return [local_features.combine(target, local_features.example(row)) for row in rows]
    action_expander = None
    action_policy = (transform or {}).get('reply_action_crosses')
    if action_policy is not None:
        from src.generator.fewshot import action_crosses
        require(action_policy == action_crosses.VERSION, 'Unsupported reply action feature transform')
        action_expander = action_crosses.expand
    result = []
    for example in rows:
        keys = refs[(case['case_id'], example['id'])]
        tk, ck, rk = keys[:3]
        row = combine(case, example,
            {**values[tk], **context_local(case)},
            {**values[ck], **context_local(example, example=True)},
            {**values[rk], **reply_local(example)})
        row = crosses.expand(row)
        row['id_cross.chat_id'] = identity_crosses.pair(row, 'target.chat_id', 'example_context.chat_id')
        if action_expander is not None:
            row = action_expander(row)
        if (transform or {}).get('self_concern') is not None:
            from src.generator.fewshot import concern
            require(transform['self_concern'] == concern.VERSION,
                    'Unsupported self concern feature transform')
            require(len(keys) == 5, 'Self concern feature references are missing')
            row = concern.expand(row, values[keys[3]], values[keys[4]])
        result.append(row)
    return result


def choose(rows, scores, retriever, *, count, budget, decisions=None, sender_scope=None,
           prefer_same_chat=False, deduplicate_context=True, sender_rank_limit=None):
    """Select complete examples; optionally record the exact rejection reasons."""
    require(len(rows) == len(scores), 'Ranker score count differs from recall')
    selected, content_seen, source_seen = [], set(), set()
    contexts_seen = []
    ranked = sorted(zip(rows, scores), key=lambda p: (-float(p[1]), str(p[0]['id'])))
    if sender_scope is not None:
        chat, sender = sender_scope
        if prefer_same_chat:
            ranked.sort(key=lambda pair: pair[0]['source_span']['chat_id'] != chat)
        preferred = next((index for index, (row, _) in enumerate(ranked[:sender_rank_limit])
            if row['source_span']['chat_id'] == chat and row.get('context_messages')
            and row['context_messages'][-1].get('is_self') is False
            and row['context_messages'][-1].get('sender') == sender), None)
        if preferred is not None:
            ranked.insert(0, ranked.pop(preferred))
    for row, score in ranked:
        require(float('-inf') < float(score) < float('inf'), 'Nonfinite ranker score')
        content = digest(dict(context=[{'sender': m['sender'], 'text': m['text']}
            for m in row['context_messages']], reply=row['reply']))
        source = digest([row['context_message_ids'], row['reply_message_ids']])
        detail = dict(example_id=row['id'], score=float(score))
        if decisions is not None:
            decisions.append(detail)
        if content in content_seen or source in source_seen:
            detail['decision'] = 'duplicate'
            continue
        if len(selected) >= count:
            detail['decision'] = 'count_limit'
            continue
        chat = row.get('source_span', {}).get('chat_id')
        context_ids = set(row['context_message_ids'])
        if deduplicate_context and chat and any(
                chat == previous_chat and len(context_ids & previous_ids) >= 3
                and 2 * len(context_ids & previous_ids) >= max(len(context_ids), len(previous_ids))
                for previous_chat, previous_ids in contexts_seen):
            detail['decision'] = 'context_overlap'
            continue
        proposed = [*selected, row]
        block, ids = retriever.render_selected(proposed, max_chars=budget)
        if ids != [x['id'] for x in proposed] or len(block) > budget:
            detail['decision'] = 'budget'
            continue
        detail.update(decision='selected', combined_chars=len(block))
        selected.append(row)
        content_seen.add(content)
        source_seen.add(source)
        contexts_seen.append((chat, context_ids))
    return selected


class LearnedSelector:
    def __init__(self, directory, feature_cache):
        self.directory = Path(directory)
        self.proof = read_json(self.directory / 'provenance.json')
        self.model = read_json(self.directory / 'model.json')
        self.client = None
        if self.uses_local_features:
            from .local_features import VERSION
            require(self.model['feature_transform'] == {'local': VERSION},
                    'Unsupported local feature transform')
        else:
            transport = self.proof['feature_config']
            self.client = CodexJudgeClient(transport.get('config', transport))
            require(self.client.cache_identity() == self.proof['feature_identity'],
                    'Learned selector feature client differs from training')
        self.cache = Path(feature_cache)

    @property
    def uses_local_features(self):
        return self.model.get('feature_transform', {}).get('local') is not None

    def tasks(self, case, rows):
        if self.uses_local_features:
            return {}, {}
        groups = [dict(target_id=case['case_id'], target=case,
            candidates=[dict(example=row) for row in rows])]
        tasks, refs = extraction.prepare(groups, self.proof['feature_identity'])
        policy = self.model.get('feature_transform', {}).get('self_concern')
        if policy is not None:
            from src.generator.fewshot import concern
            require(policy == concern.VERSION, 'Unsupported self concern feature transform')
            extra, extra_refs = concern.prepare(groups, self.proof['feature_identity'])
            require(not tasks.keys() & extra.keys(), 'Feature request key collision')
            tasks.update(extra)
            refs = {key: (*value, *extra_refs[key]) for key, value in refs.items()}
        return tasks, refs

    def select(self, case, rows, *, count, budget, retriever, check, same_sender_selection=None):
        if not rows or count <= 0:
            return []
        from src.generator.fewshot.boosting import score_document
        from src.data.online import OnlineCase
        from src.iteration import control
        from src.iteration.parallel import completed_map
        check()
        online = isinstance(case, OnlineCase)
        sender_scope = (_same_sender_scope(case)
                        if same_sender_selection in (SAME_SENDER_SELECTION, SAME_CHAT_SELECTION) else None)
        prefer_same_chat = same_sender_selection == SAME_CHAT_SELECTION
        if online:
            case = case._owner.feature_view(case)
        if self.uses_local_features:
            control.check()
            scores = score_document(self.model, feature_rows(case, rows, {}, {},
                transform=self.model['feature_transform']))
            check()
            control.check()
            return choose(rows, scores, retriever, count=count, budget=budget,
                          sender_scope=sender_scope, prefer_same_chat=prefer_same_chat,
                          sender_rank_limit=count)
        tasks, refs = self.tasks(case, rows)
        extractor = extraction
        if self.model.get('feature_transform', {}).get('self_concern') is not None:
            from src.generator.fewshot import supplemental
            extractor = supplemental
        client = _CheckedFeatureClient(self.client, check)

        def extract(item):
            key, task = item
            control.check()
            value = extractor.extract_one(self.cache, key, task, client)
            control.check()
            return key, value

        workers = min(16, len(tasks)) if online else 1
        values = dict(completed_map(extract, tasks.items(), workers=workers))
        check()
        scores = score_document(self.model, feature_rows(case, rows, refs, values,
            transform=self.model.get('feature_transform')))
        check()
        return choose(rows, scores, retriever, count=count, budget=budget,
                      sender_scope=sender_scope, prefer_same_chat=prefer_same_chat,
                      sender_rank_limit=count)
