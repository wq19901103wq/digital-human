"""Shared draft selection, followed by send review for live replies."""
from __future__ import annotations

import copy
import time
from functools import cache
from contextlib import nullcontext

from src import tracing
from src.data.history.sources import digest
from src.data.online import OnlineCase
from src.infrastructure.config import ConfigError
from src.llm import ChatClient
from src.review import INFORMATION_PROMPT, review_information

from .context import kimi_web
from .group_strategy import GroupStrategyEngine
from .private_strategy import PrivateStrategyRunner
from .reply_policy import (_FULL_TOP3_RUNTIME, _PRE_TITLE_RUNTIME, _PRE_TOP3_RUNTIME,
                           _RECOVERY_RUNTIME, _RETRIEVAL_RUNTIME, resolve)
from .strategy_history import StrategyHistory


def _visible(case):
    # In particular, never serialize the answer, source span or evaluation labels.
    fields = ('sender', 'text', 'is_self', 'timestamp', 'time_basis', 'reply_source')
    return dict(chat_type=case['chat_type'], chat_name=case.get('chat_name', ''),
                input_cutoff=dict(timestamp=case['input_cutoff']['timestamp']),
                context=[{k: m[k] for k in fields if k in m} for m in case['context']])


class ReplyPipeline:
    def __init__(self, generator, config):
        self.generator = generator
        self.policy = copy.deepcopy(config['reply_pipeline'])
        self.guard, self.backend, self.phrases = resolve(config, generator._settings)
        self.binding = dict(schema=1, sha256=digest(self.policy), judge=self.guard.judge)
        self.web = self.policy.get('retrieval_provider') == kimi_web.PROVIDER
        if self.web:
            self.binding['retrieval_provider'] = kimi_web.PROVIDER
        self.information_prompt = INFORMATION_PROMPT.read_text(encoding='utf-8')
        self.background = generator._background
        self.name = config.get('self_name')
        self.logic = None
        self.recover = self.policy.get('material_agent') == 'adaptive-v4'
        self.short_group_examples = self.recover and self.policy['runtime_sha256'] == _RECOVERY_RUNTIME
        self.direct_group_examples = self.short_group_examples or (
            self.recover and self.policy['runtime_sha256'] == _FULL_TOP3_RUNTIME)
        self.distilled = self.recover or self.policy.get('material_agent') == 'adaptive-v3'
        self.aligned = self.distilled or self.policy.get('material_agent') == 'adaptive-v2'
        self.adaptive = self.aligned or self.policy.get('material_agent') == 'adaptive-v1'
        if self.adaptive or self.policy.get('material_agent') == 'focused-v2':
            from .fewshot.context_logic import ContextLogic
            self.logic = ContextLogic(generator._retriever.pool, config['retriever']['context_logic'], self.backend)
        self.bind_sources()

    def bind_sources(self, *, database=None, aliases=None, sent_index=None):
        self.sent = sent_index
        if self.backend is not None:
            self.history = StrategyHistory(self.generator._history_sources,
                self.policy['memory']['account'], database=database, aliases=aliases,
                sent_index=sent_index, backend=self.backend)

    def base_tools(self, case):
        @cache
        def history():
            return self.history.for_case(case)

        tools = {}
        if self.policy.get('material_agent'):
            tools['sender_history'] = dict(records=[], sources=[], reason='focused_retrieval')
            return tools, history
        if self.policy.get('private_history') and case['chat_type'] == 'private':
            tools['history_lookup'] = history
        if self.policy.get('sender_history'):
            tools['sender_history'] = history().sender_history()
        return tools, history

    def prepare_materials(self, case, constraints, review_prompt, parts, history, start):
        from .group_strategy import chat_rows
        from .material_agent import AdaptiveMaterialAgent, DistilledMaterialAgent, MaterialAgent, TurnMaterialAgent
        gen = self.generator
        cfg = dict(self.policy[case['chat_type']], self_name=self.name, single_passage=True)
        settings = {**gen._settings, 'llm': {**gen._settings['llm'], 'max_retries': 0}}

        def chat(turns, timeout):
            if review_prompt is not None and review_prompt(copy.deepcopy(turns)) is not True:
                raise ConfigError('资料获取提示未通过检查')
            gen._check_request_sources(constraints)
            return ChatClient(settings, dict(cfg['model'], timeout_seconds=timeout)).chat(turns, json_mode=True)

        def wiki(_, query):
            matches = self.background.search(case, query)
            tracing.note('wiki_matches', dict(query=query, matched=matches.get('matched_facts'),
                         omitted=matches.get('omitted'), returned=len(matches['results'])))
            return [item['card'] for item in matches['results']]

        row = _visible(case)
        budget = cfg.get('wall_budget_seconds', 300)
        deadline = start + budget if budget else None
        engine = TurnMaterialAgent if self.aligned else AdaptiveMaterialAgent if self.adaptive else MaterialAgent
        if self.recover:
            from .material_agent import ReviewableMaterialAgent
            from .reply_policy import _EDIT_REVIEW_RUNTIME, _PRE_ACCESS_RUNTIME
            runtime = self.policy['runtime_sha256']
            cfg['source_context'] = runtime in (_PRE_TOP3_RUNTIME, _FULL_TOP3_RUNTIME, _RECOVERY_RUNTIME)
            cfg['legacy_access'] = runtime == _PRE_ACCESS_RUNTIME
            cfg['legacy_edit_review'] = runtime in (_PRE_ACCESS_RUNTIME, _EDIT_REVIEW_RUNTIME)
            engine = ReviewableMaterialAgent
        elif self.distilled:
            engine = DistilledMaterialAgent
        agent = engine(cfg, chat_fn=chat, mem_search=history,
                       wiki_search=wiki if self.background is not None else None,
                       search_fn=kimi_web.search, browse_fn=kimi_web.browse)
        lines = chat_rows(row)
        parts['focus'] = agent.focus(row, lines, deadline)
        plan, pool = agent.prepare(row, parts, lines, deadline, 0)
        parts['materials'] = dict(target=plan['binding']['D']['target'],
                                  records=[dict(source=m['source'], data=m['data']) for m in pool.values()])
        if self.adaptive:
            parts['materials']['completion'] = agent.retrieval['completion']
        if self.aligned:
            parts['materials']['brief'] = agent.brief
            parts['example_filter'] = lambda *args: agent.choose_examples(*args, deadline=deadline)
        return agent, plan, pool, deadline

    def generate(self, case, *, forced_reply, constraints, review_prompt):
        if forced_reply and isinstance(case, OnlineCase):
            raise ConfigError('线上请求不能使用强制评测模式')
        start = time.monotonic()
        gen = self.generator
        if gen._background is not self.background:
            raise ConfigError('禁止替换冻结流水线的检索逻辑')
        kind = case['chat_type']
        tools, history = self.base_tools(case)
        parts, evidence = dict(tools=tools), []
        if self.logic is not None:
            agent, plan, pool, deadline = self.prepare_materials(
                case, constraints, review_prompt, parts, history, start)
        hints = nullcontext()
        if self.phrases and kind == 'group':
            blocked = self.phrases.blocked(self.sent.sends if self.sent else (),
                                           case['source_chat_id'], case['input_cutoff']['timestamp'])
            hints = self.phrases.prompt(gen._builder, blocked)
        with hints:
            base = gen._generate_base(case, forced_reply, constraints, review_prompt, draft_material=parts)
        row = _visible(case)
        replies = base['replies']
        info = dict(route='base')

        def finish(decision, **details):
            gen._check_request_sources(constraints)
            outcome = dict(**info, decision=decision, **details)
            outcome['changed'] = replies != base['replies']
            tracing.note('reply_pipeline', outcome)
            return dict(replies=replies if decision in ('allow', 'draft') else [], pipeline=outcome,
                        latency_ms=round((time.monotonic() - start) * 1000, 3))

        if self.logic is not None:
            agent.delivered(pool)
            info['retrieval'] = agent.retrieval
            if agent.retrieval.get('source_error'):
                info['failed_stage'] = 'lookup'
            if agent.retrieval.get('examples_error'):
                info['failed_stage'] = 'examples'
            if agent.retrieval.get('interrupted_at') or agent.retrieval.get('completion') in ('budget', 'invalid'):
                info['failed_stage'] = agent.retrieval.get('interrupted_at', 'investigate')
        if not replies:
            return finish('silence', stage='base')

        def request(client, turns):
            if review_prompt is not None and review_prompt(copy.deepcopy(turns)) is not True:
                raise ConfigError('回复策略或审核提示未通过检查')
            gen._check_request_sources(constraints)
            return client.chat(turns, json_mode=True)

        scores = {}

        def score(_, draft, timeout):
            key = tuple(draft)
            if key not in scores:
                gen._check_request_sources(constraints)
                result = self.guard.review(row, draft, timeout=timeout)
                if result is None:
                    return None
                scores[key] = result
            return scores[key]['score']

        if self.logic is not None:
            agent.score_fn = score
            replies, selection = agent.revise(row, plan, pool, replies, deadline)
            info.update(selection)
            if agent.retrieval.get('interrupted_at'):
                info['failed_stage'] = agent.retrieval['interrupted_at']
            evidence = agent.evidence
        elif kind in self.policy:
            cfg = dict(self.policy[kind], self_name=self.name)
            settings = {**gen._settings, 'llm': {**gen._settings['llm'], 'max_retries': 0}}

            def chat(turns, timeout):
                model = dict(cfg['model'], timeout_seconds=timeout)
                return request(ChatClient(settings, model), turns)

            def lookup(tool, query, _):
                return history().lookup(tool, query)

            def wiki(_, query):
                matches = self.background.search(case, query)
                tracing.note('wiki_matches', dict(query=query, matched=matches.get('matched_facts'),
                             omitted=matches.get('omitted'), returned=len(matches['results'])))
                return [item['card'] for item in matches['results']]

            if 'prompts' in cfg:
                budget = cfg.get('wall_budget_seconds', 300)
                cfg['legacy_browse'] = self.policy['runtime_sha256'] == _RETRIEVAL_RUNTIME
                engine_type = GroupStrategyEngine
                if self.policy.get('material_agent'):
                    from .material_agent import MaterialAgent
                    engine_type = MaterialAgent
                    lookup = history
                engine = engine_type(cfg, chat_fn=chat, score_fn=score,
                                     search_fn=kimi_web.search if self.web else None,
                                     browse_fn=kimi_web.browse if self.web else None,
                                     mem_search=lookup, wiki_search=wiki if self.background is not None else None)
                replies, info = engine.run(row, parts, replies, start + budget if budget else None)
                evidence = engine.evidence
            else:
                def private_history(_):
                    material = history().private_context()
                    evidence.append(dict(name='history', result=material))
                    return material

                engine = PrivateStrategyRunner(cfg, chat_fn=chat, score_fn=score, history_fn=private_history)
                info = engine.run_one(row, replies)
                replies = info.pop('replies')
                info.pop('seconds', None)

        if gen._draft_editor is not None and kind in self.policy['edit_chats'] and replies:
            replies = gen._edit_draft(row, dict(replies=replies), forced_reply, constraints, review_prompt)['replies']
        if self.phrases and kind == 'group':
            replies = self.phrases.trim(replies, blocked)
        valid = gen._validate(dict(replies=replies), forced_reply)
        if valid is None:
            raise RuntimeError('策略返回的气泡格式无效')
        replies = valid['replies']
        if forced_reply:
            return finish('draft', stage='selection')
        if not replies:
            return finish('silence', stage='postprocess')

        evidence = [*base.get('evidence', []), *evidence]
        client = gen._llm[kind]
        check = review_information(row, replies, client, remaining=0, web_enabled=False,
                                   tool_results=evidence, prompt=self.information_prompt,
                                   clean_retry=self.recover and self.policy['runtime_sha256'] in (
                                       _PRE_TITLE_RUNTIME, _PRE_TOP3_RUNTIME, _FULL_TOP3_RUNTIME, _RECOVERY_RUNTIME),
                                   chat=lambda turns: request(client, turns))
        if check['decision'] != 'accept':
            return finish('block', stage='information')
        value = score(row, replies, self.policy.get(kind, {}).get('score_timeout_seconds', 150))
        if value is None:
            raise RuntimeError('冻结的单稿审核不可用')
        return finish(scores[tuple(replies)]['decision'], stage='pointwise', score=value)
