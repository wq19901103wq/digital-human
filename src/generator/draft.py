"""Explicit-instance draft runtime; no sender, bot, dashboard or pointer writes."""
from contextlib import ExitStack, nullcontext

from src.data import online_history
from src.data.history import sources
from src.data.sent_replies import POLICY as SOURCE_POLICY
from src.generator.context.reply_source import INSTRUCTION as SOURCE_INSTRUCTION
from src.data.history.sources import digest, require
from src.generator.generator import ReplyGenerator
from src.generator.group_phrases import GroupPhrases
from src.generator.online import open_online_session
from src.generator.participation import INSTRUCTION, POLICY, group_instruction
from src.generator.context.timeline import INSTRUCTION as TIME_INSTRUCTION, POLICY as TIME_POLICY
from src.infrastructure.config import load_settings, valid_name
from src.infrastructure.storage import read_json
from src.iteration import runtime, versions
from src.iteration.materials import seals, validation
from src.iteration.pack_transport import evidence_watch_transport, online_history_transport
from src.llm import build_clients
from src.review import pointwise


class DraftRuntime:
    def __init__(self, instance, *, generator_ref=None, data_ref=None, sent_replies=None):
        versions.switch_instance(instance)
        settings = load_settings()
        info = (versions.load_generator(valid_name(generator_ref)) if generator_ref is not None
                else versions.current_generator('production'))
        config = info['config']
        require(config.get('context_projection') is None,
                '草稿入口尚不支持历史身份投影；禁止静默移除配置')
        data = versions.data_version_dir(config['data_version'])
        online_data = versions.data_version_dir(valid_name(data_ref)) if data_ref is not None else None
        config = online_history.snapshot_config(online_data, config)
        self._history = ExitStack()
        try:
            self._history.enter_context(online_history_transport())
            with evidence_watch_transport(runtime, sources, seals), validation.verified_materials():
                self.generator = ReplyGenerator(settings, config, build_clients(settings, config['llm']),
                                                prompt_root=info['dir'], pool_path=data / 'fewshot_pool.jsonl',
                                                retriever_factory=open_online_session,
                                                online_data_path=online_data)
            require(self.generator._retriever is not None, '线上文本入口要求已批准的历史召回池')
            self.inputs = self.generator._retriever.online_inputs
            require(self.inputs.sources is self.generator._history_sources, '生成器和线上数据来源绑定不符')
            self_account = config.get('background', {}).get('self_account')
            if self_account is not None:
                from src.generator.context.wiki_tools import SENDER_HISTORY_POLICIES
                self.inputs.bind_self_account(self_account,
                    sender_history=config['background']['policy'] in SENDER_HISTORY_POLICIES)
            source_policy = config.get('context_reply_source')
            require(source_policy in (None, SOURCE_POLICY), '未知的机器人回复来源策略')
            require(source_policy is None or sent_replies is not None, '回复来源标记要求绑定发送记录')
            if sent_replies is not None:
                self.inputs.bind_sent_replies(sent_replies, context_policy=source_policy)
            self.source_overlap = config.get('retriever', {}).get('source_overlap_policy') is not None
            self.binding = {'instance': instance, 'generator': info['id'],
                            'data': (online_data or data).name, 'parent_data': data.name,
                            'config_sha256': digest(config), 'sources_sha256': digest(self.inputs.sources.hashes),
                            'participation_policy': {
                                'id': POLICY, 'sha256': digest(INSTRUCTION)},
                            'context_time_policy': {'id': TIME_POLICY, 'sha256': digest(TIME_INSTRUCTION)}}
            snapshot = getattr(self.inputs.sources, '_online_snapshot', None)
            if snapshot is not None:
                self.binding['online_snapshot'] = dict(sha256=digest(snapshot), source_id=snapshot['source_id'],
                                                       search_sha256=snapshot['files']['search.sqlite'])
            if config.get('group_participation') is not None:
                self.binding['group_participation_policy'] = {
                    'id': config['group_participation'],
                    'sha256': digest(group_instruction(config['group_participation']))}
            if source_policy is not None:
                self.binding['context_reply_source'] = {'id': source_policy, 'sha256': digest(SOURCE_INSTRUCTION)}
            if self.inputs.self_account_binding is not None:
                self.binding['fewshot_account'] = self.inputs.self_account_binding
            if self.inputs.sent_replies_binding is not None:
                self.binding['sent_replies'] = self.inputs.sent_replies_binding
            self.phrases = None
            settings_path = versions.PRIVATE / 'group-phrases.json'
            if self.generator.pipeline is not None:
                pipeline = self.generator.pipeline
                self.binding['reply_pipeline'] = pipeline.binding
                pipeline.bind_sources(sent_index=self.inputs._sent_reply_index)
                profile = read_json(versions.PRIVATE / 'live-review' / (info['id'] + '.json'), default=None)
                if profile is not None:
                    pipeline.guard = pointwise.bound(dict(pipeline.policy['judge'], threshold=profile['threshold']))
                    pipeline.information_prompt = pipeline.information_prompt.rstrip() + '\n\n' + profile['instructions']
                    self.binding['live_review'] = dict(sha256=digest(profile), threshold=pipeline.guard.threshold)
            elif source_policy == SOURCE_POLICY and settings_path.is_file():
                policy = read_json(settings_path)
                self.phrases = GroupPhrases(policy)
                self.binding['group_phrases'] = digest(policy)
        except BaseException:
            self.close()
            raise

    def update_sent_replies(self, evidence):
        self.inputs.update_sent_replies(evidence)
        self.binding = {**self.binding, 'sent_replies': self.inputs.sent_replies_binding}

    def draft(self, request, *, review_prompt=None):
        require(isinstance(request, dict) and set(request) == {'request_id', 'input'}, '草稿请求字段不符')
        request_id = request['request_id']
        require(isinstance(request_id, str) and 0 < len(request_id) <= 128, '请求 ID 非法')
        case = self.inputs.create(request['input'])
        with evidence_watch_transport(runtime, sources, seals, request_owner=self.generator), \
                self.inputs.generation(case, source_overlap=self.source_overlap):
            blocked = None
            hints = nullcontext()
            if self.phrases and case.get('input_kind') == 'observed' and case['chat_type'] == 'group':
                blocked = self.phrases.blocked(self.inputs._sent_reply_index.sends, case['source_chat_id'],
                                               case['input_cutoff']['timestamp'])
                hints = self.phrases.prompt(self.generator._builder, blocked)
            with hints:
                result = self.generator.generate(case, forced_reply=False, review_prompt=review_prompt)
        replies = result['replies']
        if blocked is not None:
            replies = self.phrases.trim(replies, blocked)
        return {'request_id': request_id, 'binding': self.binding, 'draft_only': True, 'sent': False,
                **({'pipeline': result['pipeline']} if 'pipeline' in result else {}),
                'status': 'draft' if replies else 'silence', 'replies': replies,
                'latency_ms': result['latency_ms'], 'input_sha256': case._fingerprint,
                'input_payload_sha256': digest(request['input'])}

    def close(self):
        try:
            retriever = getattr(getattr(self, 'generator', None), '_retriever', None)
            if retriever is not None:
                retriever.close()
        finally:
            self._history.close()
