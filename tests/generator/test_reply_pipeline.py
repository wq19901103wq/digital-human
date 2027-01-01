"""Compare actual requests from both entry points, with fake model transports."""
import json

import pytest

from leakage_support import historical
from test_group_strategy import happy_chat, make_cfg
from test_online_draft import env
from test_pointwise import production
from test_strategy_history import Backend
from src.generator import draft, pipeline, reply_policy
from src.generator.generator import ReplyGenerator
from src.infrastructure.config import ConfigError, load_settings
from src.infrastructure.storage import read_json, write_json
from src.iteration import experiment, versions
from src.review import pointwise


class Memory(Backend):
    def identity(self):
        return dict(assets={'model': 'synthetic', 'index': 'synthetic'})


def setup_version(env, monkeypatch, kind, *, multi=False, web=False):
    source = historical(env.root / 'data' / 'd-scope', self_account='acct1', chat_type=kind)
    production(env.root, monkeypatch, threshold=.5)
    monkeypatch.setattr(reply_policy, 'configured', lambda *_: Memory())
    config = dict(env.config, data_version='d-scope', self_name='本人', context_identity='named-self-v1')
    base = dict(id='g-synth', config=config)
    judge = read_json(env.root / 'send-review.json')['j-local']
    strategy = make_cfg(judge_ref='j-local', judge_config_sha256=judge['config_sha256'],
                        rewrite_prompt='REWRITE', score_advantage_min=.01, score_timeout_seconds=60)
    strategy['memory'].update(index_path='index', model_path='encoder')
    write_json(env.root / f'{kind}_strategy.json', strategy)
    disabled = 'group' if kind == 'private' else 'private'
    write_json(env.root / f'{disabled}_strategy.json', {'enabled': False})
    policy = reply_policy.from_instance(base)
    assert disabled not in policy and 'history_db' not in policy['memory']
    if multi:
        policy['private'] = {key: strategy[key] for key in ('prompts', 'model', 'threshold', 'edits')}
        policy['edit_chats'] = []
    if web:
        policy['retrieval_provider'] = 'kimi-code-v1'
        del policy[kind]['prompts']['review']
    config['reply_pipeline'] = policy
    config = reply_policy.freeze(config)
    write_json(env.gdir / 'config.json', config)
    # Neither serving nor evaluation may consult these after freezing.
    for name in ('group_strategy', 'private_strategy', 'send-review', 'group-phrases'):
        (env.root / f'{name}.json').write_text('invalid after freeze')
    return source, config


@pytest.mark.parametrize('kind,multi,web', [('private', False, False), ('group', False, False),
                                           ('private', True, False), ('group', False, True), ('private', True, True)])
@pytest.mark.parametrize('decision', ['allow', 'silence', 'information', 'pointwise'])
def test_same_requests_and_review_through_both_entry_points(env, monkeypatch, kind, multi, web, decision):
    source, config = setup_version(env, monkeypatch, kind, multi=multi, web=web)
    config['reply_pipeline']['runtime_sha256'] = reply_policy._PRE_QUALITY_RUNTIME
    write_json(env.gdir / 'config.json', config)
    case = source.roles['development'][0]
    raw = dict(kind='messages', **{key: case[key] for key in
               ('chat_name', 'chat_type', 'context', 'source_chat_id')})
    calls = []
    output = ['新方案版本1'] if multi else ['新方案版本0'] if kind == 'group' else ['换一个回答']
    query = 'Python 3.12 pathlib.Path / API'
    url = 'https://example.org/docs?part=1&lang=zh%2DCN'
    page = '新方案提供了全新的路径查询方式。'

    def search(q, timeout):
        assert web and q == query and timeout > 0
        return [dict(title='路径文档', url=url, snippet='这里有个可用的示例。')]

    def browse(target, timeout):
        assert web and target == url and timeout > 0
        return page

    monkeypatch.setattr(pipeline.kimi_web, 'search', search)
    monkeypatch.setattr(pipeline.kimi_web, 'browse', browse)

    class Transport:
        def __init__(self, settings, model):
            self.model_name = model['model']

        def chat(self, messages, **options):
            calls.append((self.model_name, messages, options))
            system = messages[0]['content']
            if self.model_name == 'synthetic-model':
                if kind == 'private' and not multi:
                    assert system == 'REWRITE'
                    return json.dumps(dict(replies=output))
                if web and system == 'SYS_SELECT':
                    return json.dumps(dict(D=dict(id='r1', read=True, why='正文'),
                                           K=dict(id='', read=False, why='')))
                if web and system == 'SYS_NARROW':
                    return json.dumps(dict(D=['B1'], K=[]))
                if web and system == 'SYS_PLAN':
                    assert json.loads(messages[1]['content'])['suggested_records'] == ['1.1']
                answer = happy_chat(None, {})(messages, 60)
                if system.startswith('SYS_WIDE'):
                    rows = [dict(tool='history', query='问题')]
                    if web:
                        rows.append(dict(tool='web', query=query))
                    return json.dumps(dict(searches=rows))
                if system.startswith('SYS_NEXT'):
                    assert '1.1' in json.loads(messages[1]['content'])['steps'][0]['results']
                if 'SYS_WRITER' in system:
                    proposal = dict(json.loads(answer), evidence='问题')
                    body = json.loads(messages[1]['content'])
                    if web:
                        assert body['record_sources'] == {'R1': 'history', 'R2': 'web'}
                        assert body['topics'][0]['target'] == 'C1'
                        assert body['topics'][0]['records'] == ['R1', 'R2']
                        assert body['records']['R2']['excerpt'] == page
                        proposal.update(source='R2', evidence='新方案')
                    else:
                        assert 'record_sources' not in body and 'topics' not in body
                    if 'REVISION_HINT' in system:
                        assert json.loads(messages[1]['content'])['previous'] == [['新方案版本0']]
                        proposal['replies'] = output
                    answer = json.dumps(proposal)
                return answer
            if system == pipeline.INFORMATION_PROMPT.read_text(encoding='utf-8'):
                data = json.loads(messages[1]['content'])
                assert data['replies'] == output
                if web:
                    assert any(t['name'] == 'web' and t['result']['excerpt'] == page for t in data['tool_results'])
                assert 'human_reply' not in str(data)
                bad = decision == 'information'
                return json.dumps(dict(checks=[dict(reply=output[0], decision='revise' if bad else 'accept',
                    analysis='checked', reason='missing evidence' if bad else '',
                    evidence=[dict(source='context:0', quote='问题')])]))
            silent = decision == 'silence' and '<force_reply>' not in str(messages)
            return json.dumps(dict(replies=[] if silent else ['初稿']))

    def worker(self, command, payload, *, timeout):
        state = payload['states'][0]
        calls.append(('judge', state, timeout))
        score = -6. if state['draft'] != output else (-1. if decision == 'pointwise' else 2.)
        return [dict(standalone=[score, score])]

    monkeypatch.setattr(pointwise.JsonWorker, 'request', worker)
    monkeypatch.setattr(pipeline, 'ChatClient', Transport)
    monkeypatch.setattr(draft, 'build_clients', Transport)
    settings = load_settings()
    offline = ReplyGenerator(settings, config, Transport(settings, config['llm']),
                             prompt_root=env.gdir, pool_path=source.directory / 'fewshot_pool.jsonl')
    live = draft.DraftRuntime('draft-test', generator_ref='g-0001')
    try:
        assert live.binding['reply_pipeline'] == offline.pipeline.binding
        assert (live.binding['reply_pipeline'].get('retrieval_provider') == 'kimi-code-v1') == web
        first = offline.generate(case)
        requests = calls[:]
        calls.clear()
        second = live.draft(dict(request_id='compare', input=raw))
        assert calls == requests
        assert '<force_reply>' not in str(calls) and case['human_reply'][0] not in str(calls)
        assert first['pipeline'] == second['pipeline']
        assert first['replies'] == second['replies'] == (output if decision == 'allow' else [])
        if decision == 'silence':
            assert len(calls) == 1 and first['pipeline']['decision'] == 'silence'
        else:
            if web:
                stats = second['pipeline']['retrieval']
                assert stats['cited'] == 'web' and stats['writer_called']
                for name in ('web', 'browse'):
                    assert stats['sources'][name] == dict(calls=1, hits=1, errors=0, skipped=0, to_writer=1)
            assert first['pipeline']['route'] == ('pass' if kind == 'group' or multi else 'replace_score')
            if multi:
                assert first['pipeline']['selected_n'] == 1
                assert first['pipeline']['attempts_n'] == 2
            assert first['pipeline']['decision'] == ('allow' if decision == 'allow' else 'block')
            assert first['pipeline']['stage'] == ('information' if decision == 'information' else 'pointwise')
            assert sum(name == 'judge' for name, *_ in calls) == (1 if kind == 'group' else 2)
        calls.clear()
        selected = offline.generate(case, forced_reply=True)
        assert '<force_reply>' in str(calls[0]) and case['human_reply'][0] not in str(calls)
        assert selected['replies'] == output
        assert selected['pipeline']['decision'] == 'draft'
        assert selected['pipeline']['stage'] == 'selection'
        assert pipeline.INFORMATION_PROMPT.read_text(encoding='utf-8') not in [
            messages[0]['content'] for name, messages, _ in calls if name != 'judge']
        assert sum(name == 'judge' for name, *_ in calls) == (1 if kind == 'group' else 2)
        if multi:
            assert selected['pipeline']['selected_n'] == 1
            assert selected['pipeline']['attempts_n'] == 2
        with pytest.raises(ConfigError, match='线上'):
            live.generator.generate(live.inputs.create(raw), forced_reply=True)
        live.generator._background = object()
        with pytest.raises(ConfigError, match='替换'):
            live.draft(dict(request_id='tamper', input=raw))
    finally:
        offline._retriever.close()
        live.close()


def test_pipeline_requires_bound_runtime_and_preserves_frozen_protocol(env, monkeypatch):
    _, config = setup_version(env, monkeypatch, 'group')
    settings = load_settings()
    proto = dict(force_reply=True, flip_extra_rounds=0)
    assert experiment.generation_protocol(proto, {}, {}) is proto
    for pair in ((config, config), (config, {}), ({}, config)):
        assert experiment.generation_protocol(proto, *pair) == dict(proto, reply_pipeline=2)
    old = dict(proto, reply_pipeline=1, force_reply=False)
    assert experiment.generation_protocol(old, config, config) == old
    with pytest.raises(ConfigError):
        experiment.generation_protocol(old, {}, config)
    with pytest.raises(ConfigError):
        experiment.generation_protocol(dict(proto, reply_pipeline=2), {}, {})
    with pytest.raises(ConfigError):
        experiment.generation_protocol(dict(proto, flip_extra_rounds=2), config, config)
    with pytest.raises(ConfigError, match='冻结'):
        reply_policy.resolve(config, {**settings, 'llm': dict(settings['llm'], max_retries=123)})
    config['reply_pipeline']['runtime_sha256'] = reply_policy._PRE_DRAFT_RUNTIME
    reply_policy.resolve(config, settings)
    with pytest.raises(ConfigError, match='冻结'):
        reply_policy.resolve(dict(config, reply_pipeline=dict(config['reply_pipeline'],
                             retrieval_provider='kimi-code-v1')), settings)
    monkeypatch.setattr(reply_policy, '_implementation', lambda: reply_policy._DRAFT_RUNTIME)
    reply_policy.resolve(config, settings)
    monkeypatch.setattr(reply_policy, '_implementation', lambda: '1' * 64)
    with pytest.raises(ConfigError, match='冻结'):
        reply_policy.resolve(config, settings)
    config['reply_pipeline']['runtime_sha256'] = '0' * 64
    with pytest.raises(ConfigError, match='冻结'):
        reply_policy.resolve(config, settings)


@pytest.mark.parametrize('mode', ['candidate_unavailable', 'base_timeout_recovers', 'all_unavailable'])
def test_score_unavailability_only_blocks_when_final_review_unavailable(env, monkeypatch, mode):
    source, config = setup_version(env, monkeypatch, 'private')
    raw = {'kind': 'messages', 'chat_type': 'private'}
    case = source.roles['development'][0]
    raw.update(chat_name=case['chat_name'], context=case['context'], source_chat_id=case['source_chat_id'])
    judged = []

    class Transport:
        def __init__(self, settings, model):
            self.model_name = model['model']

        def chat(self, messages, **options):
            system = messages[0]['content']
            if self.model_name == 'synthetic-model':
                return json.dumps(dict(replies=['换一个回答']))
            if system == pipeline.INFORMATION_PROMPT.read_text(encoding='utf-8'):
                data = json.loads(messages[1]['content'])
                return json.dumps(dict(checks=[dict(
                    reply=data['replies'][0], decision='accept', analysis='ok', reason='',
                    evidence=[dict(source='context:0', quote='问题')])]))
            return json.dumps(dict(replies=['初稿']))

    def worker(self, command, payload, *, timeout):
        draft_text = payload['states'][0]['draft']
        judged.append(draft_text)
        if mode == 'all_unavailable' or draft_text == ['换一个回答'] or (
                mode == 'base_timeout_recovers' and draft_text == ['初稿'] and judged.count(['初稿']) == 1):
            raise TimeoutError('synthetic score worker timeout')
        score = 4.0 if draft_text == ['初稿'] else -4.0
        return [dict(standalone=[score, score])]

    monkeypatch.setattr(pointwise.JsonWorker, 'request', worker)
    monkeypatch.setattr(pipeline, 'ChatClient', Transport)
    monkeypatch.setattr(draft, 'build_clients', Transport)
    live = draft.DraftRuntime('draft-test', generator_ref='g-0001')
    try:
        if mode != 'all_unavailable':
            out = live.draft(dict(request_id='score-keep-' + mode, input=raw))
            assert out['replies'] == ['初稿'] and out['pipeline']['decision'] == 'allow'
            assert out['pipeline']['route'] == 'keep_score'
            assert ['换一个回答'] in judged
            if mode == 'base_timeout_recovers':
                assert judged.count(['初稿']) == 2
        else:
            with pytest.raises(RuntimeError, match='单稿审核不可用'):
                live.draft(dict(request_id='score-fail-final', input=raw))
    finally:
        live.close()


def test_pipeline_review_receives_base_wiki_tool_evidence(env, monkeypatch):
    source, config = setup_version(env, monkeypatch, 'private')
    case = source.roles['development'][0]
    raw = dict(kind='messages', chat_name=case['chat_name'], chat_type='private',
               context=case['context'], source_chat_id=case['source_chat_id'])
    seen_tool_results = []
    wiki_result = dict(results=[dict(card=dict(facts=[dict(value='绿色星球证据')]))])

    class FakeBackground:
        tool_mode = True

        def message(self, case, client):
            return dict(role='system', content='wiki tools')

        def cache_binding(self, case):
            return {}

        def check(self):
            return None

        def search(self, case, query, top_k=3):
            return wiki_result

        def generate(self, case, messages, client, forced_reply, check):
            res = self.search(case, '星球', 3)
            assert res == wiki_result
            return dict(replies=['绿色星球在发光'])

    class Transport:
        def __init__(self, settings, model):
            pass

        def chat(self, messages, **options):
            system = messages[0]['content']
            if system == pipeline.INFORMATION_PROMPT.read_text(encoding='utf-8'):
                data = json.loads(messages[1]['content'])
                seen_tool_results.extend(data['tool_results'])
                wi = next(i for i, item in enumerate(data['tool_results']) if item.get('name') == 'search_wiki')
                return json.dumps(dict(checks=[dict(
                    reply=data['replies'][0], decision='accept', analysis='ok', reason='',
                    evidence=[dict(source=f'tool:{wi}', quote='绿色星球证据')])]))
            return json.dumps(dict(replies=['绿色星球在发光']))

    def worker(self, command, payload, *, timeout):
        return [dict(standalone=[4.0, 4.0])]

    monkeypatch.setattr(pointwise.JsonWorker, 'request', worker)
    monkeypatch.setattr(pipeline, 'ChatClient', Transport)
    monkeypatch.setattr(draft, 'build_clients', Transport)
    # Strategy scores tie (both 4.0) so Base is kept and goes to review with its wiki evidence.
    settings = load_settings()
    orig_init = ReplyGenerator.__init__
    def patched_init(self, *a, **kw):
        orig_init(self, *a, **kw)
        self._background = FakeBackground()
        from src.generator.pipeline import ReplyPipeline
        self.pipeline = ReplyPipeline(self, self._cfg)
    monkeypatch.setattr(ReplyGenerator, '__init__', patched_init)
    offline = ReplyGenerator(settings, config, Transport(settings, config['llm']),
                             prompt_root=env.gdir, pool_path=source.directory / 'fewshot_pool.jsonl')
    try:
        out = offline.generate(source.roles['development'][0])
        assert out['replies'] == ['绿色星球在发光'] and out['pipeline']['decision'] == 'allow'
        assert any(t.get('name') == 'search_wiki' for t in seen_tool_results)
    finally:
        offline._retriever.close()


@pytest.mark.parametrize('query', ['问题', '毫无匹配'])
def test_private_base_history_without_rewrite(env, monkeypatch, query):
    from src.generator.context import wiki_tools
    from src.iteration import shares
    source, config = setup_version(env, monkeypatch, 'private')
    config['reply_pipeline'].pop('private')
    config['reply_pipeline'].update(private_history=True, sender_history=True)
    config['background'] = dict(policy=wiki_tools.SENDER_HISTORY_POLICY, self_account='acct1')
    config = reply_policy.freeze(config)
    write_json(env.gdir / 'config.json', config)
    case = source.roles['development'][0]
    calls = []

    class Background(wiki_tools.Background):
        def __init__(self, *args):
            self.policy = config['background']
            self.library = self

        def identity_addresses(self, *args, **kwargs):
            return dict(self=dict(records=[]), participants=dict(records=[]))

        def cache_binding(self, case):
            return dict(sender_history=dict(records=[]))

        def check(self):
            pass

    class Transport:
        def __init__(self, *args):
            pass

        def chat(self, messages, **options):
            if messages[0]['content'].startswith(pipeline.INFORMATION_PROMPT.read_text(encoding='utf-8')):
                data = json.loads(messages[1]['content'])
                sender, history = data['tool_results']
                assert sender['name'] == 'sender_history' and len(sender['result']) == 3
                assert history['name'] == 'search_chat_history'
                if query == '问题':
                    assert '问题0-2' in str(history['result']['matches'])
                    evidence = dict(source=history['source_id'], quote='问题0-2')
                else:
                    assert history['status'] == 'no_matches' and 'source_id' not in history
                    evidence = dict(source=sender['source_id'], quote=sender['result'][-1]['text'])
                calls.append(data)
                return json.dumps(dict(checks=[dict(reply='初稿', decision='accept', analysis='ok',
                                                     reason='', evidence=[evidence])]))
            assert 'search_chat_history' in messages[1]['content'] and '问题8-2' in messages[1]['content']
            if messages[-2]['role'] != 'assistant':
                return json.dumps(dict(tool_call=dict(name='search_chat_history', arguments=dict(query=query))))
            return json.dumps(dict(replies=['初稿']))

    monkeypatch.setattr(shares, 'require_runtime', lambda *a, **kw: {})
    monkeypatch.setattr('src.generator.background.create_background', Background)
    monkeypatch.setattr(pointwise.JsonWorker, 'request', lambda *a, **kw: [dict(standalone=[4., 4.])])
    monkeypatch.setattr(draft, 'build_clients', Transport)
    offline = ReplyGenerator(load_settings(), config, Transport(), prompt_root=env.gdir,
                             pool_path=source.directory / 'fewshot_pool.jsonl')
    live = draft.DraftRuntime('draft-test', generator_ref='g-0001')
    try:
        raw = dict(kind='observed', chat_type='private', chat_name=case['chat_name'],
                   source_chat_id=case['source_chat_id'], context=[
                       dict(sender=m['sender'], is_self=m['is_self'], text=m['text'],
                            timestamp=m['timestamp'], time_basis='first_observed') for m in case['context']])
        assert offline.generate(case)['replies'] == ['初稿']
        assert live.draft(dict(request_id='test', input=raw))['replies'] == ['初稿']
        assert len(calls) == 2 and calls[0]['tool_results'] == calls[1]['tool_results']
        assert 'sender_id' not in str(calls) and 'message_id' not in str(calls)
    finally:
        offline._retriever.close()
        live.close()


@pytest.mark.parametrize('kind', ['private', 'group'])
def test_live_review_is_bound_only_for_online_drafts(env, monkeypatch, kind):
    source, config = setup_version(env, monkeypatch, kind, multi=kind == 'private')
    case = source.roles['development'][0]
    raw = dict(kind='messages', **{k: case[k] for k in ('chat_name', 'chat_type', 'context', 'source_chat_id')})
    profile = dict(threshold=.1, instructions='SYNTHETIC REVIEW')
    write_json(env.root / 'live-review/g-0001.json', profile)
    system = pipeline.INFORMATION_PROMPT.read_text(encoding='utf-8').rstrip() + '\n\n' + profile['instructions']
    verdicts = iter(['accept', 'accept', 'revise'])
    scores = iter([-1., -4.])

    def chat(messages, **kwargs):
        if messages[0]['content'] != system:
            return json.dumps(dict(replies=['draft']))
        decision = next(verdicts)
        return json.dumps(dict(checks=[dict(reply='draft', analysis='test', decision=decision,
            reason='test' if decision == 'revise' else '', evidence=[dict(source='context:0', quote='问题')])]))

    monkeypatch.setattr(pipeline.GroupStrategyEngine, 'run', lambda self, row, parts, replies, deadline:
                        (replies, dict(route='keep')))
    monkeypatch.setattr(env.client, 'chat', chat, raising=False)
    monkeypatch.setattr(draft, 'build_clients', lambda *args: env.client)
    monkeypatch.setattr(pointwise.JsonWorker, 'request',
                        lambda *args, **kwargs: [dict(standalone=[next(scores)] * 2)])
    live = draft.DraftRuntime('draft-test', generator_ref='g-0001')
    try:
        assert live.binding['live_review'] == dict(sha256=draft.digest(profile), threshold=.1)
        assert live.generator.pipeline.policy['judge']['threshold'] == config['reply_pipeline']['judge']['threshold'] == .5
        for stage, decision in [('pointwise', 'allow'), ('pointwise', 'block'), ('information', 'block')]:
            result = live.draft(dict(request_id='review', input=raw))
            assert result['pipeline']['stage'] == stage and result['pipeline']['decision'] == decision
            assert result['replies'] == (['draft'] if decision == 'allow' else [])
    finally:
        live.close()


@pytest.mark.parametrize('kind', ['group', 'private'])
@pytest.mark.parametrize('mode', ['adaptive-v1', 'adaptive-v2', 'adaptive-v3', 'adaptive-v4'])
def test_adaptive_materials_reach_first_draft_in_both_entry_points(env, monkeypatch, kind, mode):
    aligned = mode != 'adaptive-v1'
    distilled = mode in ('adaptive-v3', 'adaptive-v4')
    from src.generator import material_agent
    from src.generator.fewshot import context_logic
    source, config = setup_version(env, monkeypatch, kind, multi=True, web=True)
    policy = config['reply_pipeline']
    policy['material_agent'] = mode
    policy['group'] = policy['private']
    policy.pop('runtime_sha256')
    config['retriever'] = dict(enabled=True, context_logic={})
    config = reply_policy.freeze(config)
    config['reply_pipeline']['runtime_sha256'] = reply_policy._QUALITY_QUESTION_RUNTIME
    config['reply_pipeline'].pop('writer_context_messages', None)
    write_json(env.gdir / 'config.json', config)
    case = source.roles['development'][0]
    raw = dict(kind='messages', **{key: case[key] for key in ('chat_name', 'chat_type', 'context', 'source_chat_id')})
    events = []

    class Logic:
        def __init__(self, *args):
            pass

        def recall(self, rows, query):
            events.append('recall')
            return []

        def rank(self, *args):
            events.append('rank')
            return [], []

    class Transport:
        def __init__(self, settings, model):
            self.model_name = model['model']

        def chat(self, messages, **kwargs):
            prompt = messages[0]['content']
            if prompt.startswith(material_agent.CURRENT_TURN if aligned else material_agent.TARGET):
                events.append('focus')
                return json.dumps(dict(target=1, related=[], topic='讨论问题', why='最新消息'))
            if distilled and prompt == material_agent.PICK_SUPPORT:
                events.append('filter')
                return json.dumps(dict(primary='W1', extra='', why='找到公告'))
            if distilled and prompt == material_agent.BRIEF:
                events.append('brief')
                record = json.loads(messages[1]['content'])['evidence']['W1']
                assert ('title' in record) == (mode == 'adaptive-v4')
                if mode == 'adaptive-v4':
                    assert record['title'] == '项目公告' and record['site'] == 'example.org'
                return json.dumps(dict(brief='可说明具体开放日期', why='公告有说明'))
            if (prompt.startswith(material_agent.SEARCH_TURN) if distilled else prompt ==
                    (material_agent.INVESTIGATE_TURN if aligned else material_agent.INVESTIGATE)):
                steps = json.loads(messages[1]['content'])['steps']
                events.append('assess')
                if aligned:
                    assert [s['tool'] for s in steps[:2]] == ['history', 'self']
                    steps = steps[2:]
                if not steps:
                    return json.dumps(dict(action='web', query='项目进度', why='查公告'))
                return json.dumps(dict(action='enough', keep=['W1'], why='已知时间', brief='可说明具体开放日期'))
            if prompt.startswith(pipeline.INFORMATION_PROMPT.read_text(encoding='utf-8')[:25]):
                events.append('review')
                assert '周一开放' in str(json.loads(messages[1]['content'])['tool_results'])
                return json.dumps(dict(checks=[dict(reply='可以啊', decision='accept', analysis='checked',
                                  reason='', evidence=[dict(source='context:0', quote='问题')])]))
            assert '周一开放' in str(messages) and 'previous' not in str(messages)
            if mode == 'adaptive-v4':
                assert '项目公告' in str(messages) and 'example.org' in str(messages)
            if aligned:
                assert '可说明具体开放日期' in str(messages) and '本轮只接' in messages[-1]['content']
            events.append('draft')
            return json.dumps(dict(replies=['可以啊']))

    def worker(self, command, payload, *, timeout):
        events.append('score')
        return [dict(standalone=[2., 2.])]

    if aligned:
        monkeypatch.setattr(Memory, 'score', lambda self, q, texts, complete:
                            ([0.] * len(texts), dict(eligible_messages=len(texts))))
    monkeypatch.setattr(context_logic, 'ContextLogic', Logic)
    monkeypatch.setattr(pipeline.kimi_web, 'search', lambda *_: [dict(
        title='项目公告', url='https://example.org/a', snippet='周一开放')])
    monkeypatch.setattr(pointwise.JsonWorker, 'request', worker)
    monkeypatch.setattr(pipeline, 'ChatClient', Transport)
    monkeypatch.setattr(draft, 'build_clients', Transport)
    settings = load_settings()
    offline = ReplyGenerator(settings, config, Transport(settings, config['llm']),
                             prompt_root=env.gdir, pool_path=source.directory / 'fewshot_pool.jsonl')
    live = draft.DraftRuntime('draft-test', generator_ref='g-0001')
    try:
        expected = ['focus', 'assess', 'assess']
        if distilled:
            expected.extend(['filter', 'brief'])
        expected.extend(['recall', 'rank', 'draft', 'score'])
        first = offline.generate(case, forced_reply=True)
        assert events == expected
        events.clear()
        second = live.draft(dict(request_id='compare', input=raw))
        assert events == expected + ['review']
        assert first['replies'] == second['replies'] == ['可以啊']
        assert first['pipeline']['selected_n'] == second['pipeline']['selected_n'] == 0
        if aligned:
            if mode == 'adaptive-v4':
                assert 'failed_stage' not in first['pipeline'] and 'failed_stage' not in second['pipeline']
                assert second['pipeline']['retrieval']['sources']['wiki']['errors'] == 0
            else:
                assert first['pipeline']['failed_stage'] == second['pipeline']['failed_stage'] == 'lookup'
                assert second['pipeline']['retrieval']['sources']['wiki']['errors'] == 1
    finally:
        offline._retriever.close()
        live.close()


@pytest.mark.parametrize('kind', ['private', 'group'])
@pytest.mark.parametrize('failure', ['web', 'revision', 'denied', 'score', 'filter', 'reject', 'final_score'])
def test_reviewable_drafts_must_pass_both_reviews(env, monkeypatch, kind, failure):
    from src.generator import material_agent
    from src.generator.fewshot import context_logic
    from src.llm import LLMError
    source, config = setup_version(env, monkeypatch, kind, multi=True, web=True)
    policy = config['reply_pipeline']
    policy.update(material_agent='adaptive-v4', group=policy['private'])
    policy.pop('runtime_sha256')
    config['retriever'] = dict(enabled=True, context_logic={})
    config = reply_policy.freeze(config)
    config['reply_pipeline']['runtime_sha256'] = reply_policy._QUALITY_QUESTION_RUNTIME
    config['reply_pipeline'].pop('writer_context_messages')
    write_json(env.gdir / 'config.json', config)
    case = source.roles['development'][0]
    raw = dict(kind='messages', **{k: case[k] for k in ('chat_name', 'chat_type', 'context', 'source_chat_id')})
    events = []

    class Logic:
        def __init__(self, *args):
            pass

        def recall(self, rows, query):
            return []

        def rank(self, *args):
            return [], []

    class Transport:
        def __init__(self, settings, model):
            self.model_name = model['model']

        def chat(self, messages, **kwargs):
            prompt = messages[0]['content']
            if prompt.startswith(material_agent.CURRENT_TURN):
                return json.dumps(dict(target=1, related=[], topic='项目', why='新话题'))
            if prompt.startswith(material_agent.SEARCH_TURN):
                if len(json.loads(messages[1]['content'])['steps']) == 2:
                    return json.dumps(dict(action='web', query='公开项目', why='看看进展'))
                return json.dumps(dict(action='enough', why='结束'))
            if prompt == material_agent.PICK_SUPPORT:
                return json.dumps(dict(primary='W7' if failure == 'filter' else '', why='筛选'))
            if prompt == material_agent.BRIEF:
                return json.dumps(dict(brief='回应进展', why='已取得消息'))
            if prompt.startswith(pipeline.INFORMATION_PROMPT.read_text(encoding='utf-8')[:25]):
                events.append('review')
                response = json.loads(messages[1]['content'])
                assert response['replies'] == ['初稿']
                return json.dumps(dict(checks=[dict(reply='初稿', analysis='ok',
                    decision='revise' if failure == 'reject' else 'accept',
                    reason='信息不符' if failure == 'reject' else '',
                    evidence=[dict(source='context:0', quote='问题')])]))
            if 'previous' in messages[1]['content']:
                events.append('revision')
                raise LLMError('调用失败 HTTP 403' if failure == 'denied' else '调用失败 HTTP 503')
            events.append('draft')
            return json.dumps(dict(replies=['初稿']))

    def search(*_):
        if failure in ('web', 'reject'):
            raise pipeline.kimi_web.ServiceError(429)
        return [dict(title='公告', url='https://example.org/news', snippet='项目周一开放')]

    def worker(self, command, payload, *, timeout):
        events.append('score')
        if failure == 'final_score' or failure == 'score' and events.count('score') == 1:
            raise TimeoutError()
        z = -10. if failure in ('revision', 'denied') else 2.
        return [dict(standalone=[z, z])]

    monkeypatch.setattr(Memory, 'score', lambda self, q, texts, complete: ([0.] * len(texts), {}))
    monkeypatch.setattr(context_logic, 'ContextLogic', Logic)
    monkeypatch.setattr(pipeline.kimi_web, 'search', search)
    monkeypatch.setattr(pointwise.JsonWorker, 'request', worker)
    monkeypatch.setattr(pipeline, 'ChatClient', Transport)
    monkeypatch.setattr(draft, 'build_clients', Transport)
    live = draft.DraftRuntime('draft-test', generator_ref='g-0001')
    try:
        request = dict(request_id='recover', input=raw)
        if failure == 'final_score':
            with pytest.raises(RuntimeError, match='单稿审核不可用'):
                live.draft(request)
            assert events == ['draft', 'score', 'review', 'score']
            return
        result = live.draft(request)
        p = result['pipeline']
        issues = p['retrieval']['issues']
        assert events.count('review') == 1 and p['failed_stage']
        if failure in ('web', 'reject'):
            assert dict(origin='external', stage='web_search', cause='http', http=429) in issues
        if failure == 'filter':
            assert p['failed_stage'] == 'filter' and p['retrieval']['completion'] == 'invalid'
        if failure in ('revision', 'denied'):
            if failure == 'denied':
                assert dict(origin='external', stage='revision', cause='access_denied', http=403) in issues
            assert p['failed_stage'] == 'revision' and events == ['draft', 'score', 'revision', 'review']
            assert p['stage'] == 'pointwise' and p['decision'] == 'block'
        elif failure == 'reject':
            assert p['stage'] == 'information' and p['decision'] == 'block'
        else:
            if failure == 'score':
                assert events == ['draft', 'score', 'review', 'score'] and p['route'] == 'keep_score'
            assert p['stage'] == 'pointwise' and p['decision'] == 'allow'
        assert result['replies'] == (['初稿'] if p['decision'] == 'allow' else [])
    finally:
        live.close()


@pytest.mark.parametrize('kind,frozen,hits', [
    ('group', None, 20), ('group', None, 2), ('group', None, 0), ('private', None, 20),
    ('group', reply_policy._PRE_TOP3_RUNTIME, 20), ('group', reply_policy._FULL_TOP3_RUNTIME, 20)])
def test_direct_group_examples_only_for_new_group(env, monkeypatch, kind, frozen, hits):
    from types import SimpleNamespace
    from xml.etree import ElementTree as ET
    from src.generator.fewshot import context_logic
    from src.generator.fewshot.session import RecallSession

    source, config = setup_version(env, monkeypatch, kind, multi=True, web=True)
    policy = config['reply_pipeline']
    policy.update(material_agent='adaptive-v4', group=policy['private'])
    config['retriever'] = dict(enabled=True, context_logic={})
    if frozen:
        policy['runtime_sha256'] = frozen
    else:
        policy.pop('runtime_sha256')
        config = reply_policy.freeze(config)
    use_filter = kind == 'private' or frozen == reply_policy._PRE_TOP3_RUNTIME
    case = source.roles['development'][0]
    history = [dict(sender=name, is_self=False, text=t) for name, t in [
        ('甲', '旧话题'), ('乙', '前文一'), ('丙', '前文二'), ('甲', '很长的上文' * 1100), ('甲', '连发')]]
    rows = [dict(id=str(i), context_messages=history if i % 2 else history[-2:],
                 reply=[f'回复{i}', '第二句']) for i in range(hits)]
    filtered = []

    def rank(context, recalled, count):
        assert context == case['context'][:1] and recalled == rows
        assert count == (hits if use_filter else 3)
        return list(reversed(recalled))[:count], []

    def select(context, ranked, candidates, count):
        filtered.append(len(candidates))
        return []

    monkeypatch.setattr(context_logic, 'ContextLogic', lambda *_: SimpleNamespace(rank=rank))
    gen = ReplyGenerator(load_settings(), config, env.client, prompt_root=env.gdir,
                         pool_path=source.directory / 'fewshot_pool.jsonl')
    try:
        monkeypatch.setattr(gen._retriever, 'retrieve', lambda **kw: rows[:kw['limit']])
        monkeypatch.setattr(gen._retriever, 'render_selected', RecallSession.render)
        block = gen._style_block(case, focus=dict(target=1, related=[]), example_filter=select)
        if use_filter:
            assert filtered == [hits] and not block
        else:
            assert not filtered
            examples = ET.fromstring(block).findall('example') if block else []
            selected = rows[::-1][:3]
            assert [ex.get('id') for ex in examples] == [row['id'] for row in selected]
            for ex, row in zip(examples, selected):
                context = row['context_messages'] if frozen else row['context_messages'][-4:]
                assert [m.text for m in ex.findall('context/message')] == [m['text'] for m in context]
                assert [m.text for m in ex.findall('response/message')] == row['reply']
            assert len(history) == 5
    finally:
        gen._retriever.close()
