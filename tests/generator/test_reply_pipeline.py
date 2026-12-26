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


def setup_version(env, monkeypatch, kind):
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
    config['reply_pipeline'] = policy
    config = reply_policy.freeze(config)
    write_json(env.gdir / 'config.json', config)
    # Neither serving nor evaluation may consult these after freezing.
    for name in ('group_strategy', 'private_strategy', 'send-review', 'group-phrases'):
        (env.root / f'{name}.json').write_text('invalid after freeze')
    return source, config


@pytest.mark.parametrize('kind', ['private', 'group'])
@pytest.mark.parametrize('decision', ['allow', 'silence', 'information', 'pointwise'])
def test_same_requests_and_review_through_both_entry_points(env, monkeypatch, kind, decision):
    source, config = setup_version(env, monkeypatch, kind)
    case = source.roles['development'][0]
    raw = dict(kind='messages', **{key: case[key] for key in
               ('chat_name', 'chat_type', 'context', 'source_chat_id')})
    calls = []
    output = ['新方案版本0'] if kind == 'group' else ['换一个回答']

    class Transport:
        def __init__(self, settings, model):
            self.model_name = model['model']

        def chat(self, messages, **options):
            calls.append((self.model_name, messages, options))
            system = messages[0]['content']
            if self.model_name == 'synthetic-model':
                if kind == 'private':
                    assert system == 'REWRITE'
                    return json.dumps(dict(replies=output))
                answer = happy_chat(None, {})(messages, 60)
                if system.startswith('SYS_WIDE'):
                    return json.dumps(dict(searches=[dict(tool='history', query='问题')]))
                if system.startswith('SYS_NEXT'):
                    assert '1.1' in json.loads(messages[1]['content'])['steps'][0]['results']
                if 'SYS_WRITER' in system:
                    answer = json.dumps(dict(json.loads(answer), evidence='问题'))
                return answer
            if system == pipeline.INFORMATION_PROMPT.read_text(encoding='utf-8'):
                data = json.loads(messages[1]['content'])
                assert data['replies'] == output
                assert 'human_reply' not in str(data)
                bad = decision == 'information'
                return json.dumps(dict(checks=[dict(reply=output[0], decision='revise' if bad else 'accept',
                    analysis='checked', reason='missing evidence' if bad else '',
                    evidence=[dict(source='context:0', quote='问题')])]))
            return json.dumps(dict(replies=[] if decision == 'silence' else ['初稿']))

    def worker(self, command, payload, *, timeout):
        state = payload['states'][0]
        calls.append(('judge', state, timeout))
        score = -6. if state['draft'] == ['初稿'] else (-1. if decision == 'pointwise' else 2.)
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
            assert first['pipeline']['route'] == ('pass' if kind == 'group' else 'replace_score')
            assert first['pipeline']['decision'] == ('allow' if decision == 'allow' else 'block')
            assert first['pipeline']['stage'] == ('information' if decision == 'information' else 'pointwise')
            assert sum(name == 'judge' for name, *_ in calls) == (1 if kind == 'group' else 2)
        live.generator._background = object()
        with pytest.raises(ConfigError, match='替换'):
            live.draft(dict(request_id='tamper', input=raw))
    finally:
        offline._retriever.close()
        live.close()


def test_pipeline_requires_bound_runtime_and_nonforced_protocol(env, monkeypatch):
    _, config = setup_version(env, monkeypatch, 'group')
    settings = load_settings()
    proto = dict(force_reply=True, flip_extra_rounds=0)
    assert experiment.generation_protocol(proto, {}, {}) is proto
    assert experiment.generation_protocol(proto, config, config) == dict(
        force_reply=False, flip_extra_rounds=0, reply_pipeline=1)
    with pytest.raises(ConfigError):
        experiment.generation_protocol(proto, config, {})
    with pytest.raises(ConfigError):
        experiment.generation_protocol(proto, {}, config)
    with pytest.raises(ConfigError):
        experiment.generation_protocol(dict(proto, flip_extra_rounds=2), config, config)
    with pytest.raises(ConfigError, match='冻结'):
        reply_policy.resolve(config, {**settings, 'llm': dict(settings['llm'], max_retries=123)})
    config['reply_pipeline']['runtime_sha256'] = '0' * 64
    with pytest.raises(ConfigError, match='冻结'):
        reply_policy.resolve(config, settings)
