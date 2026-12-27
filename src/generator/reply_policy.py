"""Freeze reply behavior once. Only data providers may differ at serving time."""
from __future__ import annotations

import os

from src.data.history.sources import digest
from src.infrastructure.config import ConfigError, ROOT, load_settings, sha256_file
from src.infrastructure.storage import read_json
from src.iteration import versions
from src.review import pointwise
from src.share.memory.memory_dense import configured

from .context import kimi_web
from .group_phrases import GroupPhrases
from .scopes import online_candidate_scope


# Only this exact extension adds forced historical drafts to the frozen live path.
_PRE_DRAFT_RUNTIME = '7d1c23a190e409539baae511da3c6be47a6cd2a194b5323b765617135745af33'
_DRAFT_RUNTIME = 'f2cd957578e22a23503587c2e2e4f71d73f7998a774f0fe7c7670e4a82db78f9'
_RECOVERY_RUNTIME = '3ebf703e1fe48bba4a1c9a708b0255c9a879300d0441c7eae565e7b32d91b995'
_PRE_ACCESS_RUNTIME = 'ecb23e7088ed50c490c2bbd31a349746184ca2b51b8f4f067b789532364c72a5'
_DISTILLED_RUNTIME = '369547c0635d7dbfbbef1213b3ba14f56ae28da7a45e64c5094334c7565a62e9'
_TURN_RUNTIME = '67fec561f2d0848155239c7e8aa0f7b829b88d2dacc3f28a681b411049537b84'
_ADAPTIVE_RUNTIME = 'f80e90ec55f97449dac36df78ed36d1400fcc1808481f9c4786c50fd576b5931'
_LOGIC_RUNTIME = '66e9c37531b5de178f9cc4d2fa50b2fe1caf576de550ecf87908023ae0dd9c55'
_AGENT_RUNTIME = '88c8df11d234a0beacecfbdff8cc300449b528add89928ec4cff4ef296b91a29'
_QUERY_RUNTIME = '76cea609325a10f5163b2c3bed2168fd7c782f0b752467236dbad031de9d746a'
_TRACE_RUNTIME = '5ef90ab2dde39172b2b8bbca94f7323c1c2727df09ab150e083292a96ae9de56'
_RETRIEVAL_RUNTIME = '212ff5ce4c7e731828401eee404c525529231432f74d5cf81bbecc8459a31280'


def _implementation():
    # Keep the binding local to generation. Changes to dashboards, evidence
    # validation or the evaluation harness do not invalidate a generator.
    files = ('generator.py', 'pipeline.py', 'group_strategy.py', 'material_agent.py', 'private_strategy.py',
             'group_phrases.py', 'strategy_history.py', 'participation.py', 'context/persona.py',
             'context/identity.py', 'context/timeline.py', 'context/reply_source.py',
             'context/wiki_tools.py', 'context/kimi_web.py', 'fewshot/rank.py', 'fewshot/rendering.py',
             'fewshot/learned_selection.py', 'fewshot/reranker.py', 'fewshot/context_logic.py', 'fewshot/session.py')
    paths = [ROOT / 'src/generator' / name for name in files]
    paths += [ROOT / name for name in ('src/llm.py', 'src/review/pointwise.py',
              'src/review/information.py', 'src/share/memory/memory_search.py',
              'src/share/memory/memory_dense.py', 'src/share/memory/wiki_library.py',
              'prompts/review/online_information_review.md')]
    return digest({str(p.relative_to(ROOT)): sha256_file(p) for p in paths})


def _environment(settings, config):
    llm = settings['llm']
    models = config['llm']
    base = [models.get(k) for k in ('group', 'private')] if 'group' in models or 'private' in models else [models]
    models = [*base, config.get('draft_edit', {}).get('model'),
              config.get('retriever', {}).get('reranker'),
              *(config['reply_pipeline'].get(k, {}).get('model') for k in ('private', 'group'))]
    endpoints = {model.get('base_url_env', llm['base_url_env']) for model in models if model}
    if 'DH_C280_URL' in endpoints:
        raise ConfigError('不能用实验代理作为新流水线的基础模型')
    return digest(dict(endpoints={k: os.environ.get(k, '').rstrip('/') for k in endpoints},
                       defaults={k: llm.get(k) for k in ('base_url_env', 'api_key_env', 'max_retries')}))


def from_instance(base):
    """The sole migration boundary for unversioned strategy and review files."""
    if 'reply_pipeline' in base['config']:
        raise ConfigError('已有流水线的版本请直接基于冻结配置迭代')
    root = versions.PRIVATE
    ref = versions.load_pointers()['production_judge']
    judge = read_json(root / 'send-review.json')[ref]
    policy = dict(schema=1, judge=dict(ref=ref, **judge), edit_chats=['private'])
    if (root / 'group-phrases.json').exists():
        policy['phrases'] = read_json(root / 'group-phrases.json')
    for kind in ('group', 'private'):
        raw = read_json(root / f'{kind}_strategy.json', default={})
        if not raw.get('enabled'):
            continue
        if (raw['base_gen_ref'] != base['id'] or raw['judge_ref'] != ref
                or raw['judge_config_sha256'] != judge['config_sha256']
                or raw['self_name'] != base['config']['self_name']):
            raise ConfigError(f'{kind} 策略与基础生成器或审核版本不符')
        memory = raw['memory']
        data = {k: memory[k] for k in ('account', 'index_path', 'model_path')}
        if policy.setdefault('memory', data) != data:
            raise ConfigError('群私策略需要同一账号和记忆模型')
        fields = ('model', 'score_timeout_seconds', 'prompts', 'threshold', 'edits',
                  'wall_budget_seconds') if kind == 'group' else (
                  'model', 'score_timeout_seconds', 'score_advantage_min', 'rewrite_prompt')
        policy[kind] = {k: raw[k] for k in fields if k in raw}
    return policy


def freeze(config, settings=None):
    if 'reply_pipeline' not in config:
        return config
    settings = settings or load_settings()
    policy = dict(config['reply_pipeline'])
    config = dict(config, reply_pipeline=policy)
    ev = settings['evaluation']
    config.setdefault('max_shots_per_case', ev['few_shots_per_case'])
    config.setdefault('shots_char_budget', ev['few_shots_char_budget'])
    resolve(config, settings, initializing='runtime_sha256' not in policy)
    return config


def resolve(config, settings, *, initializing=False):
    """Verify once per generator construction or adoption, never per turn."""
    from .context.wiki_tools import _WEB_POLICIES, SENDER_HISTORY_POLICY
    policy = config['reply_pipeline']
    runtime, environment = _implementation(), _environment(settings, config)
    logic = policy.get('material_agent') in ('focused-v2', 'adaptive-v1', 'adaptive-v2', 'adaptive-v3', 'adaptive-v4')
    switches = config.get('retriever', {})
    if logic != ('context_logic' in switches) or (logic and (
            set(switches) - {'enabled', 'context_logic', 'example_instruction'} or policy['edit_chats'])):
        raise ConfigError('单话题资料获取与逻辑 JEV 需要独立的示例排序配置')
    if runtime == _RECOVERY_RUNTIME and policy.get('runtime_sha256') == _PRE_ACCESS_RUNTIME:
        runtime = _PRE_ACCESS_RUNTIME
    if runtime == _RECOVERY_RUNTIME and policy.get('material_agent') != 'adaptive-v4' and policy.get('runtime_sha256') in (
            _PRE_DRAFT_RUNTIME, _DRAFT_RUNTIME, _RETRIEVAL_RUNTIME, _QUERY_RUNTIME, _AGENT_RUNTIME,
            _LOGIC_RUNTIME, _ADAPTIVE_RUNTIME, _TURN_RUNTIME, _DISTILLED_RUNTIME):
        runtime = _DISTILLED_RUNTIME
    if runtime == _DISTILLED_RUNTIME and policy.get('material_agent') != 'adaptive-v3' and policy.get('runtime_sha256') in (
            _PRE_DRAFT_RUNTIME, _DRAFT_RUNTIME, _RETRIEVAL_RUNTIME, _QUERY_RUNTIME, _AGENT_RUNTIME,
            _LOGIC_RUNTIME, _ADAPTIVE_RUNTIME, _TURN_RUNTIME):
        runtime = _TURN_RUNTIME
    if runtime == _TURN_RUNTIME and policy.get('material_agent') != 'adaptive-v2' and policy.get('runtime_sha256') in (
            _PRE_DRAFT_RUNTIME, _DRAFT_RUNTIME, _RETRIEVAL_RUNTIME, _QUERY_RUNTIME, _AGENT_RUNTIME,
            _LOGIC_RUNTIME, _ADAPTIVE_RUNTIME):
        runtime = _ADAPTIVE_RUNTIME
    if runtime == _ADAPTIVE_RUNTIME and policy.get('material_agent') != 'adaptive-v1' and policy.get('runtime_sha256') in (
            _PRE_DRAFT_RUNTIME, _DRAFT_RUNTIME, _RETRIEVAL_RUNTIME, _QUERY_RUNTIME, _AGENT_RUNTIME, _LOGIC_RUNTIME):
        runtime = _LOGIC_RUNTIME
    if runtime == _LOGIC_RUNTIME and not logic and policy.get('runtime_sha256') in (
            _PRE_DRAFT_RUNTIME, _DRAFT_RUNTIME, _RETRIEVAL_RUNTIME, _QUERY_RUNTIME, _AGENT_RUNTIME):
        runtime = _AGENT_RUNTIME
    if 'material_agent' in policy:
        if (policy['material_agent'] not in ('focused-v1', 'focused-v2', 'adaptive-v1', 'adaptive-v2', 'adaptive-v3', 'adaptive-v4') or policy.get('retrieval_provider') != kimi_web.PROVIDER
                or not all('prompts' in policy.get(kind, {}) for kind in ('group', 'private'))):
            raise ConfigError('资料获取策略需要群私共用的检索配置')
        if not initializing and policy.get('runtime_sha256') != runtime:
            raise ConfigError('资料获取策略与冻结版本不一致')
    elif runtime == _AGENT_RUNTIME and policy.get('runtime_sha256') in (
            _PRE_DRAFT_RUNTIME, _DRAFT_RUNTIME, _RETRIEVAL_RUNTIME, _QUERY_RUNTIME):
        runtime = _QUERY_RUNTIME
    if runtime == _QUERY_RUNTIME and policy.get('runtime_sha256') in (
            _PRE_DRAFT_RUNTIME, _DRAFT_RUNTIME, _RETRIEVAL_RUNTIME):
        # The first Kimi pipeline keeps its legacy URL handling at replay time.
        runtime = _RETRIEVAL_RUNTIME
    if runtime == _TRACE_RUNTIME:
        # Only trace additional lookup metadata. No change to inputs, outputs or selection.
        runtime = _RETRIEVAL_RUNTIME
    if initializing:
        policy.update(runtime_sha256=runtime, environment_sha256=environment)
    if 'retrieval_provider' in policy:
        if policy['retrieval_provider'] != kimi_web.PROVIDER or not any(
                'prompts' in policy.get(kind, {}) for kind in ('group', 'private')):
            raise ConfigError('联网检索需要支持的后端及资料策略')
    elif runtime == _RETRIEVAL_RUNTIME and policy.get('runtime_sha256') in (_PRE_DRAFT_RUNTIME, _DRAFT_RUNTIME):
        # Old versions keep the same prompts and never call the new web provider.
        runtime = _DRAFT_RUNTIME
    if runtime == _DRAFT_RUNTIME and policy.get('runtime_sha256') == _PRE_DRAFT_RUNTIME:
        runtime = _PRE_DRAFT_RUNTIME
    if (policy.get('schema') != 1 or set(policy) - {'schema', 'judge', 'edit_chats', 'memory',
            'group', 'private', 'phrases', 'private_history', 'sender_history',
            'runtime_sha256', 'environment_sha256', 'retrieval_provider', 'material_agent'}
            or policy.get('runtime_sha256') != runtime
            or policy.get('environment_sha256') != environment
            or not {'max_shots_per_case', 'shots_char_budget'} <= config.keys()):
        raise ConfigError('回复流水线版本、运行代码或模型设置与冻结配置不一致')
    switches = config.get('retriever', {})
    online_candidate_scope(switches)
    if (config.get('context_projection') or not switches.get('enabled', True)
            or config.get('background', {}).get('policy') in _WEB_POLICIES):
        raise ConfigError('流水线不支持仅单端可用的上下文、召回池或实时联网工具')
    if not set(policy['edit_chats']) <= {'group', 'private'}:
        raise ConfigError('未知编辑范围')
    history = policy.get('private_history') or policy.get('sender_history')
    if history and config.get('background', {}).get('policy') != SENDER_HISTORY_POLICY:
        raise ConfigError('历史查询和发言者背景需要绑定 v11 Wiki 工具')
    backend = None
    if history or 'group' in policy or 'private' in policy:
        memory = policy['memory']
        account = config.get('background', {}).get('self_account', memory['account'])
        if not account or account != memory['account'] or not config.get('self_name'):
            raise ConfigError('策略需要绑定本人身份及同一账号')
        backend = configured(memory['index_path'], memory['model_path'])
        if initializing:
            policy['memory'] = memory = dict(memory, assets=backend.identity()['assets'])
        if backend.identity()['assets'] != memory['assets']:
            raise ConfigError('策略记忆模型或索引不符')
    phrases = GroupPhrases(policy['phrases']) if 'phrases' in policy else None
    guard = pointwise.bound(policy['judge'])
    guard.seal.check()
    return guard, backend, phrases


def require_candidate(spec):
    if spec.get('kind') == 'gen_ab' and spec['protocol'].get('reply_pipeline'):
        from src.iteration.experiment import generation_protocol
        configs = [versions.load_generator(spec[side + '_ref'])['config'] for side in ('baseline', 'candidate')]
        if generation_protocol(spec['protocol'], *configs) != spec['protocol']:
            raise ConfigError('晋升实验与冻结回复协议不符')
        settings = load_settings()
        for config in configs:
            if 'reply_pipeline' in config:
                resolve(config, settings)
