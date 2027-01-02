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
_DIRECT_V3_FIRST_RUNTIME = '1d56b1376d73b6a1daf570ad70db8fe693be44f8173e2828077d2efa071ef53f'
_DIRECT_V3_SECOND_RUNTIME = '1ff54225c650249cc1a3b081e98f6035a116809e59d101a57c6a373ddd3d07b8'
_PEOPLE_WIKI_RUNTIME = '5678b1267de06063a852bff697418d18d820b8782f83d115b7a767095705d1c7'
_VOICE_V5_RUNTIME = '5270c2f9bacfa97e6c2dd9d8f11622a829dc6589578a9ead044cdb56bc248e86'
_VOICE_V6_RUNTIME = 'fda286333a17b32ad8fb04047fff9646c2316c6ded3d02eb78825e7e343c0807'
_VOICE_V7_RUNTIME = '608ad3f5488ab6a30aef5871da4582ee216e218a7792735927bb04bd7c66423e'
_LOCAL_WIKI_RUNTIME = '1924fc7eed9a00774762e7d38dad5f7476cd5684096e92ca05c318a42cef40ba'
_NAMED_WIKI_RUNTIME = '55b85a76fff090e251333ab2bdbaeb6bdabe410dec2553d1afed1fdc197fd9b6'
_WRITER_RUNTIME = 'e232e42092c4a8b8d2d2e725a5013a3f16063366bb5d7b4fb652f839b86ad1f9'
_CONTEXT_WINDOW_RUNTIME = 'e920cd81e546830f85256fcec39022f78a8909ce72bd67cc2eb88ef410938ea2'
_HISTORY_UNREAD_RUNTIME = '671573a6fb1c8a834f3936b4a47faa2f8d410a4eb53878a8fe4dd48f414f66c8'
_PEER_RUNTIME = 'c98e410ff8ca1d0dbd62c603b88b997d7d19cbdfc5a4f9cead53e80c4cfcceca'
_PEER_WINDOW_RUNTIME = 'de946dab2c4432b8b7443568ade2e864e893e626f91d0e2221c3e89f593ebab7'
_LAYOUT_RUNTIME = '8f11722add6e88a68194fce671b3da08e70da8ddb8694ec9178d18a57907e626'
_SCENE_RUNTIME = 'e17e3528cb07bf85ca96eb11e4833a57c7c78b447a4913e5783248c6cba111a1'
_TOPIC_RUNTIME = '6d15777ecfecf03e7516bd322816f47e5ab1e598bbe194c96e9782b02a95753b'
_PRIORITY_RUNTIME = 'e731e622d075ae5e0e470d22658630c71eab204d66963e82d77fc757ebc2b046'
_PAIRED_RUNTIME = '2ee07c67100051c75b8accabf84bd79d2c0ba37f8401fcadb8bda0ca710f8de2'
_PLAN_RUNTIME = '15ffc06b610d8572d3a3d545364215cd5ff8ff63a0772268a31e35baabb1f961'
_SCENE_PLAN_RUNTIME = '502a458761e03dc894502ef009449050fd3b02716f14b4c402c905853b8e3cf5'
_SCENE_PROMPT_RUNTIME = 'b922bdee8647ee89bac85fd60e70ed1a534b61f08732ff494f520a114980f5a0'
_ADDRESS_RUNTIME = '1b4f8b500dfbb52d3ad1e1ac830d4ca2a2a5ee9e57a8019f015c148f228a036b'
_DELIVERY_RUNTIME = 'f511957cbb7660ab560dbedb69283578a59a9f5c9e514318c56406a62cfd4fbf'
_NEED_RUNTIME = '96c3d0aa951d29e762aa2b5984ed90d25e319bc89855b505838eef8b8af85daa'
_COMPACT_ADDRESS_RUNTIME = 'dadb745d415b5fb33765197179b0fca1637a2e0145a5f3ae165efd50acb9c9d7'
_REPLY_ADDRESS_RUNTIME = '2e49f82e8ca3beb16b9d4803f5383987711c4b8d54d45703393f1445bf452150'
_SCENE_EXAMPLE_RUNTIME = '96a6c8a5554d54c3d4d4b0a02a9e0ccdbe4d1c44c253c5b996c9625d71cf85bf'
_WRITER_CONTEXT_RUNTIME = '35b50095de135ff5636c40362202c23f782e064a234a2759b2195b59c92f0137'
_INTERACTION_RUNTIME = 'dc00f5c11e1e9798b30ef4d08f4b25e8b457f7ba2bc2bc50df4601059e1f6252'
_INTERACTION_CONTEXT_RUNTIME = 'c141c67590b9afa0675ced5fe3b4db3ba8b656511c3632992d069e999ac71146'
_FITTING_RUNTIME = 'd665f2990a26bbec0e6503d2a4aef58b9b56c218b54ba95a3509f1ea3341ed75'
_SHORTLIST_RUNTIME = '90d6b7f9e0efefcf0ff8abf34ee58c3a1e35691695e8890e97e0b8ade02f0bec'
_ACTION_RUNTIME = 'ca1b930670f9c8e3aa697a0f0082c2cae82b89a80b0dcf6c1195156595a272f6'
_WRITER_CONTEXT_RUNTIMES = (_ACTION_RUNTIME, _SHORTLIST_RUNTIME, _FITTING_RUNTIME, _INTERACTION_CONTEXT_RUNTIME, _WRITER_CONTEXT_RUNTIME)
_WRITER_CONTEXT_MESSAGES = 20
_SCENE_EXAMPLE_RUNTIMES = (*_WRITER_CONTEXT_RUNTIMES, _INTERACTION_RUNTIME, _SCENE_EXAMPLE_RUNTIME)
_REPLY_ADDRESS_RUNTIMES = (*_SCENE_EXAMPLE_RUNTIMES, _REPLY_ADDRESS_RUNTIME)
_ADDRESS_RUNTIMES = (*_REPLY_ADDRESS_RUNTIMES, _COMPACT_ADDRESS_RUNTIME, _NEED_RUNTIME, _DELIVERY_RUNTIME, _ADDRESS_RUNTIME)
_SCENE_PLAN_RUNTIMES = (*_ADDRESS_RUNTIMES, _SCENE_PROMPT_RUNTIME, _SCENE_PLAN_RUNTIME)
_PLAN_RUNTIMES = (*_SCENE_PLAN_RUNTIMES, _PLAN_RUNTIME)
_LAYOUT_RUNTIMES = (*_PLAN_RUNTIMES, _LAYOUT_RUNTIME, _SCENE_RUNTIME, _TOPIC_RUNTIME, _PRIORITY_RUNTIME, _PAIRED_RUNTIME)
_WRITER_RUNTIMES = (_WRITER_RUNTIME, _CONTEXT_WINDOW_RUNTIME, _HISTORY_UNREAD_RUNTIME, _PEER_RUNTIME,
                    _PEER_WINDOW_RUNTIME, *_LAYOUT_RUNTIMES)
_NAMED_WIKI_RUNTIMES = (_NAMED_WIKI_RUNTIME, *_WRITER_RUNTIMES)
_LOCAL_WIKI_RUNTIMES = (_LOCAL_WIKI_RUNTIME, *_NAMED_WIKI_RUNTIMES)
_RHYTHM_RUNTIME = '419cbdeae907f927514932a78a92d680b50ed1a22745c8058d0c6716e489bbba'
_BOUND_RUNTIME = 'bee93a680f72b57b3f477de79b2c1ec363c1e8f831f03e491adf0fb506292235'
_RECOVERY_RUNTIME = 'ba2b9b2330f3599f3175bde5e82b467ab8161178327ec8b5d9928f9a40644340'
_PRE_QUALITY_RUNTIME = '2698e4607afd05aa2758f9a5fea6b976d416ae498ea399c81e5b8902deb2ebb6'
_QUALITY_QUESTION_RUNTIME = '3c71aef93639ac91aa383dfa81a620d50dce9685462f60bc687748ab92860f9c'
_RHYTHM_V4_RUNTIMES = (_DIRECT_V3_SECOND_RUNTIME, _PEOPLE_WIKI_RUNTIME, _VOICE_V5_RUNTIME, _VOICE_V6_RUNTIME, _VOICE_V7_RUNTIME)
_PEOPLE_WIKI_RUNTIMES = (_PEOPLE_WIKI_RUNTIME, _VOICE_V5_RUNTIME, _VOICE_V6_RUNTIME, _VOICE_V7_RUNTIME)
_DIRECT_V3_RUNTIMES = (_PEOPLE_WIKI_RUNTIME, _VOICE_V5_RUNTIME, _VOICE_V6_RUNTIME, _VOICE_V7_RUNTIME, _DIRECT_V3_FIRST_RUNTIME, _DIRECT_V3_SECOND_RUNTIME)
_THREE_TURN_RUNTIMES = (*_LOCAL_WIKI_RUNTIMES, _RHYTHM_RUNTIME, _BOUND_RUNTIME, _RECOVERY_RUNTIME, _PEOPLE_WIKI_RUNTIME, _VOICE_V5_RUNTIME, _VOICE_V6_RUNTIME, _VOICE_V7_RUNTIME, _QUALITY_QUESTION_RUNTIME, _PRE_QUALITY_RUNTIME)
_REVIEW_REPAIR_RUNTIMES = (*_LOCAL_WIKI_RUNTIMES, _RHYTHM_RUNTIME, _BOUND_RUNTIME, _RECOVERY_RUNTIME, _PEOPLE_WIKI_RUNTIME, _VOICE_V5_RUNTIME, _VOICE_V6_RUNTIME, _VOICE_V7_RUNTIME, _QUALITY_QUESTION_RUNTIME, _DIRECT_V3_FIRST_RUNTIME, _DIRECT_V3_SECOND_RUNTIME)
_FULL_TOP3_RUNTIME = '1322dea6fd0cdb73c9b0953efdc24d7e87bc6e490a7f13273c17f38a0bf34eff'
_PRE_TOP3_RUNTIME = 'd8c5812646578c9477b239a193c40adb61545051172261bddd9388ad2dcdafd8'
_PRE_TITLE_RUNTIME = 'ff7fab1817be3be1d5cd8f61e24b8d92ffe588cae7e26d432d2e44122058a24d'
_PRE_RETRY_RUNTIME = '1831ec688d37a103f00245edecd59e08330c2c31a923511653960d590c8cef48'
_EDIT_REVIEW_RUNTIME = '3ebf703e1fe48bba4a1c9a708b0255c9a879300d0441c7eae565e7b32d91b995'
_PRE_ACCESS_RUNTIME = 'ecb23e7088ed50c490c2bbd31a349746184ca2b51b8f4f067b789532364c72a5'
_DISTILLED_RUNTIME = '369547c0635d7dbfbbef1213b3ba14f56ae28da7a45e64c5094334c7565a62e9'
_TURN_RUNTIME = '67fec561f2d0848155239c7e8aa0f7b829b88d2dacc3f28a681b411049537b84'
_ADAPTIVE_RUNTIME = 'f80e90ec55f97449dac36df78ed36d1400fcc1808481f9c4786c50fd576b5931'
_LOGIC_RUNTIME = '66e9c37531b5de178f9cc4d2fa50b2fe1caf576de550ecf87908023ae0dd9c55'
_AGENT_RUNTIME = '88c8df11d234a0beacecfbdff8cc300449b528add89928ec4cff4ef296b91a29'
_QUERY_RUNTIME = '76cea609325a10f5163b2c3bed2168fd7c782f0b752467236dbad031de9d746a'
_TRACE_RUNTIME = '5ef90ab2dde39172b2b8bbca94f7323c1c2727df09ab150e083292a96ae9de56'
_RETRIEVAL_RUNTIME = '212ff5ce4c7e731828401eee404c525529231432f74d5cf81bbecc8459a31280'

_LOGIC_MODES = ('focused-v2', 'adaptive-v1', 'adaptive-v2', 'adaptive-v3', 'adaptive-v4')
_MATERIAL_MODES = ('focused-v1', *_LOGIC_MODES)
_MATERIAL_FALLBACKS = (
    *((runtime, 'adaptive-v4', _DISTILLED_RUNTIME) for runtime in _PLAN_RUNTIMES),
    (_PAIRED_RUNTIME, 'adaptive-v4', _DISTILLED_RUNTIME),
    (_PRIORITY_RUNTIME, 'adaptive-v4', _DISTILLED_RUNTIME),
    (_TOPIC_RUNTIME, 'adaptive-v4', _DISTILLED_RUNTIME),
    (_SCENE_RUNTIME, 'adaptive-v4', _DISTILLED_RUNTIME),
    (_LAYOUT_RUNTIME, 'adaptive-v4', _DISTILLED_RUNTIME),
    (_PEER_WINDOW_RUNTIME, 'adaptive-v4', _DISTILLED_RUNTIME),
    (_PEER_RUNTIME, 'adaptive-v4', _DISTILLED_RUNTIME),
    (_HISTORY_UNREAD_RUNTIME, 'adaptive-v4', _DISTILLED_RUNTIME),
    (_CONTEXT_WINDOW_RUNTIME, 'adaptive-v4', _DISTILLED_RUNTIME),
    (_WRITER_RUNTIME, 'adaptive-v4', _DISTILLED_RUNTIME),
    (_NAMED_WIKI_RUNTIME, 'adaptive-v4', _DISTILLED_RUNTIME),
    (_LOCAL_WIKI_RUNTIME, 'adaptive-v4', _DISTILLED_RUNTIME),
    (_RHYTHM_RUNTIME, 'adaptive-v4', _DISTILLED_RUNTIME),
    (_BOUND_RUNTIME, 'adaptive-v4', _DISTILLED_RUNTIME),
    (_RECOVERY_RUNTIME, 'adaptive-v4', _DISTILLED_RUNTIME),
    (_PEOPLE_WIKI_RUNTIME, 'adaptive-v4', _DISTILLED_RUNTIME),
    (_VOICE_V5_RUNTIME, 'adaptive-v4', _DISTILLED_RUNTIME),
    (_VOICE_V6_RUNTIME, 'adaptive-v4', _DISTILLED_RUNTIME),
    (_VOICE_V7_RUNTIME, 'adaptive-v4', _DISTILLED_RUNTIME),
    (_DISTILLED_RUNTIME, 'adaptive-v3', _TURN_RUNTIME),
    (_TURN_RUNTIME, 'adaptive-v2', _ADAPTIVE_RUNTIME),
    (_ADAPTIVE_RUNTIME, 'adaptive-v1', _LOGIC_RUNTIME),
)


def _implementation():
    # Keep the binding local to generation. Changes to dashboards, evidence
    # validation or the evaluation harness do not invalidate a generator.
    files = ('generator.py', 'codex_writer.py', 'pipeline.py', 'group_strategy.py', 'material_agent.py', 'private_strategy.py',
             'group_phrases.py', 'strategy_history.py', 'participation.py', 'context/persona.py',
             'context/identity.py', 'context/timeline.py', 'context/reply_source.py', 'context/peer.py',
             'context/wiki_tools.py', 'context/kimi_web.py', 'fewshot/rank.py', 'fewshot/rendering.py',
             'fewshot/learned_selection.py', 'fewshot/reranker.py', 'fewshot/context_logic.py', 'fewshot/session.py')
    paths = [ROOT / 'src/generator' / name for name in files]
    paths += [ROOT / name for name in ('src/llm.py', 'src/judge/codex_transport.py', 'src/review/pointwise.py',
              'src/review/information.py', 'src/share/memory/memory_search.py',
              'src/share/memory/memory_dense.py', 'src/share/memory/wiki_library.py',
              'prompts/review/online_information_review.md')]
    return digest({str(p.relative_to(ROOT)): sha256_file(p) for p in paths})


def _environment(settings, config):
    llm = settings['llm']
    models = config['llm']
    base = [models.get(k) for k in ('group', 'private')] if 'group' in models or 'private' in models else [models]
    extras = [config.get('draft_edit', {}).get('model'), config.get('retriever', {}).get('reranker')]
    for kind in ('private', 'group'):
        for field in ('model', 'material_model'):
            extras.append(config['reply_pipeline'].get(kind, {}).get(field))
    present = [m for m in (*base, *extras) if m]
    endpoints = {m.get('base_url_env', llm['base_url_env']) for m in present}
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


def short_private_examples(policy):
    return policy.get('material_agent') == 'adaptive-v4' and (
        policy['runtime_sha256'] in (_CONTEXT_WINDOW_RUNTIME, _PEER_WINDOW_RUNTIME) or 'material_plan' in policy)


def writer_context_messages(policy):
    if policy['runtime_sha256'] in _WRITER_CONTEXT_RUNTIMES and policy.get('material_agent') == 'adaptive-v4':
        window = policy.get('writer_context_messages')
        if type(window) is not int or window != _WRITER_CONTEXT_MESSAGES:
            raise ConfigError('写稿上文窗口应为 20 条')
        return window
    if 'writer_context_messages' in policy:
        raise ConfigError('写稿上文窗口与生成器版本不匹配')
    # Before the window was frozen explicitly it shared the private example switch.
    return 20 if short_private_examples(policy) else 8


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
    logic = policy.get('material_agent') in _LOGIC_MODES
    switches = config.get('retriever', {})
    if logic != ('context_logic' in switches) or (logic and (
            set(switches) - {'enabled', 'context_logic', 'example_instruction'} or policy['edit_chats'])):
        raise ConfigError('单话题资料获取与逻辑 JEV 需要独立的示例排序配置')
    frozen = policy.get('runtime_sha256')
    if runtime == _ACTION_RUNTIME and frozen in (_SHORTLIST_RUNTIME, _FITTING_RUNTIME):
        runtime = frozen
    if runtime == _SHORTLIST_RUNTIME and frozen == _FITTING_RUNTIME:
        runtime = frozen
    if runtime in _WRITER_RUNTIMES and frozen in (_WRITER_RUNTIME, _NAMED_WIKI_RUNTIME, _LOCAL_WIKI_RUNTIME):
        runtime = frozen
    if runtime in _LAYOUT_RUNTIMES and frozen in _WRITER_RUNTIMES:
        runtime = frozen
    if runtime == _PEER_RUNTIME and frozen in (_HISTORY_UNREAD_RUNTIME, _CONTEXT_WINDOW_RUNTIME):
        runtime = frozen
    if runtime == _HISTORY_UNREAD_RUNTIME and frozen == _CONTEXT_WINDOW_RUNTIME:
        runtime = frozen
    if runtime == _NAMED_WIKI_RUNTIME and frozen == _LOCAL_WIKI_RUNTIME:
        runtime = frozen
    elif runtime in _LOCAL_WIKI_RUNTIMES and frozen == _RHYTHM_RUNTIME:
        runtime = frozen
    if runtime in (*_LOCAL_WIKI_RUNTIMES, _RHYTHM_RUNTIME) and frozen == _BOUND_RUNTIME:
        runtime = frozen
    elif runtime in (*_LOCAL_WIKI_RUNTIMES, _RHYTHM_RUNTIME, _BOUND_RUNTIME, _RECOVERY_RUNTIME) and frozen in (
            _RECOVERY_RUNTIME,
            _PRE_ACCESS_RUNTIME, _EDIT_REVIEW_RUNTIME, _PRE_RETRY_RUNTIME, _PRE_TITLE_RUNTIME, _PRE_TOP3_RUNTIME,
            _FULL_TOP3_RUNTIME, _QUALITY_QUESTION_RUNTIME, _DIRECT_V3_FIRST_RUNTIME, _DIRECT_V3_SECOND_RUNTIME,
            _PEOPLE_WIKI_RUNTIME, _VOICE_V5_RUNTIME, _VOICE_V6_RUNTIME, _VOICE_V7_RUNTIME, _PRE_QUALITY_RUNTIME):
        runtime = frozen
    for current, mode, previous in _MATERIAL_FALLBACKS:
        if runtime == current and frozen and frozen != current and policy.get('material_agent') != mode:
            runtime = previous
    if runtime == _LOGIC_RUNTIME and not logic and frozen in (
            _PRE_DRAFT_RUNTIME, _DRAFT_RUNTIME, _RETRIEVAL_RUNTIME, _QUERY_RUNTIME, _AGENT_RUNTIME):
        runtime = _AGENT_RUNTIME
    if 'material_agent' in policy:
        if (policy['material_agent'] not in _MATERIAL_MODES or policy.get('retrieval_provider') != kimi_web.PROVIDER
                or not all('prompts' in policy.get(kind, {}) for kind in ('group', 'private'))):
            raise ConfigError('资料获取策略需要群私共用的检索配置')
        if not initializing and frozen != runtime:
            raise ConfigError('资料获取策略与冻结版本不一致')
        if runtime in (*_LOCAL_WIKI_RUNTIMES, _RHYTHM_RUNTIME):
            for kind in ('group', 'private'):
                scene = policy[kind]['prompts'].get('scene_context')
                if 'scene_context' in policy[kind]['prompts'] and (
                        runtime not in (_SCENE_PROMPT_RUNTIME, *_ADDRESS_RUNTIMES) or policy.get('material_plan') != 'scene'
                        or not isinstance(scene, str) or not scene.strip()):
                    raise ConfigError('场景提示需要匹配的资料规划版本和非空文本')
                rhythm = policy[kind]['prompts'].get('message_rhythm')
                if rhythm is not None and not (isinstance(rhythm, str) and rhythm.strip()):
                    raise ConfigError(f'{kind} message_rhythm must be nonempty text')
    elif runtime == _AGENT_RUNTIME and frozen in (
            _PRE_DRAFT_RUNTIME, _DRAFT_RUNTIME, _RETRIEVAL_RUNTIME, _QUERY_RUNTIME):
        runtime = _QUERY_RUNTIME
    if runtime == _QUERY_RUNTIME and frozen in (
            _PRE_DRAFT_RUNTIME, _DRAFT_RUNTIME, _RETRIEVAL_RUNTIME):
        # The first Kimi pipeline keeps its legacy URL handling at replay time.
        runtime = _RETRIEVAL_RUNTIME
    if runtime == _TRACE_RUNTIME:
        # Only trace additional lookup metadata. No change to inputs, outputs or selection.
        runtime = _RETRIEVAL_RUNTIME
    if 'first_draft' in policy:
        from .codex_writer import profile
        writer = policy['first_draft']
        if (runtime not in _WRITER_RUNTIMES or policy.get('material_agent') != 'adaptive-v4'
                or not isinstance(writer, dict) or not isinstance(writer.get('model'), str)
                or not writer['model'].strip() or writer != profile(writer['model'])):
            raise ConfigError('首稿模型需要兼容的单稿流水线与已冻结的写稿客户端')
    if initializing:
        policy.update(runtime_sha256=runtime, environment_sha256=environment)
        if policy.get('material_agent') == 'adaptive-v4':
            policy.setdefault('writer_context_messages', _WRITER_CONTEXT_MESSAGES)
    if 'retrieval_provider' in policy:
        if policy['retrieval_provider'] != kimi_web.PROVIDER or (
                'material_agent' not in policy and not any('prompts' in policy.get(kind, {}) for kind in ('group', 'private'))):
            raise ConfigError('联网检索需要支持的后端及资料策略')
    elif runtime == _RETRIEVAL_RUNTIME and policy.get('runtime_sha256') in (_PRE_DRAFT_RUNTIME, _DRAFT_RUNTIME):
        # Old versions keep the same prompts and never call the new web provider.
        runtime = _DRAFT_RUNTIME
    if runtime == _DRAFT_RUNTIME and policy.get('runtime_sha256') == _PRE_DRAFT_RUNTIME:
        runtime = _PRE_DRAFT_RUNTIME
    if (policy.get('schema') != 1 or set(policy) - {'schema', 'judge', 'edit_chats', 'memory',
            'group', 'private', 'phrases', 'private_history', 'sender_history',
            'runtime_sha256', 'environment_sha256', 'retrieval_provider', 'material_agent', 'first_draft',
            'writer_layout', 'peer_view', 'material_plan', 'scene_examples_before', 'writer_context_messages', 'example_rank'}
            or policy.get('runtime_sha256') != runtime
            or policy.get('environment_sha256') != environment
            or not {'max_shots_per_case', 'shots_char_budget'} <= config.keys()):
        raise ConfigError('回复流水线版本、运行代码或模型设置与冻结配置不一致')
    writer_context_messages(policy)
    if 'scene_examples_before' in policy and (
            runtime not in _SCENE_EXAMPLE_RUNTIMES or policy.get('material_agent') != 'adaptive-v4'
            or type(policy['scene_examples_before']) is not int or policy['scene_examples_before'] <= 0
            or 'writer_layout' in policy or 'material_plan' in policy):
        raise ConfigError('分层场景示例需要对应的生成版本、原版布局和真人历史截止时间')
    if 'example_rank' in policy and (
            runtime not in (_INTERACTION_RUNTIME, _INTERACTION_CONTEXT_RUNTIME, _FITTING_RUNTIME, _SHORTLIST_RUNTIME, _ACTION_RUNTIME)
            or 'scene_examples_before' not in policy or not (
                policy['example_rank'] == 'interaction-v1'
                or runtime in (_FITTING_RUNTIME, _SHORTLIST_RUNTIME, _ACTION_RUNTIME) and policy['example_rank'] in ('direct-v1', 'fine-v1')
                or runtime in (_SHORTLIST_RUNTIME, _ACTION_RUNTIME) and policy['example_rank'] == 'fine-v2'
                or runtime == _ACTION_RUNTIME and policy['example_rank'] == 'action-v1')):
        raise ConfigError('接话方式排序需要对应的场景示例配置和运行版本')
    if 'material_plan' in policy and (
            runtime not in _PLAN_RUNTIMES or policy.get('material_agent') != 'adaptive-v4'
            or policy['material_plan'] not in ('parallel', 'planned', 'scene')
            or (policy['material_plan'] == 'scene' and runtime not in _SCENE_PLAN_RUNTIMES)):
        raise ConfigError('资料规划方式与生成器版本不匹配')
    views = ('scene-v1', 'topic-v2') if runtime in (_TOPIC_RUNTIME, _PRIORITY_RUNTIME, _PAIRED_RUNTIME, *_PLAN_RUNTIMES) else (
        ('scene-v1',) if runtime == _SCENE_RUNTIME else ())
    if runtime in _ADDRESS_RUNTIMES:
        views += ('address-v3',)
    if runtime in (_COMPACT_ADDRESS_RUNTIME, *_REPLY_ADDRESS_RUNTIMES):
        views += ('address-v4',)
    if runtime in _REPLY_ADDRESS_RUNTIMES:
        views += ('address-v5',)
    if runtime in (_DELIVERY_RUNTIME, _NEED_RUNTIME, *_REPLY_ADDRESS_RUNTIMES) and policy.get('material_plan') == 'scene':
        views += ('scene-v4',)
        if runtime in (_NEED_RUNTIME, *_REPLY_ADDRESS_RUNTIMES):
            views += ('scene-v5',)
    if 'peer_view' in policy and (policy.get('material_agent') != 'adaptive-v4' or policy['peer_view'] not in views):
        raise ConfigError('人物资料取用方式与生成器版本不匹配')
    layouts = ('target-last-v1',)
    if runtime in (_PRIORITY_RUNTIME, _PAIRED_RUNTIME, *_PLAN_RUNTIMES):
        layouts += ('priority-v2',)
    if runtime in (_PAIRED_RUNTIME, *_PLAN_RUNTIMES):
        layouts += ('priority-v3',)
    if 'writer_layout' in policy and (runtime not in _LAYOUT_RUNTIMES or policy.get('material_agent') != 'adaptive-v4'
                                      or policy['writer_layout'] not in layouts):
        raise ConfigError('写稿排布与生成器版本不匹配')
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
        assets = backend.identity()['assets']
        if initializing:
            policy['memory'] = memory = dict(memory, assets=assets)
        if assets != memory['assets']:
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
