"""Bind an additive utterance study to a certified response-role predecessor."""
from __future__ import annotations

import copy

from src.infrastructure.config import sha256_file
from src.infrastructure.storage import read_json as read
from src.judge.features import response_role_features as role
from src.judge.features import utterance_attribution_features as channel
from . import training_evidence as audit, versions


def source_binding(value, parent_spec):
    from src.share import versions as shares
    from src.judge.scoring.identity_bindings import bound_channel
    from .identity_training_evidence import BACKGROUND_FIELDS, RECIPE, base_layout, candidate_study
    source = versions.judge_dir(value['background_judge'])
    config, directory = source['config'], source['dir']
    role.require_policy(config)
    study = candidate_study(directory)
    prior = read(study / 'spec.json')
    proposal = prior['proposal']
    audit.require(prior['kind'] == role.KIND and proposal['kind'] == role.KIND
        and proposal['source_study'] == value['source_study']
        and proposal['source_arm'] == value['source_arm'], '言论增量来源与原训练分支不同')
    audit.require(config['background']['data_version'] == prior['data_ref'] == parent_spec['data_ref']
        and config['feature_llm'] == prior['feature_config'] == parent_spec['feature_configs'][value['source_arm']],
        '言论增量不得改变训练数据或抽取模型')
    audit.require(prior['recipe'] == RECIPE
        and {key: item for key, item in parent_spec['recipe'].items() if key != 'id'} == RECIPE,
        '言论增量不得改变GBDT配方')
    layout = base_layout(versions.PRIVATE / 'judge_training' / value['source_study'])
    audit.require(read(directory / 'base_layout.json') == layout, '言论增量来源基础布局不符')
    original_channel = bound_channel(read(directory / 'feature_channel.json'), role.channel_document(layout))
    audit.require(read(directory / 'scorer.json')['dimensions'] == len(original_channel['feature_names']),
                  '言论增量来源GBDT维度不符')
    expected = {'prompt.md': config['prompt_sha256'], **config['assets']}
    audit.require(all(sha256_file(directory / name) == fingerprint for name, fingerprint in expected.items()),
                  '言论增量来源资产指纹不符')
    binding = dict(judge_ref=value['background_judge'], config=copy.deepcopy(config),
        config_sha256=sha256_file(directory / 'config.json'), files=expected,
        source_study=study.name, source_spec_sha256=sha256_file(study / 'spec.json'))
    context = {field: config[field] for field in (*BACKGROUND_FIELDS, 'scorer_file')}
    share = shares.root() / config['share_ref']
    files = [directory / 'config.json', *(directory / name for name in expected),
             study / 'spec.json', share / 'content' / 'knowledge.json']
    return binding, context, files, [share]


def candidate_config(spec, assets):
    from .identity_training_evidence import BACKGROUND_FIELDS
    source = spec['inherited']['config']
    audit.require(spec['feature_config'] == source['feature_llm'], '言论增量基础模型配置变化')
    config = {field: copy.deepcopy(source[field]) for field in (
        *BACKGROUND_FIELDS, 'mode', 'runtime_sha256', 'feature_llm', 'scorer_file')}
    config.update(feature_channel=channel.CHANNEL, decision_policy='gbdt_only',
        prompt_sha256=assets['prompt.md'],
        assets={name: fingerprint for name, fingerprint in assets.items() if name != 'prompt.md'})
    channel.require_policy(config)
    return config


def candidate_assets(spec):
    # Original scorer and override assets are provenance, never serving inputs.
    binding = spec['inherited']
    directory = versions.judge_dir(binding['judge_ref'])['dir']
    audit.require(read(directory / 'config.json') == binding['config']
        and sha256_file(directory / 'config.json') == binding['config_sha256']
        and all(sha256_file(directory / name) == digest for name, digest in binding['files'].items()),
        '言论增量来源配置或资产变化')
    return {'prompt.md': channel.prompt_template().encode()}
