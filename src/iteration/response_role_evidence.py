"""Inheritance and independent request proof for the additive role channel."""
from __future__ import annotations

import copy
import json

from src.infrastructure.config import sha256_file
from src.infrastructure.storage import read_json as read
from src.judge.features import response_role_features as role
from . import training_evidence as audit, versions

RENAMED = {'source_judge.json': 'inherited_source_judge.json',
           'learning.json': 'inherited_learning.json'}


def source_binding(value, parent_spec):
    from src.share import versions as shares
    source = versions.judge_dir(value['background_judge'])
    config, directory = source['config'], source['dir']
    role.require_policy({**config, 'feature_channel': role.CHANNEL})
    audit.require('feature_channel' not in config, '角色增量来源必须是原基础特征通道')
    origin = read(directory / 'source_judge.json')
    audit.require(origin == dict(origin='history_gbdt_v1', study=value['source_study'],
                                 arm=value['source_arm']), '角色增量来源与原训练分支不同')
    audit.require(config['background']['data_version'] == parent_spec['data_ref']
        and config['feature_llm'] == parent_spec['feature_configs'][value['source_arm']],
        '角色增量不得改变数据或基础抽取模型')
    from .identity_training_evidence import RECIPE, base_layout
    audit.require({key: item for key, item in parent_spec['recipe'].items() if key != 'id'} == RECIPE,
                  '角色增量不得改变原GBDT配方')
    layout = base_layout(versions.PRIVATE / 'judge_training' / value['source_study'])
    scorer = read(directory / 'scorer.json')
    audit.require(scorer['dimensions'] == len(layout['feature_names']), '角色增量来源布局不符')
    names = ['prompt.md', *config['assets']]
    audit.require(not (set(names) & {'base_layout.json', 'feature_channel.json', *RENAMED.values()}),
                  '角色增量来源含已有增量资产')
    files = [directory / 'config.json', *(directory / name for name in names)]
    expected = {'prompt.md': config['prompt_sha256'], **config['assets']}
    audit.require(all(sha256_file(directory / name) == fingerprint for name, fingerprint in expected.items()),
                  '角色增量来源资产指纹不符')
    binding = dict(judge_ref=value['background_judge'], config=copy.deepcopy(config),
                   config_sha256=sha256_file(directory / 'config.json'), files=expected)
    fields = ('background', 'share_ref', 'share_sha256', 'context_render', 'scorer_file', *role.OWNERSHIP)
    context = {field: config[field] for field in fields}
    share = shares.root() / config['share_ref']
    return binding, context, [*files, share / 'content' / 'knowledge.json'], [share]


def candidate_config(spec, assets):
    config = copy.deepcopy(spec['inherited']['config'])
    config.update(feature_channel=role.CHANNEL, prompt_sha256=assets['prompt.md'],
                  assets={name: fingerprint for name, fingerprint in assets.items() if name != 'prompt.md'})
    role.require_policy(config)
    audit.require(config['feature_llm'] == spec['feature_config'], '角色增量基础模型配置变化')
    return config


def candidate_assets(spec):
    binding = spec['inherited']
    source = versions.judge_dir(binding['judge_ref'])['dir']
    audit.require(read(source / 'config.json') == binding['config']
        and sha256_file(source / 'config.json') == binding['config_sha256'], '角色增量来源配置变化')
    assets = {}
    for name, fingerprint in binding['files'].items():
        payload = (source / name).read_bytes()
        import hashlib
        audit.require(hashlib.sha256(payload).hexdigest() == fingerprint, '角色增量来源资产变化')
        if name != 'scorer.json':
            assets[RENAMED.get(name, name)] = payload
    return assets


def feature_request(evidence, operation, case_id, blind, features, config, *, channel=role):
    channel.parse_response(json.dumps(features), blind)
    parts = channel.request_parts(blind, features)
    groups = {}
    current = None
    for event in operation.get('events', []):
        if event['kind'] == 'feature_part':
            part = event.get('request', {}).get('part')
            audit.require(part in parts and part not in groups
                and part == tuple(parts)[len(groups)], f'{case_id}: invalid feature part ordering')
            audit.require(event.get('status') == 'ok'
                and event.get('response') == {'parsed': parts[part]['expected']},
                f'{case_id}: feature part output differs')
            groups[part] = []
            current = groups[part]
        elif event['kind'] in ('codex', 'cache_hit', 'cache_lookup', 'judge_instructions'):
            audit.require(current is not None, f'{case_id}: unscoped feature request')
            current.append(event)
    audit.require(tuple(groups) == tuple(parts), f'{case_id}: missing independent feature part')
    for part, events in groups.items():
        expected = parts[part]
        instructions = expected['developer']
        instruction_seen = instructions is None
        verified = 0
        for event in events:
            if event['kind'] == 'judge_instructions':
                audit.require(instructions is not None and event['data'] == instructions,
                              f'{case_id}: feature instruction differs')
                instruction_seen = True
                continue
            audit.require(instruction_seen, f'{case_id}: missing feature instruction before request')
            if event['kind'] != 'codex':
                continue
            audit.require(event['request'] == dict(prompt=expected['prompt'], schema=expected['schema'], config=config),
                          f'{case_id}: actual feature prompt/config/schema differs')
            if event['status'] == 'ok':
                try:
                    parsed = expected['parser'](event['response']['text'])
                except (ValueError, TypeError, KeyError):
                    continue
                audit.require(parsed == expected['expected'], f'{case_id}: actual feature output differs')
                verified += 1
        for entry in evidence.entries({**operation, 'events': events}, case_id):
            identity = entry['identity']
            audit.require(entry['layer'] == 'llm_request'
                and identity.get('prompt') == expected['prompt'] and identity.get('schema') == expected['schema'],
                f'{case_id}: foreign cached feature request')
            client = identity['client']
            audit.require(client.get('judge_instructions') == instructions
                and all(client.get(key) == config[key] for key in
                        ('provider', 'model', 'reasoning_effort', 'codex_cli_version')),
                f'{case_id}: cached feature configuration/instruction differs')
            audit.require(expected['parser'](entry['value']) == expected['expected'],
                          f'{case_id}: cached feature value differs')
            verified += 1
        audit.require(verified > 0, f'{case_id}: no actual or cached feature request evidence for {part}')
    evidence.counts['feature_requests_verified'] += 1
