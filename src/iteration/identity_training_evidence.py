"""Reconstruct joint-feature training without inheriting verdicts or LR weights."""
from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path

import numpy as np

from src.infrastructure.cache import digest
from src.infrastructure.config import ConfigError
from src.infrastructure.config import sha256_file
from src.judge.scoring import identity_channels
from src.judge.features import identity_features as joint
from src.judge.features.ownership_factor_features import KIND as FACTOR_KIND
from src.judge.features.ownership_parts_features import KIND as PARTS_KIND
from ..judge.corrected import MODE, RUNTIME_PATH
from . import runtime, versions, training_evidence as audit
from . import training_selection
from .gbdt_evidence import _refit
from .materials.seals import RunSeal
from src.infrastructure.storage import read_json as read

KIND = 'identity_feature_gbdt_v1'
BACKGROUND_KIND = 'identity_background_gbdt_v1'
BACKGROUND_KINDS = (BACKGROUND_KIND, 'identity_background_group_gbdt_v1')
INHERITED_KIND = 'response_role_gbdt_v1'
INHERITED_KINDS = (INHERITED_KIND, 'utterance_attribution_gbdt_v1', 'wiki_conflict_gbdt_v1',
                   'wiki_search_gbdt_v1')
BACKGROUND_FIELDS = ('background', 'share_ref', 'share_sha256', 'context_render')
RECIPE = dict(kind='gbdt', objective='rank:pairwise', n_estimators=200,
    max_depth=2, learning_rate=.05, reg_lambda=10, reg_alpha=0,
    min_child_weight=1, subsample=1, colsample_bytree=1,
    tree_method='hist', n_jobs=1, random_state=0)
PACKAGES = ('numpy', 'scipy', 'scikit-learn', 'xgboost')
FACTOR_COMPARISON = dict(test_net='>0', test_auc_delta='>=0', test_log_loss_delta='<=0',
    group_net='>=0', private_net='>=0', require_both_chats_nonempty=True)


def inherited_evidence(kind):
    from . import response_role_evidence, utterance_attribution_evidence, wiki_conflict_evidence, wiki_search_evidence
    return {INHERITED_KIND: response_role_evidence,
            'utterance_attribution_gbdt_v1': utterance_attribution_evidence,
            'wiki_conflict_gbdt_v1': wiki_conflict_evidence,
            'wiki_search_gbdt_v1': wiki_search_evidence}[kind]


def proposal(value):
    if isinstance(value, dict) and value.get('kind') == PARTS_KIND:
        from .ownership_parts_evidence import proposal as parts_proposal
        return parts_proposal(value)
    fields = {'kind', 'source_study', 'source_arm', 'change'}
    if isinstance(value, dict) and value.get('kind') in (*BACKGROUND_KINDS, *INHERITED_KINDS):
        fields.add('background_judge')
    if isinstance(value, dict) and value.get('kind') == 'wiki_search_gbdt_v1':
        from src.judge.wiki_search import validate_policy
        validate_policy(value)
        fields.add('wiki_search')
    if isinstance(value, dict) and value.get('kind') == FACTOR_KIND:
        fields.update(('feature_examples', 'feature_examples_sha256', 'feature_model'))
    audit.require(isinstance(value, dict) and set(value) == fields and value['kind'] in identity_channels.KINDS
        and isinstance(value['change'], str) and value['change'].strip(),
        '联合训练只接受明确的来源、单一特征分支和变更说明，禁止额外评分层或调参')
    for key in ('source_study', 'source_arm'):
        name = value[key]
        audit.require(isinstance(name, str) and name not in ('', '.', '..')
            and Path(name).name == name, '联合训练来源名称无效')
    if value['kind'] in (*BACKGROUND_KINDS, *INHERITED_KINDS):
        import re
        audit.require(isinstance(value['background_judge'], str)
            and re.fullmatch(r'j-\d{4,}', value['background_judge']), '本人背景来源必须是冻结Judge版本')
    if value['kind'] == FACTOR_KIND:
        import re
        audit.require(isinstance(value['feature_examples'], str)
            and Path(value['feature_examples']).is_absolute()
            and isinstance(value['feature_examples_sha256'], str)
            and re.fullmatch('[0-9a-f]{64}', value['feature_examples_sha256'])
            and isinstance(value['feature_model'], str) and value['feature_model'].strip()
            and value['feature_model'] == value['feature_model'].strip(),
            '归属增量必须冻结示例文件、指纹和唯一模型变量')
    return value


def source(value):
    if value.get('kind') == PARTS_KIND:
        from .ownership_parts_evidence import source as parts_source
        return parts_source(value)
    value = proposal(value)
    parent = versions.PRIVATE / 'judge_training' / value['source_study']
    spec = read(parent / 'spec.json')
    audit.require(spec.get('kind') in ('history_lr_training', 'history_gbdt_training', 'judge_material_repair')
        and value['source_arm'] in spec['feature_configs'], '联合训练来源配方或分支不受支持')
    return parent, spec


def background_binding(value, parent_spec):
    if value['kind'] == FACTOR_KIND:
        path = Path(value['feature_examples'])
        audit.require(sha256_file(path) == value['feature_examples_sha256'], '归属示例文件指纹变化')
        return dict(context_render='speaker_roster_v1'), [path], []
    if value['kind'] in INHERITED_KINDS:
        _, context, files, directories = inherited_evidence(value['kind']).source_binding(value, parent_spec)
        return context, files, directories
    if value['kind'] not in BACKGROUND_KINDS:
        return {}, [], []
    from src.share import versions as shares
    source = versions.judge_dir(value['background_judge'])
    audit.require(all(field in source['config'] for field in BACKGROUND_FIELDS), '本人背景来源未冻结完整资料')
    context = {field: source['config'][field] for field in BACKGROUND_FIELDS}
    channel = identity_channels.for_kind(value['kind'])
    channel.require_policy(dict(mode=MODE, feature_channel=channel.CHANNEL,
                               decision_policy='gbdt_only', **context))
    audit.require(context['background']['data_version'] == parent_spec['data_ref'], '本人背景与训练数据版本不同')
    share = shares.root() / context['share_ref']
    return context, [source['dir'] / 'config.json', share / 'content' / 'knowledge.json'], [share]


def packages():
    return {name: importlib.metadata.version(name) for name in PACKAGES}


def base_layout(parent):
    template = read(parent / 'model_template.json')
    audit.require(not np.any(template['final_model']['coefficients']), '禁止继承非零LR权重')
    layout = dict(context_schema=template['feature_system']['context_schema'],
                  feature_names=template['final_model']['feature_names'])
    joint.load_layout(layout)
    return layout


def specification(directory, value, parent_spec, rows, layout, context=None, context_inputs=()):
    if value['kind'] == FACTOR_KIND:
        from src.data.judge_holdout import bind_feature_examples, chat_holdout
        from src.judge.features.ownership_factor_features import CHANNEL
        examples, chats = bind_feature_examples(read(value['feature_examples']), rows)
        binding = json.loads(json.dumps(dict(channel=CHANNEL, examples=examples), ensure_ascii=False))
        channel = identity_channels.resolve(binding)
        split = chat_holdout(rows, training_chats=chats)
    else:
        channel = identity_channels.for_kind(value['kind'])
        binding = channel.CHANNEL
    parent = versions.PRIVATE / 'judge_training' / value['source_study']
    result = dict(schema=1, kind=value['kind'], id=directory.name, dataset='training',
        proposal=value, source_spec_sha256=sha256_file(parent / 'spec.json'),
        data_ref=parent_spec['data_ref'], generator_ref=parent_spec['generator_ref'],
        information_end=parent_spec['information_end'], training_total=len(rows),
        training_sha256=digest(rows), feature_config=parent_spec['feature_configs'][value['source_arm']],
        feature_channel=binding, channel=channel.channel_document(layout),
        recipe=RECIPE, packages=packages(), inputs=parent_spec['inputs'],
        evaluation_used_for_fit=False, context_render='legacy')
    if context:
        result.update(context)
        if context.get('background'):
            result['background_source_sha256'] = sha256_file(context_inputs[0])
    if value['kind'] == FACTOR_KIND:
        result['feature_config'] = dict(result['feature_config'], model=value['feature_model'])
        result['internal_holdout'] = split
        result['internal_criteria'] = dict(FACTOR_COMPARISON)
    if value['kind'] in INHERITED_KINDS:
        result['inherited'] = inherited_evidence(value['kind']).source_binding(value, parent_spec)[0]
    return result


def reconstruct(directory, value, evidence, *, complete=False):
    if value.get('kind') == PARTS_KIND:
        from .ownership_parts_evidence import reconstruct as parts_reconstruct
        return parts_reconstruct(directory, value, evidence, complete=complete)[:4]
    parent, spec = source(value)
    data = versions.data_version_dir(spec['data_ref'])
    generator = versions.generator_dir(spec['generator_ref'])
    context, context_inputs, context_directories = background_binding(value, spec)
    if value['kind'] in INHERITED_KINDS:
        from .materials.validation import require_materials
        require_materials(spec['data_ref'], [versions.judge_dir(value['background_judge'])['dir']])
    if context.get('background'):
        from src.share.versions import require_runtime
        require_runtime(dict(mode=MODE, decision_policy='gbdt_only',
                             feature_channel=identity_channels.for_kind(value['kind']).CHANNEL, **context))
    immutable = [directory / name for name in
        ('proposal.json', 'spec.json', 'training.json', 'base_layout.json', 'feature_channel.json')
        if (directory / name).exists()]
    if complete:
        immutable.extend(directory / name for name in ('features.json', 'scorer.json', 'fit_receipt.json')
                         if (directory / name).exists())
        immutable.extend((directory / 'traces').glob('*.json'))
    selection = parent / training_selection.FILENAME
    selection_inputs = [selection] if selection.exists() else []
    seal = RunSeal([parent, data, generator, *context_directories],
                   [*audit.verified_input_paths(spec), *context_inputs, *selection_inputs, *immutable])
    selected = audit.sources(parent, spec, evidence)
    pool = {row['id']: row for row in audit.lines(data / 'fewshot_pool.jsonl')}
    with audit.generation_cache(evidence, parent):
        generated = audit.generations(parent, spec, selected['train'], pool, evidence, True)
    rows = audit.training_rows(selected['train'], {'entries': generated}, config=context or None)
    training_selection.require_rows(parent, spec, rows)
    if context.get('background'):
        from src.judge.background import Background
        background_config = dict(mode=MODE, decision_policy='gbdt_only',
            feature_channel=identity_channels.for_kind(value['kind']).CHANNEL, **context)
        if value['kind'] in INHERITED_KINDS:
            from src.judge.features.response_role_features import compatible_config
            background_config = compatible_config(background_config)
        if value['kind'] == 'wiki_search_gbdt_v1':
            from src.judge.wiki_search import SearchBackground
            background = SearchBackground(background_config)
        else:
            background = Background(background_config)
        by_id = {case['case_id']: case for case in selected['train']}
        for row in rows:
            row['blind']['background'] = background.query(by_id[row['case_id']])
        background.check()
    rows = json.loads(json.dumps(rows, ensure_ascii=False, allow_nan=False))
    marker = evidence.document(parent / 'source_audit.json')
    audit.require(spec['information_end'] == marker['training_information_end'], '训练截止时间与原来源不符')
    layout = base_layout(parent)
    seal.check()
    return specification(directory, value, spec, rows, layout, context, context_inputs), rows, layout, seal


def verify_training(directory, spec, rows, entries=None, *, complete=False):
    if spec.get('kind') == PARTS_KIND:
        from .ownership_parts_evidence import verify_training as parts_verify
        return parts_verify(directory, spec, rows, entries, complete=complete)
    from .materials.validation import verify_features
    directory = Path(directory)
    evidence = audit.Evidence()
    try:
        expected, original, layout, seal = reconstruct(directory, read(directory / 'proposal.json'), evidence,
                                                      complete=complete)
        from src.judge.scoring.identity_bindings import bound_channel
        expected['channel'] = bound_channel(spec.get('channel'), expected['channel'])
        audit.require(spec == expected and read(directory / 'spec.json') == expected,
                      '联合训练模型、配方、通道、来源或输入发生变化')
        audit.require(rows == original and read(directory / 'training.json') == {'rows': original},
                      '联合训练样本、标签或生成回复不属于冻结来源')
        audit.require(read(directory / 'base_layout.json') == layout
            and read(directory / 'feature_channel.json') == expected['channel'], '联合特征布局或通道发生变化')
        checkpoint = audit.checkpoint(directory, spec, rows)
        audit.require(not complete or entries is not None, '完整联合训练核验不能跳过特征请求证明')
        audit.require(entries is None or entries == checkpoint['entries'], '联合特征检查点与待核验结果不同')
        if entries is not None:
            verify_features(directory, rows, entries, spec['feature_config'], evidence,
                            complete=complete, channel=spec['feature_channel'])
        seal.check()
        return seal
    except (KeyError, ValueError, TypeError, OSError) as exc:
        raise ConfigError(f'联合训练来源核验失败：{exc}') from exc
    finally:
        evidence.store.db.close()


def matrices(rows, entries, layout, channel=joint.CHANNEL):
    extractor = identity_channels.resolve(channel)
    model = extractor.load_layout(layout)
    pairs = [extractor.option_vectors(model, entries[row['case_id']]['features'],
                                  row['blind'], row['metadata']) for row in rows]
    left, right = np.stack([pair[0] for pair in pairs]), np.stack([pair[1] for pair in pairs])
    labels = np.asarray([row['human_option'] == 'A' for row in rows], dtype=float)
    dimensions = len(extractor.channel_document(layout)['feature_names'])
    audit.require(left.shape == right.shape == (len(rows), dimensions)
        and np.isfinite(left).all() and np.isfinite(right).all(), '联合训练向量维度或值无效')
    return left, right, labels


def receipt(directory, spec, rows, entries, layout):
    left, right, labels = matrices(rows, entries, layout, spec['feature_channel'])
    return dict(schema=1, training_sha256=digest(rows),
        features_sha256=sha256_file(directory / 'features.json'), channel_sha256=digest(spec['channel']),
        matrix_sha256=digest(dict(case_ids=[row['case_id'] for row in rows],
            left=left.tolist(), right=right.tolist(), labels=labels.tolist())),
        scorer_sha256=sha256_file(directory / 'scorer.json'), evaluation_used_for_fit=False)


def proof_files(directory, spec):
    if spec.get('kind') == PARTS_KIND:
        from .ownership_parts_evidence import proof_files as parts_files
        return parts_files(directory, spec)
    parent, source_spec = source(spec['proposal'])
    names = ('spec.json', 'sources.json', 'source_audit.json', 'generations.json',
             'model_template.json', 'reference.json', 'profile.json', 'prompt.md')
    paths = [parent / name for name in names]
    selection = parent / training_selection.FILENAME
    if selection.exists():
        paths.append(selection)
    _, context_inputs, _ = background_binding(spec['proposal'], source_spec)
    paths.extend(context_inputs)
    generated = read(parent / 'generations.json')['entries']
    paths.extend(parent / 'traces' / (entry['trace_ref'] + '.json') for entry in generated.values()
                 if entry.get('status') == 'ok')
    paths.extend(directory / name for name in ('proposal.json', 'spec.json', 'training.json',
        'base_layout.json', 'feature_channel.json', 'features.json', 'scorer.json', 'fit_receipt.json'))
    paths.extend(directory / 'traces' / (ref + '.json')
        for entry in read(directory / 'features.json')['entries'].values()
        for ref in [*entry.get('previous_traces', []), entry['trace_ref']])
    paths.extend(audit.verified_input_paths(source_spec))
    return {str(path.resolve()): sha256_file(path) for path in paths}


def candidate_config(spec, assets):
    if spec['kind'] in INHERITED_KINDS:
        return inherited_evidence(spec['kind']).candidate_config(spec, assets)
    channel = identity_channels.for_spec(spec)
    config = dict(mode=MODE, feature_channel=spec['feature_channel'], decision_policy='gbdt_only',
        scorer_file='scorer.json', feature_llm=spec['feature_config'],
        runtime_sha256=sha256_file(RUNTIME_PATH),
        prompt_sha256=assets['prompt.md'],
        assets={name: value for name, value in assets.items() if name != 'prompt.md'})
    if spec['kind'] in BACKGROUND_KINDS:
        config.update({field: spec[field] for field in BACKGROUND_FIELDS})
        channel.require_policy(config)
    if spec['kind'] in (FACTOR_KIND, PARTS_KIND):
        config['context_render'] = spec['context_render']
        channel.require_policy(config)
    return config


def candidate_assets(directory, spec):
    channel = identity_channels.for_spec(spec)
    assets = {name: (directory / name).read_bytes()
              for name in ('base_layout.json', 'feature_channel.json', 'scorer.json')}
    if spec['kind'] in INHERITED_KINDS:
        assets.update(inherited_evidence(spec['kind']).candidate_assets(spec))
    else:
        assets['prompt.md'] = channel.prompt_template().encode()
    from .training import blob
    assets['source_judge.json'] = blob(dict(origin=spec['kind'], study=directory.name))
    return assets


def candidate_study(directory):
    origin = read(directory / 'source_judge.json')
    audit.require(set(origin) == {'origin', 'study'} and origin['origin'] in identity_channels.KINDS
        and isinstance(origin['study'], str) and origin['study'] not in ('', '.', '..')
        and Path(origin['study']).name == origin['study'], '联合候选来源无效')
    return versions.PRIVATE / 'judge_training' / origin['study']


def verify_candidate(data_ref, directory, record):
    study = candidate_study(directory)
    spec = read(study / 'spec.json')
    audit.require(read(directory / 'source_judge.json')['origin'] == spec['kind'], '联合候选来源类型与训练不符')
    identity_channels.for_spec(spec)
    rows = read(study / 'training.json')['rows']
    entries = audit.checkpoint(study, spec, rows)['entries']
    verify_training(study, spec, rows, entries, complete=True)
    layout = read(study / 'base_layout.json')
    left, right, labels = matrices(rows, entries, layout, spec['feature_channel'])
    scorer = read(study / 'scorer.json')
    audit.require(scorer == _refit(RECIPE, left, right, labels), '独立重拟合无法复现联合GBDT')
    audit.require(read(study / 'fit_receipt.json') == receipt(study, spec, rows, entries, layout),
                  '联合GBDT拟合凭据不符')
    expected_assets = candidate_assets(study, spec)
    for name, payload in expected_assets.items():
        audit.require((directory / name).read_bytes() == payload, '联合候选资产发生变化')
    assets = {name: sha256_file(directory / name) for name in expected_assets}
    audit.require(record == dict(schema=2, verified=True, information_end=spec['information_end'],
        asset_files=assets, evidence_files=proof_files(study, spec)), '联合候选学习来源记录不完整或变化')
    expected = candidate_config(spec, {**assets, 'learning.json': sha256_file(directory / 'learning.json')})
    audit.require(read(directory / 'config.json') == expected, '联合候选含初判、改判或未冻结配置')
    from .material_compatibility import judge_sources, require_current
    if data_ref != spec['data_ref']:
        require_current(data_ref, directory, judge_sources)


def dependencies(directory):
    study = candidate_study(directory)
    spec = read(study / 'spec.json')
    if spec.get('kind') == PARTS_KIND:
        from .ownership_parts_evidence import dependencies as parts_dependencies
        return parts_dependencies(study, spec)
    parent, parent_spec = source(spec['proposal'])
    _, context_inputs, context_directories = background_binding(spec['proposal'], parent_spec)
    selection = parent / training_selection.FILENAME
    return ([versions.data_version_dir(spec['data_ref']), parent,
             versions.generator_dir(spec['generator_ref']), *context_directories],
            [*audit.verified_input_paths(parent_spec), *context_inputs,
             *([selection] if selection.exists() else []),
             *(Path(path) for path in proof_files(study, spec))], list(PACKAGES))
