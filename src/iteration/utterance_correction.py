"""Reuse certified utterance weights without removing the baseline correction."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from src.infrastructure.config import sha256_file
from src.judge.features import response_role_features as role
from src.judge.features import utterance_attribution_features as utterance
from src.judge.features import utterance_correction_features as channel
from src.judge.scoring.identity_bindings import bound_channel
from . import versions
from .training_evidence import read, require

ORIGIN = channel.CHANNEL


def _bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode()


def parent_directories(document):
    require(set(document) == {'origin', 'baseline', 'trained'} and document['origin'] == ORIGIN,
            '言论归属纠偏来源配方不符')
    references = [document[key] for key in ('baseline', 'trained')]
    require(all(isinstance(ref, str) and ref not in ('', '.', '..') and Path(ref).name == ref
                for ref in references) and references[0] != references[1], '言论归属纠偏父版本无效')
    return [versions.JUDGE_ROOT / ref for ref in references]


def _parents(data_ref, document):
    directories = parent_directories(document)
    baseline, trained = [versions.judge_dir(directory.name) for directory in directories]
    role.require_policy(baseline['config'])
    utterance.require_policy(trained['config'])
    origin = read(trained['dir'] / 'source_judge.json')
    name = origin.get('study')
    require(origin.get('origin') == utterance.KIND and isinstance(name, str)
            and name not in ('', '.', '..') and Path(name).name == name, '复用权重缺少言论归属训练来源')
    spec = read(versions.PRIVATE / 'judge_training' / name / 'spec.json')
    inherited = spec['inherited']
    expected = {'prompt.md': baseline['config']['prompt_sha256'], **baseline['config']['assets']}
    require(spec['data_ref'] == data_ref and spec['kind'] == utterance.KIND
            and inherited['judge_ref'] == baseline['id']
            and inherited['config'] == baseline['config']
            and inherited['config_sha256'] == sha256_file(baseline['dir'] / 'config.json')
            and inherited['files'] == expected
            and all(sha256_file(baseline['dir'] / name) == fingerprint
                    for name, fingerprint in expected.items()), '复用权重不是从指定基线单项增量训练')
    layout = read(baseline['dir'] / 'base_layout.json')
    require((baseline['dir'] / 'base_layout.json').read_bytes() ==
            (trained['dir'] / 'base_layout.json').read_bytes(), '复用权重改变了基础特征布局')
    bound_channel(read(trained['dir'] / 'feature_channel.json'), utterance.channel_document(layout))
    return baseline, trained, layout


def _assemble(baseline, trained, layout, document):
    config = copy.deepcopy(baseline['config'])
    assets = {name: (baseline['dir'] / name).read_bytes()
              for name in ('prompt.md', *config['assets']) if name != 'learning.json'}
    require(not {'baseline_source_judge.json', 'baseline_learning.json'} & assets.keys(),
            '基线备份资产名称冲突')
    assets['baseline_source_judge.json'] = assets.pop('source_judge.json')
    assets['baseline_learning.json'] = (baseline['dir'] / 'learning.json').read_bytes()
    assets['source_judge.json'] = _bytes(document)
    assets['scorer.json'] = (trained['dir'] / 'scorer.json').read_bytes()
    assets['feature_channel.json'] = _bytes(channel.channel_document(layout))
    records = [read(info['dir'] / 'learning.json') for info in (baseline, trained)]
    require(all(record.get('schema') == 2 and record.get('verified') is True for record in records)
            and records[0]['information_end'] == records[1]['information_end'], '父材料学习范围不一致')
    evidence = {}
    for info, record in zip((baseline, trained), records):
        additions = {**record['evidence_files'], **{str((info['dir'] / name).resolve()):
            sha256_file(info['dir'] / name) for name in ('config.json', 'learning.json', *record['asset_files'])}}
        require(all(path not in evidence or evidence[path] == fingerprint
                    for path, fingerprint in additions.items()), '父材料来源指纹冲突')
        evidence.update(additions)
    fingerprints = {name: hashlib.sha256(payload).hexdigest() for name, payload in assets.items()}
    learning = {**records[1], 'asset_files': fingerprints, 'evidence_files': evidence}
    assets['learning.json'] = _bytes(learning)
    config.update(feature_channel=channel.CHANNEL,
        assets={**{name: fingerprint for name, fingerprint in fingerprints.items() if name != 'prompt.md'},
                'learning.json': hashlib.sha256(assets['learning.json']).hexdigest()})
    channel.require_policy(config)
    return config, assets


def dependencies(directory):
    return parent_directories(read(directory / 'source_judge.json')), [], []


def verify(data_ref, directory, record):
    from .materials import validation
    from .materials.seals import RunSeal
    document = read(directory / 'source_judge.json')
    parents = parent_directories(document)
    seal = RunSeal([directory, *parents])
    with validation.verified_materials():
        validation.require_materials(data_ref, parents)
    config, assets = _assemble(*_parents(data_ref, document), document)
    require(read(directory / 'config.json') == config and record == json.loads(assets['learning.json']),
            '言论归属纠偏配置或学习证明不符')
    require(all((directory / name).read_bytes() == payload for name, payload in assets.items()),
            '言论归属纠偏未完整继承基线或复用原权重')
    seal.check()


def create(baseline_ref, trained_ref, data_ref, change):
    """Register a comparable candidate; do not fit, request, evaluate or adopt."""
    from .materials import validation
    from .materials.seals import RunSeal
    require(isinstance(change, str) and bool(change.strip()), '必须说明本轮单项改动')
    document = dict(origin=ORIGIN, baseline=baseline_ref, trained=trained_ref)
    parents = parent_directories(document)
    seal = RunSeal(parents)
    with validation.verified_materials():
        validation.require_materials(data_ref, parents)
    config, assets = _assemble(*_parents(data_ref, document), document)
    for directory in sorted(versions.JUDGE_ROOT.glob('j-*')):
        source = directory / 'source_judge.json'
        if source.is_file() and read(source) == document:
            actual = {path.name for path in directory.iterdir() if path.is_file()
                      and path.name not in ('config.json', 'meta.json')}
            if (read(directory / 'config.json') == config and actual == set(assets)
                    and all((directory / name).read_bytes() == payload for name, payload in assets.items())):
                seal.check()
                return directory.name
    seal.check()
    return versions.create_judge_version(config, {'change': change, 'composition': document}, assets=assets)
