"""Compose certified observation parts without inventing model request traces."""
from copy import deepcopy
from pathlib import Path

from src.infrastructure.cache import digest
from src.infrastructure.config import ConfigError, sha256_file, valid_name
from src.infrastructure.storage import read_json as read, write_once_json as save
from src.judge.features.ownership_parts_features import KIND, CHANNEL, PARTS
from src.judge.scoring import identity_channels
from . import versions, training_evidence as audit
from .materials.seals import RunSeal


def proposal(value):
    audit.require(isinstance(value, dict) and set(value) == {
        'kind', 'base_study', 'ownership_study', 'screening_report', 'screening_sha256', 'change'}
        and value['kind'] == KIND and isinstance(value['change'], str) and value['change'].strip(),
        '分部训练只接受两份认证来源、已有内部对照和变更说明')
    for key in ('base_study', 'ownership_study'):
        valid_name(value[key])
    audit.require(value['base_study'] != value['ownership_study']
        and Path(value['screening_report']).is_absolute(), '分部训练来源或内部对照路径无效')
    return value


def source(value):
    from . import identity_training_evidence as proof
    proposal(value)
    sources = {part: versions.PRIVATE / 'judge_training' / value[key]
        for part, key in zip(PARTS, ('base_study', 'ownership_study'))}
    specs = {part: read(path / 'spec.json') for part, path in sources.items()}
    before, after = (specs[part] for part in PARTS)
    matched = ('source_spec_sha256', 'data_ref', 'generator_ref', 'information_end',
        'training_sha256', 'feature_channel', 'channel', 'recipe', 'packages', 'inputs',
        'context_render', 'internal_holdout', 'internal_criteria')
    audit.require(all(item.get('kind') == proof.FACTOR_KIND for item in specs.values())
        and all(before.get(key) == after.get(key) for key in matched)
        and all(before['proposal'][key] == after['proposal'][key] for key in
                ('source_study', 'source_arm', 'feature_examples', 'feature_examples_sha256'))
        and {k: v for k, v in before['feature_config'].items() if k != 'model'}
            == {k: v for k, v in after['feature_config'].items() if k != 'model'},
        '分部来源必须使用相同材料、切分、示例、编码和配方，仅抽取模型可不同')
    return sources, specs


def screening(value):
    from .training_report import load_or_run_model_report
    sources, _ = source(value)
    path = Path(value['screening_report'])
    audit.require(sha256_file(path) == value['screening_sha256'], '已有内部对照报告发生变化')
    result = load_or_run_model_report(sources['ownership_factors'], sources['base'],
                                     path.parent, ownership_only=True)
    audit.require(result['outcome'] == 'ready_for_formal_candidate', '分部方案未通过原内部筛选')
    return result


def compose(rows, entries, sources):
    combined = {}
    for row in rows:
        cid = row['case_id']
        features = {part: entries[part][cid]['features'][part] for part in PARTS}
        combined[cid] = dict(status='ok', input_sha256=digest(row), features=features,
            features_sha256=digest(features), source_parts={part: dict(study=sources[part].name,
                case_id=cid, entry_sha256=digest(entries[part][cid])) for part in PARTS})
    return combined


def reconstruct(directory, value, evidence=None, *, complete=False):
    from . import identity_training_evidence as proof
    sources, specs = source(value)
    report = screening(value)
    immutable = [directory / name for name in ('proposal.json', 'spec.json', 'training.json',
        'base_layout.json', 'feature_channel.json', 'features.json', 'scorer.json', 'fit_receipt.json')
        if (directory / name).exists()]
    files = [Path(value['screening_report'])]
    for part in PARTS:
        files.extend(Path(path) for path in proof.proof_files(sources[part], specs[part]))
    seal = RunSeal(files=[*files, *immutable])
    rows, layouts, entries = {}, {}, {}
    for part, study in sources.items():
        rows[part] = read(study / 'training.json')['rows']
        layouts[part] = read(study / 'base_layout.json')
        entries[part] = audit.checkpoint(study, specs[part], rows[part])['entries']
        proof.verify_training(study, specs[part], rows[part], entries[part], complete=True)
    audit.require(rows['base'] == rows['ownership_factors']
        and layouts['base'] == layouts['ownership_factors'], '分部来源训练行或布局不同')
    original, layout = rows['base'], layouts['base']
    binding = dict(channel=CHANNEL, examples=specs['base']['feature_channel']['examples'])
    spec = deepcopy(specs['base'])
    spec.update(kind=KIND, id=directory.name, proposal=value,
        sources={part: dict(study=study.name, spec_sha256=sha256_file(study / 'spec.json'))
                 for part, study in sources.items()},
        feature_config={part: item['feature_config'] for part, item in specs.items()},
        feature_channel=binding, channel=identity_channels.resolve(binding).channel_document(layout))
    combined = compose(original, entries, sources)
    # The existing report certifies this exact matrix, not a new inferred gain.
    left, right, labels = proof.matrices(original, combined, layout, binding)
    matrix = digest(dict(case_ids=[row['case_id'] for row in original],
        left=left.tolist(), right=right.tolist(), labels=labels.tolist()))
    audit.require(report['matrix_sha256']['candidate'] == matrix
        and report['feature_sources']['candidate'] == {part: path.name for part, path in sources.items()}
        and report['recipe'] == spec['recipe'], '分部候选与已筛选矩阵或配方不同')
    seal.check()
    return spec, original, layout, seal, combined


def initialize(directory):
    """Authenticate each source once before fitting; all writes remain resumable."""
    spec, rows, layout, seal, entries = reconstruct(directory, read(directory / 'proposal.json'))
    for name, value in (('spec.json', spec), ('training.json', {'rows': rows}),
                        ('base_layout.json', layout), ('feature_channel.json', spec['channel'])):
        save(directory / name, value)
    expected = digest(dict(training=spec['training_sha256'], config=spec['feature_config'], channel=spec['channel']))
    save(directory / 'features.json', dict(identity=expected, entries=entries))
    return spec, rows, entries, seal


def verify_training(directory, spec, rows, entries=None, *, complete=False):
    expected, original, layout, seal, combined = reconstruct(
        directory, read(directory / 'proposal.json'), complete=complete)
    audit.require(spec == expected and read(directory / 'spec.json') == expected
        and rows == original and read(directory / 'training.json') == {'rows': original}
        and read(directory / 'base_layout.json') == layout
        and read(directory / 'feature_channel.json') == spec['channel'], '分部训练冻结输入不符')
    checkpoint = audit.checkpoint(directory, spec, rows)['entries']
    audit.require(checkpoint == combined and (entries is None or entries == combined)
        and (not complete or entries is not None), '分部特征与已认证来源不同，禁止替换或伪造请求证明')
    seal.check()
    return seal


def proof_files(directory, spec):
    from . import identity_training_evidence as proof
    sources, specs = source(spec['proposal'])
    files = {}
    for part, study in sources.items():
        files.update(proof.proof_files(study, specs[part]))
    paths = [directory / name for name in ('proposal.json', 'spec.json', 'training.json',
        'base_layout.json', 'feature_channel.json', 'features.json', 'scorer.json', 'fit_receipt.json')]
    paths.append(Path(spec['proposal']['screening_report']))
    files.update({str(path.resolve()): sha256_file(path) for path in paths})
    return files


def dependencies(directory, spec):
    from . import identity_training_evidence as proof
    sources, specs = source(spec['proposal'])
    parents = [proof.source(item['proposal'])[0] for item in specs.values()]
    return (list(dict.fromkeys([versions.data_version_dir(spec['data_ref']),
                versions.generator_dir(spec['generator_ref']), *parents])),
            [Path(path) for path in proof_files(directory, spec)], list(proof.PACKAGES))


def complete_screen(study, baseline_study, output):
    """Reuse the selected report, binding it to the published mixed candidate."""
    spec = read(study / 'spec.json')
    audit.require(baseline_study.name == spec['proposal']['base_study'], '分部筛选基线不符')
    report = screening(spec['proposal'])
    receipt = read(study / 'fit_receipt.json')
    audit.require(receipt['matrix_sha256'] == report['matrix_sha256']['candidate'], '分部拟合矩阵与筛选不同')
    save(output / 'report.json', report)
    return report
