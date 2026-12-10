"""Certified source parts compose once; mismatches fail before publication."""
from copy import deepcopy

import pytest

from src.infrastructure.cache import digest
from src.infrastructure.config import ConfigError
from src.infrastructure.storage import read_json, write_json
from src.judge import corrected_v1 as base_runtime
from src.iteration import ownership_parts_evidence as parts, identity_training_evidence as proof
from src.iteration import training_evidence as audit, versions
from tests.judge.test_identity_features import case, pair, layout
from tests.judge.test_ownership_factor_features import channel, observations
from tests.judge.test_ownership_semantic_factors import blind


@pytest.fixture
def composed(tmp_path, monkeypatch, channel, blind, layout, pair):
    monkeypatch.setattr(versions, 'PRIVATE', tmp_path)
    rows = [dict(case_id='c', blind=blind, human_option='A', metadata=pair[1])]
    spec = dict(kind=proof.FACTOR_KIND, proposal=dict(source_study='parent', source_arm='inherited',
        feature_examples='/examples', feature_examples_sha256='examples'), feature_config=dict(model='luna'),
        training_sha256=digest(rows), feature_channel=channel.document, channel=channel.channel_document(layout),
        recipe=proof.RECIPE)
    sources, entries = {}, {}
    for part, name in zip(parts.PARTS, ('luna', 'sol')):
        study = tmp_path / 'judge_training' / name
        sources[part] = study
        item = deepcopy(spec)
        item['feature_config']['model'] = name
        value = observations(blind)
        if name == 'sol':
            value['base']['option_A'][base_runtime.BOOLEAN_FIELDS[0]] = True
        entries[part] = {'c': dict(status='ok', input_sha256=digest(rows[0]), features=value,
                                  features_sha256=digest(value), trace_ref=name + '.json')}
        identity = digest(dict(training=item['training_sha256'], config=item['feature_config'], channel=item['channel']))
        for filename, document in (('spec', item), ('training', {'rows': rows}), ('base_layout', layout),
                                  ('features', dict(identity=identity, entries=entries[part]))):
            write_json(study / (filename + '.json'), document)
    verified = []
    monkeypatch.setattr(proof, 'proof_files', lambda study, spec:
                        {str(study / 'spec.json'): 'delegated'})
    monkeypatch.setattr(proof, 'verify_training', lambda study, *a, **kw:
                        verified.append((study.name, kw)))
    report = dict(outcome='ready_for_formal_candidate', recipe=proof.RECIPE,
                  feature_sources={'candidate': {part: study.name for part, study in sources.items()}})
    combined = parts.compose(rows, entries, sources)
    from src.judge.features.ownership_parts_features import CHANNEL
    binding = dict(channel=CHANNEL, examples=channel.document['examples'])
    left, right, labels = proof.matrices(rows, combined, layout, binding)
    report['matrix_sha256'] = {'candidate': digest(dict(case_ids=['c'], left=left.tolist(),
        right=right.tolist(), labels=labels.tolist()))}
    monkeypatch.setattr(parts, 'screening', lambda value: report)
    directory = tmp_path / 'judge_training' / 'mixed'
    value = dict(kind=parts.KIND, base_study='luna', ownership_study='sol',
                 screening_report=str(tmp_path / 'report.json'), screening_sha256='report', change='parts')
    write_json(tmp_path / 'report.json', report)
    write_json(directory / 'proposal.json', value)
    return directory, value, report, verified, combined


def test_initialize_and_resume_delegate_both_sources_without_fake_traces(composed):
    directory, value, report, verified, combined = composed
    spec, rows, entries, _ = parts.initialize(directory)
    assert entries == combined and 'trace_ref' not in entries['c']
    assert entries['c']['source_parts']['base']['study'] == 'luna'
    assert entries['c']['source_parts']['ownership_factors']['study'] == 'sol'
    assert spec['feature_config'] == dict(base=dict(model='luna'), ownership_factors=dict(model='sol'))
    assert audit.checkpoint(directory, spec, rows)['entries'] == entries
    assert parts.initialize(directory)[:3] == (spec, rows, entries)
    parts.verify_training(directory, spec, rows, entries, complete=True)
    assert verified == [('luna', {'complete': True}), ('sol', {'complete': True})] * 3
    damaged = read_json(directory / 'features.json')
    damaged['entries']['c']['source_parts']['base']['study'] = 'sol'
    write_json(directory / 'features.json', damaged)
    with pytest.raises(ConfigError, match='认证来源'):
        parts.verify_training(directory, spec, rows, complete=True)


@pytest.mark.parametrize('mismatch', ['matrix', 'recipe', 'source'])
def test_different_selected_matrix_or_source_conditions_rejected(composed, mismatch):
    directory, value, report, verified, _ = composed
    if mismatch == 'source':
        path = directory.parent / 'sol' / 'spec.json'
        spec = read_json(path)
        spec['feature_config']['reasoning_effort'] = 'high'
        write_json(path, spec)
    elif mismatch == 'recipe':
        report['recipe'] = {**report['recipe'], 'max_depth': 3}
    else:
        report['matrix_sha256']['candidate'] = 'different'
    with pytest.raises(ConfigError, match='来源必须|已筛选矩阵'):
        parts.initialize(directory)
    assert not (directory / 'spec.json').exists()
