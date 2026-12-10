import copy
import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from src.infrastructure.cache import digest
from src.infrastructure.config import ConfigError, sha256_file
from src.infrastructure.storage import read_json as read, write_json as save
from src.iteration import identity_training as training, identity_training_evidence as proof
from src.iteration import training_evidence as audit, training_operations as operations
from src.iteration import training_selection, versions
from src.iteration.materials import validation
from src.iteration.materials.seals import RunSeal
from src.judge import background, corrected
from src.judge.features import identity_background_features as joint
from src.judge.scoring import identity_bindings
from src.share import versions as shares
from test_identity_background_features import background_pair, identity_config
from test_identity_features import bundle, case, layout, pair
from test_identity_refined_features import observations
from test_identity_training import study, stub_run


@pytest.fixture
def background_study(study, background_pair, identity_config):
    directory, spec, rows, entries, layout = copy.deepcopy(study)
    share_source = versions.PRIVATE / 'share-source'
    save(share_source / 'knowledge.json', {})
    context = {**identity_config, **shares.binding(shares.create(share_source))}
    spec.update(kind=proof.BACKGROUND_KIND, feature_channel=joint.CHANNEL,
                channel=joint.channel_document(layout),
                **{key: context[key] for key in proof.BACKGROUND_FIELDS})
    spec['proposal'].update(kind=proof.BACKGROUND_KIND, background_judge='j-0099')
    for row in rows:
        row['blind']['background'] = background_pair[0]['background']
        features = observations(row['blind'])
        entries[row['case_id']].update(input_sha256=digest(row), features=features,
                                      features_sha256=digest(features))
    spec['training_sha256'] = digest(rows)
    for name, value in (('proposal.json', spec['proposal']), ('spec.json', spec),
        ('training.json', {'rows': rows}), ('feature_channel.json', spec['channel'])):
        save(directory / name, value)
    (directory / 'features.json').unlink()
    save(directory / 'features.json', {**audit.checkpoint(directory, spec, rows), 'entries': entries})
    return directory, spec, rows, entries, layout


def test_training_reuses_certified_channel_without_rewriting_evidence(background_study, monkeypatch):
    directory, spec, rows, entries, layout = background_study
    expected = copy.deepcopy(spec)
    expected['channel']['code']['judge/background.py'] = 'compatible-current-code'
    files = [directory / name for name in ('spec.json', 'training.json', 'feature_channel.json')]
    before = {path: path.read_bytes() for path in files}
    monkeypatch.setattr(proof, 'reconstruct', lambda *args, **kwargs:
        (copy.deepcopy(expected), rows, layout, RunSeal(files=files)))
    monkeypatch.setattr(identity_bindings, 'TRANSITIONS', frozenset({
        (joint.CHANNEL, digest(spec['channel']['code']), digest(expected['channel']['code']))}))
    proof.verify_training(directory, spec, rows)
    assert before == {path: path.read_bytes() for path in files}
    expected['recipe'] = {'changed': True}
    with pytest.raises(ConfigError, match='配方'):
        proof.verify_training(directory, spec, rows)
    expected.pop('recipe')
    expected['channel']['code']['unknown.py'] = 'unreviewed'
    with pytest.raises(ConfigError, match='未认证'):
        proof.verify_training(directory, spec, rows)


def test_background_binding_copies_only_materials_not_old_override(study, identity_config, monkeypatch):
    directory, spec, rows, entries, layout = study
    source = versions.PRIVATE / 'source-judge'
    share_root = versions.PRIVATE / 'share'
    source_config = {**identity_config, 'ownership_correction': {'enabled': True},
                     'ownership_output': {'enabled': True}, 'scorer_file': 'old.json'}
    save(source / 'config.json', source_config)
    save(share_root / 's-test' / 'content' / 'knowledge.json', {})
    monkeypatch.setattr(versions, 'judge_dir', lambda ref: dict(config=source_config, dir=source))
    monkeypatch.setattr(shares, 'root', lambda: share_root)
    value = {**spec['proposal'], 'kind': proof.BACKGROUND_KIND, 'background_judge': 'j-0099'}
    assert proof.proposal(value) == value
    context, inputs, directories = proof.background_binding(value, dict(data_ref='d-0001'))
    assert context == {key: identity_config[key] for key in proof.BACKGROUND_FIELDS}
    assert inputs == [source / 'config.json', share_root / 's-test' / 'content' / 'knowledge.json']
    assert directories == [share_root / 's-test']
    with pytest.raises(ConfigError):
        proof.background_binding(value, dict(data_ref='d-0002'))
    with pytest.raises(ConfigError):
        proof.proposal({**value, 'background_judge': '../j-0099'})
    with pytest.raises(ConfigError):
        proof.proposal({**value, 'kind': proof.KIND})


def test_background_run_single_gbdt_without_production_pointer_change(background_study, monkeypatch):
    stub_run(monkeypatch, background_study)
    directory, spec, rows, entries, layout = background_study
    pointers = versions.PRIVATE / 'pointers.json'
    save(pointers, {'production_judge': 'j-0018'})
    before = pointers.read_bytes()
    ref = training.run(directory, 1)
    target = versions.judge_dir(ref)
    config = target['config']
    assert config['feature_channel'] == joint.CHANNEL
    assert config['decision_policy'] == 'gbdt_only'
    assert all(config[key] == spec[key] for key in proof.BACKGROUND_FIELDS)
    assert not any(key.startswith('ownership_') for key in config)
    assert 'llm' not in config
    assert read(target['dir'] / 'scorer.json')['dimensions'] == 385
    assert (target['dir'] / 'prompt.md').read_text() == joint.prompt_template()
    assert training.run(directory, 1) == ref
    assert pointers.read_bytes() == before


def test_background_resume_extracts_only_missing_new_channel_rows(background_study, monkeypatch):
    directory, spec, rows, entries, layout = background_study
    value = read(directory / 'features.json')
    value['entries'].pop(rows[-1]['case_id'])
    save(directory / 'features.json', value)
    monkeypatch.setattr(validation, 'verify_training', lambda *args, **kwargs: RunSeal())
    monkeypatch.setattr(operations, 'CodexJudgeClient', lambda config: object())
    calls = []
    def extract(client, blind, guard):
        calls.append(blind)
        assert blind['background']['self_identity']['name'] == '阿禾'
        return observations(blind)
    monkeypatch.setattr(joint, 'extract', extract)
    assert operations.train_features(directory, spec, rows, 1, 0)
    assert operations.train_features(directory, spec, rows, 1, 0)
    assert len(calls) == 1
    assert read(directory / 'features.json')['entries'][rows[0]['case_id']] == entries[rows[0]['case_id']]
    changed = copy.deepcopy(spec)
    changed['channel']['channel'] = 'identity_joint_v2'
    with pytest.raises(ConfigError):
        audit.checkpoint(directory, changed, rows)


def test_reconstruction_reuses_approved_selection_and_original_rendered_cases(
        study, identity_config, background_pair, case, monkeypatch):
    directory, spec, rows, entries, layout = study
    parent = versions.PRIVATE / 'judge_training' / 'parent'
    data = versions.PRIVATE / 'data'
    generator = versions.PRIVATE / 'generator'
    data.mkdir()
    generator.mkdir()
    cases = [{**copy.deepcopy(case), 'case_id': f'row-{index}'} for index in range(4)]
    parent_spec = dict(kind='history_gbdt_training', data_ref='d-0001', generator_ref='g-0001',
        information_end=1, training_total=len(cases), inputs={},
        feature_configs={'inherited': spec['feature_config']})
    save(parent / 'spec.json', parent_spec)
    save(parent / 'source_audit.json', {'training_information_end': 1})
    save(parent / 'sources.json', {'train': cases})
    generated = dict(identity=digest(parent_spec), entries={item['case_id']:
        dict(status='ok', input_sha256=digest(item), replies=['九点'],
             output_sha256=digest(['九点'])) for item in cases})
    generated['entries'][cases[-1]['case_id']].update(status='failed', error='declined')
    save(parent / 'generations.json', generated)
    accepted = training_selection._value(parent, parent_spec, cases, generated,
        [cases[-1]['case_id']], 'explicitly approved existing valid pairs')
    save(parent / training_selection.FILENAME, accepted)
    source_config = versions.PRIVATE / 'source-config.json'
    save(source_config, identity_config)
    wiki_file = versions.PRIVATE / 'share' / 'knowledge.json'
    save(wiki_file, {})
    context = {key: identity_config[key] for key in proof.BACKGROUND_FIELDS}
    monkeypatch.setattr(proof, 'background_binding',
        lambda *args: (context, [source_config, wiki_file], [wiki_file.parent]))
    monkeypatch.setattr(versions, 'data_version_dir', lambda ref: data)
    monkeypatch.setattr(versions, 'generator_dir', lambda ref: generator)
    monkeypatch.setattr(shares, 'require_runtime', lambda *args, **kwargs: None)
    monkeypatch.setattr(audit, 'verified_input_paths', lambda value: [])
    monkeypatch.setattr(audit, 'sources', lambda *args: {'train': cases})
    monkeypatch.setattr(audit, 'lines', lambda path: [])
    monkeypatch.setattr(audit, 'generation_cache', lambda *args: nullcontext())
    monkeypatch.setattr(audit, 'generations', lambda *args: generated['entries'])
    monkeypatch.setattr(proof, 'base_layout', lambda target: layout)
    queries = []
    monkeypatch.setattr(background, 'Background', lambda config:
        SimpleNamespace(check=lambda: None,
            query=lambda original: queries.append(original) or background_pair[0]['background']))
    value = dict(kind=proof.BACKGROUND_KIND, source_study='parent', source_arm='inherited',
                 background_judge='j-0099', change='background input for learned features')
    assert proof.source(value) == (parent, parent_spec)
    result, reconstructed, _, seal = proof.reconstruct(directory, value,
        SimpleNamespace(document=read))
    expected = audit.training_rows(cases, generated, config=context)
    assert [row['case_id'] for row in reconstructed] == accepted['training_case_ids']
    assert [row['human_option'] for row in reconstructed] == [row['human_option'] for row in expected]
    assert [row['blind']['context_original'] for row in reconstructed] == [
        row['blind']['context_original'] for row in expected]
    assert any('<speaker_roster' in fragment for fragment in reconstructed[0]['blind']['context_original'])
    assert queries == cases[:-1]
    assert all(row['blind']['background'] == background_pair[0]['background'] for row in reconstructed)
    assert result['training_total'] == 3
    assert result['background_source_sha256'] == sha256_file(source_config)
    assert result['training_sha256'] == digest(reconstructed)
    assert all(result[key] == context[key] for key in proof.BACKGROUND_FIELDS)
    seal.check()
    with pytest.raises(ConfigError):
        training_selection.require_rows(parent, parent_spec, list(reversed(reconstructed)))
    (parent / training_selection.FILENAME).unlink()
    with pytest.raises(ConfigError, match='unapproved partial'):
        proof.reconstruct(directory, value, SimpleNamespace(document=read))


def test_background_trace_cannot_reuse_old_channel_evidence(background_study):
    directory, spec, rows, entries, layout = background_study
    row = rows[0]
    features = entries[row['case_id']]['features']
    operation = dict(round=0, events=[dict(kind='judge_instructions',
        data=dict(role='developer', content=joint.developer_for(row['blind']))),
        dict(kind='codex', status='ok',
        request=dict(prompt=joint.prompt_for(row['blind']), schema=joint.response_schema(row['blind']),
                     config=spec['feature_config']), response=dict(text=json.dumps(features)))])
    evidence = audit.Evidence()
    try:
        evidence.feature_request(operation, row['case_id'], row['blind'], features,
                                 spec['feature_config'], channel=joint.CHANNEL)
        changed = copy.deepcopy(row['blind'])
        changed['background']['self_identity']['name'] = '小乙'
        with pytest.raises(ConfigError):
            evidence.feature_request(operation, row['case_id'], changed, features,
                                     spec['feature_config'], channel=joint.CHANNEL)
    finally:
        evidence.store.db.close()


@pytest.mark.parametrize('change', ['missing', 'role', 'content'])
def test_background_trace_requires_exact_instruction_evidence(background_study, change):
    directory, spec, rows, entries, layout = background_study
    row = rows[0]
    features = entries[row['case_id']]['features']
    instructions = dict(role='developer', content=joint.developer_for(row['blind']))
    if change == 'role':
        instructions['role'] = 'user'
    elif change == 'content':
        instructions['content'] += 'changed'
    events = [] if change == 'missing' else [dict(kind='judge_instructions', data=instructions)]
    events.append(dict(kind='codex', status='ok',
        request=dict(prompt=joint.prompt_for(row['blind']), schema=joint.response_schema(row['blind']),
                     config=spec['feature_config']), response=dict(text=json.dumps(features))))
    evidence = audit.Evidence()
    try:
        with pytest.raises(ConfigError, match='instruction role/content evidence'):
            evidence.feature_request(dict(round=0, events=events), row['case_id'], row['blind'],
                                     features, spec['feature_config'], channel=joint.CHANNEL)
    finally:
        evidence.store.db.close()


@pytest.mark.parametrize('change', [None, 'missing', 'role', 'content'])
def test_background_cached_features_require_instruction_identity(background_study, monkeypatch, change):
    directory, spec, rows, entries, layout = background_study
    row = rows[0]
    features = entries[row['case_id']]['features']
    instructions = dict(role='developer', content=joint.developer_for(row['blind']))
    config = dict(reasoning_effort='low', codex_cli_version='0.144.1', **spec['feature_config'])
    client = {**config, 'judge_instructions': copy.deepcopy(instructions)}
    if change == 'missing':
        client.pop('judge_instructions')
    elif change == 'role':
        client['judge_instructions']['role'] = 'user'
    elif change == 'content':
        client['judge_instructions']['content'] += 'changed'
    entry = dict(layer='llm_request', identity=dict(client=client,
        prompt=joint.prompt_for(row['blind']), schema=joint.response_schema(row['blind'])),
        value=json.dumps(features))
    operation = dict(round=0, events=[dict(kind='judge_instructions', data=instructions)])
    evidence = audit.Evidence()
    monkeypatch.setattr(evidence, 'entries', lambda *args: [entry])
    try:
        if change is None:
            evidence.feature_request(operation, row['case_id'], row['blind'], features,
                                     config, channel=joint.CHANNEL)
        else:
            with pytest.raises(ConfigError, match='cached feature instruction'):
                evidence.feature_request(operation, row['case_id'], row['blind'], features,
                                         config, channel=joint.CHANNEL)
    finally:
        evidence.store.db.close()


def test_joint_preflight_uses_representative_subset_and_full_checkpoint(background_study, monkeypatch):
    directory, spec, source_rows, entries, layout = background_study
    rows = [copy.deepcopy(source_rows[0]) for _ in range(12)]
    for index, row in enumerate(rows):
        row['case_id'] = str(index)
        row['blind']['relationship'] = 'private' if index >= 9 else 'group'
        row['blind']['context_original'] = ['x' * (index + 1)]
    spec['training_sha256'] = digest(rows)
    save(directory / 'spec.json', spec)
    save(directory / 'training.json', {'rows': rows})
    (directory / 'features.json').unlink()
    monkeypatch.setattr(validation, 'verify_training', lambda *args, **kwargs: RunSeal())
    monkeypatch.setattr(operations, 'CodexJudgeClient', lambda config: object())
    calls = []
    def extract(client, blind, guard):
        calls.append(blind)
        return observations(blind)
    monkeypatch.setattr(joint, 'extract', extract)
    training.run(directory, 2, preflight_only=True)
    state = read(directory / 'state.json')
    report = read(directory / state['report'])
    assert state['phase'] == 'preflight_complete'
    assert report['status'] == 'passed'
    assert report['training_total'] == 12
    assert report['case_ids'][:4] == ['0', '8', '9', '11']
    assert len(calls) == len(report['case_ids']) == 8
    assert set(read(directory / 'features.json')['entries']) == set(report['case_ids'])
    assert not (directory / 'scorer.json').exists()
    assert not (directory / 'candidate.json').exists()
    assert [row['case_id'] for row in read(directory / 'training.json')['rows']] == [str(index) for index in range(12)]
    assert operations.train_features(directory, spec, rows, 2, 0)
    assert len(calls) == 12


def test_joint_preflight_does_not_accept_failed_selected_rows(background_study, monkeypatch):
    directory, spec, rows, entries, layout = background_study
    value = read(directory / 'features.json')
    value['entries'].pop(rows[-1]['case_id'])
    save(directory / 'features.json', value)
    monkeypatch.setattr(operations, 'train_features', lambda *args, **kwargs: False)
    with pytest.raises(ConfigError, match='preflight incomplete'):
        training.run(directory, 1, preflight_only=True)
    report = read(next(directory.glob('preflight-*.json')))
    assert report['status'] == 'incomplete'
    assert not (directory / 'candidate.json').exists()
