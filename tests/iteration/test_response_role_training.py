import copy
import hashlib
import json

import numpy as np
import pytest

from src.infrastructure import cache
from src.infrastructure.config import ConfigError, sha256_file
from src.infrastructure.storage import read_json as read, write_json as save
from src.iteration import identity_training as training
from src.iteration import identity_training_evidence as proof
from src.iteration import response_role_evidence as evidence
from src.iteration import training_evidence as audit, training_operations as operations, versions
from src.iteration.materials import validation
from src.iteration.materials.seals import RunSeal
from src.judge import corrected
from src.judge.features import response_role_features as role
from src.share import versions as shares
from tests.iteration.test_identity_training import study, stub_run
from tests.judge.test_identity_features import bundle, case, layout, pair
from tests.judge.test_identity_background_features import background_pair
from tests.judge.test_gbdt_judge import document
from tests.judge.test_response_role_features import feature_observation, role_config


@pytest.fixture(autouse=True)
def offline_clients(monkeypatch):
    monkeypatch.setattr(corrected.CodexJudgeClient, '_run',
        lambda *args, **kwargs: pytest.fail('real model calls forbidden'))
    monkeypatch.setattr(shares, 'validate_binding', lambda *args, **kwargs: None)


@pytest.fixture
def inherited_study(study, bundle, background_pair, monkeypatch):
    directory, spec, rows, entries, layout = copy.deepcopy(study)
    feature_config = dict(provider='codex_cli', model='test', reasoning_effort='low',
                          codex_cli_version='test-version')
    original_config, original_directory = bundle
    source = versions.JUDGE_ROOT / 'j-0001'
    source.mkdir(parents=True)
    assets = {name: (original_directory / name).read_bytes()
              for name in ('prompt.md', *original_config['assets'])}
    for name, value in (('source_judge.json', dict(origin='history_gbdt_v1', study='parent', arm='luna')),
                        ('learning.json', {'original_training_proof': True}),
                        ('scorer.json', document(len(layout['feature_names'])))):
        assets[name] = json.dumps(value).encode()
    for name, payload in assets.items():
        (source / name).write_bytes(payload)
    source_config = {**original_config, **role.compatible_config(role_config()),
        'feature_llm': feature_config,
        'prompt_sha256': hashlib.sha256(assets['prompt.md']).hexdigest(),
        'assets': {name: hashlib.sha256(payload).hexdigest() for name, payload in assets.items()
                   if name != 'prompt.md'}}
    save(source / 'config.json', source_config)
    save(source / 'meta.json', {})
    proposal = dict(kind=role.KIND, source_study='parent', source_arm='luna',
                    background_judge='j-0001', change='仅增加独立回复角色特征')
    parent_spec = dict(data_ref='d-0001', feature_configs={'luna': feature_config},
                       recipe={'id': 'original-recipe', **proof.RECIPE})
    parent = versions.PRIVATE / 'judge_training' / 'parent'
    save(parent / 'model_template.json', dict(
        feature_system={'context_schema': layout['context_schema']},
        final_model=dict(coefficients=[0.] * len(layout['feature_names']),
                         feature_names=layout['feature_names'])))
    monkeypatch.setattr(shares, 'root', lambda: versions.PRIVATE / 'share')
    save(shares.root() / source_config['share_ref'] / 'content' / 'knowledge.json', {})
    binding, context, files, directories = evidence.source_binding(proposal, parent_spec)
    spec.update(kind=role.KIND, proposal=proposal, feature_channel=role.CHANNEL,
                channel=role.channel_document(layout), inherited=binding,
                feature_config=feature_config, **context)
    for row in rows:
        row['blind'] = copy.deepcopy(background_pair[0])
        features = feature_observation(row['blind'])
        entries[row['case_id']].update(input_sha256=cache.digest(row), features=features,
                                     features_sha256=cache.digest(features))
    spec['training_sha256'] = cache.digest(rows)
    for name, value in (('proposal.json', proposal), ('spec.json', spec),
                        ('training.json', {'rows': rows}), ('feature_channel.json', spec['channel'])):
        save(directory / name, value)
    (directory / 'features.json').unlink()
    save(directory / 'features.json', {**audit.checkpoint(directory, spec, rows), 'entries': entries})
    return directory, spec, rows, entries, layout, parent_spec


def test_response_role_training_uses_dedicated_kind():
    assert proof.INHERITED_KIND == role.KIND == 'response_role_gbdt_v1'


def test_candidate_config_and_assets_preserve_original_conditions(inherited_study):
    directory, spec, rows, entries, layout, parent_spec = inherited_study
    before = copy.deepcopy(spec['inherited'])
    source_assets = evidence.candidate_assets(spec)
    assert 'scorer.json' not in source_assets
    assert 'inherited_source_judge.json' in source_assets
    assert 'inherited_learning.json' in source_assets
    assert 'source_judge.json' not in source_assets
    assert 'learning.json' not in source_assets
    source = versions.judge_dir(before['judge_ref'])['dir']
    for name in before['files']:
        if name != 'scorer.json':
            assert source_assets[evidence.RENAMED.get(name, name)] == (source / name).read_bytes()
    bound = {'prompt.md': before['files']['prompt.md'], 'scorer.json': 'new-scorer',
             'base_layout.json': 'original-layout', 'feature_channel.json': 'new-channel'}
    candidate = proof.candidate_config(spec, bound)
    expected = copy.deepcopy(before['config'])
    expected.update(feature_channel=role.CHANNEL, prompt_sha256=bound['prompt.md'],
                    assets={name: value for name, value in bound.items() if name != 'prompt.md'})
    assert candidate == expected
    assert spec['inherited'] == before
    candidate['background']['self_name'] = '不可传播到来源'
    assert spec['inherited'] == before


@pytest.mark.parametrize('change', ['data', 'model', 'recipe', 'dimensions', 'prior_channel', 'asset'])
def test_inheritance_rejects_other_changes(inherited_study, change):
    directory, spec, rows, entries, layout, parent_spec = inherited_study
    source = versions.judge_dir(spec['inherited']['judge_ref'])['dir']
    if change == 'data':
        parent_spec['data_ref'] = 'd-0002'
    elif change == 'model':
        parent_spec['feature_configs']['luna']['model'] = 'other'
    elif change == 'recipe':
        parent_spec['recipe']['max_depth'] = 3
    elif change == 'dimensions':
        value = read(source / 'scorer.json')
        save(source / 'scorer.json', {**value, 'dimensions': value['dimensions'] + 1})
    elif change == 'prior_channel':
        value = read(source / 'config.json')
        save(source / 'config.json', {**value, 'feature_channel': role.CHANNEL})
    else:
        (source / 'prompt.md').write_text('来源提示被更改')
    with pytest.raises(ConfigError):
        evidence.source_binding(spec['proposal'], parent_spec)


@pytest.mark.parametrize('change', ['config', 'asset', 'feature_model'])
def test_candidate_rejects_mutated_inheritance(inherited_study, change):
    directory, spec, rows, entries, layout, parent_spec = inherited_study
    source = versions.judge_dir(spec['inherited']['judge_ref'])['dir']
    if change == 'config':
        save(source / 'config.json', {**read(source / 'config.json'), 'threshold': .9})
    elif change == 'asset':
        (source / 'prompt.md').write_text('被更改')
    else:
        spec['feature_config'] = {**spec['feature_config'], 'model': 'other'}
        with pytest.raises(ConfigError, match='基础模型'):
            evidence.candidate_config(spec, {'prompt.md': 'hash'})
        return
    with pytest.raises(ConfigError, match='来源'):
        evidence.candidate_assets(spec)


def test_training_matrices_append_only_four_and_refit_original_recipe(inherited_study):
    directory, spec, rows, entries, layout, parent_spec = inherited_study
    left, right, labels = proof.matrices(rows, entries, layout, role.CHANNEL)
    dimensions = len(layout['feature_names']) + 4
    assert left.shape == right.shape == (len(rows), dimensions)
    np.testing.assert_array_equal(labels, [0, 1, 0, 1])
    np.testing.assert_array_equal(left[:, -4:], np.tile([0., 1., 0., 0.], (len(rows), 1)))
    fitted = proof._refit(proof.RECIPE, left, right, labels)
    assert fitted['dimensions'] == dimensions
    assert fitted == proof._refit(proof.RECIPE, left, right, labels)
    assert {name: value for name, value in parent_spec['recipe'].items() if name != 'id'} == proof.RECIPE


def test_tmp_only_training_and_resume_preserve_source_assets_and_pointers(monkeypatch, inherited_study):
    directory, spec, rows, entries, layout, parent_spec = inherited_study
    stub_run(monkeypatch, inherited_study[:5])
    pointers = versions.PRIVATE / 'pointers.json'
    save(pointers, {'production_judge': 'j-0001', 'iteration_judge': 'j-0001'})
    before = pointers.read_bytes()
    source = versions.judge_dir('j-0001')['dir']
    source_hashes = {name: sha256_file(source / name) for name in
                     ('config.json', *spec['inherited']['files'])}
    reference = training.run(directory, 1)
    target = versions.judge_dir(reference)
    assert target['config']['feature_channel'] == role.CHANNEL
    for name in role.OWNERSHIP:
        assert target['config'][name] == spec['inherited']['config'][name]
    assert target['config']['background'] == spec['inherited']['config']['background']
    for name, payload in evidence.candidate_assets(spec).items():
        assert (target['dir'] / name).read_bytes() == payload
    assert training.run(directory, 1) == reference
    assert pointers.read_bytes() == before
    assert source_hashes == {name: sha256_file(source / name) for name in source_hashes}
    assert read(directory / 'fit_receipt.json')['evaluation_used_for_fit'] is False


def test_resume_extracts_only_missing_rows(monkeypatch, inherited_study):
    directory, spec, rows, entries, layout, parent_spec = inherited_study
    checkpoint = read(directory / 'features.json')
    missing = rows[-1]['case_id']
    checkpoint['entries'].pop(missing)
    previous = copy.deepcopy(checkpoint['entries'])
    save(directory / 'features.json', checkpoint)
    monkeypatch.setattr(validation, 'verify_training', lambda *args, **kwargs: RunSeal())
    monkeypatch.setattr(operations, 'CodexJudgeClient', lambda config: object())
    calls = []
    def extract(client, blind, guard):
        calls.append(copy.deepcopy(blind))
        return feature_observation(blind)
    monkeypatch.setattr(role, 'extract', extract)
    assert operations.train_features(directory, spec, rows, 1, 0)
    assert operations.train_features(directory, spec, rows, 1, 0)
    assert len(calls) == 1
    completed = read(directory / 'features.json')['entries']
    assert {name: entry for name, entry in completed.items() if name != missing} == previous
    assert completed[missing]['features'] == feature_observation(rows[-1]['blind'])


def actual_events(blind, features, config):
    events = []
    for name, part in role.request_parts(blind, features).items():
        events.append(dict(kind='feature_part', request={'part': name}, status='ok',
                           response={'parsed': part['expected']}))
        if part['developer'] is not None:
            events.append(dict(kind='judge_instructions', data=part['developer']))
        events.append(dict(kind='codex', status='ok', request=dict(
            prompt=part['prompt'], schema=part['schema'], config=copy.deepcopy(config)),
            response={'text': json.dumps(part['expected'])}))
    return events


def verify_request(inherited_study, events, *, round_index=0):
    directory, spec, rows, entries, layout, parent_spec = inherited_study
    row = rows[0]
    features = entries[row['case_id']]['features']
    verifier = audit.Evidence()
    try:
        verifier.feature_request(dict(round=round_index, events=events), row['case_id'], row['blind'],
                                 features, spec['feature_config'], channel=role.CHANNEL)
        assert verifier.counts['feature_requests_verified'] == 1
    finally:
        verifier.store.db.close()


def test_independent_actual_evidence_and_failed_parse_before_success(inherited_study):
    directory, spec, rows, entries, layout, parent_spec = inherited_study
    row = rows[0]
    events = actual_events(row['blind'], entries[row['case_id']]['features'], spec['feature_config'])
    failed = copy.deepcopy(events[-1])
    failed['response']['text'] = '{invalid json'
    events.insert(-1, failed)
    verify_request(inherited_study, events)


@pytest.mark.parametrize('change', ['missing_role', 'base_instruction', 'role_instruction',
    'instruction_after_request', 'prompt', 'schema', 'config', 'output', 'part_order', 'marker_output'])
def test_request_proof_rejects_changed_or_missing_independent_evidence(inherited_study, change):
    directory, spec, rows, entries, layout, parent_spec = inherited_study
    row = rows[0]
    events = actual_events(row['blind'], entries[row['case_id']]['features'], spec['feature_config'])
    if change == 'missing_role':
        events = events[:2]
    elif change == 'base_instruction':
        events.insert(1, copy.deepcopy(events[3]))
    elif change == 'role_instruction':
        events[3]['data'] = {'role': 'developer', 'content': '不同身份'}
    elif change == 'instruction_after_request':
        events[3], events[4] = events[4], events[3]
    elif change in ('prompt', 'schema', 'config'):
        events[-1]['request'][change] = 'changed'
    elif change == 'output':
        output = json.loads(events[-1]['response']['text'])
        output['option_A']['reason'] = '不同的实际抽取输出'
        events[-1]['response']['text'] = json.dumps(output)
    elif change == 'part_order':
        events = events[2:] + events[:2]
    else:
        events[2]['response'] = {'parsed': {}}
    with pytest.raises(ConfigError):
        verify_request(inherited_study, events)


def cached_events(inherited_study, *, change=None):
    directory, spec, rows, entries, layout, parent_spec = inherited_study
    row = rows[0]
    features = entries[row['case_id']]['features']
    store = cache.get_store(versions.PRIVATE / '.cache')
    events = []
    for name, part in role.request_parts(row['blind'], features).items():
        events.append(dict(kind='feature_part', request={'part': name}, status='ok',
                           response={'parsed': part['expected']}))
        if part['developer'] is not None:
            events.append(dict(kind='judge_instructions', data=part['developer']))
        client = copy.deepcopy(spec['feature_config'])
        if part['developer'] is not None:
            client['judge_instructions'] = part['developer']
        identity = dict(client=client, prompt=part['prompt'], schema=part['schema'])
        context = dict(dataset='training', experiment_id=directory.name, case_id=row['case_id'],
                       round=0, sample_epoch=0, epoch=0)
        if name == 'response_role':
            if change == 'case':
                context['case_id'] = 'foreign-case'
            elif change == 'round':
                context['round'] = 1
            elif change == 'model':
                client['model'] = 'foreign-model'
            elif change == 'instructions':
                client.pop('judge_instructions')
            elif change == 'schema':
                identity['schema'] = {'type': 'string'}
        key = cache.memo_key('llm_request', identity, context)
        store.remember(key, 'llm_request', identity, context, lambda: json.dumps(part['expected']))
        events.append(dict(kind='cache_hit', data={'key': key, 'layer': 'llm_request'}))
    return events


def test_both_parts_may_reuse_only_their_exact_original_cache_identity(inherited_study):
    verify_request(inherited_study, cached_events(inherited_study))


@pytest.mark.parametrize('change', ['case', 'round', 'model', 'instructions', 'schema'])
def test_cache_proof_rejects_foreign_inputs_or_independent_round(inherited_study, change):
    events = cached_events(inherited_study, change=change)
    with pytest.raises(ConfigError):
        verify_request(inherited_study, events)

