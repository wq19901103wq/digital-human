import copy
import json

import numpy as np
import pytest

from src.infrastructure import cache
from src.infrastructure.config import ConfigError
from src.infrastructure.storage import read_json as read, write_json as save
from src.iteration import identity_training as training, identity_training_evidence as proof
from src.iteration import training_evidence as audit, versions
from src.iteration import utterance_attribution_evidence as evidence
from src.judge.features import response_role_features as role, utterance_attribution_features as utterance
from tests.iteration.test_identity_training import study, stub_run
from tests.iteration.test_response_role_training import inherited_study, offline_clients
from tests.judge.test_identity_features import bundle, case, layout, pair
from tests.judge.test_identity_background_features import background_pair
from tests.judge.test_utterance_attribution_features import observations


@pytest.fixture
def additive_study(monkeypatch, inherited_study):
    return prepare_additive(monkeypatch, inherited_study, utterance, evidence)


def prepare_additive(monkeypatch, inherited_study, channel, channel_evidence):
    directory, spec, rows, entries, layout, parent_spec = inherited_study
    spec['recipe'] = proof.RECIPE
    save(directory / 'spec.json', spec)
    stub_run(monkeypatch, inherited_study[:5])
    source_ref = training.run(directory, 1)
    proposal = dict(kind=channel.KIND, source_study='parent', source_arm='luna',
                    background_judge=source_ref, change='只增加独立观察，由GBDT单独预测')
    binding, context, files, directories = channel_evidence.source_binding(proposal, parent_spec)
    target = directory.parent / channel.CHANNEL
    target.mkdir()
    new_spec = {**spec, **context, 'kind': channel.KIND, 'proposal': proposal,
                'feature_channel': channel.CHANNEL, 'channel': channel.channel_document(layout),
                'inherited': binding}
    for name in role.OWNERSHIP:
        new_spec.pop(name, None)
    new_entries = copy.deepcopy(entries)
    for row in rows:
        value = observations(row['blind'])
        if channel is not utterance:
            value.pop('utterance_attribution')
            value['wiki_conflict'] = {option: {'claims': []} for option in ('option_A', 'option_B')}
        new_entries[row['case_id']].update(features=value, features_sha256=cache.digest(value))
    for name, value in (('proposal.json', proposal), ('spec.json', new_spec),
                        ('training.json', {'rows': rows}), ('base_layout.json', layout),
                        ('feature_channel.json', new_spec['channel'])):
        save(target / name, value)
    save(target / 'features.json', {**audit.checkpoint(target, new_spec, rows), 'entries': new_entries})
    for entry in new_entries.values():
        save(target / 'traces' / (entry['trace_ref'] + '.json'), {'status': 'ok'})
    return target, new_spec, rows, new_entries, layout, parent_spec


def test_inherits_exact_role_training_but_no_override_or_old_model_assets(additive_study):
    directory, spec, rows, entries, layout, parent_spec = additive_study
    assert proof.proposal(spec['proposal']) == spec['proposal']
    before = copy.deepcopy(spec['inherited'])
    config = proof.candidate_config(spec, {'prompt.md': 'prompt', 'scorer.json': 'scorer'})
    assert config['feature_channel'] == utterance.CHANNEL
    assert config['background'] == before['config']['background']
    assert config['feature_llm'] == before['config']['feature_llm']
    assert not any(name.startswith('ownership_') for name in config)
    assert 'llm' not in config
    assert evidence.candidate_assets(spec) == {'prompt.md': utterance.prompt_template().encode()}
    assert spec['inherited'] == before


@pytest.mark.parametrize('change', ['source_arm', 'data', 'model', 'recipe', 'dimensions', 'layout', 'asset'])
def test_source_binding_rejects_changed_training_or_source(additive_study, change):
    directory, spec, rows, entries, layout, parent_spec = additive_study
    proposal = copy.deepcopy(spec['proposal'])
    source = versions.judge_dir(proposal['background_judge'])['dir']
    # This synthetic candidate was finalized read-only; allow the deliberate
    # corruption below so the test exercises the provenance check itself.
    if change in ('dimensions', 'layout', 'asset'):
        source.chmod(0o755)
        (source / 'prompt.md').chmod(0o644)
    if change == 'source_arm':
        proposal['source_arm'] = 'foreign'
    elif change == 'data':
        parent_spec['data_ref'] = 'd-9999'
    elif change == 'model':
        parent_spec['feature_configs']['luna']['model'] = 'foreign'
    elif change == 'recipe':
        parent_spec['recipe']['max_depth'] = 8
    elif change == 'dimensions':
        scorer = read(source / 'scorer.json')
        save(source / 'scorer.json', {**scorer, 'dimensions': scorer['dimensions'] + 1})
    elif change == 'layout':
        saved = read(source / 'base_layout.json')
        saved['feature_names'].reverse()
        save(source / 'base_layout.json', saved)
    else:
        (source / 'prompt.md').write_text('changed')
    with pytest.raises(ConfigError):
        evidence.source_binding(proposal, parent_spec)


def test_fit_resume_and_candidate_leave_existing_pointer_unchanged(monkeypatch, additive_study):
    directory, spec, rows, entries, layout, parent_spec = additive_study
    stub_run(monkeypatch, additive_study[:5])
    pointer = versions.PRIVATE / 'pointers.json'
    save(pointer, dict(production_judge=spec['proposal']['background_judge']))
    before = pointer.read_bytes()
    left, right, labels = proof.matrices(rows, entries, layout, utterance.CHANNEL)
    assert left.shape == right.shape == (4, len(layout['feature_names']) + 12)
    np.testing.assert_array_equal(left[:, -8:], np.tile([1, 0, 0, 0, 0, 0, 0, 0], (4, 1)))
    ref = training.run(directory, 1)
    assert training.run(directory, 1) == ref
    assert pointer.read_bytes() == before
    target = versions.judge_dir(ref)
    assert target['config']['feature_channel'] == utterance.CHANNEL
    assert not any(name.startswith('ownership_') for name in target['config'])
    assert read(directory / 'fit_receipt.json')['evaluation_used_for_fit'] is False


def request_events(spec, row, features, *, cached=False, channel=utterance):
    events = []
    for name, part in channel.request_parts(row['blind'], features).items():
        events.append(dict(kind='feature_part', request={'part': name}, status='ok',
                           response={'parsed': part['expected']}))
        if part['developer'] is not None:
            events.append(dict(kind='judge_instructions', data=part['developer']))
        if cached:
            client = copy.deepcopy(spec['feature_config'])
            if part['developer']:
                client['judge_instructions'] = part['developer']
            identity = dict(prompt=part['prompt'], schema=part['schema'], client=client)
            context = dict(dataset='training', experiment_id='prior-study', case_id=row['case_id'],
                           round=0, sample_epoch=0, epoch=0)
            key = cache.memo_key('llm_request', identity, context)
            cache.get_store(versions.PRIVATE / '.cache').remember(
                key, 'llm_request', identity, context, lambda: json.dumps(part['expected']))
            events.append(dict(kind='cache_hit', data=dict(key=key, layer='llm_request')))
        else:
            events.append(dict(kind='codex', status='ok', request=dict(
                prompt=part['prompt'], schema=part['schema'], config=copy.deepcopy(spec['feature_config'])),
                response={'text': json.dumps(part['expected'])}))
    return events


def verify(spec, row, features, events, *, channel=utterance):
    verifier = audit.Evidence()
    try:
        verifier.feature_request(dict(round=0, events=events), row['case_id'], row['blind'],
                                 features, spec['feature_config'], channel=channel.CHANNEL)
        assert verifier.counts['feature_requests_verified'] == 1
    finally:
        verifier.store.db.close()


@pytest.mark.parametrize('cached', [False, True])
def test_three_independent_request_proofs_support_exact_cache_reuse(additive_study, cached):
    directory, spec, rows, entries, layout, parent_spec = additive_study
    row = rows[0]
    features = entries[row['case_id']]['features']
    verify(spec, row, features, request_events(spec, row, features, cached=cached))


@pytest.mark.parametrize('change', ['missing_new', 'wrong_prompt', 'wrong_instruction', 'foreign_cache'])
def test_new_part_cannot_reuse_old_or_foreign_evidence(additive_study, change):
    directory, spec, rows, entries, layout, parent_spec = additive_study
    row = rows[0]
    features = entries[row['case_id']]['features']
    events = request_events(spec, row, features, cached=change == 'foreign_cache')
    if change == 'missing_new':
        events = events[:-3]
    elif change == 'wrong_prompt':
        events[-1]['request']['prompt'] = role.prompt_for(row['blind'])
    elif change == 'wrong_instruction':
        events[-2]['data'] = {'role': 'developer', 'content': 'different identity'}
    else:
        events[-1]['data'] = copy.deepcopy(events[1]['data'])
    with pytest.raises(ConfigError):
        verify(spec, row, features, events)
