import copy
import json

import numpy as np
import pytest

from src.infrastructure.cache import digest
from src.infrastructure.config import ConfigError
from src.infrastructure.storage import read_json as read, write_json as save
from src.iteration import identity_training as training, identity_training_evidence as proof
from src.iteration import training_evidence as audit, training_operations as operations, versions
from src.iteration.materials import validation
from src.iteration.materials.seals import RunSeal
from src.judge.features import identity_ownership_features as joint
from src.judge.features import identity_features as previous
from src.judge.gbdt import GBDTScorer
from test_identity_features import bundle, case, layout, pair
from test_identity_ownership_features import observations
from test_identity_training import study, stub_run


@pytest.fixture
def ownership_study(study):
    directory, spec, rows, entries, layout = copy.deepcopy(study)
    spec.update(kind='identity_ownership_gbdt_v1', feature_channel=joint.CHANNEL,
                channel=joint.channel_document(layout))
    spec['proposal']['kind'] = spec['kind']
    for row in rows:
        value = observations(row['blind'])
        for option in ('A', 'B'):
            value['identity'][f'option_{option}']['experience_domain']['state'] = (
                'shared' if option == row['human_option'] else 'personal')
        entries[row['case_id']].update(features=value, features_sha256=digest(value))
    for name, value in (('proposal.json', spec['proposal']), ('spec.json', spec),
                        ('feature_channel.json', spec['channel'])):
        save(directory / name, value)
    (directory / 'features.json').unlink()
    save(directory / 'features.json', {**audit.checkpoint(directory, spec, rows), 'entries': entries})
    return directory, spec, rows, entries, layout


@pytest.mark.parametrize('name,positive,negative', [
    ('experience_domain', 'shared', 'personal'),
    ('self_membership', 'included', 'excluded'),
    ('event_relation', 'distinct_event', 'same_event')])
def test_fixed_fit_learns_each_added_feature_and_option_swap_is_symmetric(
        ownership_study, name, positive, negative):
    directory, spec, rows, entries, layout = ownership_study
    for row in rows:
        value = observations(row['blind'])
        for option in ('A', 'B'):
            value['identity'][f'option_{option}'][name].update(
                state=positive if option == row['human_option'] else negative,
                evidence_refs=[joint.build_input(row['blind'])['context'][0]['ref']])
        entries[row['case_id']]['features'] = value
    left, right, labels = proof.matrices(rows, entries, layout, spec['feature_channel'])
    assert left.shape == right.shape == (4, len(layout['feature_names']) + 13)
    assert np.array_equal(left[:, :len(layout['feature_names'])], right[:, :len(layout['feature_names'])])
    fitted = proof._refit(proof.RECIPE, left, right, labels)
    scorer = GBDTScorer(fitted)
    probabilities = scorer.probability_a(left, right)
    assert np.array_equal(probabilities > .5, labels.astype(bool))
    assert np.allclose(probabilities + scorer.probability_a(right, left), 1)
    assert np.all(scorer.probability_a(left, left) == .5)
    # The sign is learned from labels, not an implicit reward for any state.
    inverse = GBDTScorer(proof._refit(proof.RECIPE, left, right, 1 - labels))
    assert np.array_equal(inverse.probability_a(left, right) > .5, (1 - labels).astype(bool))


def test_training_creates_pure_scorer_and_reuses_completed_fit(ownership_study, monkeypatch):
    stub_run(monkeypatch, ownership_study)
    directory, spec, rows, entries, layout = ownership_study
    pointers = versions.PRIVATE / 'pointers.json'
    save(pointers, {'production_judge': 'j-0018'})
    before = pointers.read_bytes()
    ref = training.run(directory, 1)
    target = versions.judge_dir(ref)
    config = target['config']
    joint.require_policy(config)
    assert config['feature_channel'] == joint.CHANNEL
    assert read(target['dir'] / 'scorer.json')['dimensions'] == len(layout['feature_names']) + 13
    assert read(target['dir'] / 'source_judge.json')['origin'] == spec['kind']
    assert (target['dir'] / 'prompt.md').read_text() == joint.prompt_template()
    assert read(directory / 'fit_receipt.json')['evaluation_used_for_fit'] is False
    assert training.run(directory, 1) == ref
    assert pointers.read_bytes() == before


def test_training_resume_extracts_only_missing_rows_in_new_channel(ownership_study, monkeypatch):
    directory, spec, rows, entries, layout = ownership_study
    value = read(directory / 'features.json')
    value['entries'].pop(rows[-1]['case_id'])
    save(directory / 'features.json', value)
    monkeypatch.setattr(validation, 'verify_training', lambda *args, **kwargs: RunSeal())
    monkeypatch.setattr(operations, 'CodexJudgeClient', lambda config: object())
    monkeypatch.setattr(previous, 'extract', lambda *args: pytest.fail('old channel fallback forbidden'))
    calls = []

    def extract(client, blind, guard):
        calls.append(blind)
        return observations(blind)

    monkeypatch.setattr(joint, 'extract', extract)
    assert operations.train_features(directory, spec, rows, 1, 0)
    assert operations.train_features(directory, spec, rows, 1, 0)
    assert len(calls) == 1
    assert read(directory / 'features.json')['entries'][rows[0]['case_id']] == entries[rows[0]['case_id']]


def test_training_evidence_binds_new_prompt_and_schema(ownership_study):
    directory, spec, rows, entries, layout = ownership_study
    row = rows[0]
    features = entries[row['case_id']]['features']
    operation = dict(round=0, events=[dict(kind='codex', status='ok',
        request=dict(prompt=joint.prompt_for(row['blind']), schema=joint.response_schema(row['blind']),
                     config=spec['feature_config']), response=dict(text=json.dumps(features)))])
    evidence = audit.Evidence()
    try:
        evidence.feature_request(operation, row['case_id'], row['blind'], features,
                                 spec['feature_config'], channel=joint.CHANNEL)
        operation['events'][0]['request']['prompt'] = previous.prompt_for(row['blind'])
        with pytest.raises(ConfigError, match='actual feature'):
            evidence.feature_request(operation, row['case_id'], row['blind'], features,
                                     spec['feature_config'], channel=joint.CHANNEL)
    finally:
        evidence.store.db.close()
