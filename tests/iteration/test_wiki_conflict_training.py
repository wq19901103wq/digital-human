import copy

import numpy as np
import pytest

from src.infrastructure.config import ConfigError
from src.infrastructure.storage import read_json as read, write_json as save
from src.iteration import identity_training as training, identity_training_evidence as proof, versions
from src.iteration import wiki_conflict_evidence as evidence
from src.judge.features import wiki_conflict_features as wiki
from tests.iteration.test_identity_training import study, stub_run
from tests.iteration.test_response_role_training import inherited_study, offline_clients
from tests.iteration.test_utterance_attribution_training import prepare_additive, request_events, verify
from tests.judge.test_identity_features import bundle, case, layout, pair
from tests.judge.test_identity_background_features import background_pair


@pytest.fixture
def wiki_study(monkeypatch, inherited_study):
    return prepare_additive(monkeypatch, inherited_study, wiki, evidence)


def test_training_inherits_recipe_background_and_rows_without_overrides(wiki_study, monkeypatch):
    directory, spec, rows, entries, layout, parent_spec = wiki_study
    assert proof.proposal(spec['proposal']) == spec['proposal']
    cfg = proof.candidate_config(spec, {'prompt.md': 'prompt', 'scorer.json': 'scorer'})
    assert cfg['background'] == spec['inherited']['config']['background']
    assert cfg['feature_llm'] == spec['inherited']['config']['feature_llm']
    assert not any(key.startswith('ownership_') for key in cfg)
    assert evidence.candidate_assets(spec) == {'prompt.md': wiki.prompt_template().encode()}
    left, right, labels = proof.matrices(rows, entries, layout, wiki.CHANNEL)
    assert left.shape == right.shape == (4, len(layout['feature_names']) + 8)
    np.testing.assert_array_equal(left[:, -4:], np.tile([1, 0, 0, 0], (4, 1)))
    stub_run(monkeypatch, wiki_study[:5])
    pointer = versions.PRIVATE / 'pointers.json'
    save(pointer, dict(production_judge=spec['proposal']['background_judge']))
    before = pointer.read_bytes()
    ref = training.run(directory, 1)
    assert training.run(directory, 1) == ref
    assert pointer.read_bytes() == before
    assert versions.judge_dir(ref)['config']['feature_channel'] == wiki.CHANNEL
    assert read(directory / 'fit_receipt.json')['evaluation_used_for_fit'] is False


@pytest.mark.parametrize('cached', [False, True])
def test_new_wiki_request_requires_its_own_exact_proof(wiki_study, cached):
    _, spec, rows, entries, _, _ = wiki_study
    row = rows[0]
    features = entries[row['case_id']]['features']
    events = request_events(spec, row, features, cached=cached, channel=wiki)
    verify(spec, row, features, events, channel=wiki)
    with pytest.raises(ConfigError):
        verify(spec, row, features, events[:-3], channel=wiki)
    corrupt = copy.deepcopy(events)
    if cached:
        corrupt[-1]['data'] = copy.deepcopy(events[1]['data'])
    else:
        corrupt[-1]['request']['prompt'] = 'old feature request'
    with pytest.raises(ConfigError):
        verify(spec, row, features, corrupt, channel=wiki)
