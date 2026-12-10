"""Separate extractor routing preserves the vector and single final decision."""
import json

import numpy as np
import pytest

from src.infrastructure.config import ConfigError
from src.judge.features.ownership_parts_features import OwnershipPartsChannel, CHANNEL, KIND
from src.judge.scoring import identity_channels
from src.judge.scoring.ownership_parts_runtime import OwnershipPartsGBDTJudge
from tests.judge.test_corrected_judge import features
from tests.judge.test_identity_features import bundle, case, pair, layout, save_channel
from tests.judge.test_ownership_factor_features import channel, observations
from tests.judge.test_ownership_semantic_factors import blind


def test_parts_keep_vector_and_dispatch(channel, blind, pair, layout):
    mixed = OwnershipPartsChannel({**channel.document, 'channel': CHANNEL})
    value = observations(blind)
    for old, new in zip(channel.option_vectors(channel.load_layout(layout), value, blind, pair[1]),
            mixed.option_vectors(mixed.load_layout(layout), value, blind, pair[1])):
        np.testing.assert_array_equal(old, new)
    assert identity_channels.for_spec(dict(kind=KIND, feature_channel=mixed.document)).CHANNEL == CHANNEL
    assert identity_channels.runtime_class(mixed.document) is OwnershipPartsGBDTJudge
    config = dict(feature_channel=mixed.document, decision_policy='gbdt_only',
                  context_render='speaker_roster_v1', feature_llm={'base': {}, 'ownership_factors': {}})
    mixed.require_policy(config)
    for invalid in ({}, {'model': 'one'}, {'base': {}, 'ownership_factors': {}, 'fallback': {}}):
        with pytest.raises(ConfigError, match='分别冻结'):
            mixed.require_policy({**config, 'feature_llm': invalid})
    with pytest.raises(ConfigError, match='单一GBDT'):
        mixed.require_policy({**config, 'llm': {}})


def test_runtime_routes_each_request_then_scores_once(bundle, layout, case, channel, monkeypatch):
    mixed = OwnershipPartsChannel({**channel.document, 'channel': CHANNEL})
    config, directory = save_channel(bundle, layout, mixed)
    config.update(feature_channel=mixed.document, context_render='speaker_roster_v1',
                  feature_llm={part: dict(model=part) for part in ('base', 'ownership_factors')})
    calls = []

    class Client:
        def __init__(self, config):
            self.config = config

        def cache_identity(self):
            return self.config

        def run(self, prompt, schema):
            part = self.config['model']
            calls.append(part)
            if part == 'base':
                return json.dumps(dict(option_A=features(), option_B=features()))
            return json.dumps(dict(source_events=[], option_A=[], option_B=[]))

    from src.judge.scoring import ownership_parts_runtime
    monkeypatch.setattr(ownership_parts_runtime, 'CodexJudgeClient', Client)
    judge = OwnershipPartsGBDTJudge(config, directory)
    assert judge.feature_client.cache_identity() == {
        part: dict(model=part) for part in ('base', 'ownership_factors')}
    predictions = []
    original = judge.scorer.probability_a

    def score(left, right):
        predictions.append(left.shape[1])
        return original(left, right)

    monkeypatch.setattr(judge.scorer, 'probability_a', score)
    judge.is_ai(case, ['九点'])
    assert calls == ['base', 'ownership_factors']
    assert predictions == [len(layout['feature_names']) + 124]
    assert not hasattr(judge, 'client')
    assert 'base_verdict' not in judge.last_verdict and 'correction_applied' not in judge.last_verdict
