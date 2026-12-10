"""The additive ownership channel keeps base features and one final scorer."""
import copy
import json

import numpy as np
import pytest

from src.data import judge_holdout
from src.infrastructure.config import ConfigError
from src.judge import corrected, corrected_v1 as rt
from src.judge.gbdt import option_vectors
from src.judge.features.ownership_factor_features import OwnershipFactorChannel, CHANNEL, KIND
from src.judge.scoring import identity_channels
from src.judge.scoring.ownership_factor_runtime import OwnershipFactorGBDTJudge
from tests.judge.test_identity_features import bundle, case, pair, layout, save_channel
from tests.judge.test_corrected_judge import features
from tests.judge.test_ownership_semantic_factors import blind, annotated, shared


@pytest.fixture
def channel(blind):
    return OwnershipFactorChannel(json.loads(json.dumps(
        dict(channel=CHANNEL, examples=[(blind, annotated(blind))]))))


def observations(blind):
    return dict(base=dict(option_A=features(), option_B=features()),
                ownership_factors=shared(blind))


def test_original_base_vector_preserved_with_124_observations(channel, blind, pair, layout):
    _, metadata = pair
    value = observations(blind)
    model = channel.load_layout(layout)
    old = option_vectors(model, value['base'], blind, metadata)
    actual = channel.option_vectors(model, value, blind, metadata)
    additions = channel.factors.option_additions(value['ownership_factors'])
    for before, after, extra in zip(old, actual, additions):
        np.testing.assert_array_equal(after[:len(before)], before)
        np.testing.assert_array_equal(after[len(before):], extra)
        assert len(after) == len(before) + 124
    assert identity_channels.for_spec(dict(kind=KIND, feature_channel=channel.document)).CHANNEL == CHANNEL
    with pytest.raises(ConfigError, match='类型与通道'):
        identity_channels.for_spec(dict(kind='identity_feature_gbdt_v1', feature_channel=channel.document))


@pytest.mark.parametrize('field', ['llm', 'ownership_correction', 'fusion_file', 'background'])
def test_policy_rejects_extra_decision_or_background(channel, field):
    config = dict(feature_channel=channel.document, decision_policy='gbdt_only',
                  context_render='speaker_roster_v1')
    channel.require_policy(config)
    with pytest.raises(ConfigError, match='单一GBDT'):
        channel.require_policy({**config, field: {}})


def test_runtime_two_extractions_one_final_prediction(bundle, layout, case, channel, monkeypatch):
    config, directory = save_channel(bundle, layout, channel)
    config.update(feature_channel=channel.document, context_render='speaker_roster_v1')
    calls = []

    class Client:
        def cache_identity(self):
            return dict(provider='test', model='test')

        def run(self, prompt, schema):
            calls.append(prompt)
            if len(calls) == 1:
                return json.dumps(dict(option_A=features(), option_B=features()))
            return json.dumps(dict(source_events=[], option_A=[], option_B=[]))

    judge = OwnershipFactorGBDTJudge(config, directory, feature_client=Client())
    original = judge.scorer.probability_a
    predictions = []

    def score(left, right):
        predictions.append((left, right))
        return original(left, right)

    monkeypatch.setattr(judge.scorer, 'probability_a', score)
    judge.is_ai(case, ['九点'])
    assert len(calls) == 2 and len(predictions) == 1
    assert predictions[0][0].shape[1] == len(layout['feature_names']) + 124
    assert not hasattr(judge, 'client')
    assert 'base_verdict' not in judge.last_verdict and 'correction_applied' not in judge.last_verdict


def example_rows(blind):
    rows = [dict(case_id=f'c{i}', split='train', source_case_id=f's{i}',
        source_chat_id=f'chat{i}', blind=blind) for i in range(10)]
    review = dict(case_id='c0', context=blind['context_original'], A=blind['option_A'],
        B=blind['option_B'], features=annotated(blind), decision=dict(retained=True),
        source={'source_path': '/untrusted/review/path'})
    document = dict(schema='ownership-retained-materials-v1', kind='review_annotations_only', rows=[review])
    return rows, document


def test_examples_bind_certified_chat_and_keep_it_in_train(blind):
    rows, document = example_rows(blind)
    examples, chats = judge_holdout.bind_feature_examples(document, rows)
    assert examples == [(blind, annotated(blind))] and chats == {'chat0'}
    split = judge_holdout.chat_holdout(rows, training_chats=chats)
    assert 0 in split['train'] and 0 not in split['test']
    default = judge_holdout.chat_holdout(rows)
    assert default == judge_holdout.chat_holdout(rows, training_chats=())
    assert default['policy'] == 'whole_source_chat_sha256_20pct_v1'


@pytest.mark.parametrize('mutation', ['split', 'context', 'reply', 'duplicate', 'unbound'])
def test_example_binding_rejects_untrusted_or_modified_rows(blind, mutation):
    rows, document = copy.deepcopy(example_rows(blind))
    if mutation == 'split':
        rows[0]['split'] = 'test'
    elif mutation == 'context':
        document['rows'][0]['context'] = ['changed']
    elif mutation == 'reply':
        document['rows'][0]['A'] = ['changed']
    elif mutation == 'duplicate':
        document['rows'].append(copy.deepcopy(document['rows'][0]))
    else:
        document['rows'][0]['case_id'] = 'outside'
    with pytest.raises(ConfigError):
        judge_holdout.bind_feature_examples(document, rows)
