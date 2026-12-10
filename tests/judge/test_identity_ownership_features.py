import copy
import json

import numpy as np
import pytest

from src.infrastructure import cache, tracing
from src.infrastructure.config import ConfigError
from src.judge import corrected, codex_transport, lr_retrain
from src.judge.features import identity_ownership_features as joint
from src.judge.features import identity_refined_features as previous
from src.judge.gbdt import option_vectors as base_vectors
from src.judge.judge import build_judge
from src.judge.scoring import identity_channels, identity_ownership_runtime
from test_corrected_judge import bundle, case, features
from test_identity_features import layout, pair, make_layout, save_channel
from test_identity_refined_features import observations as previous_observations


def observations(blind):
    return dict(base=dict(option_A=features(), option_B=features()),
        identity={option: {name: dict(state='unknown', reason='信息不足', evidence_refs=[])
                          for name in joint.FEATURES} for option in ('option_A', 'option_B')})


@pytest.fixture
def saved(bundle, layout):
    return save_channel(bundle, layout, joint)


@pytest.mark.parametrize('members', [28, 48])
def test_only_thirteen_new_states_append_to_source_layout(pair, members):
    blind, metadata = pair
    layout = make_layout(pair, member_count=members)
    model = joint.load_layout(layout)
    value = observations(blind)
    channel = joint.channel_document(layout)
    base = base_vectors(model, value['base'], blind, metadata)
    vectors = joint.option_vectors(model, value, blind, metadata)
    assert len(joint.IDENTITY_NAMES) == 13
    assert channel['feature_names'] == layout['feature_names'] + list(joint.IDENTITY_NAMES)
    assert json.loads(json.dumps(channel)) == channel
    for before, after in zip(base, vectors):
        assert np.array_equal(before, after[:len(before)])
        assert len(after) == len(before) + 13
        assert after[len(before):].sum() == 3
    changed = copy.deepcopy(value)
    changed['identity']['option_A']['experience_domain']['reason'] = '仅供审阅的解释'
    changed['identity']['option_A']['experience_domain']['evidence_refs'] = [
        joint.build_input(blind)['context'][0]['ref']]
    assert all(np.array_equal(a, b) for a, b in zip(vectors,
        joint.option_vectors(model, changed, blind, metadata)))


@pytest.mark.parametrize('name,state', [(name, state) for name, states in joint.STATES.items()
                                      for state in states])
def test_states_encode_independently_without_scoring_rules(pair, layout, name, state):
    blind, metadata = pair
    value = observations(blind)
    value['identity']['option_A'][name].update(state=state,
        evidence_refs=[joint.build_input(blind)['context'][0]['ref']])
    a, b = joint.option_vectors(joint.load_layout(layout), value, blind, metadata)
    index = len(layout['feature_names']) + joint.IDENTITY_NAMES.index(f'identity:{name}={state}')
    assert a[index] == 1
    assert b[index] == float(state == 'unknown')
    assert a[len(layout['feature_names']):].sum() == 3


@pytest.mark.parametrize('name,state', [('self_membership', 'included'), ('self_membership', 'excluded'),
                                      ('event_relation', 'same_event'), ('event_relation', 'distinct_event')])
def test_explicit_relations_require_context_evidence(pair, name, state):
    blind, _ = pair
    value = observations(blind)
    value['identity']['option_A'][name]['state'] = state
    with pytest.raises(ValueError, match='题内引用'):
        joint.parse_response(json.dumps(value), blind)


@pytest.mark.parametrize('ref', ['option_A', 'fact:0', 'memory:0', 'roster:0', 'context:99:0'])
def test_non_source_references_rejected(pair, ref):
    blind, _ = pair
    value = observations(blind)
    value['identity']['option_A']['experience_domain']['evidence_refs'] = [ref]
    with pytest.raises(ValueError, match='题内引用非法'):
        joint.parse_response(json.dumps(value), blind)


def test_new_personal_statement_and_unknown_need_no_prior_proof(pair):
    blind, _ = pair
    value = observations(blind)
    value['identity']['option_A']['experience_domain']['state'] = 'personal'
    assert joint.parse_response(json.dumps(value), blind) == value
    with pytest.raises(ValueError, match='禁止夹带判定'):
        joint.parse_response(json.dumps({**value, 'winner': 'A'}), blind)
    with pytest.raises(ValueError, match='字段不符'):
        joint.parse_response(json.dumps(previous_observations(blind)), blind)


def test_factory_uses_one_extraction_and_the_actual_gbdt_probability(saved, case, monkeypatch):
    config, directory = saved
    calls = []
    blind, metadata = corrected.blind_case(case, ['八点'], ['九点'])
    value = observations(blind)
    value['base']['option_B'] = features(2)

    class FeatureClient:
        def __init__(self, client_config):
            assert client_config == config['feature_llm']

        def cache_identity(self):
            return config['feature_llm']

        def run(self, prompt, schema):
            calls.append((prompt, schema))
            return json.dumps(value)

    monkeypatch.setattr(identity_ownership_runtime, 'CodexJudgeClient', FeatureClient)
    monkeypatch.setattr(corrected.CodexJudgeClient, '__init__',
        lambda *args: pytest.fail('initial verdict client forbidden'))
    monkeypatch.setattr(codex_transport, 'install', lambda: None)
    monkeypatch.setattr(lr_retrain.random, 'random', lambda: 1)
    judge = build_judge({}, dict(config=config, dir=directory))
    assert isinstance(judge, identity_ownership_runtime.OwnershipFeatureGBDTJudge)
    a, b = joint.option_vectors(judge.model, value, blind, metadata)
    expected = float(judge.scorer.probability_a(a[None], b[None])[0])
    assert judge.is_ai(case, ['九点']) == (expected >= .5)
    assert calls == [(joint.prompt_for(blind), joint.response_schema(blind))]
    assert judge.last_verdict['small_model_probability_a'] == expected
    assert judge.last_verdict['decision_policy'] == 'gbdt_only'
    assert not hasattr(judge, 'client')
    assert not {'base_verdict', 'correction_applied'} & judge.last_verdict.keys()


@pytest.mark.parametrize('key', ['llm', 'ownership_correction', 'contribution_correction',
    'correction_threshold', 'fusion_file', 'embedding_file', 'ownership_role_correction',
    'ownership_semantics', 'ownership_schema', 'ownership_output'])
def test_factory_rejects_extra_decision_layers_before_dispatch(saved, key, monkeypatch):
    config, directory = saved
    monkeypatch.setattr(codex_transport, 'install', lambda: pytest.fail('must reject before transport'))
    with pytest.raises(ConfigError, match='单一GBDT'):
        build_judge({}, dict(config={**config, key: None}, dir=directory))


def test_old_feature_replay_and_unknown_channel_rejected(saved):
    config, directory = saved
    with pytest.raises(ConfigError, match='单一GBDT'):
        identity_ownership_runtime.OwnershipFeatureGBDTJudge(config, directory, replay=object())
    assert identity_channels.for_kind('identity_ownership_gbdt_v1') is joint
    assert identity_channels.resolve(previous.CHANNEL) is previous
    with pytest.raises(ConfigError):
        identity_channels.resolve('identity_ownership_v99')


def test_changed_feature_request_misses_cache_and_exact_repeat_reuses_it(pair, tmp_path, monkeypatch):
    blind, _ = pair
    calls = []

    def run(client, prompt, schema):
        calls.append((prompt, schema))
        return json.dumps(observations(blind) if prompt == joint.prompt_for(blind)
                          else previous_observations(blind))

    monkeypatch.setattr(corrected.CodexJudgeClient, '_run', run)
    monkeypatch.setattr(corrected.CodexJudgeClient, '__init__',
                        lambda self, config: setattr(self, 'config', config))
    client = corrected.CodexJudgeClient({'provider': 'codex_cli', 'model': 'test',
        'reasoning_effort': 'low', 'codex_cli_version': 'test-version'})
    trace = tracing.CaseTrace(tmp_path / 'experiments/current', {'case_id': 'one'},
                             {'kind': 'judge_eval', 'dataset': 'development'})
    with cache.scope(trace.exp_dir, trace.value, {'kind': 'judge', 'branch': 'candidate'}, 0):
        previous.extract(client, blind)
        assert joint.extract(client, blind) == observations(blind)
        assert joint.extract(client, blind) == observations(blind)
    assert len(calls) == 2
    assert calls[0][0] != calls[1][0] and calls[0][1] != calls[1][1]
