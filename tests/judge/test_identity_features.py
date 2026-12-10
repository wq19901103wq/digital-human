import copy
import json

import numpy as np
import pytest

from src.infrastructure.config import ConfigError
from src.infrastructure.config import sha256_file
from src.iteration import versions
from src.judge import corrected
from src.judge import corrected_v1 as rt
from src.judge.features import identity_features as joint
from src.judge.gbdt import GBDTJudge
from src.judge.scoring.identity_runtime import IdentityGBDTJudge
from src.judge.judge import build_judge
from test_corrected_judge import bundle, case, features
from test_gbdt_judge import document


def observations(blind):
    return dict(base=dict(option_A=features(), option_B=features()),
        context_attribution=[], identity={option: {name: dict(state='unknown',
            reason='材料不足', evidence_refs=[]) for name in joint.FEATURES}
            for option in ('option_A', 'option_B')})


@pytest.fixture
def pair(case):
    return corrected.blind_case(case, ['八点'], ['九点'])


@pytest.fixture
def layout(pair):
    return make_layout(pair)


def make_layout(pair, *, member_count=28):
    _, metadata = pair
    schema = {'known_group_names': [f'group-{index}' for index in range(15)],
              'known_group_members': [[f'group-{index % 15}', f'member-{index}']
                                      for index in range(member_count)]}
    option, names = rt.vectorize_boolean_option(features())
    observed, observed_names = rt.vectorize_observable_option_booleans(['八点'], metadata)
    group, group_names = rt.vectorize_group_pattern_option_boolean(['八点'], metadata)
    context, context_names = rt.vectorize_context_booleans(metadata, schema)
    _, expanded = rt.expand_boolean_option_with_refined_context(
        np.concatenate((option, observed, group)), names + observed_names + group_names,
        context, context_names)
    return dict(context_schema=schema, feature_names=expanded)


def save_channel(bundle, layout, channel=joint):
    _, directory = bundle
    channel_document = channel.channel_document(layout)
    assets = {'prompt.md': b'joint features only'}
    for name, value in (('base_layout.json', layout),
                        ('feature_channel.json', channel_document),
                        ('scorer.json', document(len(channel_document['feature_names'])))):
        assets[name] = json.dumps(value).encode()
    from hashlib import sha256
    cfg = dict(mode=corrected.MODE, feature_channel=channel.CHANNEL,
        decision_policy='gbdt_only', scorer_file='scorer.json',
        feature_llm=dict(provider='codex_cli', model='test'),
        runtime_sha256=sha256_file(corrected.RUNTIME_PATH),
        prompt_sha256=sha256(assets['prompt.md']).hexdigest(),
        assets={name: sha256(value).hexdigest() for name, value in assets.items()
                if name != 'prompt.md'})
    ref = versions.create_judge_version(cfg, {}, root=directory.parent, assets=assets)
    return cfg, directory.parent / ref


@pytest.fixture
def saved(bundle, layout):
    return save_channel(bundle, layout)


def test_context_refs_only_identified_direct_source_messages(pair):
    blind, _ = pair
    blind = {**blind, 'context_original': [
        '<speaker_roster><message role="self">名册不是消息</message></speaker_roster>',
        '<conversation_history><message role="unknown">未知</message>'
        '<message role="other">他人的话</message><nested><message role="self">嵌套</message></nested>'
        '<message role="self">本人的话</message></conversation_history>',
        '<conversation_history>bad xml',
        '<messages_to_reply><message role="self">本人接续</message></messages_to_reply>']}
    assert joint.build_input(blind)['context'] == [
        dict(ref='context:1:1', role='other', section='conversation_history', text='他人的话'),
        dict(ref='context:1:2', role='self', section='conversation_history', text='本人的话'),
        dict(ref='context:3:0', role='self', section='messages_to_reply', text='本人接续')]


@pytest.mark.parametrize('ref', ['option_A', 'option_B', 'fact:0', 'memory:0',
                                'roster:0', 'context:99:0'])
def test_identity_rejects_non_source_evidence(pair, ref):
    blind, _ = pair
    value = observations(blind)
    value['identity']['option_A']['discourse_ownership'].update(
        state='contradicted', evidence_refs=[ref])
    with pytest.raises(ValueError, match='证据非法'):
        joint.parse_response(json.dumps(value), blind)


@pytest.mark.parametrize('role,refs', [('other', ['context:0:0']),
    ('unknown', ['context:0:0']), ('self', ['context:0:0', 'context:1:0']),
    ('self', ['option_A']), ('self', [])])
def test_attribution_rejects_role_or_reference_mismatch(pair, role, refs):
    blind, _ = pair
    value = observations(blind)
    value['context_attribution'] = [dict(speaker_role=role, speaker='本人', subject='本人',
        target='', proposition='明天见', attitude=joint.ATTITUDES[0], statement='明天见',
        evidence_refs=refs)]
    with pytest.raises(ValueError):
        joint.parse_response(json.dumps(value), blind)


@pytest.mark.parametrize('state', joint.STATES[2:])
def test_claimed_identity_alignment_requires_source_evidence(pair, state):
    blind, _ = pair
    value = observations(blind)
    value['identity']['option_A']['self_fact_consistency']['state'] = state
    with pytest.raises(ValueError):
        joint.parse_response(json.dumps(value), blind)
    value['identity']['option_A']['self_fact_consistency']['evidence_refs'] = ['context:0:0']
    assert joint.parse_response(json.dumps(value), blind) == value


def test_367_dimensions_encode_states_not_reasons_or_attributions(layout, pair):
    blind, metadata = pair
    value = observations(blind)
    vectors = joint.option_vectors(joint.load_layout(layout), value, blind, metadata)
    assert all(vector.shape == (367,) for vector in vectors)
    assert all(vector[352:].sum() == 3 for vector in vectors)
    changed = copy.deepcopy(value)
    changed['identity']['option_A']['self_fact_consistency']['reason'] = '不影响评分'
    assert all(np.array_equal(old, new) for old, new in zip(vectors,
        joint.option_vectors(joint.load_layout(layout), changed, blind, metadata)))
    changed['identity']['option_A']['self_fact_consistency']['state'] = 'not_applicable'
    assert not np.array_equal(vectors[0],
        joint.option_vectors(joint.load_layout(layout), changed, blind, metadata)[0])


def test_single_joint_request_single_gbdt_no_initial_or_override(saved, case, monkeypatch):
    cfg, directory = saved
    calls = []
    class FeatureClient:
        def __init__(self, config):
            assert config == cfg['feature_llm']

        def cache_identity(self):
            return cfg['feature_llm']

        def run(self, prompt, schema):
            calls.append((prompt, schema))
            blind, _ = corrected.blind_case(case, ['八点'], ['九点'])
            return json.dumps(observations(blind))
    from src.judge.scoring import identity_runtime
    monkeypatch.setattr(identity_runtime, 'CodexJudgeClient', FeatureClient)
    monkeypatch.setattr(corrected.CodexJudgeClient, '__init__',
        lambda *args: pytest.fail('initial client must not be constructed'))
    judge = build_judge({}, dict(config=cfg, dir=directory))
    assert isinstance(judge, IdentityGBDTJudge)
    assert not hasattr(judge, 'client')
    score_calls = []
    def probability(features, blind, metadata):
        score_calls.append(features)
        return .6
    monkeypatch.setattr(judge, 'probability_a', probability)
    judge.is_ai(case, ['九点'])
    assert len(calls) == len(score_calls) == 1
    assert judge.last_verdict['small_model_probability_a'] == .6
    assert 'base_verdict' not in judge.last_verdict
    assert 'correction_applied' not in judge.last_verdict


@pytest.mark.parametrize('key', ['ownership_correction', 'contribution_correction',
    'correction_threshold', 'fusion_file', 'embedding_file'])
def test_extra_decision_layers_rejected(saved, key):
    cfg, directory = saved
    with pytest.raises(ConfigError, match='单一GBDT'):
        IdentityGBDTJudge({**cfg, key: {}}, directory)


def test_old_feature_runtime_and_replay_rejected(saved):
    cfg, directory = saved
    with pytest.raises(ConfigError, match='联合通道'):
        GBDTJudge(cfg, directory)
    with pytest.raises(ConfigError, match='旧特征重放'):
        IdentityGBDTJudge(cfg, directory, replay=object())


def test_layout_cannot_include_lr_coefficients(layout):
    with pytest.raises(ConfigError, match='不含评分权重'):
        joint.load_layout({**layout, 'coefficients': [0.] * 352})


@pytest.mark.parametrize('names', [[], ['duplicate', 'duplicate'], [''], [{}]])
def test_layout_rejects_invalid_feature_names(layout, names):
    with pytest.raises(ConfigError):
        joint.load_layout({**layout, 'feature_names': names})


def test_response_cannot_include_initial_verdict(pair):
    blind, _ = pair
    with pytest.raises(ValueError, match='禁止夹带判定'):
        joint.parse_response(json.dumps({**observations(blind), 'winner': 'A'}), blind)
