import copy
import json
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from src.infrastructure.cache import digest
from src.infrastructure.config import ConfigError
from src.judge import background, corrected
from src.judge.features import identity_background_features as joint
from src.judge.features import identity_refined_features as refined
from src.judge.judge import build_judge
from src.judge.scoring import identity_background_runtime, identity_channels
from src.judge.scoring.identity_background_runtime import BackgroundIdentityGBDTJudge
from src.share import versions as shares
from test_identity_features import bundle, case, layout, make_layout, pair, save_channel
from test_identity_refined_features import observations


@pytest.fixture
def identity_config():
    return dict(mode=corrected.MODE, decision_policy='gbdt_only',
        feature_channel=joint.CHANNEL, context_render='speaker_roster_v1',
        share_ref='s-test', share_sha256='b' * 64,
        background=dict(policy=background.POLICY, self_name='阿禾', self_account='self',
                        data_version='d-0001', messages_sha256='a' * 64))


@pytest.fixture
def background_pair(pair):
    blind, metadata = copy.deepcopy(pair)
    blind['background'] = dict(self_identity=dict(speaker_id='P1', role='self',
        name='阿禾', account='self', person_id='self-id'), identities=[], facts=[])
    return blind, metadata


@pytest.fixture
def saved_background(bundle, layout, identity_config):
    config, directory = save_channel(bundle, layout, joint)
    return {**config, **identity_config}, directory


def test_background_is_input_not_label_and_changes_prompt_identity(background_pair):
    blind, _ = background_pair
    blind.update(human_option='LABEL_SECRET', human_reply=['ANSWER_SECRET'],
                 case_id='CASE_SECRET', winner='WINNER_SECRET')
    payload = joint.build_input(blind)
    assert payload['background'] == {'identities': [], 'facts': []}
    assert payload['channel'] == joint.CHANNEL
    assert not any(secret in json.dumps(payload) for secret in
                   ('LABEL_SECRET', 'ANSWER_SECRET', 'CASE_SECRET', 'WINNER_SECRET'))
    legacy_prompt = refined.prompt_for(blind)
    old_prompt = joint.prompt_for(blind)
    changed = copy.deepcopy(blind)
    changed['background']['self_identity']['name'] = '小乙'
    assert joint.prompt_for(changed) == old_prompt
    assert digest(joint.developer_for(changed)) != digest(joint.developer_for(blind))
    assert refined.prompt_for(changed) == legacy_prompt
    assert 'background' not in refined.build_input(blind)
    assert '阿禾' in joint.developer_for(blind) and '小乙' in joint.developer_for(changed)
    assert 'self-id' not in joint.developer_for(blind)
    assert all(secret not in joint.developer_for(blind) for secret in
               ('LABEL_SECRET', 'ANSWER_SECRET', 'CASE_SECRET', 'WINNER_SECRET'))


@pytest.mark.parametrize('change', [None, {}, {'speaker_id': 'P2'}, {'role': 'other'},
                                   {'name': ''}, {'account': None}])
def test_missing_or_mismatched_self_identity_rejected(background_pair, change):
    blind, _ = background_pair
    if change is None:
        blind.pop('background')
    elif change == {}:
        blind['background'] = {}
    else:
        blind['background']['self_identity'].update(change)
    with pytest.raises(ConfigError):
        joint.prompt_for(blind)


def test_background_keeps_385_dimensions_and_audit_fields_unscored(background_pair, layout):
    blind, metadata = background_pair
    value = observations(blind)
    vectors = joint.option_vectors(joint.load_layout(layout), value, blind, metadata)
    assert all(vector.shape == (385,) for vector in vectors)
    document = joint.channel_document(layout)
    assert document['feature_names'] == refined.channel_document(layout)['feature_names']
    assert json.loads(json.dumps(document)) == document
    assert 'judge/features/identity_background_features.py' in document['code']
    assert 'judge/background.py' in document['code']
    changed = copy.deepcopy(value)
    changed['identity']['option_A']['self_fact']['reason'] = '审阅说明'
    changed['identity']['option_A']['response_role']['comparison']['context_subject'] = '审阅主体'
    assert all(np.array_equal(old, new) for old, new in zip(vectors,
        joint.option_vectors(joint.load_layout(layout), changed, blind, metadata)))


@pytest.mark.parametrize('member_count', [0, 28, 30])
def test_background_preserves_source_vocabulary_dimensions(background_pair, member_count):
    layout = make_layout(background_pair, member_count=member_count)
    blind, metadata = background_pair
    expected = len(layout['feature_names']) + len(joint.IDENTITY_NAMES)
    assert (len(layout['feature_names']) == 352) == (member_count == 28)
    vectors = joint.option_vectors(joint.load_layout(layout), observations(blind), blind, metadata)
    assert all(vector.shape == (expected,) for vector in vectors)
    assert len(joint.channel_document(layout)['feature_names']) == expected


@pytest.mark.parametrize('reference', ['fact:0', 'memory:0', 'self-id', 'option_A'])
def test_background_cannot_replace_current_context_evidence(background_pair, reference):
    blind, _ = background_pair
    value = observations(blind)
    value['identity']['option_A']['response_role'].update(state='shifted',
                                                         evidence_refs=[reference])
    with pytest.raises(ValueError):
        joint.parse_response(json.dumps(value), blind)
    assert joint.parse_response(json.dumps(observations(blind)), blind) == observations(blind)


def test_prompt_keeps_normal_expression_and_unknown_boundaries():
    prompt = joint.prompt_template()
    assert background.RULES in joint.DEVELOPER_TEMPLATE
    assert background.RULES not in prompt
    assert '正常评价他人、附和、玩笑、拒绝或纠正不自动是身份混淆' in prompt
    assert '使用本人姓名自称' in prompt
    assert '无法确定同一命题的主体转移时保留unknown' in prompt
    assert 'Wiki事实不作为self_fact冲突的独立证据' in prompt
    assert 'reason及两类comparison仅留审阅，不进入评分向量' in prompt


def test_factory_has_one_background_query_one_extraction_one_scorer(
        saved_background, background_pair, case, monkeypatch):
    config, directory = saved_background
    wiki = background_pair[0]['background']
    queries, requests, scores = [], [], []
    instructions = []
    from src.judge import codex_transport
    @contextmanager
    def instruction_scope(content):
        instructions.append(content)
        yield
    monkeypatch.setattr(codex_transport, 'instructions', instruction_scope)
    monkeypatch.setattr(shares, 'require_runtime', lambda *args, **kwargs: None)
    monkeypatch.setattr(identity_background_runtime, 'Background', lambda received:
        SimpleNamespace(check=lambda: None, query=lambda original: queries.append(original) or wiki))
    class FeatureClient:
        def __init__(self, received):
            assert received == config['feature_llm']

        def cache_identity(self):
            return config['feature_llm']

        def run(self, prompt, schema):
            payload = json.loads(prompt.split('\n输入：')[-1])
            assert payload['background'] == {key: value for key, value in wiki.items()
                                             if key != 'self_identity'}
            assert '阿禾' in instructions[-1]
            requests.append((prompt, schema))
            value = observations(payload)
            role = value['identity']['option_A']['response_role']
            role.update(state='shifted', evidence_refs=[payload['context'][0]['ref']],
                comparison=dict(context_speaker='本人', context_addressee='对方',
                    context_subject='对方', context_proposition='对方的计划',
                    response_subject='本人', response_proposition='本人的计划'))
            return json.dumps(value)
    monkeypatch.setattr(identity_background_runtime, 'CodexJudgeClient', FeatureClient)
    monkeypatch.setattr(corrected.CodexJudgeClient, '__init__',
        lambda *args: pytest.fail('initial verdict client forbidden'))
    judge = build_judge({}, dict(config=config, dir=directory))
    assert isinstance(judge, BackgroundIdentityGBDTJudge)
    assert not hasattr(judge, 'client')
    def probability(features, blind, metadata):
        scores.append(features)
        assert features['identity']['option_A']['response_role']['state'] == 'shifted'
        assert blind['background'] == wiki
        return .6
    monkeypatch.setattr(judge, 'probability_a', probability)
    judge.is_ai(case, ['九点'])
    assert queries == [case]
    assert len(requests) == len(scores) == 1
    assert len(instructions) == 1
    assert judge.last_verdict['small_model_probability_a'] == .6
    assert judge.last_verdict['human_option'] == 'A'
    assert 'base_verdict' not in judge.last_verdict
    assert 'correction_applied' not in judge.last_verdict


@pytest.mark.parametrize('key', ['ownership_correction', 'ownership_role_correction',
    'ownership_semantics', 'ownership_schema', 'ownership_output', 'ownership_new_path',
    'contribution_correction', 'llm', 'fusion_file'])
def test_factory_rejects_all_extra_decision_paths_before_transport(
        saved_background, key, monkeypatch):
    config, directory = saved_background
    from src.judge import codex_transport
    monkeypatch.setattr(codex_transport, 'install',
        lambda: pytest.fail('policy rejection must precede dispatch'))
    with pytest.raises(ConfigError):
        build_judge({}, dict(config={**config, key: {}}, dir=directory))


def test_new_channel_exact_policy_and_old_replay_rejected(identity_config):
    joint.require_policy(identity_config)
    assert identity_channels.resolve(joint.CHANNEL) is joint
    assert identity_channels.for_kind('identity_background_gbdt_v1') is joint
    with pytest.raises(ConfigError):
        joint.require_policy(identity_config, replay=object())
    for channel in ('identity_joint_v1', 'identity_joint_v2', 'identity_joint_v99'):
        with pytest.raises(ConfigError):
            background.validate_policy({**identity_config, 'feature_channel': channel})
    with pytest.raises(ConfigError):
        joint.require_policy({**identity_config, 'decision_policy': 'lr_only'})
