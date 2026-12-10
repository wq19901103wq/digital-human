import copy
import json

import numpy as np
import pytest

from src.infrastructure.config import ConfigError
from src.judge import corrected
from src.judge.scoring import identity_channels
from src.judge.features import identity_refined_features as joint
from src.judge.scoring.identity_refined_runtime import RefinedIdentityGBDTJudge
from src.judge.judge import build_judge
from test_corrected_judge import bundle, case, features
from test_identity_features import layout, pair, save_channel


@pytest.fixture
def saved(bundle, layout):
    return save_channel(bundle, layout, joint)


def observations(blind):
    value = dict(base=dict(option_A=features(), option_B=features()),
        identity={option: {name: dict(state=('insufficient' if name == 'information_coverage'
                                            else 'unclear' if name == 'assertion_scope' else 'unknown'),
            reason='信息不足不是错误', evidence_refs=[]) for name in joint.FEATURES}
            for option in ('option_A', 'option_B')})
    for option in value['identity'].values():
        option['response_role']['comparison'] = dict.fromkeys(joint.ROLE_FIELDS, '')
        option['self_fact']['comparison'] = dict(subject='', attribute='', prior_value='',
            response_value='', time_relation='unclear', claim_scope='unclear')
    return value


def test_385_dimensions_json_roundtrip_and_audit_fields_not_scored(layout, pair):
    blind, metadata = pair
    document = joint.channel_document(layout)
    assert json.loads(json.dumps(document)) == document
    assert len(document['feature_names']) == 385
    value = observations(blind)
    vectors = joint.option_vectors(joint.load_layout(layout), value, blind, metadata)
    assert all(vector.shape == (385,) and vector[352:].sum() == 7 for vector in vectors)
    changed = copy.deepcopy(value)
    changed['identity']['option_A']['self_fact']['reason'] = '理由不影响评分'
    changed['identity']['option_A']['self_fact']['comparison']['subject'] = '审阅用'
    changed['identity']['option_A']['response_role']['comparison']['context_subject'] = '另一对象'
    updated = joint.option_vectors(joint.load_layout(layout), changed, blind, metadata)
    assert all(np.array_equal(old, new) for old, new in zip(vectors, updated))


def test_unknown_and_insufficient_do_not_require_support(pair):
    blind, _ = pair
    assert joint.parse_response(json.dumps(observations(blind)), blind) == observations(blind)


@pytest.mark.parametrize('ref', ['option_A', 'fact:0', 'memory:0', 'context:99:0'])
def test_illegal_evidence_rejected(pair, ref):
    blind, _ = pair
    value = observations(blind)
    value['identity']['option_A']['response_role'].update(state='shifted', evidence_refs=[ref])
    with pytest.raises(ValueError, match='引用非法'):
        joint.parse_response(json.dumps(value), blind)


@pytest.mark.parametrize('refs', [[], ['context:0:0']])
def test_borrowing_requires_other_message(pair, refs):
    blind, _ = pair
    value = observations(blind)
    value['identity']['option_A']['experience_owner'].update(state='other_borrowed', evidence_refs=refs)
    with pytest.raises(ValueError):
        joint.parse_response(json.dumps(value), blind)


@pytest.mark.parametrize('change', [dict(time_relation='changed'), dict(claim_scope='non_asserted'),
                                   dict(attribute='')])
def test_fact_conflict_requires_scoped_comparison(pair, change):
    blind, _ = pair
    value = observations(blind)
    value['identity']['option_A']['self_fact'].update(state='contradicted', evidence_refs=['context:0:0'],
        comparison=dict(subject='本人', attribute='时间', prior_value='八点', response_value='九点',
                        time_relation='same', claim_scope='asserted'))
    value['identity']['option_A']['self_fact']['comparison'].update(change)
    with pytest.raises(ValueError, match='事实冲突'):
        joint.parse_response(json.dumps(value), blind)


def test_role_shift_requires_explicit_subject_comparison(pair):
    blind, _ = pair
    value = observations(blind)
    role = value['identity']['option_A']['response_role']
    role.update(state='shifted', evidence_refs=['context:1:0'])
    with pytest.raises(ValueError, match='回应角色错位'):
        joint.parse_response(json.dumps(value), blind)
    role['comparison'].update(context_speaker='同事', context_addressee='本人',
        context_subject='同事', context_proposition='评价同事的表现',
        response_subject='本人', response_proposition='把该评价接为针对本人的辩解')
    assert joint.parse_response(json.dumps(value), blind) == value


@pytest.mark.parametrize('change', [dict(context_subject=None), dict(extra='forbidden')])
def test_role_comparison_contract_rejects_missing_or_extra_fields(pair, change):
    blind, _ = pair
    value = observations(blind)
    value['identity']['option_A']['response_role']['comparison'].update(change)
    with pytest.raises(ValueError, match='回应角色比较字段'):
        joint.parse_response(json.dumps(value), blind)


@pytest.mark.parametrize('key', ['winner', 'probability_a', 'context_attribution'])
def test_verdict_and_legacy_table_cannot_be_smuggled(pair, key):
    blind, _ = pair
    with pytest.raises(ValueError, match='夹带判定'):
        joint.parse_response(json.dumps({**observations(blind), key: 'forbidden'}), blind)


def test_single_joint_call_no_initial_or_audit(pair):
    blind, _ = pair
    calls = []
    class Client:
        def run(self, prompt, schema):
            calls.append((prompt, schema))
            return json.dumps(observations(blind))
    assert joint.extract(Client(), blind) == observations(blind)
    assert len(calls) == 1
    assert set(calls[0][1]['properties']) == {'base', 'identity'}


def test_generic_prompt_does_not_encode_diagnostic_answers():
    prompt = joint.prompt_template()
    for phrase in ('桃花', '花心', '白菜', '品牌', '设计方案', '逛过', '全绿', '我臭'):
        assert phrase not in prompt


def test_prompt_distinguishes_subject_transfer_from_normal_topic_changes():
    prompt = joint.prompt_template()
    assert '接收者不等于被评价者' in prompt
    assert '回答后转问、新话题都不自动为shifted' in prompt
    assert '未发现冲突不等于consistent' in prompt
    assert '不用回复自身' in prompt


def test_prompt_separates_noncooperation_and_specific_claim_support():
    prompt = joint.prompt_template()
    assert '拒绝、纠正、不接受建议或终止讨论不等于主体挪用' in prompt
    assert '不衡量是否配合、采纳建议或完整回答' in prompt
    assert '同领域宽泛经历不能支持具体个人事实' in prompt
    assert '具体程度、时点、数量和状态' in prompt
    assert 'experience_owner为unknown，coverage为insufficient' in prompt


def test_registry_preserves_v1_and_rejects_unknown():
    from src.judge.features import identity_features
    assert identity_channels.resolve('identity_joint_v1') is identity_features
    assert identity_channels.resolve('identity_joint_v2') is joint
    with pytest.raises(ConfigError):
        identity_channels.resolve('identity_joint_v99')


def test_refined_policy_rejects_initial_llm():
    with pytest.raises(ConfigError, match='单一GBDT'):
        joint.require_policy(dict(feature_channel=joint.CHANNEL, decision_policy='gbdt_only', llm={}))


def test_factory_dispatches_refined_single_extractor_and_scorer(saved, case, monkeypatch):
    config, directory = saved
    calls = []
    class FeatureClient:
        def __init__(self, client_config):
            assert client_config == config['feature_llm']

        def cache_identity(self):
            return config['feature_llm']

        def run(self, prompt, schema):
            calls.append((prompt, schema))
            blind, _ = corrected.blind_case(case, ['八点'], ['九点'])
            return json.dumps(observations(blind))
    from src.judge.scoring import identity_refined_runtime
    monkeypatch.setattr(identity_refined_runtime, 'CodexJudgeClient', FeatureClient)
    monkeypatch.setattr(corrected.CodexJudgeClient, '__init__',
        lambda *args: pytest.fail('initial client must not be constructed'))
    judge = build_judge({}, dict(config=config, dir=directory))
    assert isinstance(judge, RefinedIdentityGBDTJudge)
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


@pytest.mark.parametrize('channel', ['identity_joint_v99', '', None])
def test_factory_rejects_unknown_channel_before_transport(saved, channel, monkeypatch):
    config, directory = saved
    from src.judge import codex_transport
    monkeypatch.setattr(codex_transport, 'install',
        lambda: pytest.fail('unsupported channel must not install transport'))
    with pytest.raises(ConfigError, match='unsupported training feature channel'):
        build_judge({}, dict(config={**config, 'feature_channel': channel}, dir=directory))


@pytest.mark.parametrize('channel', ['identity_joint_v1', 'identity_joint_v2'])
def test_factory_rejects_joint_channel_in_pairwise_mode(saved, channel):
    config, directory = saved
    with pytest.raises(ConfigError, match='纯GBDT模式'):
        build_judge({}, dict(config={**config, 'feature_channel': channel,
                                    'mode': 'pairwise_llm'}, dir=directory))
