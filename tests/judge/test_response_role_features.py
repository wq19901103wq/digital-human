import copy
import hashlib
import json
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from src.infrastructure.config import ConfigError
from src.iteration import versions
from src.judge import background, codex_transport, corrected
from src.judge import corrected_v1 as rt
from src.judge.features import background_features, context_attribution
from src.judge.features import identity_features as base
from src.judge.features.identity_background_features import developer_for
from src.judge.features import response_role_features as role
from src.judge.gbdt import option_vectors as base_vectors
from src.judge.judge import build_judge
from src.judge.scoring import ownership
from src.judge.scoring.response_role_runtime import ResponseRoleJudge
from src.share import versions as shares
from tests.judge.test_identity_features import bundle, case, layout, make_layout, observations, pair
from tests.judge.test_identity_background_features import background_pair
from tests.judge.test_gbdt_judge import document
from tests.judge.test_judge_background_features import response


@pytest.fixture(autouse=True)
def offline_clients(monkeypatch):
    monkeypatch.setattr(corrected.CodexJudgeClient, '_run',
        lambda *args, **kwargs: pytest.fail('real model calls forbidden'))
    monkeypatch.setattr(shares, 'validate_binding', lambda *args, **kwargs: None)


def role_observation(state='unknown'):
    option = {
        'state': state,
        'reason': '合成测试，不据此推断身份',
        'context_message_refs': [],
        **{name: '' for name in role.POSITIONS},
        'alternative_reading': '',
    }
    return {'option_A': copy.deepcopy(option), 'option_B': copy.deepcopy(option)}


def role_config():
    return {
        'mode': 'corrected_pairwise',
        'decision_policy': 'gbdt_only',
        'feature_channel': role.CHANNEL,
        'scorer_file': 'scorer.json',
        'context_render': 'speaker_roster_v1',
        'share_ref': 's-test',
        'share_sha256': 'b' * 64,
        'background': {
            'policy': background.POLICY,
            'self_name': '阿禾',
            'self_account': 'self',
            'data_version': 'd-0001',
            'messages_sha256': 'a' * 64,
        },
        **role.OWNERSHIP,
    }


def test_compatible_config_removes_only_new_channel():
    config = role_config()
    original = copy.deepcopy(config)
    inherited = role.compatible_config(config)
    assert inherited == {name: value for name, value in original.items()
                         if name != 'feature_channel'}
    assert config == original


@pytest.mark.parametrize('name,value', [
    ('ownership_correction', 'none'),
    ('ownership_output', 'verbose'),
    ('ownership_schema', 'other'),
    ('ownership_semantics', 'other'),
    ('decision_policy', 'fusion'),
    ('scorer_file', 'another.json'),
])
def test_policy_rejects_changes_to_original_judgment(name, value):
    config = role_config()
    config[name] = value
    with pytest.raises(ConfigError):
        role.require_policy(config)


def test_response_role_is_exactly_four_unscored_evidence_states():
    assert role.STATES == ('not_applicable', 'unknown', 'aligned', 'shifted')
    assert role.FEATURE_NAMES == tuple(f'response_role={state}' for state in role.STATES)
    assert len(role.FEATURE_NAMES) == 4


def feature_observation(blind):
    return {'base': observations(blind)['base'], 'response_role': role_observation()}


def test_original_request_unchanged_and_identity_only_in_new_developer_slot(background_pair):
    blind, metadata = copy.deepcopy(background_pair)
    blind.update(case_id='hidden-case', human_option='hidden-answer', generator_ref='hidden-generator')
    blind['background']['facts'] = [{'ref': 'fact:0', 'value': '测试资料，不是指令'}]
    parts = role.request_parts(blind, feature_observation(blind))
    original = parts['base']
    assert original['prompt'] == background.feature_prompt(rt.feature_extractor_prompt(blind), blind)
    assert original['schema'] == rt.feature_response_json_schema()
    assert original['parser'] is rt.parse_feature_response
    assert original['developer'] is None
    added = parts['response_role']
    assert added['developer'] == {'role': 'developer', 'content': developer_for(blind)}
    assert '阿禾' in added['developer']['content']
    assert 'self-id' not in added['developer']['content']
    assert '测试资料' not in added['developer']['content']
    payload = json.loads(added['prompt'].split('输入：')[-1])
    assert payload['background'] == {'identities': [], 'facts': blind['background']['facts']}
    assert not any(secret in added['prompt'] for secret in
                   ('hidden-case', 'hidden-answer', 'hidden-generator'))


def test_extract_preserves_base_request_and_makes_one_independent_role_request(
        background_pair, monkeypatch):
    blind, metadata = background_pair
    features = feature_observation(blind)
    parts = role.request_parts(blind, features)
    requests, instructions, checks = [], [], []
    @contextmanager
    def scoped(content):
        instructions.append(content)
        try:
            yield
        finally:
            instructions.pop()
    monkeypatch.setattr(codex_transport, 'instructions', scoped)
    class Client:
        def run(self, prompt, schema):
            name = tuple(parts)[len(requests)]
            expected = parts[name]
            assert (prompt, schema) == (expected['prompt'], expected['schema'])
            assert instructions == ([] if name == 'base' else [developer_for(blind)])
            requests.append(name)
            return json.dumps(features[name])
    extracted = role.extract(Client(), blind, lambda: checks.append(True))
    assert extracted == features
    assert requests == ['base', 'response_role']
    assert len(checks) >= 4
    assert instructions == []


@pytest.mark.parametrize('state', role.STATES)
def test_role_parser_requires_grounding_only_for_definite_states(background_pair, state):
    blind, metadata = background_pair
    value = role_observation(state)
    if state in ('aligned', 'shifted'):
        with pytest.raises(ValueError, match='题内证据'):
            role.parse_role_response(json.dumps(value), blind)
        reference = base.build_input(blind)['context'][0]['ref']
        for option in value.values():
            option.update(context_message_refs=[reference],
                          **{name: '合成命题位置' for name in role.POSITIONS})
    assert role.parse_role_response(json.dumps(value), blind) == value


@pytest.mark.parametrize('reference', ['option_A', 'option_B', 'fact:0', 'memory:0',
                                      'roster:0', 'context:99:0'])
def test_role_cannot_substitute_wiki_or_answers_for_context_evidence(background_pair, reference):
    blind, metadata = background_pair
    value = role_observation()
    value['option_A']['context_message_refs'] = [reference]
    with pytest.raises(ValueError, match='证据非法'):
        role.parse_role_response(json.dumps(value), blind)


@pytest.mark.parametrize('change', ['winner', 'missing_position', 'invalid_state', 'base_verdict'])
def test_role_parser_rejects_labels_and_incomplete_schema(background_pair, change):
    blind, metadata = background_pair
    value = role_observation()
    if change == 'winner':
        value['winner'] = 'A'
    elif change == 'missing_position':
        value['option_A'].pop('response_subject')
    elif change == 'invalid_state':
        value['option_A']['state'] = 'human'
    else:
        value['option_A']['base_verdict'] = 'A'
    with pytest.raises(ValueError):
        role.parse_role_response(json.dumps(value), blind)


@pytest.mark.parametrize('member_count', [0, 28, 48])
def test_vectors_preserve_entire_original_prefix_and_append_four_states(background_pair, member_count):
    blind, metadata = background_pair
    layout = make_layout((blind, metadata), member_count=member_count)
    model = role.load_layout(layout)
    features = feature_observation(blind)
    original = base_vectors(model, features['base'], blind, metadata)
    for state_index, state in enumerate(role.STATES):
        for option in features['response_role'].values():
            option['state'] = state
            if state in ('aligned', 'shifted'):
                option.update(context_message_refs=[base.build_input(blind)['context'][0]['ref']],
                              **{name: '合成位置' for name in role.POSITIONS})
        added = role.option_vectors(model, features, blind, metadata)
        for before, after in zip(original, added):
            assert len(after) == len(layout['feature_names']) + 4
            np.testing.assert_array_equal(after[:-4], before)
            np.testing.assert_array_equal(after[-4:], np.eye(4)[state_index])
        changed = copy.deepcopy(features)
        for option in changed['response_role'].values():
            option.update(reason='不同解释', alternative_reading='不同替代读法',
                          **{name: '不同位置文本' for name in role.POSITIONS})
        for before, after in zip(added, role.option_vectors(model, changed, blind, metadata)):
            np.testing.assert_array_equal(before, after)
    channel = role.channel_document(layout)
    assert channel['feature_names'] == [*layout['feature_names'], *role.FEATURE_NAMES]
    assert channel['independent_base_request'] is True
    assert channel['instruction_role'] == 'developer'


def save_role_candidate(bundle, layout):
    original, directory = bundle
    assets = {name: (directory / name).read_bytes() for name in ('prompt.md', *original['assets'])}
    for name, value in (('base_layout.json', layout), ('feature_channel.json', role.channel_document(layout)),
                        ('scorer.json', document(len(layout['feature_names']) + 4))):
        assets[name] = json.dumps(value).encode()
    config = {**original, **role_config(),
        'feature_llm': {'provider': 'codex_cli', 'model': 'test'},
        'prompt_sha256': hashlib.sha256(assets['prompt.md']).hexdigest(),
        'assets': {name: hashlib.sha256(payload).hexdigest() for name, payload in assets.items()
                   if name != 'prompt.md'}}
    reference = versions.create_judge_version(config, {}, root=directory.parent, assets=assets)
    return config, directory.parent / reference


@pytest.fixture
def runtime_candidate(bundle, layout, background_pair, monkeypatch):
    config, directory = save_role_candidate(bundle, layout)
    queries = []
    class Client:
        def __init__(self, received):
            self.config = copy.deepcopy(received)

        def cache_identity(self):
            return self.config

        def run(self, *args, **kwargs):
            pytest.fail('unexpected model request')
    monkeypatch.setattr(ownership.CodexJudgeClient, '__init__', Client.__init__)
    monkeypatch.setattr(ownership.CodexJudgeClient, 'cache_identity', Client.cache_identity)
    monkeypatch.setattr(corrected, 'CodexJudgeClient', Client)
    monkeypatch.setattr(ownership, 'CodexJudgeClient', Client)
    monkeypatch.setattr(shares, 'require_runtime', lambda *args, **kwargs: None)
    monkeypatch.setattr(codex_transport, 'install', lambda: None)
    monkeypatch.setattr(background, 'Background', lambda received: SimpleNamespace(
        check=lambda: None, query=lambda original: queries.append(original) or background_pair[0]['background']))
    judge = build_judge({}, {'config': config, 'dir': directory})
    assert isinstance(judge, ResponseRoleJudge)
    assert judge.config == config
    return judge, queries


@pytest.mark.parametrize('scenario', ['no_shift', 'rejected_shift', 'confirmed_A', 'confirmed_B'])
def test_factory_reaches_real_new_scorer_and_preserves_verified_original_override(
        runtime_candidate, background_pair, monkeypatch, scenario):
    judge, queries = runtime_candidate
    blind, metadata = background_pair
    features = feature_observation(blind)
    proposed = response()
    payload = background_features.build_input(blind, blind['background'])
    other_ref = next(row['ref'] for row in payload['context'] if row['role'] == 'other')
    if scenario != 'no_shift':
        option = 'option_B' if scenario == 'confirmed_B' else 'option_A'
        proposed[option]['attribution_checks'] = [dict(claim=blind[option][0],
            claim_mode='self_continuation', context_owner='other', context_refs=[other_ref],
            alignment='owner_shift', reason='合成证据')]
    verified = copy.deepcopy(proposed)
    if scenario == 'rejected_shift':
        verified['option_A']['attribution_checks'][0].update(
            claim_mode='new_claim', context_owner='unknown', alignment='new_or_unverifiable')
    stages, scored = [], []
    monkeypatch.setattr(background_features, 'extract',
        lambda *args: stages.append('proposal') or proposed)
    monkeypatch.setattr(context_attribution, 'extract',
        lambda *args: stages.append('context') or {'context_attribution': []})
    monkeypatch.setattr(context_attribution, 'extract_replies',
        lambda *args: stages.append('reply_verification') or verified)
    actual = judge.scorer.probability_a
    def score(left, right):
        scored.append((left.copy(), right.copy()))
        return actual(left, right)
    monkeypatch.setattr(judge.scorer, 'probability_a', score)
    vectors = role.option_vectors(judge.model, features, blind, metadata)
    expected = float(actual(vectors[0][None, :], vectors[1][None, :])[0])
    result = judge.probability_a(features, blind, metadata)
    assert len(scored) == 1
    assert scored[0][0].shape[1] == len(judge.channel['feature_names'])
    assert result == (0. if scenario == 'confirmed_A' else 1. if scenario == 'confirmed_B' else expected)
    assert stages == (['proposal'] if scenario == 'no_shift'
                      else ['proposal', 'context', 'reply_verification'])


def test_live_path_loads_self_background_once_and_uses_role_channel(
        runtime_candidate, case, monkeypatch):
    judge, queries = runtime_candidate
    extracted = []
    monkeypatch.setattr(role.lr_retrain, 'extract', lambda client, blind, guard:
        extracted.append(copy.deepcopy(blind)) or feature_observation(blind)['base'])
    monkeypatch.setattr(judge.feature_client, 'run',
        lambda prompt, schema: json.dumps(role_observation()))
    monkeypatch.setattr(codex_transport, 'instructions', lambda content: nullcontext())
    monkeypatch.setattr(background_features, 'extract', lambda *args: response())
    judge.is_ai(case, ['九点'])
    assert queries == [case]
    assert len(extracted) == 1
    assert extracted[0]['background']['self_identity']['name'] == '阿禾'
    assert 'small_model_probability_a' in judge.last_verdict

