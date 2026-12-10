from copy import deepcopy
import json
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from src.infrastructure.cache import digest
from src.infrastructure.config import ConfigError
from src.judge import corrected, corrected_v1
from src.judge.features import identity_background_features as previous
from src.judge.features import identity_group_features as joint
from src.judge.judge import build_judge
from src.judge.scoring import identity_background_runtime, identity_bindings, identity_channels, identity_group_runtime
from src.judge.scoring.identity_group_runtime import GroupPatternIdentityGBDTJudge
from src.share import versions as shares
from test_identity_background_features import background_pair, identity_config, saved_background
from test_identity_features import bundle, case, layout, pair, save_channel
from test_identity_refined_features import observations


@pytest.fixture
def group_config(identity_config):
    return {**identity_config, 'feature_channel': joint.CHANNEL}


@pytest.fixture
def saved_group(bundle, layout, group_config):
    config, directory = save_channel(bundle, layout, joint)
    return {**config, **group_config}, directory


def test_prompt_restores_only_the_original_group_sentence(background_pair):
    blind, _ = background_pair
    original = previous.prompt_template()
    restored = joint.prompt_template()
    assert restored.count(joint.GROUP_PATTERN_GUIDANCE) == 1
    assert joint.GROUP_PATTERN_GUIDANCE not in original
    assert restored.replace(joint.GROUP_PATTERN_GUIDANCE, '', 1) == original
    assert joint.GROUP_PATTERN_GUIDANCE in corrected_v1.feature_extractor_prompt(blind)
    assert joint.developer_for(blind) == previous.developer_for(blind)
    assert joint.DEVELOPER_TEMPLATE == previous.DEVELOPER_TEMPLATE


def test_group_channel_changes_request_identity_not_features(background_pair, layout):
    blind, metadata = background_pair
    assert joint.build_input(blind) == {**previous.build_input(blind), 'channel': joint.CHANNEL}
    assert digest(joint.prompt_for(blind)) != digest(previous.prompt_for(blind))
    assert joint.response_schema(blind) == previous.response_schema(blind)
    features = observations(blind)
    assert joint.parse_response(json.dumps(features), blind) == features
    assert joint.FEATURES is previous.FEATURES
    assert joint.STATES is previous.STATES
    assert joint.IDENTITY_NAMES is previous.IDENTITY_NAMES
    current = joint.option_vectors(joint.load_layout(layout), features, blind, metadata)
    original = previous.option_vectors(previous.load_layout(layout), features, blind, metadata)
    assert all(np.array_equal(restored, old) for restored, old in zip(current, original))
    document = joint.channel_document(layout)
    assert document['feature_names'] == previous.channel_document(layout)['feature_names']
    assert document['channel'] == joint.CHANNEL
    assert 'judge/features/identity_group_features.py' in document['code']
    assert 'judge/scoring/identity_group_runtime.py' in document['code']


def test_group_factory_queries_background_extracts_and_scores_once(
        saved_group, background_pair, case, monkeypatch):
    config, directory = saved_group
    wiki = background_pair[0]['background']
    queries, requests, scores, instructions = [], [], [], []
    from src.judge import codex_transport

    @contextmanager
    def instruction_scope(content):
        instructions.append(content)
        yield

    monkeypatch.setattr(codex_transport, 'instructions', instruction_scope)
    monkeypatch.setattr(shares, 'require_runtime', lambda *args, **kwargs: None)
    monkeypatch.setattr(identity_group_runtime, 'Background', lambda received:
        SimpleNamespace(check=lambda: None, query=lambda original: queries.append(original) or wiki))

    class FeatureClient:
        def __init__(self, received):
            assert received == config['feature_llm']

        def cache_identity(self):
            return config['feature_llm']

        def run(self, prompt, schema):
            payload = json.loads(prompt.split('\n输入：')[-1])
            assert payload['channel'] == joint.CHANNEL
            assert payload['background'] == {key: value for key, value in wiki.items()
                                             if key != 'self_identity'}
            assert '阿禾' in instructions[-1]
            assert joint.GROUP_PATTERN_GUIDANCE in prompt
            requests.append((prompt, schema))
            return json.dumps(observations(payload))

    monkeypatch.setattr(identity_group_runtime, 'CodexJudgeClient', FeatureClient)
    monkeypatch.setattr(corrected.CodexJudgeClient, '__init__',
        lambda *args: pytest.fail('initial verdict client forbidden'))
    judge = build_judge({}, dict(config=config, dir=directory))
    assert isinstance(judge, GroupPatternIdentityGBDTJudge)
    assert not hasattr(judge, 'client')
    original_probability = judge.scorer.probability_a

    def probability(left, right):
        scores.append((left.shape, right.shape))
        return original_probability(left, right)

    monkeypatch.setattr(judge.scorer, 'probability_a', probability)
    judge.is_ai(case, ['九点'])
    assert queries == [case]
    assert len(requests) == len(scores) == len(instructions) == 1
    assert scores == [((1, 385), (1, 385))]
    assert 'base_verdict' not in judge.last_verdict
    assert 'correction_applied' not in judge.last_verdict


@pytest.mark.parametrize('key', ['ownership_correction', 'ownership_role_correction',
    'ownership_semantics', 'ownership_schema', 'ownership_output', 'ownership_new_path',
    'contribution_correction', 'llm', 'fusion_file'])
def test_group_factory_rejects_extra_decision_paths_before_transport(saved_group, key, monkeypatch):
    config, directory = saved_group
    from src.judge import codex_transport
    monkeypatch.setattr(codex_transport, 'install',
        lambda: pytest.fail('policy rejection must precede dispatch'))
    with pytest.raises(ConfigError):
        build_judge({}, dict(config={**config, key: {}}, dir=directory))


def test_group_channel_does_not_accept_old_assets_or_replay(bundle, layout, group_config, monkeypatch):
    config, directory = save_channel(bundle, layout, previous)
    monkeypatch.setattr(shares, 'require_runtime', lambda *args, **kwargs: None)
    with pytest.raises(ConfigError, match='未认证'):
        GroupPatternIdentityGBDTJudge({**config, **group_config}, directory)
    with pytest.raises(ConfigError):
        joint.require_policy(group_config, replay=object())
    with pytest.raises(ConfigError):
        joint.require_policy({**group_config, 'feature_channel': previous.CHANNEL})
    with pytest.raises(ConfigError):
        previous.require_policy(group_config)
    assert identity_channels.resolve(joint.CHANNEL) is joint
    assert identity_channels.for_kind('identity_background_group_gbdt_v1') is joint
    assert identity_channels.for_kind('identity_background_gbdt_v1') is previous


@pytest.mark.parametrize('channel_name', ['background', 'group'])
def test_runtime_uses_the_certified_frozen_channel(
        saved_background, saved_group, channel_name, monkeypatch):
    module, channel, saved = (
        (identity_background_runtime, previous, saved_background) if channel_name == 'background'
        else (identity_group_runtime, joint, saved_group))
    config, directory = saved
    frozen = json.loads((directory / 'feature_channel.json').read_text())
    current = deepcopy(frozen)
    current['code']['judge/background.py'] = 'compatible-current-code'
    monkeypatch.setattr(channel, 'channel_document', lambda layout: current)
    monkeypatch.setattr(identity_bindings, 'TRANSITIONS', frozenset({
        (channel.CHANNEL, digest(frozen['code']), digest(current['code']))}))
    monkeypatch.setattr(shares, 'require_runtime', lambda *args, **kwargs: None)
    monkeypatch.setattr(module, 'Background', lambda config: SimpleNamespace(check=lambda: None))
    constructor = (module.BackgroundIdentityGBDTJudge if channel_name == 'background'
                   else module.GroupPatternIdentityGBDTJudge)
    judge = constructor(config, directory, feature_client=object())
    assert judge.channel == frozen
    monkeypatch.setattr(identity_bindings, 'TRANSITIONS', frozenset())
    with pytest.raises(ConfigError, match='未认证'):
        constructor(config, directory, feature_client=object())
