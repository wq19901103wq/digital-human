import copy
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from src.infrastructure.config import ConfigError
from src.iteration import versions
from src.judge import background, codex_transport, corrected
from src.judge.features import background_features, context_attribution
from src.judge.features import response_role_features as role
from src.judge.features import utterance_attribution_features as utterance
from src.judge.features import utterance_correction_features as channel
from src.judge.judge import build_judge
from src.judge.scoring import ownership
from src.judge.scoring.utterance_correction_runtime import UtteranceCorrectionJudge
from src.share import versions as shares
from tests.judge.test_identity_features import bundle, case, layout, make_layout, pair
from tests.judge.test_identity_background_features import background_pair
from tests.judge.test_gbdt_judge import document
from tests.judge.test_judge_background_features import response
from tests.judge.test_response_role_features import offline_clients, role_config
from tests.judge.test_utterance_attribution_features import observations


def test_observation_requests_and_encoding_are_unchanged(background_pair):
    blind, metadata = background_pair
    features = observations(blind)
    layout = make_layout(background_pair)
    model = channel.load_layout(layout)
    original = utterance.request_parts(blind, features)
    actual = channel.request_parts(blind, features)
    assert tuple(actual) == tuple(original)
    for name, part in original.items():
        assert {key: value for key, value in actual[name].items() if key != 'parser'} == {
            key: value for key, value in part.items() if key != 'parser'}
        raw = json.dumps(part['expected'])
        assert actual[name]['parser'](raw) == part['parser'](raw)
    inherited = {key: features[key] for key in ('base', 'response_role')}
    prefix = role.option_vectors(model, inherited, blind, metadata)
    vectors = channel.option_vectors(model, features, blind, metadata)
    for before, after in zip(prefix, vectors):
        np.testing.assert_array_equal(before, after[:-8])
        np.testing.assert_array_equal(after[-8:], [1, 0, 0, 0, 0, 0, 0, 0])
    frozen = channel.channel_document(layout)
    assert frozen['inherited_channel'] == utterance.channel_document(layout)
    assert frozen['ownership'] == role.OWNERSHIP


def test_new_channel_keeps_old_correction_and_does_not_relax_old_channel():
    config = {**role_config(), 'feature_channel': channel.CHANNEL}
    channel.require_policy(config)
    assert channel.compatible_config(config) == {
        key: value for key, value in config.items() if key != 'feature_channel'}
    with pytest.raises(ConfigError):
        utterance.require_policy(config)
    for name in role.OWNERSHIP:
        changed = copy.deepcopy(config)
        changed.pop(name)
        with pytest.raises(ConfigError):
            channel.require_policy(changed)


@pytest.fixture
def runtime_candidate(bundle, layout, background_pair, monkeypatch):
    original, directory = bundle
    assets = {name: (directory / name).read_bytes() for name in ('prompt.md', *original['assets'])}
    for name, value in (('base_layout.json', layout),
                        ('feature_channel.json', channel.channel_document(layout)),
                        ('scorer.json', document(len(layout['feature_names']) + 12))):
        assets[name] = json.dumps(value).encode()
    config = {**original, **role_config(), 'feature_channel': channel.CHANNEL,
        'feature_llm': {'provider': 'codex_cli', 'model': 'test'},
        'prompt_sha256': hashlib.sha256(assets['prompt.md']).hexdigest(),
        'assets': {name: hashlib.sha256(payload).hexdigest() for name, payload in assets.items()
                   if name != 'prompt.md'}}
    reference = versions.create_judge_version(config, {}, root=directory.parent, assets=assets)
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
    judge = build_judge({}, {'config': config, 'dir': directory.parent / reference})
    assert isinstance(judge, UtteranceCorrectionJudge)
    assert judge.config == config
    return judge, queries


@pytest.mark.parametrize('scenario', ['no_shift', 'rejected_shift', 'confirmed_A', 'confirmed_B'])
def test_real_scorer_is_followed_by_original_verified_correction(
        runtime_candidate, background_pair, monkeypatch, scenario):
    judge, queries = runtime_candidate
    blind, metadata = background_pair
    features = observations(blind)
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
    vectors = channel.option_vectors(judge.model, features, blind, metadata)
    expected = float(actual(vectors[0][None, :], vectors[1][None, :])[0])
    result = judge.probability_a(features, blind, metadata)
    assert len(scored) == 1
    assert scored[0][0].shape[1] == len(judge.channel['feature_names'])
    assert result == (0. if scenario == 'confirmed_A' else 1. if scenario == 'confirmed_B' else expected)
    assert stages == (['proposal'] if scenario == 'no_shift'
                      else ['proposal', 'context', 'reply_verification'])


def test_live_path_loads_self_background_once(runtime_candidate, case, monkeypatch):
    judge, queries = runtime_candidate
    extracted = []
    monkeypatch.setattr(channel, 'extract', lambda client, blind, guard:
        extracted.append(copy.deepcopy(blind)) or observations(blind))
    monkeypatch.setattr(background_features, 'extract', lambda *args: response())
    judge.is_ai(case, ['九点'])
    assert queries == [case]
    assert len(extracted) == 1
    assert extracted[0]['background']['self_identity']['name'] == '阿禾'
    assert 'small_model_probability_a' in judge.last_verdict
