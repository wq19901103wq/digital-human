import copy
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from src.infrastructure.config import ConfigError
from src.iteration import versions
from src.judge import codex_transport
from src.judge.features import citation_features as citation, reply_quality_features as quality
from src.judge.judge import build_judge
from src.judge.scoring import identity_channels, reply_quality_runtime as runtime
from src.share import versions as shares
from tests.judge.test_identity_features import bundle, case, layout, make_layout, pair
from tests.judge.test_identity_background_features import background_pair
from tests.judge.test_gbdt_judge import document
from tests.judge.test_response_role_features import offline_clients
from tests.judge.test_utterance_attribution_features import config, observations


def quality_observations():
    return {option: {name: dict(state='unknown', reply_span='', evidence=[], reason='资料不足')
        for name in quality.DIMENSIONS} for option in ('option_A', 'option_B')}


def features(blind):
    return dict(observations(blind), reply_quality=quality_observations())


def definite(blind, state='problem'):
    row = quality.build_input(blind)['context'][0]
    return dict(state=state, reply_span=blind['option_A'][0],
        evidence=[dict(ref=row['ref'], span=row['text'])], reason='按当前上下文观察')


@pytest.mark.parametrize('member_count', [28, 31])
def test_original_requests_and_vector_prefix_are_unchanged(background_pair, member_count):
    blind, metadata = background_pair
    value = features(blind)
    parts = quality.request_parts(blind, value)
    previous = citation.request_parts(blind, observations(blind))
    assert tuple(parts) == (*previous, 'reply_quality')
    for name, old in previous.items():
        assert {key: item for key, item in parts[name].items() if key != 'parser'} == {
            key: item for key, item in old.items() if key != 'parser'}
        raw = json.dumps(old['expected'])
        assert parts[name]['parser'](raw) == old['parser'](raw)
    model = quality.load_layout(make_layout(background_pair, member_count=member_count))
    before = citation.option_vectors(model, observations(blind), blind, metadata)
    after = quality.option_vectors(model, value, blind, metadata)
    assert len(quality.FEATURE_NAMES) == 44
    for original, added in zip(before, after):
        np.testing.assert_array_equal(original, added[:-44])
        np.testing.assert_array_equal(added[-44:].reshape(11, 4), [[0, 0, 1, 0]] * 11)


def test_states_are_independent_and_reasons_never_affect_vectors(background_pair):
    blind, metadata = background_pair
    value = features(blind)
    value['reply_quality']['option_A']['group_echo'] = definite(blind, 'supported')
    value['reply_quality']['option_A']['self_repetition']['state'] = 'not_applicable'
    value['reply_quality']['option_B']['group_echo'].update(
        definite(blind), reply_span=blind['option_B'][0])
    model = quality.load_layout(make_layout(background_pair))
    before = quality.option_vectors(model, value, blind, metadata)
    left, right = (vector[-44:].reshape(11, 4) for vector in before)
    names = list(quality.DIMENSIONS)
    np.testing.assert_array_equal(left[names.index('group_echo')], [1, 0, 0, 0])
    np.testing.assert_array_equal(right[names.index('group_echo')], [0, 1, 0, 0])
    np.testing.assert_array_equal(left[names.index('self_repetition')], [0, 0, 0, 1])
    for option in value['reply_quality'].values():
        for observation in option.values():
            observation['reason'] = '不同说明但相同观察'
    for original, changed in zip(before, quality.option_vectors(model, value, blind, metadata)):
        np.testing.assert_array_equal(original, changed)


@pytest.mark.parametrize('change', ['missing_dimension', 'winner', 'label', 'invalid_state',
    'wrong_option_span', 'empty_reply', 'empty_evidence', 'foreign_ref', 'invented_source',
    'empty_source', 'extra_source_field', 'non_list_evidence', 'too_many_sources'])
def test_observation_parser_rejects_unbound_evidence_and_decisions(background_pair, change):
    blind, _ = background_pair
    value = quality_observations()
    item = definite(blind)
    value['option_A']['target_alignment'] = item
    if change == 'missing_dimension':
        value['option_A'].pop('social_intent')
    elif change == 'winner':
        value['winner'] = 'A'
    elif change == 'label':
        item['source_label'] = 'AI'
    elif change == 'invalid_state':
        item['state'] = 'false'
    elif change == 'wrong_option_span':
        item['reply_span'] = blind['option_B'][0]
    elif change == 'empty_reply':
        item['reply_span'] = ''
    elif change == 'empty_evidence':
        item['evidence'] = []
    elif change == 'foreign_ref':
        item['evidence'][0]['ref'] = 'future:0'
    elif change == 'invented_source':
        item['evidence'][0]['span'] = '不存在的资料'
    elif change == 'empty_source':
        item['evidence'][0]['span'] = ' '
    elif change == 'extra_source_field':
        item['evidence'][0]['source_role'] = 'self'
    elif change == 'non_list_evidence':
        item['evidence'] = {}
    else:
        item['evidence'] *= 4
    with pytest.raises(ValueError):
        quality.parse_observations(json.dumps(value), blind)


def test_background_refs_preserve_relationship_paths_and_cannot_impersonate_context(background_pair):
    blind = copy.deepcopy(background_pair[0])
    blind['background']['facts'] = [{'person': '同事', 'habit~/name': '惯用叫法', 'verified': True}]
    payload = quality.build_input(blind)
    ref = 'background:/facts/0/habit~0~1name'
    assert dict(ref=ref, text='惯用叫法') in payload['background']
    assert dict(ref='background:/facts/0/verified', text='true') in payload['background']
    value = quality_observations()
    item = definite(blind, 'supported')
    item['evidence'] = [dict(ref=ref, span='惯用叫法')]
    value['option_A']['identity_addressing'] = item
    assert quality.parse_observations(json.dumps(value), blind) == value
    item['evidence'][0]['ref'] = payload['context'][0]['ref']
    with pytest.raises(ValueError):
        quality.parse_observations(json.dumps(value), blind)
    schema = quality.response_schema(blind)
    allowed = schema['properties']['option_A']['properties']['identity_addressing']['properties']['evidence']['items']['properties']['ref']['enum']
    assert ref in allowed


def test_prompt_excludes_gold_and_preserves_unknown_and_normal_expression_boundaries(background_pair):
    blind = copy.deepcopy(background_pair[0])
    blind.update(human_option='HIDDEN_ANSWER', case_id='HIDDEN_ID', generator_ref='HIDDEN_GENERATOR')
    prompt = quality.prompt_for(blind)
    assert all(secret not in prompt for secret in ('HIDDEN_ANSWER', 'HIDDEN_ID', 'HIDDEN_GENERATOR'))
    assert all(name in prompt for name in quality.DIMENSIONS)
    assert 'role=self仅证明消息归属，不证明本人手发' in prompt
    assert '资料不足不是problem，也不是supported' in prompt
    assert '保留合理推断' in prompt and '首次接梗和自我重复' in prompt


def test_extraction_adds_only_one_request_and_can_reuse_saved_original_features(background_pair):
    blind, _ = background_pair
    value = features(blind)
    parts = quality.request_parts(blind, value)
    calls, checks = [], []

    class Client:
        def run(self, prompt, schema):
            name = list(parts)[len(calls)]
            assert (prompt, schema) == (parts[name]['prompt'], parts[name]['schema'])
            calls.append(name)
            return json.dumps(value[name])

    assert quality.extract(Client(), blind) == value
    assert calls == ['base', 'response_role', 'utterance_attribution', 'reply_quality']
    calls.clear()
    client = SimpleNamespace(run=lambda prompt, schema:
        calls.append((prompt, schema)) or json.dumps(value['reply_quality']))
    assert quality.extract_observations(client, blind, lambda: checks.append(True)) == value['reply_quality']
    assert len(calls) == 1 and len(checks) == 2


@pytest.mark.parametrize('field', ['ownership_correction', 'llm', 'fusion_file', 'contribution_correction'])
def test_quality_channel_disallows_rule_override_and_is_not_a_training_alias(field):
    cfg = dict(config(), feature_channel=quality.CHANNEL)
    quality.require_policy(cfg)
    assert identity_channels.resolve(quality.CHANNEL) is quality
    assert quality.CHANNEL not in identity_channels.KINDS.values()
    cfg[field] = 'forbidden'
    with pytest.raises(ConfigError):
        quality.require_policy(cfg)


def test_factory_uses_all_features_and_a_single_gbdt(bundle, layout, background_pair, case, monkeypatch):
    original, directory = bundle
    channel = quality.channel_document(layout)
    assert channel['feature_names'][:-44] == citation.channel_document(layout)['feature_names']
    assets = {'prompt.md': quality.prompt_template().encode(),
        'base_layout.json': json.dumps(layout).encode(),
        'feature_channel.json': json.dumps(channel).encode(),
        'scorer.json': json.dumps(document(len(channel['feature_names']))).encode()}
    cfg = {**config(), 'feature_channel': quality.CHANNEL, 'runtime_sha256': original['runtime_sha256'],
        'feature_llm': {'provider': 'codex_cli', 'model': 'test'},
        'prompt_sha256': hashlib.sha256(assets['prompt.md']).hexdigest(),
        'assets': {name: hashlib.sha256(payload).hexdigest() for name, payload in assets.items() if name != 'prompt.md'}}
    ref = versions.create_judge_version(cfg, {}, root=directory.parent, assets=assets)
    monkeypatch.setattr(shares, 'require_runtime', lambda *args, **kwargs: None)
    monkeypatch.setattr(codex_transport, 'install', lambda: None)
    monkeypatch.setattr(runtime, 'Background', lambda cfg: SimpleNamespace(
        check=lambda: None, query=lambda case: background_pair[0]['background']))
    monkeypatch.setattr(runtime, 'CodexJudgeClient', lambda cfg: SimpleNamespace(cache_identity=lambda: cfg))
    extracted = []
    monkeypatch.setattr(quality, 'extract', lambda client, blind, guard:
        extracted.append(blind) or features(blind))
    judge = build_judge({}, {'config': cfg, 'dir': directory.parent / ref})
    assert isinstance(judge, runtime.ReplyQualityJudge)
    predictions = []
    monkeypatch.setattr(judge.scorer, 'probability_a', lambda left, right:
        predictions.append((left, right)) or np.asarray([.73]))
    judge.is_ai(case, ['九点'])
    assert len(predictions) == len(extracted) == 1
    assert predictions[0][0].shape[1] == len(channel['feature_names'])
    assert judge.last_verdict['small_model_probability_a'] == .73
    assert not hasattr(judge, 'judge_client')
