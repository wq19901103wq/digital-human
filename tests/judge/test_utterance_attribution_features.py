import copy
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from src.infrastructure.config import ConfigError
from src.iteration import versions
from src.judge import codex_transport
from src.judge.features import identity_features as base, response_role_features as role
from src.judge.features import utterance_attribution_features as utterance
from src.judge.judge import build_judge
from src.judge.scoring import utterance_attribution_runtime as runtime
from src.share import versions as shares
from tests.judge.test_identity_features import bundle, case, layout, make_layout, pair
from tests.judge.test_identity_background_features import background_pair
from tests.judge.test_gbdt_judge import document
from tests.judge.test_response_role_features import (
    feature_observation as role_observation, offline_clients, role_config,
)


def observations(blind):
    return {**role_observation(blind), 'utterance_attribution': {
        'option_A': {'mentions': []}, 'option_B': {'mentions': []}}}


def config():
    return {**{key: value for key, value in role_config().items() if key not in role.OWNERSHIP},
            'feature_channel': utterance.CHANNEL}


def mention(blind, *, attributed='other', kind='direct', source_role='self'):
    row = next(row for row in base.build_input(blind)['context'] if row['role'] == source_role)
    return dict(reply_span=blind['option_A'][0], source_span=row['text'],
        attributed_role=attributed, source_kind=kind, context_message_refs=[row['ref']],
        reason='只记录原文和角色', alternative_reading='')


def controlled_blind(background_pair):
    blind = copy.deepcopy(background_pair[0])
    blind['context_original'] = [
        '<conversation_history><message role="self">小林的室友养猫</message>'
        '<message role="other">是吗</message></conversation_history>']
    blind['option_A'] = ['你不是说小林的室友养猫吗']
    blind['option_B'] = ['我也不太清楚']
    return blind


def test_original_requests_and_all_original_vector_dimensions_are_preserved(background_pair):
    blind, metadata = background_pair
    features = observations(blind)
    model = utterance.load_layout(make_layout(background_pair))
    parts = utterance.request_parts(blind, features)
    old_parts = role.request_parts(blind, features)
    for name, old in old_parts.items():
        assert {key: value for key, value in parts[name].items() if key != 'parser'} == {
            key: value for key, value in old.items() if key != 'parser'}
        raw = json.dumps(old['expected'])
        assert parts[name]['parser'](raw) == old['parser'](raw)
    before = role.option_vectors(model, {key: features[key] for key in ('base', 'response_role')}, blind, metadata)
    after = utterance.option_vectors(model, features, blind, metadata)
    for original, added in zip(before, after):
        np.testing.assert_array_equal(original, added[:-8])
        np.testing.assert_array_equal(added[-8:], [1, 0, 0, 0, 0, 0, 0, 0])


@pytest.mark.parametrize('source,attributed,index', [
    ('self', 'self', 4), ('self', 'other', 5), ('other', 'self', 6), ('other', 'other', 7)])
def test_source_is_message_speaker_not_proposition_subject(background_pair, source, attributed, index):
    blind = controlled_blind(background_pair)
    features = observations(blind)
    item = mention(blind, source_role=source, attributed=attributed)
    features['utterance_attribution']['option_A']['mentions'] = [item]
    parsed = utterance.parse_response(json.dumps(features), blind)
    vector = utterance.observation_vector(parsed['utterance_attribution']['option_A'],
                                         base.build_input(blind)['context'])
    np.testing.assert_array_equal(vector, np.eye(8)[index])


@pytest.mark.parametrize('kind', ['quoted_or_reported', 'ambiguous'])
def test_reported_or_ambiguous_speaker_does_not_create_role_transfer(background_pair, kind):
    blind = controlled_blind(background_pair)
    observation = {'mentions': [mention(blind, kind=kind)]}
    vector = utterance.observation_vector(observation, base.build_input(blind)['context'])
    assert vector[1] == 1
    assert vector[2] == (kind == 'quoted_or_reported')
    assert not vector[4:].any()


def test_repeated_words_by_both_roles_remain_ambiguous_even_when_only_one_ref_selected(background_pair):
    blind = controlled_blind(background_pair)
    item = mention(blind)
    blind['context_original'].append('<messages_to_reply><message role="other">小林的室友养猫</message></messages_to_reply>')
    parsed = utterance.parse_attribution_response(json.dumps({
        'option_A': {'mentions': [item]}, 'option_B': {'mentions': []}}), blind)
    vector = utterance.observation_vector(parsed['option_A'], base.build_input(blind)['context'])
    np.testing.assert_array_equal(vector, [0, 1, 0, 1, 0, 0, 0, 0])


@pytest.mark.parametrize('change', ['foreign_ref', 'source_text', 'reply_text', 'source_role',
                                   'winner', 'empty_direct', 'invalid_kind', 'duplicate_ref'])
def test_parser_rejects_fabricated_evidence_or_extra_decisions(background_pair, change):
    blind = controlled_blind(background_pair)
    item = mention(blind)
    value = {'option_A': {'mentions': [item]}, 'option_B': {'mentions': []}}
    if change == 'foreign_ref':
        item['context_message_refs'] = ['fact:0']
    elif change == 'source_text':
        item['source_span'] = '不存在的前文'
    elif change == 'reply_text':
        item['reply_span'] = '不存在的回复'
    elif change == 'source_role':
        item['source_role'] = 'other'
    elif change == 'winner':
        value['winner'] = 'A'
    elif change == 'empty_direct':
        item.update(source_span='', context_message_refs=[])
    elif change == 'duplicate_ref':
        item['context_message_refs'] *= 2
    else:
        item['source_kind'] = 'human'
    with pytest.raises(ValueError):
        utterance.parse_attribution_response(json.dumps(value), blind)


def test_unknown_source_and_normal_parallel_facts_are_not_mismatches(background_pair):
    blind = controlled_blind(background_pair)
    item = mention(blind, kind='ambiguous')
    item.update(source_span='', context_message_refs=[], attributed_role='unknown')
    value = {'option_A': {'mentions': [item]}, 'option_B': {'mentions': []}}
    parsed = utterance.parse_attribution_response(json.dumps(value), blind)
    context = base.build_input(blind)['context']
    np.testing.assert_array_equal(utterance.observation_vector(parsed['option_A'], context), [0, 1, 0, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(utterance.observation_vector(parsed['option_B'], context), [1, 0, 0, 0, 0, 0, 0, 0])


def test_extract_makes_only_three_independent_observation_requests(background_pair):
    blind = controlled_blind(background_pair)
    features = observations(blind)
    parts = utterance.request_parts(blind, features)
    calls = []
    class Client:
        def run(self, prompt, schema):
            name = tuple(parts)[len(calls)]
            assert (prompt, schema) == (parts[name]['prompt'], parts[name]['schema'])
            calls.append(name)
            return json.dumps(features[name])
    assert utterance.extract(Client(), blind) == features
    assert calls == ['base', 'response_role', 'utterance_attribution']


@pytest.mark.parametrize('field', ['ownership_semantics', 'ownership_correction', 'llm', 'fusion_file'])
def test_new_channel_rejects_post_scoring_paths(field):
    value = config()
    utterance.require_policy(value)
    value[field] = 'forbidden'
    with pytest.raises(ConfigError):
        utterance.require_policy(value)


def test_factory_and_live_prediction_use_only_new_gbdt(bundle, layout, background_pair, case, monkeypatch):
    original, directory = bundle
    assets = {'prompt.md': utterance.prompt_template().encode(),
        'base_layout.json': json.dumps(layout).encode(),
        'feature_channel.json': json.dumps(utterance.channel_document(layout)).encode(),
        'scorer.json': json.dumps(document(len(layout['feature_names']) + 12)).encode()}
    cfg = {**config(), 'runtime_sha256': original['runtime_sha256'],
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
    monkeypatch.setattr(utterance, 'extract', lambda client, blind, guard:
        extracted.append(blind) or observations(blind))
    judge = build_judge({}, {'config': cfg, 'dir': directory.parent / ref})
    assert isinstance(judge, runtime.UtteranceAttributionGBDTJudge)
    predictions = []
    monkeypatch.setattr(judge.scorer, 'probability_a', lambda left, right:
        predictions.append((left, right)) or np.asarray([.73]))
    judge.is_ai(case, ['九点'])
    assert len(predictions) == len(extracted) == 1
    assert predictions[0][0].shape[1] == len(layout['feature_names']) + 12
    assert judge.last_verdict['small_model_probability_a'] == .73
    assert not hasattr(judge, 'judge_client')


def test_request_does_not_include_gold_or_source_identifiers(background_pair):
    blind = controlled_blind(background_pair)
    blind.update(human_option='HIDDEN_ANSWER', case_id='HIDDEN_ID', generator_ref='HIDDEN_GENERATOR')
    prompt = utterance.prompt_for(blind)
    assert all(secret not in prompt for secret in ('HIDDEN_ANSWER', 'HIDDEN_ID', 'HIDDEN_GENERATOR'))
