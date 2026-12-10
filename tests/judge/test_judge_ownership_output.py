"""Compact explanations preserve scoring, evidence and unchanged request caches."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from src.infrastructure import cache
from src.infrastructure.config import ConfigError
from src.iteration import runtime
from src.judge import background, codex_transport
from src.judge import judge as factory
from src.judge.features import background_features, context_attribution
from src.judge.scoring import ownership, ownership_output
from tests.judge.test_judge_background_features import response
from tests.judge.test_judge_ownership import BLIND, evidence


@pytest.fixture
def config():
    return {'mode': 'corrected_pairwise', 'decision_policy': 'gbdt_only',
            'ownership_correction': ownership.VERIFIED_POLICY,
            'ownership_output': ownership_output.VARIANT,
            'context_render': 'speaker_roster_v1',
            'llm': {'model': 'test', 'reasoning_effort': 'low', 'codex_cli_version': 'test'},
            'background': {'policy': background.POLICY, 'self_name': '阿禾',
                'self_account': 'self', 'data_version': 'd-0001', 'messages_sha256': 'a' * 64},
            'share_ref': 's-0001', 'share_sha256': 'b' * 64}


@pytest.fixture
def clients(monkeypatch):
    monkeypatch.setattr(ownership.CodexJudgeClient, '__init__',
                        lambda self, config: setattr(self, 'config', config))
    return {'model': 'test', 'reasoning_effort': 'medium', 'codex_cli_version': 'test'}


@pytest.fixture
def initialized_judge(config, clients, monkeypatch, tmp_path):
    def initialize(judge, frozen, directory, *args, **kwargs):
        judge.config = frozen
        judge.feature_client = object()
        judge._check_sources = lambda: None
    monkeypatch.setattr(ownership.GBDTJudge, '__init__', initialize)
    monkeypatch.setattr(ownership.GBDTJudge, 'probability_a', lambda *args: .8)
    return ownership_output.CompactOwnershipJudge(config, tmp_path)


@pytest.mark.parametrize('stage', ['proposal', 'reply_verification'])
def test_new_request_cache_is_isolated_and_reusable(clients, monkeypatch, stage):
    requests = []
    stored = {}
    identities = []
    def run(client, prompt, schema):
        requests.append((prompt, schema))
        return 'parsed'
    def memo(layer, identity, compute, **kwargs):
        identities.append(deepcopy(identity))
        key = cache.digest(identity)
        if key not in stored:
            stored[key] = compute()
        return stored[key]
    monkeypatch.setattr(ownership.CodexJudgeClient, '_run', run)
    monkeypatch.setattr(cache, 'memo', memo)
    old = ownership._PolicyClient(clients, stage)
    compact = ownership_output._CompactPolicyClient(clients, stage)
    schema = {'type': 'object'}
    assert old.run('original prompt', schema) == 'parsed'
    assert compact.run('original prompt', schema) == 'parsed'
    assert compact.run('original prompt', schema) == 'parsed'
    assert len(requests) == 2
    assert requests == [('original prompt', schema),
                        (ownership_output.INSTRUCTIONS + '\n\noriginal prompt', schema)]
    assert 'ownership_output' not in identities[0]['client']
    assert identities[1] == identities[2] and identities[0] != identities[1]
    new_identity = dict(identities[1]['client'])
    assert new_identity.pop('ownership_output') == ownership_output.VARIANT
    assert new_identity.pop('ownership_output_adapter') == cache.code_digest(ownership_output.__file__)
    assert new_identity == identities[0]['client']


def test_only_reason_bearing_clients_change(initialized_judge, clients):
    judge = initialized_judge
    assert type(judge.ownership_client) is ownership_output._CompactPolicyClient
    assert type(judge.verification_client) is ownership_output._CompactPolicyClient
    assert type(judge.context_client) is ownership._PolicyClient
    assert judge.context_client.cache_identity() == ownership._PolicyClient(clients, 'context').cache_identity()
    assert judge.ownership_client.config == judge.context_client.config == judge.verification_client.config
    assert judge.context_client.config['reasoning_effort'] == 'medium'
    assert ownership_output.CompactOwnershipJudge.probability_a is ownership.OwnershipJudge.probability_a
    assert ownership_output.CompactOwnershipJudge._extract_stage is ownership.OwnershipJudge._extract_stage


@pytest.mark.parametrize('triggered', [False, True])
def test_existing_stages_and_source_checks_remain(initialized_judge, monkeypatch, triggered):
    judge = initialized_judge
    stages, checks = [], []
    judge._check_sources = lambda: checks.append(True)
    proposed = evidence()
    if not triggered:
        proposed['option_A']['attribution_checks'] = []
    def proposal(client, payload):
        stages.append('proposal')
        assert client is judge.ownership_client
        return proposed
    def context(client, payload):
        stages.append('context')
        assert client is judge.context_client
        assert 'SECRET' not in json.dumps(payload)
        return {'context_attribution': []}
    def replies(client, payload, attribution):
        stages.append('reply_verification')
        assert client is judge.verification_client
        return proposed
    monkeypatch.setattr(background_features, 'extract', proposal)
    monkeypatch.setattr(context_attribution, 'extract', context)
    monkeypatch.setattr(context_attribution, 'extract_replies', replies)
    assert judge.probability_a({}, BLIND, {}) == (0 if triggered else .8)
    assert stages == (['proposal', 'context', 'reply_verification'] if triggered else ['proposal'])
    assert len(checks) == 2 * len(stages)


@pytest.mark.parametrize('stage', ['proposal', 'reply_verification'])
def test_full_input_schema_and_original_parser_are_preserved(clients, monkeypatch, stage):
    wiki = {'lookup_mode': background.POLICY, 'self_identity': {
        'speaker_id': 'P1', 'role': 'self', 'name': '阿禾', 'account': 'self', 'person_id': 'self-id'},
        'identities': [], 'facts': [{'ref': 'fact:1', 'value': '完整资料' * 100}]}
    payload = background_features.build_input(BLIND, wiki)
    value = response()
    value['option_A']['features']['background_ownership']['reason'] = '必要依据' * 100
    attribution = {'context_attribution': []}
    if stage == 'proposal':
        prompt = background_features.prompt_for(payload)
        schema = background_features.response_schema(payload)
        raw = json.dumps(value)
    else:
        staged = {**payload, 'extraction_protocol': context_attribution.VERSION, **attribution}
        prompt = background_features.prompt_for(staged, precomputed_context=True)
        schema = background_features._object({key: item for key, item in
            background_features.response_schema(payload)['properties'].items()
            if key != 'context_attribution'})
        raw = json.dumps({key: value[key] for key in ('option_A', 'option_B')})
    def run(client, actual_prompt, actual_schema):
        assert actual_prompt == ownership_output.INSTRUCTIONS + '\n\n' + prompt
        assert actual_schema == schema
        assert json.loads(actual_prompt.split('输入：')[-1])['background'] == wiki
        assert 'SECRET' not in actual_prompt
        return raw
    monkeypatch.setattr(ownership.CodexJudgeClient, '_run', run)
    monkeypatch.setattr(cache, 'memo', lambda layer, identity, compute, **kwargs: compute())
    client = ownership_output._CompactPolicyClient(clients, stage)
    if stage == 'proposal':
        parsed = background_features.extract(client, payload)
    else:
        parsed = context_attribution.extract_replies(client, payload, attribution)
    assert parsed == value
    assert len(parsed['option_A']['features']) == 9
    value['option_A']['features']['background_ownership']['evidence_refs'] = ['missing']
    with pytest.raises(ValueError):
        background_features.parse_response(json.dumps(value), payload)


@pytest.mark.parametrize('change', [
    {'ownership_output': None}, {'ownership_output': ''}, {'ownership_output': 'unknown'},
    {'mode': 'pairwise_llm'}, {'decision_policy': 'lr_only'},
    {'ownership_correction': ownership.POLICY}, {'feature_channel': 'identity'},
    {'contribution_correction': None},
])
def test_incompatible_config_is_rejected_before_initialization(config, change, tmp_path):
    config.update(change)
    with pytest.raises(ConfigError):
        ownership_output.CompactOwnershipJudge(config, tmp_path)


def test_context_cannot_accidentally_use_compact_prompt(clients):
    with pytest.raises(ConfigError):
        ownership_output._CompactPolicyClient(clients, 'context')


@pytest.mark.parametrize('background_overlay', [False, True])
def test_source_reconstruction_accepts_only_explicit_prompt_overlay(config, background_overlay):
    source = {key: value for key, value in config.items() if key != 'ownership_output'}
    if background_overlay:
        source = {key: value for key, value in source.items()
                  if key not in ('background', 'share_ref', 'share_sha256')}
    original = deepcopy(source)
    background.require_source_config(config, source)
    background.require_source_config(config, config)
    assert source == original


@pytest.mark.parametrize('change', [
    {'llm': {'model': 'different'}}, {'runtime_sha256': 'different'},
    {'feature_llm': {'reasoning_effort': 'low'}}, {'ownership_output': ''},
    {'ownership_correction': ownership.POLICY},
])
def test_prompt_overlay_does_not_allow_unrelated_source_changes(config, change):
    source = {key: value for key, value in config.items() if key != 'ownership_output'}
    config.update(change)
    with pytest.raises(ConfigError):
        background.require_source_config(config, source)


@pytest.mark.parametrize('compact', [False, True])
def test_factory_dispatch_is_explicit(config, monkeypatch, tmp_path, compact):
    from src.iteration import shares
    from src.judge import ownership as compatibility
    if not compact:
        config.pop('ownership_output')
    monkeypatch.setattr(shares, 'require_runtime', lambda config: None)
    monkeypatch.setattr(codex_transport, 'install', lambda: None)
    monkeypatch.setattr(ownership_output, 'CompactOwnershipJudge', lambda frozen, directory: 'compact')
    monkeypatch.setattr(compatibility, 'OwnershipJudge', lambda frozen, directory: 'original')
    assert factory._build_judge({}, {'config': config, 'dir': tmp_path}) == (
        'compact' if compact else 'original')


def test_factory_does_not_ignore_invalid_selector(config, monkeypatch, tmp_path):
    from src.iteration import shares
    config['ownership_output'] = ''
    monkeypatch.setattr(shares, 'require_runtime', lambda config: None)
    with pytest.raises(ConfigError):
        factory._build_judge({}, {'config': config, 'dir': tmp_path})


def test_variant_source_is_included_in_runtime_snapshots():
    path = Path(ownership_output.__file__).resolve()
    assert path in runtime.files(path.parents[3])
