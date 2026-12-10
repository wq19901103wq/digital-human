import pytest

from src.infrastructure.cache import digest
from src.infrastructure.config import ConfigError
from src.infrastructure.storage import write_json as save
from src.iteration import identity_training_evidence as proof, versions
from src.judge.features import identity_group_features as joint
from src.share import versions as shares
from test_identity_background_features import identity_config
from test_identity_features import bundle, case, layout, pair

KIND = 'identity_background_group_gbdt_v1'


def group_proposal():
    return dict(kind=KIND, source_study='parent', source_arm='base',
                background_judge='j-0099', change='restore original group-pattern guidance')


@pytest.mark.parametrize('kind', [proof.BACKGROUND_KIND, KIND])
def test_background_binding_keeps_existing_materials(kind, tmp_path, identity_config, monkeypatch):
    source = tmp_path / 'source-judge'
    share_root = tmp_path / 'share'
    source_config = {**identity_config, 'ownership_output': {'enabled': True}, 'scorer_file': 'old.json'}
    monkeypatch.setattr(versions, 'judge_dir', lambda ref: dict(config=source_config, dir=source))
    monkeypatch.setattr(shares, 'root', lambda: share_root)
    value = {**group_proposal(), 'kind': kind}
    assert proof.proposal(value) == value
    context, inputs, directories = proof.background_binding(value, dict(data_ref='d-0001'))
    assert context == {key: identity_config[key] for key in proof.BACKGROUND_FIELDS}
    assert inputs == [source / 'config.json', share_root / 's-test' / 'content' / 'knowledge.json']
    assert directories == [share_root / 's-test']
    with pytest.raises(ConfigError):
        proof.proposal({key: member for key, member in value.items() if key != 'background_judge'})


def test_group_candidate_config_inherits_background_not_decision_layers(identity_config):
    context = {key: identity_config[key] for key in proof.BACKGROUND_FIELDS}
    spec = dict(kind=KIND, feature_channel=joint.CHANNEL,
                feature_config={'provider': 'codex_cli', 'model': 'test'}, **context)
    assets = {name: 'c' * 64 for name in
              ('prompt.md', 'base_layout.json', 'feature_channel.json', 'scorer.json')}
    config = proof.candidate_config(spec, assets)
    assert all(config[key] == context[key] for key in proof.BACKGROUND_FIELDS)
    assert config['feature_channel'] == joint.CHANNEL
    assert config['feature_llm'] == spec['feature_config']
    assert config['decision_policy'] == 'gbdt_only'
    assert config['scorer_file'] == 'scorer.json'
    assert config['assets'] == {name: value for name, value in assets.items() if name != 'prompt.md'}
    assert not any(key.startswith('ownership_') for key in config)
    with pytest.raises(ConfigError, match='类型与通道不符'):
        proof.candidate_config({**spec, 'feature_channel': 'identity_self_background_v1'}, assets)


def test_group_specification_preserves_rows_recipe_and_generation_conditions(
        tmp_path, identity_config, layout, monkeypatch):
    monkeypatch.setattr(versions, 'PRIVATE', tmp_path)
    monkeypatch.setattr(proof, 'packages', lambda: {})
    parent = tmp_path / 'judge_training' / 'parent'
    parent_spec = dict(data_ref='d-0001', generator_ref='g-0001', information_end=1,
        feature_configs={'base': {'provider': 'codex_cli', 'model': 'test'}}, inputs={})
    save(parent / 'spec.json', parent_spec)
    context = {key: identity_config[key] for key in proof.BACKGROUND_FIELDS}
    background_source = tmp_path / 'background-config.json'
    save(background_source, context)
    rows = [dict(case_id=f'train-{index}') for index in range(1199)]
    directory = tmp_path / 'candidate'
    spec = proof.specification(directory, group_proposal(), parent_spec, rows, layout,
                               context, [background_source])
    assert spec['training_total'] == 1199
    assert spec['training_sha256'] == digest(rows)
    assert spec['recipe'] == proof.RECIPE
    for field in ('data_ref', 'generator_ref', 'information_end', 'inputs'):
        assert spec[field] == parent_spec[field]
    assert spec['feature_config'] == parent_spec['feature_configs']['base']
    assert spec['feature_channel'] == joint.CHANNEL
    assert all(spec[key] == context[key] for key in proof.BACKGROUND_FIELDS)
    assert spec['evaluation_used_for_fit'] is False
    assert not directory.exists()
