"""Narrow registration repair for already frozen citation experiments."""
from copy import deepcopy
import json
import sys

import pytest

from src.infrastructure.config import ConfigError, sha256_file
from src.iteration import pack_transport
from src.judge import background
from src.judge.features import citation_features as channel
from src.share import versions as shares
from tests.judge.test_judge_background import config


@pytest.fixture
def archive(tmp_path, monkeypatch):
    snapshot = tmp_path / 'archive'
    share_path = snapshot / 'src/share/versions.py'
    channel_path = snapshot / 'src/judge/features/citation_features.py'
    for path in (share_path, channel_path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('# authenticated fixture\n')
    monkeypatch.setattr(pack_transport, '_CITATION_SHARE_LEGACY_SHA256', sha256_file(share_path))
    monkeypatch.setattr(shares, '__file__', str(share_path))
    monkeypatch.setattr(channel, '__file__', str(channel_path))
    calls = []

    def legacy(config, *, consumer=None):
        calls.append((deepcopy(config), consumer))
        background.validate_policy(config)
        if config.get('share_ref') != 's-test':
            raise ConfigError('invalid share binding')
        return {'id': 's-test'}

    monkeypatch.setattr(shares, 'require_runtime', legacy)
    return snapshot, calls, legacy


@pytest.mark.parametrize('consumer', [None, 'judge'])
@pytest.mark.parametrize('damage', [None, 'share', 'policy'])
def test_repair_preserves_bindings_policy_and_restores(archive, tmp_path, config, consumer, damage):
    snapshot, calls, original = archive
    config.update(feature_channel=channel.CHANNEL, scorer_file='scorer.json')
    if damage == 'share':
        config['share_ref'] = 'changed'
    if damage == 'policy':
        config['ownership_correction'] = 'forbidden'
    before = deepcopy(config)
    with pack_transport.citation_share_transport(snapshot, tmp_path):
        if damage:
            with pytest.raises(ConfigError):
                shares.require_runtime(config, consumer=consumer)
        else:
            assert shares.require_runtime(config, consumer=consumer) == {'id': 's-test'}
    assert shares.require_runtime is original and config == before
    if damage == 'policy':
        assert not calls
    else:
        assert calls == [(channel.compatible_config(config), consumer)]
    receipt, = (tmp_path / 'citation_share_transports').glob('*.json')
    assert json.loads(receipt.read_text())['scoring_assets'] == 'unchanged'


def test_repair_leaves_other_channels_and_gen_unchanged(archive, tmp_path, config):
    snapshot, calls, original = archive
    with pack_transport.citation_share_transport(snapshot, tmp_path):
        assert shares.require_runtime(config) == {'id': 's-test'}
        config.update(feature_channel=channel.CHANNEL, scorer_file='scorer.json')
        with pytest.raises(ConfigError):
            shares.require_runtime(config, consumer='gen')
    assert calls[-1] == (config, 'gen')
    assert shares.require_runtime is original


def test_repair_requires_known_bytes_and_archive_modules(archive, tmp_path, monkeypatch):
    snapshot, _, original = archive
    monkeypatch.setattr(shares, '__file__', str(tmp_path / 'live.py'))
    with pytest.raises(ValueError, match='authenticated archive'):
        with pack_transport.citation_share_transport(snapshot, tmp_path):
            pytest.fail('untrusted module admitted')
    (snapshot / 'src/share/versions.py').write_text('# changed\n')
    with pack_transport.citation_share_transport(snapshot, tmp_path):
        assert shares.require_runtime is original
    assert not (tmp_path / 'citation_share_transports').exists()


@pytest.mark.parametrize('failure', [False, True])
@pytest.mark.parametrize('archived_present', [False, True])
def test_recipe_transport_preserves_training_imports_and_restores_modules(
        tmp_path, monkeypatch, failure, archived_present):
    from src import iteration
    from src.iteration import citation_candidate, citation_recipe, citation_training
    snapshot = tmp_path / 'archive'
    archived = snapshot / 'src/iteration/citation_candidate.py'
    archived.parent.mkdir(parents=True)
    files = {}
    if archived_present:
        archived.write_text('# authenticated older candidate\n')
        files['src/iteration/citation_candidate.py'] = sha256_file(archived)
        monkeypatch.setattr(citation_candidate, '__file__', str(archived))
    else:
        for name in ('citation_recipe', 'citation_candidate'):
            monkeypatch.delitem(sys.modules, 'src.iteration.' + name)
            monkeypatch.delattr(iteration, name)
    (snapshot / 'manifest.json').write_text(json.dumps({'files': files}))
    try:
        with pack_transport.citation_recipe_transport(snapshot, tmp_path):
            current = iteration.citation_candidate
            assert current is not citation_candidate
            assert current.training is citation_training
            assert current.recipe.training is citation_training
            assert sys.modules['src.iteration.citation_recipe'] is iteration.citation_recipe
            if failure:
                raise RuntimeError('body failed')
    except RuntimeError as exc:
        assert failure and str(exc) == 'body failed'
    if archived_present:
        assert iteration.citation_candidate is citation_candidate
        assert iteration.citation_recipe is citation_recipe
        assert sys.modules['src.iteration.citation_candidate'] is citation_candidate
    else:
        for name in ('citation_recipe', 'citation_candidate'):
            assert not hasattr(iteration, name)
            assert 'src.iteration.' + name not in sys.modules
    receipt, = (tmp_path / 'citation_recipe_transports').glob('*.json')
    recorded = json.loads(receipt.read_text())
    assert recorded['vector_builders'] == 'authenticated_archive'
    assert recorded['archive_candidate_sha256'] == files.get('src/iteration/citation_candidate.py')


@pytest.mark.parametrize('declared_missing', [False, True])
def test_recipe_transport_rejects_unbound_archive_module(tmp_path, declared_missing):
    snapshot = tmp_path / 'archive'
    archived = snapshot / 'src/iteration/citation_candidate.py'
    archived.parent.mkdir(parents=True)
    files = {}
    if declared_missing:
        files['src/iteration/citation_candidate.py'] = 'missing'
    else:
        archived.write_text('# unbound\n')
    (snapshot / 'manifest.json').write_text(json.dumps({'files': files}))
    with pytest.raises(ValueError, match='authenticated archive'):
        with pack_transport.citation_recipe_transport(snapshot, tmp_path):
            pytest.fail('unbound archive admitted')


@pytest.mark.parametrize('archived_present', [False, True])
def test_report_recipe_transport_does_not_import_publication_module(
        tmp_path, monkeypatch, archived_present):
    from src import iteration
    from src.iteration import citation_recipe, citation_training
    snapshot = tmp_path / 'archive'
    archived = snapshot / 'src/iteration/citation_candidate.py'
    archived.parent.mkdir(parents=True)
    files = {}
    if archived_present:
        archived.write_text('raise RuntimeError("publication unavailable")\n')
        files['src/iteration/citation_candidate.py'] = sha256_file(archived)
    (snapshot / 'manifest.json').write_text(json.dumps({'files': files}))
    original_import = pack_transport.importlib.import_module
    original_load = pack_transport.load_external_module

    def import_module(name, *args, **kwargs):
        assert name != 'src.iteration.citation_candidate'
        return original_import(name, *args, **kwargs)

    def load_module(name, path):
        assert name != 'src.iteration.citation_candidate'
        return original_load(name, path)

    monkeypatch.setattr(pack_transport.importlib, 'import_module', import_module)
    monkeypatch.setattr(pack_transport, 'load_external_module', load_module)
    with pack_transport.citation_recipe_transport(snapshot, tmp_path, include_candidate=False):
        assert iteration.citation_recipe is not citation_recipe
        assert iteration.citation_recipe.training is citation_training
    assert iteration.citation_recipe is citation_recipe
    receipt, = (tmp_path / 'citation_recipe_transports').glob('*.json')
    recorded = json.loads(receipt.read_text())
    assert {path.rsplit('/', 1)[-1] for path in recorded['implementation']} == {'citation_recipe.py'}


@pytest.mark.parametrize('failure', [False, True])
def test_learning_source_transport_only_routes_composed_candidates_and_restores(tmp_path, monkeypatch, failure):
    from types import SimpleNamespace
    from src.iteration import material_compatibility as materials
    from src.judge.features.ownership_parts_features import KIND
    snapshot = tmp_path / 'archive'
    archived = snapshot / 'src/iteration/material_compatibility.py'
    archived.parent.mkdir(parents=True)
    archived.write_text('# authenticated old source loader\n')
    (snapshot / 'manifest.json').write_text(json.dumps({'files': {
        'src/iteration/material_compatibility.py': sha256_file(archived)}}))
    monkeypatch.setattr(materials, '__file__', str(archived))
    candidate = tmp_path / 'candidate'
    candidate.mkdir()
    calls = []

    def legacy(*args, **kwargs):
        calls.append(('archive', args, kwargs))
        return 'archive'

    def reviewed(*args, **kwargs):
        calls.append(('reviewed', args, kwargs))
        return 'composed'

    monkeypatch.setattr(materials, 'judge_sources', legacy)
    monkeypatch.setattr(pack_transport, 'load_external_module', lambda name, path:
                        SimpleNamespace(judge_sources=reviewed))
    bindings = {}
    try:
        with pack_transport.learning_source_transport(snapshot, tmp_path):
            assert materials.judge_sources(candidate, bindings) == 'archive'
            (candidate / 'source_judge.json').write_text(json.dumps(dict(origin=KIND)))
            assert materials.judge_sources(candidate, bindings, detailed=True) == 'composed'
            (candidate / 'source_judge.json').write_text(json.dumps(dict(origin='other')))
            assert materials.judge_sources(candidate, bindings, detailed=True) == 'archive'
            if failure:
                raise RuntimeError('body failed')
    except RuntimeError as exc:
        assert failure and str(exc) == 'body failed'
    assert materials.judge_sources is legacy
    assert [call[0] for call in calls] == ['archive', 'reviewed', 'archive']
    assert calls[1][1] == (candidate, bindings) and calls[1][2] == {'detailed': True}
    receipt, = (tmp_path / 'learning_source_transports').glob('*.json')
    assert json.loads(receipt.read_text())['source_bindings'] == 'preserved'


@pytest.mark.parametrize('damage', ['bytes', 'module'])
def test_learning_source_transport_rejects_unauthenticated_archive(tmp_path, monkeypatch, damage):
    from src.iteration import material_compatibility as materials
    snapshot = tmp_path / 'archive'
    archived = snapshot / 'src/iteration/material_compatibility.py'
    archived.parent.mkdir(parents=True)
    archived.write_text('# source loader\n')
    (snapshot / 'manifest.json').write_text(json.dumps({'files': {
        'src/iteration/material_compatibility.py': sha256_file(archived)}}))
    monkeypatch.setattr(materials, '__file__', str(archived if damage == 'bytes' else tmp_path / 'other.py'))
    if damage == 'bytes':
        archived.write_text('# changed\n')
    with pytest.raises(ConfigError, match='authenticated archive'):
        with pack_transport.learning_source_transport(snapshot, tmp_path):
            pytest.fail('untrusted archive admitted')
    assert not (tmp_path / 'learning_source_transports').exists()
