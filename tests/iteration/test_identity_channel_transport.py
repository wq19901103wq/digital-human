"""Reviewed channel documents remain closed inside an authenticated archive."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

from src.infrastructure.cache import digest
from src.infrastructure.config import ConfigError, sha256_file
from src.iteration import pack_transport
from src.judge.scoring import identity_bindings


@pytest.fixture
def archive(tmp_path, monkeypatch):
    snapshot = tmp_path / 'archive'
    relative = 'src/judge/scoring/identity_bindings.py'
    path = snapshot / relative
    path.parent.mkdir(parents=True)
    path.write_bytes(Path(identity_bindings.__file__).read_bytes())
    (snapshot / 'manifest.json').write_text(json.dumps({'files': {relative: sha256_file(path)}}))
    module = pack_transport.load_external_module('_test_archived_bindings', path)
    module.DOCUMENT_TRANSITIONS = frozenset()
    monkeypatch.setitem(sys.modules, 'src.judge.scoring.identity_bindings', module)
    return snapshot, module


def test_transport_extends_only_reviewed_documents_and_restores_on_failure(archive, tmp_path, monkeypatch):
    snapshot, module = archive
    frozen = dict(channel='response_role_v1', code={'transport.py': 'old'}, prompt='unchanged')
    current = {**deepcopy(frozen), 'code': {'transport.py': 'new'}}
    pair = (digest(frozen), digest(current))
    reviewed = type('Reviewed', (), dict(DOCUMENT_TRANSITIONS=frozenset({pair}),
                                        __file__=identity_bindings.__file__))
    monkeypatch.setattr(pack_transport, 'load_external_module', lambda *args: reviewed)
    original = module.DOCUMENT_TRANSITIONS
    # Callers that imported the function before installation must also see the
    # reviewed set, without replacing any archive function or frozen document.
    previously_imported = module.bound_channel
    with pytest.raises(RuntimeError, match='worker stopped'):
        with pack_transport.identity_channel_transport(snapshot, tmp_path):
            assert module.bound_channel is previously_imported
            assert previously_imported(frozen, current) is frozen
            for left, right in ((current, frozen), (frozen, {**current, 'prompt': 'changed'})):
                with pytest.raises(ConfigError):
                    previously_imported(left, right)
            raise RuntimeError('worker stopped')
    assert module.DOCUMENT_TRANSITIONS is original
    receipt, = (tmp_path / 'identity_channel_transports').glob('*.json')
    value = json.loads(receipt.read_text())
    assert value['document_transitions'] == [list(pair)]
    assert value['frozen_identity'] == 'preserved'
    with pytest.raises(ConfigError):
        previously_imported(frozen, current)


@pytest.mark.parametrize('change', ['path', 'bytes'])
def test_transport_rejects_unbound_archive_module(archive, tmp_path, change):
    snapshot, module = archive
    if change == 'path':
        module.__file__ = identity_bindings.__file__
    else:
        Path(module.__file__).write_text('# changed archive\n')
    with pytest.raises(ConfigError, match='authenticated archive'):
        with pack_transport.identity_channel_transport(snapshot, tmp_path):
            pytest.fail('unbound module admitted')
    assert not (tmp_path / 'identity_channel_transports').exists()


def test_transport_has_no_effect_on_archives_without_channel_bindings(tmp_path):
    with pack_transport.identity_channel_transport(tmp_path, tmp_path):
        pass
    assert not (tmp_path / 'identity_channel_transports').exists()
