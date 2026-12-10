from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import gc
import hashlib
import json
from types import SimpleNamespace
import weakref

import pytest

from src.infrastructure.config import ConfigError
from src.iteration import training_preparation_transport as transport


@pytest.fixture
def archive(tmp_path, monkeypatch):
    snapshot = tmp_path / 'runtime'
    source = snapshot / 'src/iteration/identity_training.py'
    source.parent.mkdir(parents=True)
    source.write_text('request-free preparation')
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    (snapshot / 'manifest.json').write_text(json.dumps(
        {'files': {'src/iteration/identity_training.py': digest}}))
    study = tmp_path / 'study'
    study.mkdir()
    (study / 'proposal.json').write_text(json.dumps({'kind': 'wiki_search_gbdt_v1'}))
    owner = SimpleNamespace(__file__=str(source), prepare=lambda target: {'rows': []})
    monkeypatch.setattr(transport.importlib, 'import_module', lambda name: owner)
    return SimpleNamespace(snapshot=snapshot, source=source, study=study, owner=owner)


def test_preserves_preparation_result_and_collects_before_extraction(archive):
    fixture = archive
    state = []
    references = []
    expected = {'rows': [{'case_id': 'saved', 'features': [1, 0]}]}

    class Cycle:
        pass

    def prepare(target):
        state.append(gc.isenabled())
        cycle = Cycle()
        cycle.loop = cycle
        references.append(weakref.ref(cycle))
        return expected

    fixture.owner.prepare = prepare
    metrics = []

    @contextmanager
    def span(name):
        metrics.append(name)
        yield

    with transport.install(fixture.snapshot, fixture.study, profile=SimpleNamespace(span=span)):
        assert gc.isenabled()
        assert fixture.owner.prepare(fixture.study) is expected
        assert gc.isenabled()  # Any following extraction observes the original policy.
        assert references[0]() is None
    assert fixture.owner.prepare is prepare
    assert state == [False]
    assert metrics == ['training_preparation_gc_batched', 'training_preparation_gc_flush']
    receipt, = (fixture.study / 'preparation_transports').glob('*.json')
    assert json.loads(receipt.read_text())['policy'] == transport.MODE


@pytest.mark.parametrize('error', [ValueError('source changed'), KeyboardInterrupt()])
def test_source_errors_and_cancellation_restore_collection_and_function(archive, error):
    def prepare(target):
        assert not gc.isenabled()
        raise error

    archive.owner.prepare = prepare
    with pytest.raises(type(error)) as raised:
        with transport.install(archive.snapshot, archive.study):
            archive.owner.prepare(archive.study)
    assert raised.value is error
    assert gc.isenabled()
    assert archive.owner.prepare is prepare


def test_other_studies_and_worker_threads_keep_collection_enabled(archive):
    archive.owner.prepare = lambda target: gc.isenabled()
    with transport.install(archive.snapshot, archive.study):
        assert archive.owner.prepare(archive.study.parent / 'other')
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(archive.owner.prepare, archive.study).result()


def test_preexisting_disabled_policy_is_not_enabled_or_collected(archive, monkeypatch):
    archive.owner.prepare = lambda target: gc.isenabled()
    collected = []
    monkeypatch.setattr(transport.gc, 'collect', lambda: collected.append(True))
    gc.disable()
    try:
        with transport.install(archive.snapshot, archive.study):
            assert not archive.owner.prepare(archive.study)
        assert not gc.isenabled()
        assert not collected
    finally:
        gc.enable()


@pytest.mark.parametrize('invalid', ['changed_archive', 'foreign_module'])
def test_rejects_unbound_preparation_before_changing_gc(archive, invalid):
    if invalid == 'changed_archive':
        archive.source.write_text('changed')
    else:
        archive.owner.__file__ = str(archive.source.parent / 'foreign.py')
    with pytest.raises(ConfigError, match='authenticated archive'):
        with transport.install(archive.snapshot, archive.study):
            pytest.fail('unbound preparation admitted')
    assert gc.isenabled()


@pytest.mark.parametrize('kind', ['wiki_search_supplement_gbdt_v1', 'generator_training', None])
def test_generation_and_unknown_jobs_are_untouched(archive, kind):
    original = archive.owner.prepare
    proposal = archive.study / 'proposal.json'
    if kind is None:
        proposal.unlink()
    else:
        proposal.write_text(json.dumps({'kind': kind}))
    with transport.install(archive.snapshot, archive.study):
        assert archive.owner.prepare is original
        assert gc.isenabled()
    assert not (archive.study / 'preparation_transports').exists()
