from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.infrastructure.config import ConfigError
from src.iteration.wiki_preparation_transport import prepared_libraries
from src.share.memory import wiki_library, wiki_lookup
from src.share import library as delivery
from tests.share.test_wiki_runtime_library import (admit_fixture, delivered_catalog,
                                                 library_case)  # noqa: F401


ROOT = Path(__file__).resolve().parents[2]


class CountedChats(dict):
    def __init__(self, values):
        super().__init__(values)
        self.scans = 0

    def items(self):
        self.scans += 1
        return super().items()


def test_workers_prepare_once_without_sharing_case_state(library_case):
    f = library_case
    admission = admit_fixture(f.path)
    expected = wiki_library.WikiLibrary(admission, f.sources, 'self').search(f.case, '工程师')
    f.sources.chats = CountedChats(f.sources.chats)
    initializer = wiki_library.WikiLibrary.__init__
    with prepared_libraries(ROOT):
        with ThreadPoolExecutor(max_workers=16) as workers:
            libraries = list(workers.map(
                lambda unused: wiki_library.WikiLibrary(admission, f.sources, 'self'), range(16)))
        assert f.sources.chats.scans == 1
        for obj in libraries:
            assert obj.sources is f.sources and obj.search(f.case, '工程师') == expected
            future = dict(f.case, input_cutoff=dict(timestamp=80))
            assert obj.search(future, '工程师')['results'] == []
            answer = dict(f.case, reply_message_ids=['past'])
            assert obj.search(answer, '工程师')['results'] == []
            excluded = dict(f.case, history_excluded_chat_ids=['group:self:room'])
            assert obj.search(excluded, '工程师')['results'] == []
        libraries[0].pages[0].knowledge['attributes'][0]['value'] = 'changed'
        assert libraries[1].search(f.case, '工程师') == expected
        again = wiki_library.WikiLibrary(admission, f.sources, 'self')
        assert again.search(f.case, '工程师') == expected
    assert wiki_library.WikiLibrary.__init__ is initializer
    with prepared_libraries(ROOT):
        wiki_library.WikiLibrary(admission, f.sources, 'self')
    assert f.sources.chats.scans == 2


@pytest.mark.parametrize('change', ['digest', 'account', 'file', 'source', 'admission'])
def test_reuse_retains_original_input_guards(library_case, change):
    f = library_case
    admission = admit_fixture(f.path)
    account = 'self'
    with prepared_libraries(ROOT):
        wiki_library.WikiLibrary(admission, f.sources, account)
        if change == 'digest':
            admission = wiki_library.LibraryAdmission(f.path, 'wrong')
        elif change == 'account':
            account = 'someone'
        elif change == 'file':
            f.path.write_text('{}')
        elif change == 'source':
            def changed():
                raise ConfigError('changed source')
            f.sources.check = changed
        else:
            admission = SimpleNamespace(path=f.path, sha256=admission.sha256)
        with pytest.raises(ConfigError):
            wiki_library.WikiLibrary(admission, f.sources, account)


def test_distinct_source_objects_are_not_reused(library_case):
    f = library_case
    admission = admit_fixture(f.path)
    f.sources.chats = CountedChats(f.sources.chats)
    other = SimpleNamespace(**vars(f.sources))
    with prepared_libraries(ROOT):
        first = wiki_library.WikiLibrary(admission, f.sources, 'self')
        second = wiki_library.WikiLibrary(admission, other, 'self')
        assert first.sources is f.sources and second.sources is other
    assert f.sources.chats.scans == 2


def test_quote_policy_preparation_is_separate_and_queries_never_rescan_history(library_case):
    from tests.share.test_quote_addresses import add_quote
    f = library_case
    add_quote(f)
    admission = admit_fixture(f.path)
    f.sources.chats = CountedChats(f.sources.chats)
    with prepared_libraries(ROOT):
        for _ in range(2):
            old = wiki_library.WikiLibrary(admission, f.sources, 'self', include_quote_addresses=False)
            new = wiki_library.WikiLibrary(admission, f.sources, 'self', include_quote_addresses=True)
            assert not old.self_addresses(f.case)['records']
            assert new.identity_addresses(f.case, include_participants=True)['self']['records']
            excluded = dict(f.case, history_excluded_chat_ids=[f.case['source_span']['chat_id']])
            assert not new.identity_addresses(excluded, include_participants=True)['self']['records']
        assert f.sources.chats.scans == 2


def test_missing_archive_is_noop_and_wrong_import_is_rejected(tmp_path):
    initializer = wiki_library.WikiLibrary.__init__
    with prepared_libraries(tmp_path):
        assert wiki_library.WikiLibrary.__init__ is initializer
    path = tmp_path / 'src/share/memory/wiki_library.py'
    path.parent.mkdir(parents=True)
    path.write_text('')
    with pytest.raises(ValueError, match='authenticated archive'):
        with prepared_libraries(tmp_path):
            pytest.fail('foreign Wiki module admitted')


@pytest.fixture
def delivered_library(tmp_path, monkeypatch):
    catalog = delivered_catalog(tmp_path / 'delivery')
    target = tmp_path / 'library.json'

    def create(directory):
        target.write_bytes((directory / 'library.json').read_bytes())
        return 's-0001'

    monkeypatch.setattr(delivery.versions, 'create', create)
    delivery.freeze(catalog, 'self')
    return target


def test_workers_share_real_delivery_admission_once(delivered_library, monkeypatch):
    path = delivered_library
    original = delivery.require_library
    expected = original(path)
    scans = []
    inspect = delivery.wiki_delivery.inspect

    def counted(paths, *, selected_jobs=None):
        scans.append(paths)
        return inspect(paths, selected_jobs=selected_jobs)

    monkeypatch.setattr(delivery.wiki_delivery, 'inspect', counted)
    with prepared_libraries(ROOT):
        with ThreadPoolExecutor(max_workers=16) as workers:
            results = list(workers.map(lambda unused: delivery.require_library(path), range(16)))
        assert results == [expected] * 16
        assert len(scans) == 1
        path.write_text('{}')
        with pytest.raises(ConfigError, match='发生变化'):
            delivery.require_library(path)
    assert delivery.require_library is original


def test_admission_is_not_reused_across_entries_or_after_failure(delivered_library):
    path = delivered_library
    payload = json.loads(path.read_text())
    progress_path = Path(payload['delivery_batches'][0]['path']) / 'progress.json'
    saved = progress_path.read_text()
    with prepared_libraries(ROOT):
        expected = delivery.require_library(path)
    progress = json.loads(saved)
    progress['jobs']['page']['stage'] = 'incomplete'
    progress_path.write_text(json.dumps(progress))
    with prepared_libraries(ROOT):
        with pytest.raises(ConfigError, match='not an eligible completed delivery'):
            delivery.require_library(path)
        progress_path.write_text(saved)
        assert delivery.require_library(path) == expected


def test_delivery_module_must_also_be_authenticated(monkeypatch):
    monkeypatch.setattr(delivery, '__file__', '/foreign/src/share/library.py')
    with pytest.raises(ValueError, match='Wiki admission requires'):
        with prepared_libraries(ROOT):
            pytest.fail('foreign delivery module admitted')


@pytest.fixture
def standalone_lookup(library_case):
    from tests.share.test_wiki_runtime_library import add_self_address
    f = library_case
    add_self_address(f)
    f.path = f.path.with_name('knowledge.json')
    f.path.write_text(json.dumps(f.data))
    return f


def test_standalone_workers_scan_once_and_keep_per_case_isolation(standalone_lookup):
    f = standalone_lookup
    query = dict(self_name='本人', self_account='self')
    expected = wiki_lookup.WikiLookup(f.path, f.sources).query_self(f.case, **query)
    assert expected['facts']
    f.sources.chats = CountedChats(f.sources.chats)
    initializer = wiki_lookup.WikiLookup.__init__
    with prepared_libraries(ROOT):
        with ThreadPoolExecutor(max_workers=16) as workers:
            lookups = list(workers.map(
                lambda unused: wiki_lookup.WikiLookup(f.path, f.sources), range(16)))
        assert f.sources.chats.scans == 1
        for obj in lookups:
            assert obj.sources is f.sources
            assert obj.query_self(f.case, **query) == expected
            for case in (dict(f.case, input_cutoff=dict(timestamp=70)),
                         dict(f.case, reply_message_ids=['past']),
                         dict(f.case, history_excluded_chat_ids=['group:self:room'])):
                assert obj.query_self(case, **query)['facts'] == []
        lookups[0].knowledge['addresses'].clear()
        lookups[0].records.clear()
        assert lookups[1].query_self(f.case, **query) == expected
        assert wiki_lookup.WikiLookup(f.path, f.sources).query_self(f.case, **query) == expected
    assert wiki_lookup.WikiLookup.__init__ is initializer
    with prepared_libraries(ROOT):
        wiki_lookup.WikiLookup(f.path, f.sources)
    assert f.sources.chats.scans == 2


@pytest.mark.parametrize('change', ['file', 'source', 'digest'])
def test_standalone_reuse_preserves_input_guards(standalone_lookup, change):
    f = standalone_lookup
    with prepared_libraries(ROOT):
        wiki_lookup.WikiLookup(f.path, f.sources)
        if change == 'file':
            f.path.write_text('{}')
        elif change == 'digest':
            f.sources.hashes['messages.jsonl'] = 'other'
        else:
            def changed():
                raise ConfigError('changed source')
            f.sources.check = changed
        with pytest.raises(ConfigError):
            wiki_lookup.WikiLookup(f.path, f.sources)


def test_standalone_separates_sources_and_does_not_cache_failure(standalone_lookup):
    f = standalone_lookup
    f.sources.chats = CountedChats(f.sources.chats)
    other = SimpleNamespace(**vars(f.sources))
    with prepared_libraries(ROOT):
        f.path.write_text('{}')
        with pytest.raises(ConfigError):
            wiki_lookup.WikiLookup(f.path, f.sources)
        f.path.write_text(json.dumps(f.data))
        first = wiki_lookup.WikiLookup(f.path, f.sources)
        second = wiki_lookup.WikiLookup(f.path, other)
        assert first.sources is f.sources and second.sources is other
    assert f.sources.chats.scans == 2


def test_lookup_module_must_also_be_authenticated(monkeypatch):
    monkeypatch.setattr(wiki_lookup, '__file__', '/foreign/src/share/memory/wiki_lookup.py')
    with pytest.raises(ValueError, match='Wiki lookup preparation requires'):
        with prepared_libraries(ROOT):
            pytest.fail('foreign lookup module admitted')
