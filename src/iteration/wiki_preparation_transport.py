"""Reuse archived Wiki preparation within one worker process, not case results."""
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from functools import wraps
import importlib
from pathlib import Path
from threading import Lock


MODE = 'archived_wiki_single_admission_and_preparation_v3'


@contextmanager
def prepared_libraries(snapshot, *, profile=None):
    """Admit once at worker entry; clone prepared data, never query results."""
    module_path = Path(snapshot) / 'src/share/memory/wiki_library.py'
    if not module_path.is_file():
        yield
        return
    library = importlib.import_module('src.share.memory.wiki_library')
    if Path(library.__file__).resolve() != module_path.resolve():
        raise ValueError('Wiki preparation requires the authenticated archive module')
    delivery = importlib.import_module('src.share.library')
    if Path(delivery.__file__).resolve() != (Path(snapshot) / 'src/share/library.py').resolve():
        raise ValueError('Wiki admission requires the authenticated archive module')
    lookup = importlib.import_module('src.share.memory.wiki_lookup')
    if Path(lookup.__file__).resolve() != (Path(snapshot) / 'src/share/memory/wiki_lookup.py').resolve():
        raise ValueError('Wiki lookup preparation requires the authenticated archive module')
    owner = library.WikiLibrary
    original = owner.__init__
    original_lookup = lookup.WikiLookup.__init__
    original_admit = delivery.require_library
    lock, prepared = Lock(), {}
    admission_lock, admissions = Lock(), {}
    lookup_lock, lookups = Lock(), {}

    def timing(name):
        return profile.span(name) if profile is not None else nullcontext()

    @contextmanager
    def locked(mutex, metric):
        with timing(metric):
            mutex.acquire()
        try:
            yield
        finally:
            mutex.release()

    def signature(path):
        try:
            return library.stamp(path)
        except OSError as exc:
            raise library.ConfigError('Wiki 库交付来源核验失败: ' + str(exc)) from exc

    @wraps(original_admit)
    def admit(path):
        path = Path(path)
        with locked(admission_lock, 'wiki_admission_lock_wait'):
            before = signature(path)
            previous = admissions.get(path)
            if previous is not None:
                with timing('wiki_admission_reuse'):
                    if before != previous[0]:
                        raise library.ConfigError('核验后 Wiki 库内容发生变化')
                    return previous[1]
            with timing('wiki_admission_prepare'):
                admission = original_admit(path)
                if signature(path) != before:
                    raise library.ConfigError('核验期间 Wiki 库内容发生变化')
                # Delivery lineage is verified in full here, once for this run
                # entry. Subsequent workers consume the same frozen library;
                # its stamp, source inputs and per-case isolation remain guarded.
                admissions[path] = before, admission
                return admission

    @wraps(original)
    def initialize(subject, admission, sources, self_account, **options):
        if not isinstance(admission, library.LibraryAdmission):
            return original(subject, admission, sources, self_account, **options)
        key = (admission.path, admission.sha256, id(sources),
               tuple(sorted(sources.hashes.items())), self_account, tuple(sorted(options.items())))
        with locked(lock, 'wiki_library_lock_wait'):
            previous = prepared.get(key)
            if previous is None:
                with timing('wiki_library_prepare'):
                    original(subject, admission, sources, self_account, **options)
                    # The archived source object owns its reader and direct-input
                    # guards. Never copy it or share mutable page data across callers.
                    state = deepcopy(subject.__dict__, {id(sources): sources})
                    prepared[key] = state
                return
            with timing('wiki_library_reuse'):
                if library.stamp(admission.path) != previous['signature']:
                    # Preserve the archive's error semantics on changed input.
                    return original(subject, admission, sources, self_account, **options)
                subject.__dict__.update(deepcopy(previous, {id(sources): sources}))
                subject.sources.check()

    @wraps(original_lookup)
    def initialize_lookup(subject, path, sources, *, knowledge=None, source_records=None):
        # Library pages already receive prepared records. Only standalone lookups
        # (including Judge background) need this source scan reuse.
        if knowledge is not None or source_records is not None:
            return original_lookup(subject, path, sources, knowledge=knowledge,
                                   source_records=source_records)
        key = (Path(path), id(sources), tuple(sorted(sources.hashes.items())))
        with locked(lookup_lock, 'wiki_lookup_lock_wait'):
            previous = lookups.get(key)
            if previous is None:
                with timing('wiki_lookup_prepare'):
                    original_lookup(subject, path, sources)
                    state = deepcopy(subject.__dict__, {id(sources): sources})
                    lookups[key] = state
                return
            with timing('wiki_lookup_reuse'):
                if lookup.stamp(path) != previous['signature']:
                    return original_lookup(subject, path, sources)
                subject.__dict__.update(deepcopy(previous, {id(sources): sources}))
                subject.sources.check()

    owner.__init__ = initialize
    lookup.WikiLookup.__init__ = initialize_lookup
    delivery.require_library = admit
    try:
        yield
    finally:
        owner.__init__ = original
        lookup.WikiLookup.__init__ = original_lookup
        delivery.require_library = original_admit
        prepared.clear()
        admissions.clear()
        lookups.clear()
