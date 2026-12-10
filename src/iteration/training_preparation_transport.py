"""Batch cyclic collection only during request-free Wiki training preparation."""
from contextlib import contextmanager, nullcontext
from functools import wraps
import gc
import importlib
from pathlib import Path
from threading import current_thread, main_thread
import time
import uuid


MODE = 'wiki_training_preparation_cyclic_collection_v1'


@contextmanager
def install(snapshot, directory, *, profile=None):
    from src.config import ConfigError, sha256_file
    from src.iteration.storage import read_json, write_once_json

    directory = Path(directory).resolve()
    proposal = directory / 'proposal.json'
    if (not proposal.is_file()
            or read_json(proposal).get('kind') != 'wiki_search_gbdt_v1'):
        yield
        return
    snapshot = Path(snapshot).resolve()
    relative = 'src/iteration/identity_training.py'
    archived = snapshot / relative
    owner = importlib.import_module('src.iteration.identity_training')
    manifest = read_json(snapshot / 'manifest.json')['files']
    if (Path(owner.__file__).resolve() != archived
            or sha256_file(archived) != manifest.get(relative)):
        raise ConfigError('training preparation requires the authenticated archive')
    original = owner.prepare

    def timing(name):
        return profile.span(name) if profile is not None else nullcontext()

    @wraps(original)
    def prepare(target, *args, **kwargs):
        if (Path(target).resolve() != directory or current_thread() is not main_thread()
                or not gc.isenabled()):
            return original(target, *args, **kwargs)
        # prepare authenticates/reconstructs saved JSON inputs before extraction
        # threads or model requests start. Reference counting still frees acyclic
        # objects immediately; only automatic cyclic scans are deferred. Restore
        # and collect before returning, including cancellation or source errors.
        gc.disable()
        try:
            with timing('training_preparation_gc_batched'):
                return original(target, *args, **kwargs)
        finally:
            gc.enable()
            with timing('training_preparation_gc_flush'):
                gc.collect()

    write_once_json(directory / 'preparation_transports' / (uuid.uuid4().hex + '.json'),
        dict(schema=1, policy=MODE, runtime_ref=snapshot.name,
             implementation_sha256=sha256_file(Path(__file__)),
             archive_prepare_sha256=sha256_file(archived),
             scope='main_thread_prepare_only', created_at=time.time()))
    owner.prepare = prepare
    try:
        yield
    finally:
        owner.prepare = original
