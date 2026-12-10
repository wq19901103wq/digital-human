"""Resident term postings for authenticated modern recall runtimes.

Load requested offline postings once per shared reader, then match in memory.
The archived ranker, index schema and bindings stay intact.
"""
from array import array
from collections import Counter
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from functools import wraps
import json
import sys
import time
from types import MappingProxyType


MODE = 'demand_resident_candidate_term_postings_v4'
TERM_BATCH = 256


class ResidentTerms:
    """Resident immutable term blocks, populated on demand from the frozen index."""

    def __init__(self, reader):
        reader.context_length('__resident_terms_missing_id__')
        self.lengths = MappingProxyType(reader._context_lengths)
        self.identities = tuple(self.lengths)
        self.ordinals = {identity: position for position, identity in enumerate(self.identities)}
        self.reader = reader
        self.blocks = {}

    @property
    def stats(self):
        return dict(terms=len(self.blocks),
            postings=sum(len(ids) for ids, _ in self.blocks.values()),
            identities=len(self.identities),
            resident_bytes=(sys.getsizeof(self.identities) + sys.getsizeof(self.ordinals)
                + sum(sys.getsizeof(value) for value in self.ordinals.values())
                + sys.getsizeof(self.blocks) + sum(sys.getsizeof(term) + sys.getsizeof(block)
                    + sum(sys.getsizeof(view) + sys.getsizeof(view.obj) for view in block)
                    for term, block in self.blocks.items())))

    def ensure(self, terms):
        missing = [term for term in terms if term not in self.blocks]
        if not missing:
            return 0
        queries = 0
        # Only first reads touch the existing SQLite guard; resident reads do
        # not lock. Publish complete blocks (including absent terms) once.
        with self.reader.reading(), self.reader.guard():
            missing = [term for term in missing if term not in self.blocks]
            for offset in range(0, len(missing), TERM_BATCH):
                batch = missing[offset:offset + TERM_BATCH]
                blocks = {term: (array('Q'), array('q')) for term in batch}
                for term, identity, count in self.reader.connection.execute(
                        'SELECT term,id,count FROM terms WHERE term IN (' +
                        ','.join('?' for _ in batch) + ')', batch):
                    ids, counts = blocks[term]
                    ids.append(self.ordinals[identity])
                    counts.append(count)
                self.blocks.update({term: tuple(memoryview(values).toreadonly() for values in block)
                                    for term, block in blocks.items()})
                queries += 1
        return queries

    def overlaps(self, terms, candidates=None):
        queries = self.ensure(terms)
        overlaps, postings = {}, 0
        for term, query_count in terms.items():
            ids, counts = self.blocks[term]
            for ordinal, count in zip(ids, counts):
                identity = self.identities[ordinal]
                if candidates is None or identity in candidates:
                    overlaps[identity] = overlaps.get(identity, 0) + min(query_count, count)
                    postings += 1
        return overlaps, postings, queries


def prepare_terms(reader, *, profile=None):
    """Prepare once per shared reader, normally before the pool is published.

    The existing reader guard only serializes initial loading for older callers
    that supply an already hydrated pool. Resident reads never acquire it.
    """
    if reader.closing or reader.closed:
        raise ValueError('disk history reader is closed')
    result = getattr(reader, '_resident_candidate_terms', None)
    if result is None:
        with reader.reading(), reader.guard():
            result = getattr(reader, '_resident_candidate_terms', None)
            if result is None:
                timing = profile.span('retrieval_terms_prepare') if profile is not None else nullcontext()
                with timing:
                    result = ResidentTerms(reader)
                reader._resident_candidate_terms = result
    return result


class CandidateTerms(Mapping):
    def __init__(self, reader, query_terms, fallback, *, profile=None, observations=None, resident=None):
        self.reader = reader
        self.terms = Counter(query_terms)
        self.fallback = fallback
        self.full = None
        self.ids = frozenset()
        self.overlaps = {}
        self.profile = profile
        self.observations = observations
        self.resident = resident

    def prepare(self, candidates, excluded):
        if self.reader.closing or self.reader.closed:
            raise ValueError('disk history reader is closed')
        started = time.perf_counter() if self.observations is not None else None
        identities = list(dict.fromkeys(str(row['id']) for row in candidates
                                       if str(row['id']) not in (excluded or ())))
        self.ids = frozenset(identities)
        terms = list(self.terms)
        overlaps = {}
        postings = 0
        queries = 0
        timing = (self.profile.span('retrieval_candidate_term_features')
                  if self.profile is not None else nullcontext())
        with timing:
            if identities and self.resident is not None:
                overlaps, postings, queries = self.resident.overlaps(self.terms, self.ids)
            elif identities:
                # A single membership set avoids candidate-count-dependent SQL
                # batches. Unary + keeps SQLite on the term prefix: using both
                # indexed keys would seek every term/candidate combination.
                encoded_ids = json.dumps(identities, separators=(',', ':'))
                for offset in range(0, len(terms), TERM_BATCH):
                    batch = terms[offset:offset + TERM_BATCH]
                    rows = self.reader.query(
                        'SELECT term,id,count FROM terms WHERE term IN (' +
                        ','.join('?' for _ in batch) +
                        ') AND +id IN (SELECT value FROM json_each(?))',
                        (*batch, encoded_ids))
                    queries += 1
                    postings += len(rows)
                    for term, identity, count in rows:
                        overlaps[identity] = overlaps.get(identity, 0) + min(self.terms[term], count)
        self.overlaps = overlaps
        if self.observations is not None:
            self.observations.append(dict(candidates=len(identities), query_terms=len(terms),
                postings=postings, queries=queries, storage='memory' if self.resident else 'sql',
                seconds=time.perf_counter() - started))

    def _full(self):
        if self.full is None:
            if self.resident is None:
                self.full = self.fallback()
            else:
                overlaps, _, _ = self.resident.overlaps(self.terms)
                self.full = {identity: (count, self.resident.lengths.get(identity, 0))
                             for identity, count in overlaps.items()}
        return self.full

    def __getitem__(self, identity):
        if self.resident is not None:
            length = self.resident.lengths.get(identity, 0)
            if identity in self.ids:
                return self.overlaps.get(identity, 0), length
            return self._full().get(identity, (0, length))
        if identity not in self.ids:
            return self._full()[identity]
        return self.overlaps.get(identity, 0), self.reader.context_length(identity)

    def get(self, identity, default=None):
        return self[identity]

    def __iter__(self):
        return iter(self._full())

    def __len__(self):
        return len(self._full())


@contextmanager
def candidate_terms(package, *, profile=None, observations=None, resident=True):
    """Install once around a worker batch; all query state remains request-local."""
    engine = package.recall_engines.SqliteIndexedRecallEngine
    rank = package.rank
    original_terms = engine.term_features
    original_rank = rank.score_and_select
    owner = package.PreparedPool
    original_hydrate = owner.hydrate_from_index

    @wraps(original_hydrate)
    def hydrate(pool, reader):
        original_hydrate(pool, reader)
        prepare_terms(reader, profile=profile)

    @wraps(original_terms)
    def deferred(subject, pool, query_terms):
        terms = Counter(query_terms)
        return CandidateTerms(subject._reader, terms,
                              lambda: original_terms(subject, pool, terms),
                              profile=profile, observations=observations,
                              resident=prepare_terms(subject._reader, profile=profile) if resident else None)

    @wraps(original_rank)
    def score(pool, q, candidates, indexed_features=None, *args, **kwargs):
        if isinstance(indexed_features, CandidateTerms):
            # A generator must survive the preparation pass unchanged.
            candidates = tuple(candidates)
            indexed_features.prepare(candidates, q.exclude_ids)
        return original_rank(pool, q, candidates, indexed_features, *args, **kwargs)

    engine.term_features = deferred
    rank.score_and_select = score
    if resident:
        owner.hydrate_from_index = hydrate
    try:
        yield
    finally:
        rank.score_and_select = original_rank
        engine.term_features = original_terms
        owner.hydrate_from_index = original_hydrate
