"""Bulk-build historical term indexes without changing their logical contents."""
from contextlib import contextmanager


MODE = 'sorted_term_index_build_v1'
TERM_TABLE = ('CREATE TABLE terms(term TEXT, id TEXT, count INTEGER, '
              'PRIMARY KEY(term,id)) WITHOUT ROWID')
TERM_INDEX = 'CREATE INDEX term_ids ON terms(id)'


class BulkTerms:
    def __init__(self, connection):
        self.connection = connection
        self.position = 0
        self.ranges = {}
        self.identity = None
        self.start = 0

    def execute(self, statement, parameters=()):
        if statement == TERM_TABLE:
            self.connection.execute('PRAGMA temp_store=FILE')
            return self.connection.execute('CREATE TEMP TABLE bulk_terms(term TEXT, id TEXT, count INTEGER)')
        if statement == TERM_INDEX:
            return None
        if statement == 'DELETE FROM terms WHERE id=?':
            self.identity, = parameters
            self.start = self.position
            previous = self.ranges.pop(self.identity, None)
            if previous is not None:
                return self.connection.execute('DELETE FROM bulk_terms WHERE rowid>? AND rowid<=?', previous)
            return None
        return self.connection.execute(statement, parameters)

    def executemany(self, statement, parameters):
        if statement != 'INSERT INTO terms VALUES(?,?,?)':
            return self.connection.executemany(statement, parameters)

        def rows():
            for term, identity, count in parameters:
                self.position += 1
                yield self.position, term, identity, count

        result = self.connection.executemany('INSERT INTO bulk_terms(rowid,term,id,count) VALUES(?,?,?,?)', rows())
        self.ranges[self.identity] = self.start, self.position
        return result

    def finish(self):
        self.connection.execute(TERM_TABLE)
        self.connection.execute('INSERT INTO terms SELECT term,id,count FROM bulk_terms ORDER BY term,id')
        self.connection.execute('DROP TABLE bulk_terms')
        self.connection.execute(TERM_INDEX)


@contextmanager
def index_builds(module, *, profile=None):
    original = module._build_examples

    def build(connection, pool):
        def run():
            bulk = BulkTerms(connection)
            original(bulk, pool)
            bulk.finish()

        if profile is None:
            return run()
        with profile.span('history_index_build'):
            return run()

    module._build_examples = build
    try:
        yield
    finally:
        module._build_examples = original
