"""Online eligibility decoration of a session assembled only by open_session."""
from src.data.online import OnlineCase, OnlineInputs
from src.generator.fewshot import open_session
from src.generator.history import HistoryError


class _OnlineEligibility:
    def __init__(self, original, inputs):
        self.original, self.inputs = original, inputs

    def excluded_ids(self, pool, query):
        if isinstance(query.history_case, OnlineCase):
            if pool is not self.inputs.pool:
                raise HistoryError('线上召回池绑定不符')
            return self.inputs.excluded_ids(query.history_case, query.exclude_ids)
        return self.original.excluded_ids(pool, query)

    def term_features(self, pool, query_terms):
        return self.original.term_features(pool, query_terms)

    def close(self):
        self.original.close()


def open_online_session(*, path, index_policy='use_if_present', recall_context=None, dense_recall=None):
    session = open_session(path=path, index_policy=index_policy, recall_context=recall_context,
                           dense_recall=dense_recall)
    inputs = OnlineInputs(session.pool.history_sources, session.pool)
    session._engine = _OnlineEligibility(session._engine, inputs)
    session.online_inputs = inputs
    return session
