"""Candidate scopes understood by the online generator, without loading a model."""
from src.infrastructure.config import ConfigError


def online_candidate_scope(switches):
    scope = switches.get('candidate_scope')
    if scope is not None and (scope != 'all_eligible_history_v1'
                              or switches.get('learned') != 'pairwise_xgb_v1'
                              or not switches.get('enabled', True)):
        raise ConfigError('Online candidate_scope requires all_eligible_history_v1 and learned selection')
    return scope
