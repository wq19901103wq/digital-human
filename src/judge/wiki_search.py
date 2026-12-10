"""Admitted, case-bound search sessions for Judge feature extraction."""
from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
import re

from src.infrastructure.cache import digest
from src.infrastructure.config import ConfigError
from src.judge.background import Background
from src.share import versions as shares
from src.share.library import require_library
from src.share.memory.wiki_library import WikiLibrary, valid_arguments

POLICY = 'judge_content_wiki_search_v1'
FIELD = '_wiki_search'
CASE_FIELDS = ('case_id', 'source_span', 'input_cutoff', 'reply_message_ids',
               'history_excluded_chat_ids')
_sessions = OrderedDict()


def validate_policy(config):
    value = config.get('wiki_search')
    if (not isinstance(value, dict) or set(value) != {'policy', 'share_ref', 'share_sha256'}
            or value['policy'] != POLICY
            or not isinstance(value['share_ref'], str)
            or not re.fullmatch(r's-\d{4,}', value['share_ref'])
            or not isinstance(value['share_sha256'], str)
            or not re.fullmatch(r'[0-9a-f]{64}', value['share_sha256'])):
        raise ConfigError('Judge Wiki search 必须显式冻结策略、Share 及内容指纹')
    return value


def original_blind(blind):
    return {**blind, 'background': {key: value for key, value in blind['background'].items()
                                  if key != FIELD}}


class SearchBackground(Background):
    def __init__(self, config):
        policy = validate_policy(config)
        super().__init__({key: value for key, value in config.items()
                          if key not in ('feature_channel', 'wiki_search')})
        info = shares.validate_binding(policy)
        admission = require_library(info['dir'] / 'content' / 'library.json')
        self.library = WikiLibrary(admission, self.sources, self.policy['self_account'])
        self.session_id = digest(dict(policy=policy, background=self.policy,
            library_sha256=self.library.digest, self_share_ref=config['share_ref'],
            self_share_sha256=config['share_sha256']))
        previous = _sessions.get(self.session_id)
        # Equal frozen bindings share their admitted cases. Constructing another
        # Judge must not revoke handles held by an earlier instance.
        self.permits = previous.permits if previous is not None else {}
        self.results = previous.results if previous is not None else OrderedDict()
        self._register()

    def _register(self):
        previous = _sessions.get(self.session_id)
        if previous is not None and previous is not self:
            # An evicted instance can re-enter after a newer instance with the
            # same binding was opened. Keep both sets of admitted handles alive.
            previous.permits.update(self.permits)
            previous.results.update(self.results)
            self.permits, self.results = previous.permits, previous.results
        _sessions[self.session_id] = self
        _sessions.move_to_end(self.session_id)
        while len(_sessions) > 8:
            _sessions.popitem(last=False)

    def check(self):
        super().check()
        self.library.check()

    def query(self, case):
        background = super().query(case)
        case = {key: deepcopy(case.get(key, [])) for key in CASE_FIELDS}
        binding = self.library.case_binding(case)
        handle = dict(session=self.session_id, case=case, binding=binding)
        self.permits[digest(handle)] = deepcopy(handle)
        self._register()
        return {**background, FIELD: handle}

    def validate_handle(self, handle):
        self.check()
        if (handle.get('session') != self.session_id
                or self.permits.get(digest(handle)) != handle
                or self.library.case_binding(handle['case']) != handle['binding']):
            raise ConfigError('Wiki search 题目、来源或隔离绑定未经准入')

    def search(self, handle, arguments):
        self.validate_handle(handle)
        if not valid_arguments(arguments):
            raise ConfigError('search_wiki 参数无效')
        key = digest(dict(handle=handle, arguments=arguments))
        if key not in self.results:
            self.results[key] = self.library.search(handle['case'], **arguments,
                                                   recover_prior_people=True)
        self.results.move_to_end(key)
        while len(self.results) > 4096:
            self.results.popitem(last=False)
        return deepcopy(self.results[key])


def session_for(blind):
    handle = blind.get('background', {}).get(FIELD)
    session = _sessions.get(handle.get('session')) if isinstance(handle, dict) else None
    if session is None:
        raise ConfigError('Wiki search 必须先重建认证背景与题目，不能信任保存的工具上下文')
    session.validate_handle(handle)
    _sessions.move_to_end(session.session_id)
    return session


def search(blind, arguments):
    return session_for(blind).search(blind['background'][FIELD], arguments)


def evidence_blind(blind, queries):
    """Both options see the same union; result-local identifiers cannot collide."""
    session_for(blind)  # Empty queries still require admitted case/library bindings.
    projected = deepcopy(original_blind(blind))
    background = projected['background']
    facts = {fact['ref']: fact for fact in background.get('facts', [])}
    identities = {person['id']: person for person in background.get('identities', [])}
    for option in ('option_A', 'option_B'):
        for call in queries[option]:
            result = search(blind, call['arguments'])
            for entry in result['results']:
                card = entry['card']
                prefix = 'search:' + digest(card) + ':'
                mapping = {person['id']: prefix + person['id'] for person in card['identities']}
                for person in card['identities']:
                    identities[mapping[person['id']]] = {**person, 'id': mapping[person['id']]}
                for fact in card['facts']:
                    fact = deepcopy(fact)
                    fact['ref'] = prefix + fact['ref']
                    for field in ('subject_id', 'object_id', 'speaker_id', 'target_id'):
                        if fact.get(field):
                            fact[field] = mapping[fact[field]]
                    for person in fact.get('participants', []):
                        person['entity_id'] = mapping[person['entity_id']]
                    facts[fact['ref']] = fact
    background.update(facts=list(facts.values()), identities=list(identities.values()))
    return projected
