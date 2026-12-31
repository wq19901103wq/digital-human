"""On-demand search over source-admitted facts, with one history scan at opening."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re

from src.data.history.sources import stamp
from src.data.online_history import material_sources
from src.infrastructure.config import ConfigError
from src.share.knowledge_view import FIELDS, card, compact, entity_refs, records
from .wiki_lookup import WikiLookup, _OnlineWikiInput
from . import quote_addresses
from src.share import self_profile

SCHEMA = 'source_bound_wiki_library_v1'
_PROFILE_FIELDS = frozenset(('occupation', 'job', 'profession', 'employer', 'company',
    'industry', 'education', 'school', 'major', 'hometown', 'birthplace', 'residence',
    'location', 'marital_status', 'family', 'children', 'age', 'birth_year', 'gender'))


@dataclass(frozen=True)
class LibraryAdmission:
    """In-process result of delivery admission, never deserialized from a Share."""
    path: Path
    sha256: str


def tokens(text):
    result = set()
    for word in re.findall(r'[a-z0-9_]+|[\u3400-\u9fff]+', text.lower()):
        if len(word) > 1 and '\u3400' <= word[0] <= '\u9fff':
            result.update(word[i:i + 2] for i in range(len(word) - 1))
        else:
            result.add(word)
    return result


def valid_arguments(value):
    return (isinstance(value, dict) and set(value) == {'query', 'top_k'}
            and isinstance(value['query'], str) and 0 < len(value['query'].strip()) <= 120
            and bool(tokens(value['query'])) and type(value['top_k']) is int
            and 1 <= value['top_k'] <= 5)


class WikiLibrary:
    def __init__(self, admission, sources, self_account, *, include_quote_addresses=False,
                 self_profile_path=None):
        if not isinstance(admission, LibraryAdmission):
            raise ConfigError('Wiki 库必须先通过交付来源核验')
        path = admission.path
        self.path, self.sources = path, sources
        self.signature = stamp(path)
        raw = path.read_bytes()
        self.digest = sha256(raw).hexdigest()
        if self.digest != admission.sha256:
            raise ConfigError('核验后 Wiki 库内容发生变化')
        data = json.loads(raw)
        self.self_account = self_account
        if (data.get('schema') != SCHEMA or data.get('self_account') != self_account
                or not isinstance(data.get('pages'), list) or not data['pages']):
            raise ConfigError('Wiki 库格式、本人账号或原始来源不匹配')
        self.evidence_sources = material_sources(sources, data.get('source_sha256'))
        wanted = {entry.get('message_id') for page in data['pages']
                  for entry in page['knowledge'].get('evidence', {}).values()
                  if entry.get('kind') == 'raw_message'}
        profile = (self_profile.read(self_profile_path, self.evidence_sources, self_account)
                   if self_profile_path is not None else None)
        if profile is not None:
            wanted.update(self_profile.message_ids(profile))
        shared_records, quote_pages = {}, {}
        self.address_usages = {'direct', 'third_person'}
        if include_quote_addresses:
            self.address_usages.add('quoted_name')
        for chat, rows in self.evidence_sources.chats.items():
            if include_quote_addresses and chat.startswith('group:' + self_account + ':'):
                knowledge = quote_addresses.collect(chat, rows, self_account,
                    self.evidence_sources.hashes['messages.jsonl'], wanted, shared_records)
                if knowledge['addresses']:
                    quote_pages[chat] = knowledge
            else:
                shared_records.update((message.message_id, (chat, message)) for message in rows
                                      if message.message_id in wanted)
        self.curated_profile = (WikiLookup(self_profile_path, self.evidence_sources,
            knowledge=self_profile.knowledge(profile, shared_records), source_records=shared_records)
            if profile is not None else None)
        self.pages = []
        self.address_pages = {}
        self.profile_pages = {}
        for page in data['pages']:
            knowledge = page['knowledge']
            if (knowledge.get('schema') != 'wiki_structured_v1'
                    or knowledge['subject']['self_account'] != self_account):
                raise ConfigError('Wiki 页面归属不匹配')
            self.pages.append(WikiLookup(path, self.evidence_sources, knowledge=knowledge,
                                         source_records=shared_records))
            # This is only a page index. Facts and identities still pass the
            # existing per-case admission before selection or rendering.
            for account in {entity.get('account') for entity in knowledge['entities']
                            if entity.get('identity_status') == 'exact_account'
                            and entity.get('account')}:
                self.profile_pages.setdefault(account, []).append(self.pages[-1])
            # An index of page references only; historical admission still happens
            # per case. Include other targets so shared nicknames cannot look unique.
            for chat in {chat for address in knowledge.get('addresses', [])
                         for chat in address.get('chat_ids', [])}:
                self.address_pages.setdefault(chat, []).append(self.pages[-1])
        # Quote-derived addresses never enter search_wiki or modify the frozen Share.
        for chat, knowledge in quote_pages.items():
            self.address_pages.setdefault(chat, []).append(WikiLookup(path, self.evidence_sources,
                knowledge=knowledge, source_records=shared_records))
        self.check()

    def check(self):
        self.sources.check()
        if stamp(self.path) != self.signature:
            raise ConfigError('运行中 Wiki 库内容发生变化')
        if self.curated_profile is not None and stamp(self.curated_profile.path) != self.curated_profile.signature:
            raise ConfigError('运行中本人资料发生变化')

    def _case(self, case):
        from src.data.online import OnlineCase, validate_online
        if not isinstance(case, OnlineCase):
            return case
        validate_online(self.sources, case)
        case._owner.validate_case(case)
        chat = case._canonical_chat
        if chat is not None:
            parts = chat.split(':', 2)
            if len(parts) != 3 or parts[:2] != [case['chat_type'], self.self_account]:
                raise ConfigError('线上 Wiki 聊天账号不匹配')
        context = tuple(message for message in self.sources.chats.get(chat, ())
                        if message.message_id in case._context_ids) if case._context_ids else ()
        binding = dict(case_id=case['case_id'], online_fingerprint=case._fingerprint,
            canonical_chat=chat, input_cutoff=dict(case['input_cutoff']),
            history_excluded_chat_ids=list(case['history_excluded_chat_ids']))
        return _OnlineWikiInput(self.evidence_sources, self.self_account, chat, context,
            case['input_cutoff']['timestamp'], frozenset(case['history_excluded_chat_ids']),
            case._context_ids, binding)

    def case_binding(self, case):
        case = self._case(case)
        if isinstance(case, _OnlineWikiInput):
            if case.sources is not self.evidence_sources or case.account != self.self_account:
                raise ConfigError('线上 Wiki 来源或本人账号不匹配')
            return dict(library_sha256=self.digest,
                source_sha256=self.sources.hashes['messages.jsonl'], **case.binding)
        if case['source_span']['chat_id'].split(':', 2)[1] != self.self_account:
            raise ConfigError('Wiki 查询本人账号不匹配')
        return dict(library_sha256=self.digest, source_sha256=self.sources.hashes['messages.jsonl'],
            case_id=case['case_id'], source_span=case['source_span'],
            input_cutoff=case['input_cutoff'], reply_message_ids=case['reply_message_ids'],
            history_excluded_chat_ids=sorted(case.get('history_excluded_chat_ids', [])))

    def search(self, case, query, top_k=3, *, recover_prior_people=False, rank_result=None,
               project_result=None, diagnostics=None):
        if not valid_arguments(dict(query=query, top_k=top_k)):
            raise ConfigError('search_wiki 参数无效')
        self.check()
        case = self._case(case)
        self.case_binding(case)
        terms, matches = tokens(query), {}
        admitted_records = query_matched_records = rank_filtered_records = 0
        for lookup in self.pages:
            data, prior = lookup.admitted(case, recover_prior_people=recover_prior_people)
            entities = {entity['id']: entity for entity in data['entities']}
            if data['subject']['entity_id'] not in entities:
                continue
            for record in records(data):
                admitted_records += 1
                names = [entities[ref]['label'] for ref in entity_refs(record)]
                searchable = {key: record[key] for key in FIELDS if key in record
                              and key not in {'chat_ids', 'subject_id', 'object_id',
                                              'speaker_id', 'target_id', 'participants'}}
                score = len(terms & tokens(compact([names, searchable])))
                if not score:
                    continue
                query_matched_records += 1
                view = card(data, [record], prior=prior)
                # Ranking/deduplication use only admitted content, never full-page
                # titles, summaries, future facts, or corpus-wide frequencies.
                visible = compact(view)
                refs = set(record['evidence_refs'])
                refs.update(ref for entity in view['identities']
                            for ref in entities.get(entity['id'], {}).get('evidence_refs', []))
                evidence = [{key: value for key, value in data['evidence'][ref].items()
                             if key in {'kind', 'sha256', 'message_id', 'chat_id',
                                        'timestamp', 'sender_id', 'is_self'}} for ref in sorted(refs)]
                result = dict(card=view, sources=evidence)
                # Offline material selection may rank/filter already admitted
                # results before the shared output budget. The tool's default
                # ranking and all source/temporal admission stay unchanged.
                if rank_result is not None:
                    score = rank_result(result)
                    if not score:
                        rank_filtered_records += 1
                        continue
                matches.setdefault(visible, (score, record.get('last_observed_at', 0), result))
        ordered = sorted(matches.items(), key=lambda row: (-row[1][0], -row[1][1], row[0]))
        selected, size = [], 0
        sizes, budget_omissions = [], 0
        for _, (_, _, result) in ordered:
            original_length = len(compact(result)) if diagnostics is not None else 0
            if project_result is not None:
                # Offline material can budget its actual payload after admission.
                # Default search_wiki keeps its original representation/budget.
                result = project_result(result)
            length = len(compact(result))
            if diagnostics is not None:
                sizes.append(dict(original_characters=original_length, characters=length))
            if size + length <= 16000:
                selected.append(result)
                size += length
                if len(selected) == top_k:
                    break
            else:
                budget_omissions += 1
        if diagnostics is not None:
            # Record counts precede deduplication and include all admitted fact
            # types; a query hit is not semantic support for an assertion.
            diagnostics.update(admitted_records=admitted_records,
                query_matched_records=query_matched_records,
                rank_filtered_records=rank_filtered_records,
                matched_facts=len(matches), returned_facts=len(selected),
                omitted_for_budget=budget_omissions,
                omitted_for_top_k=len(matches) - len(selected) - budget_omissions,
                selected_characters=size, examined_sizes=sizes)
        self.check()
        return dict(results=selected, matched_facts=len(matches),
                    omitted=len(matches) - len(selected), absence_is_not_evidence=True)

    def self_addresses(self, case):
        """Prior, directed self nicknames in this group; no inferred alias merging."""
        return self.identity_addresses(case)['self']

    def participant_profiles(self, case):
        """Brief prior attributes for visible, account-resolved peers only."""
        self.check()
        case = self._case(case)
        self.case_binding(case)
        context = (case.context if isinstance(case, _OnlineWikiInput) else
            self.sources.chats[case['source_span']['chat_id']][
                case['source_span']['start']:case['source_span']['reply_start']])
        participants, owners = {}, {}
        for position, message in enumerate(context):
            event = message.event or {}
            account, name = event.get('sender_id'), message.sender.strip()
            if (account and name and event.get('kind') != 'system'
                    and message.is_self == (account == self.self_account)):
                participants[account] = (position, name)
                owners.setdefault(name.casefold(), set()).add(account)
        participants = {account: value for account, value in participants.items()
                        if account != self.self_account and owners[value[1].casefold()] == {account}}
        matches = self._profile_matches(case, participants)
        ordered = sorted(matches.values(), key=lambda row: (
            -participants[row[0]][0], -row[1].get('last_observed_at', 0), compact(row[1])))
        selected, sources, fields = {}, {}, {}
        for account, fact, evidence in ordered:
            seen = fields.setdefault(account, set())
            if fact['field'] in seen or len(seen) >= 3:
                continue
            view = selected.get(account, dict(name_in_chat=participants[account][1],
                                             role='其他人', facts=[]))
            proposed = dict(view, facts=[*view['facts'], fact])
            trial = dict(selected, **{account: proposed})
            if len(compact(list(trial.values()))) > 4000:
                continue
            selected[account] = proposed
            sources.setdefault(account, []).append(evidence)
            seen.add(fact['field'])
        self.check()
        return dict(records=list(selected.values()), sources=list(sources.values()),
                    matched_facts=len(matches),
                    omitted=len(matches) - sum(len(view['facts']) for view in selected.values()),
                    absence_is_not_evidence=True)

    def self_profile(self, case, *, curated=False):
        """Prior basic attributes of the configured self, independent of topic.

        Keep dated observations rather than treating one observation as a complete
        replacement of a person's history. Other attributes remain searchable.
        """
        self.check()
        case = self._case(case)
        self.case_binding(case)
        matches = self._profile_matches(case, {self.self_account},
            pages=[self.curated_profile] if curated else None)
        ordered = sorted(matches.values(), key=lambda row: (
            -row[1].get('last_observed_at', 0), compact(row[1])))
        selected, sources = [], []
        for _, fact, evidence in ordered:
            if len(compact([*selected, fact])) <= 4000:
                selected.append(fact)
                sources.append(evidence)
        self.check()
        return dict(records=selected, sources=sources, matched_facts=len(matches),
                    omitted=len(matches) - len(selected), absence_is_not_evidence=True)

    def _profile_matches(self, case, accounts, *, pages=None):
        """Project basic attributes only after the shared historical admission."""
        if pages is None:
            pages = {lookup for account in accounts for lookup in self.profile_pages.get(account, [])}
        matches = {}
        for lookup in pages:
            data, _ = lookup.admitted(case, recover_prior_people=True)
            entities = {entity['id']: entity for entity in data['entities']}
            for record in data['attributes']:
                person = entities.get(record.get('subject_id'), {})
                account = person.get('account')
                if (account not in accounts or person.get('identity_status') != 'exact_account'
                        or record.get('field') not in _PROFILE_FIELDS
                        or entity_refs(record) != {person['id']}):
                    continue
                # Explicit owner outside the fact; retain all temporal and
                # attribution fields, but never publish raw source references.
                fact = {key: record[key] for key in FIELDS if key in record
                        and key not in {'subject_id', 'chat_ids'}
                        and record[key] not in ('', [], None)}
                fact_refs = set(record['evidence_refs'])
                refs = fact_refs | set(person.get('evidence_refs', []))
                by_ref = {ref: {key: value for key, value in data['evidence'][ref].items()
                             if key in {'kind', 'sha256', 'message_id', 'chat_id',
                                        'timestamp', 'sender_id', 'is_self'}} for ref in sorted(refs)}
                evidence = list(by_ref.values())
                matches.setdefault((account, compact(fact)), (account, fact, evidence))
        return matches

    def identity_addresses(self, case, *, include_participants=False):
        """Resolve same-group names once, optionally for visible participants too."""
        self.check()
        case = self._case(case)
        self.case_binding(case)
        chat = (case.chat or '' if isinstance(case, _OnlineWikiInput) else
                case['source_span']['chat_id'])
        owners, matches = {}, {}
        participants = {}
        if include_participants and chat.startswith('group:'):
            context = (case.context if isinstance(case, _OnlineWikiInput) else
                self.sources.chats[chat][case['source_span']['start']:case['source_span']['reply_start']])
            for message in context:
                event = message.event or {}
                account, name = event.get('sender_id'), message.sender.strip()
                if (account and name and event.get('kind') != 'system'
                        and message.is_self == (account == self.self_account)):
                    participants[account] = name
                    owners.setdefault(name.casefold(), set()).add(account)
        for lookup in self.address_pages.get(chat, []) if chat.startswith('group:') else []:
            data, _ = lookup.admitted(case, recover_prior_people=True)
            entities = {entity['id']: entity for entity in data['entities']}
            for record in data['addresses']:
                term = record.get('term', '').strip()
                key = term.casefold()
                target = entities.get(record.get('target_id'), {})
                if (not term or len(term) > 40
                        or record.get('usage') not in self.address_usages
                        or record.get('mode') != 'observed' or record.get('polarity') != 'affirmed'
                        or chat not in record.get('chat_ids', [])
                        or target.get('identity_status') != 'exact_account' or not target.get('account')
                        or not any(data['evidence'][ref]['chat_id'] == chat
                                   for ref in record['evidence_refs'])):
                    continue
                owners.setdefault(key, set()).add(target['account'])
                speaker = entities.get(record.get('speaker_id'), {})
                view = dict(term=term, used_by=speaker.get('label', '未注明'),
                            **{field: record[field] for field in (
                                'usage', 'time_scope', 'valid_from', 'valid_to',
                                'first_observed_at', 'last_observed_at') if record.get(field)})
                refs = set(record['evidence_refs'])
                refs.update(ref for entity in (target, speaker) for ref in entity.get('evidence_refs', []))
                sources = [{field: value for field, value in data['evidence'][ref].items()
                            if field in {'kind', 'sha256', 'message_id', 'chat_id',
                                         'timestamp', 'sender_id', 'is_self'}} for ref in sorted(refs)]
                if record['usage'] == 'quoted_name':
                    # Repeated quotes must not consume the whole address budget.
                    # Keep the latest admitted observation for each user/name pair.
                    match_key = compact(['quote', target['account'], key, speaker.get('account')])
                    previous = matches.get(match_key)
                    if previous is None or view['last_observed_at'] > previous[1]['last_observed_at']:
                        matches[match_key] = key, view, sources, target['account']
                else:
                    matches.setdefault(compact([target['account'], view]),
                                       (key, view, sources, target['account']))
        eligible = [row for row in matches.values() if owners[row[0]] == {row[3]}]
        own = [row for row in eligible if row[3] == self.self_account]
        peers = []
        for key, view, sources, account in eligible:
            name = participants.get(account)
            if (account != self.self_account and name and key != name.casefold()
                    and owners[name.casefold()] == {account}):
                peers.append((key, dict(name_in_chat=name, role='其他人', **view), sources, account))
        self.check()
        return dict(self=self._bounded_addresses(own), participants=self._bounded_addresses(peers))

    @staticmethod
    def _bounded_addresses(eligible):
        eligible.sort(key=lambda row: (-row[1]['last_observed_at'], compact(row[1])))
        selected, sources, size = [], [], 0
        for _, view, evidence, _ in eligible:
            length = len(compact(view))
            if size + length <= 4000:
                selected.append(view)
                sources.append(evidence)
                size += length
        return dict(records=selected, sources=sources, omitted=len(eligible) - len(selected))
