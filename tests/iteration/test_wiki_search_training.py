"""New query/observer responses need real proofs; only old requests can reuse."""
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from src.infrastructure import cache
from src.infrastructure.config import ConfigError
from src.infrastructure.storage import read_json as read, write_json as save
from src.iteration import identity_training_evidence as proof, training_evidence as audit
from src.iteration import training_feature_reuse as reuse, wiki_search_evidence as evidence
from src.judge import wiki_search as search
from src.judge.features import wiki_search_features as channel
from tests.iteration.test_training_feature_reuse import study, scope
from tests.iteration.test_utterance_attribution_training import request_events, verify
from tests.judge.test_identity_features import bundle, case, layout, pair
from tests.judge.test_identity_background_features import background_pair
from tests.judge.test_response_role_features import offline_clients
from tests.judge.test_wiki_search_features import search_pair, observations, queries, config
from tests.share.test_wiki_runtime_library import library_case


@pytest.fixture
def evidence_case(search_pair, tmp_path, monkeypatch):
    store = cache.get_store(tmp_path / '.cache')
    monkeypatch.setattr(audit.versions, 'PRIVATE', tmp_path)
    monkeypatch.setattr(audit, 'SavedCache', lambda: SimpleNamespace(get=store.get, db=SimpleNamespace(close=lambda: None)))
    spec = dict(feature_config=dict(provider='codex_cli', model='fixture',
                                   reasoning_effort='low', codex_cli_version='fixture'))
    row = dict(case_id='one', blind=search_pair.blind)
    features = observations(row['blind'], queries())
    return spec, row, features


@pytest.mark.parametrize('cached', [False, True])
def test_four_responses_are_authenticated(evidence_case, cached):
    spec, row, features = evidence_case
    events = request_events(spec, row, features, channel=channel, cached=cached)
    verify(spec, row, features, events, channel=channel)


@pytest.mark.parametrize('change', ['saved_queries', 'missing_actual', 'wrong_prompt',
    'wrong_instruction', 'foreign_cache', 'missing_observer'])
def test_saved_planner_or_unrelated_cache_cannot_prove_new_features(evidence_case, change):
    spec, row, features = evidence_case
    events = request_events(spec, row, features, channel=channel, cached=change == 'foreign_cache')
    start = next(i for i, event in enumerate(events)
                 if event['kind'] == 'feature_part' and event['request']['part'] == 'wiki_queries')
    if change == 'saved_queries':
        features = {**features, 'wiki_queries': queries('别的事件')}
        events[start]['response']['parsed'] = features['wiki_queries']
    elif change == 'missing_actual':
        events.pop(start + 2)
    elif change == 'wrong_prompt':
        events[start + 2]['request']['prompt'] = 'old cached request'
    elif change == 'wrong_instruction':
        events[start + 1]['data']['content'] = 'foreign identity'
    elif change == 'foreign_cache':
        events[start + 2]['data'] = deepcopy(
            next(event['data'] for event in events[:start] if event['kind'] == 'cache_hit'))
    else:
        events = events[:start + 3]
    with pytest.raises(ConfigError):
        verify(spec, row, features, events, channel=channel)


def search_reuse_study(study):
    parent = deepcopy(study.rows[0])
    parent['blind']['background'] = {'facts': [], 'identities': []}
    save(study.source / 'training.json', {'rows': [parent]})
    entries = read(study.source / 'features.json')
    entries['entries']['one']['input_sha256'] = cache.digest(parent)
    save(study.source / 'features.json', entries)
    study.trace['case']['blind'] = deepcopy(parent['blind'])
    save(study.source / 'traces/source-trace.json', study.trace)
    study.rows = [deepcopy(parent)]
    study.rows[0]['blind']['background'][search.FIELD] = {'session': 'private admitted handle'}
    study.spec['kind'] = channel.KIND
    save(study.target / 'spec.json', study.spec)
    return study


def test_new_hidden_binding_only_projects_old_two_requests(study):
    s = search_reuse_study(study)
    transport = reuse.Reuse(s.target, s.spec, s.rows)
    with scope(s):
        for identity in s.identities.values():
            assert transport.memo(cache.memo, 'llm_request', identity,
                lambda: pytest.fail('old request was resampled'))
        planner = deepcopy(s.identities['base'])
        planner['prompt'] = 'new content planner'
        assert transport.memo(cache.memo, 'llm_request', planner, lambda: 'new response') == 'new response'
    assert len(transport.sources) == 2


@pytest.mark.parametrize('kind', [channel.KIND, 'wiki_search_supplement_gbdt_v1'])
def test_resume_rebuilds_admission_before_reading_saved_features(search_pair, tmp_path, monkeypatch, kind):
    from src.iteration import training_operations as operations
    from src.iteration.materials import validation
    from src.iteration.materials.seals import RunSeal

    p = search_pair
    directory = tmp_path / 'resume'
    directory.mkdir()
    row = dict(case_id=p.f.case['case_id'], blind=p.blind)
    spec = dict(kind=kind, training_sha256=cache.digest([row]), feature_config={},
                feature_channel=channel.CHANNEL, channel={})
    value = audit.checkpoint(directory, spec, [row])
    features = observations(p.blind)
    value['entries'][row['case_id']] = dict(status='ok', input_sha256=cache.digest(row),
        features=features, features_sha256=cache.digest(features))
    save(directory / 'features.json', value)
    saved = (directory / 'features.json').read_bytes()
    search._sessions.clear()  # A new process has none of the old permits.
    with pytest.raises(ConfigError, match='重建认证背景'):
        audit.checkpoint(directory, spec, [row])
    verifications = []

    def verify(target, cfg, rows, entries):
        verifications.append(True)
        rebuilt = search.SearchBackground(config()).query(p.f.case)
        assert rows == [row] and rebuilt == p.blind['background']
        assert audit.checkpoint(target, cfg, rows)['entries'] == entries
        return RunSeal()

    monkeypatch.setattr(validation, 'verify_training', verify)
    monkeypatch.setattr(operations, 'CodexJudgeClient', lambda cfg: pytest.fail('saved row resampled'))
    assert operations.train_features(directory, spec, [row], 1, 0)
    assert verifications == [True]
    assert (directory / 'features.json').read_bytes() == saved


@pytest.mark.parametrize('change', ['visible_context', 'background_fact', 'case'])
def test_projection_cannot_hide_changed_training_input(study, change):
    s = search_reuse_study(study)
    if change == 'visible_context':
        s.rows[0]['blind']['context'] = 'changed'
    elif change == 'background_fact':
        s.rows[0]['blind']['background']['facts'] = [{'ref': 'injected'}]
    else:
        s.rows[0]['case_id'] = 'other'
    with pytest.raises(ConfigError, match='binding differs'):
        reuse.Reuse(s.target, s.spec, s.rows)


def test_proposal_and_candidate_bind_separate_library_without_override(monkeypatch, tmp_path):
    proposal = dict(kind=channel.KIND, source_study='source', source_arm='luna',
        background_judge='j-0041', change='content search only', wiki_search=config()['wiki_search'])
    assert proof.proposal(proposal) == proposal
    assert proof.inherited_evidence(channel.KIND) is evidence
    source = {**config(), 'feature_llm': {'provider': 'codex_cli', 'model': 'fixture'},
              'runtime_sha256': 'd' * 64}
    spec = dict(kind=channel.KIND, feature_config=source['feature_llm'],
                inherited={'config': source}, wiki_search=proposal['wiki_search'])
    candidate = proof.candidate_config(spec, {'prompt.md': 'prompt', 'scorer.json': 'scorer'})
    assert candidate['wiki_search'] == proposal['wiki_search']
    assert candidate['share_ref'] == source['share_ref']
    assert candidate['feature_channel'] == channel.CHANNEL and candidate['decision_policy'] == 'gbdt_only'
    assert not any(k.startswith('ownership_') for k in candidate) and 'llm' not in candidate
    base_files, base_dirs = [tmp_path / 'base.json'], [tmp_path / 'base']
    monkeypatch.setattr(evidence.inherited, 'source_binding', lambda value, parent: (
        {'source': 'certified'}, {'background': source['background']}, base_files, base_dirs))
    lib = tmp_path / 'library'
    (lib / 'content').mkdir(parents=True)
    (lib / 'content/library.json').write_text('{}')
    monkeypatch.setattr(evidence.shares, 'validate_binding', lambda policy: {'dir': lib})
    binding, context, files, directories = evidence.source_binding(proposal, {})
    assert context['wiki_search'] == proposal['wiki_search']
    assert files == [*base_files, lib / 'manifest.json', lib / 'content/library.json']
    assert directories == [*base_dirs, lib]
    context['wiki_search']['share_ref'] = 's-9999'
    assert proposal['wiki_search']['share_ref'] == 's-0006'
