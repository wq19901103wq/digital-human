"""Content supplementation preserves isolation, search bindings and GBDT inputs."""
from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from src.data import judge_supplement as data
from src.infrastructure.cache import digest
from src.infrastructure.config import ConfigError, sha256_file
from src.infrastructure.storage import read_json as read, write_json as save
from src.iteration import citation_training as training, citation_candidate as candidate, versions
from src.iteration.materials.seals import RunSeal
from src.judge import wiki_search as search
from src.judge.features import wiki_search_features as channel
from tests.iteration.test_citation_supplement import sample, certified_selection
from tests.judge.test_identity_features import bundle, case, layout, pair, make_layout
from tests.judge.test_identity_background_features import background_pair
from tests.judge.test_wiki_search_features import search_pair, observations, queries, config
from tests.share.test_wiki_runtime_library import library_case


def test_content_coverage_needs_no_self_name_or_model_labels():
    texts = ['上次比赛结束后就回去了', '[引用 小林：收到] 好的', '嗯嗯']
    rows = [sample(str(i), text, chat) for i, (chat, text) in enumerate(
        (chat, text) for chat in ('group', 'private') for text in texts)]
    chosen, proof = data.select(rows, [], [], 120, kind=data.SEARCH_KIND)
    assert len(chosen) == len(proof['selected']) == 6
    assert set(proof['selected']) == {f'{form}:{chat}' for form in
        ('event_content', 'person_content', 'general_content') for chat in ('group', 'private')}
    altered = [dict(row, model_correct=False, probability=.99) for row in reversed(rows)]
    again, _ = data.select(altered, [], [], 120, kind=data.SEARCH_KIND)
    assert [r['case_id'] for r in chosen] == [r['case_id'] for r in again]
    contextual = dict(sample('context', '收到'), context=[dict(text='培训已经结束')])
    assert data.content_stratum(contextual) == ('event_content', 'group')


@pytest.mark.parametrize('conflict', ['same_question', 'answer_in_learning', 'learning_answer_exposed'])
@pytest.mark.parametrize('role', ['original', 'evaluation'])
def test_content_coverage_keeps_bidirectional_source_isolation(conflict, role):
    protected, addition = sample('protected'), sample('addition', '上次比赛')
    if conflict == 'same_question':
        addition['context_message_ids'] = ['earlier', 'protected-question']
    elif conflict == 'answer_in_learning':
        addition['context_message_ids'] = ['protected-answer', 'addition-question']
    else:
        addition['reply_message_ids'] = ['protected-question']
    selected, _ = data.select([addition, sample('safe', '同事来了')],
        [protected] if role == 'original' else [], [protected] if role == 'evaluation' else [],
        120, kind=data.SEARCH_KIND)
    assert [row['case_id'] for row in selected] == ['safe']


def test_content_buckets_cannot_duplicate_source_events():
    event, person = sample('event', '上次比赛'), sample('person', '同事来了')
    person['reply_message_ids'] = event['context_message_ids']
    chosen, proof = data.select([event, person], [], [], 120, kind=data.SEARCH_KIND)
    assert len(chosen) == 1 and proof['excluded']['within_supplement_overlap'] == 1


@pytest.mark.parametrize('parents', [[], ['original', 'outside'], ['original', 'original']])
def test_search_parent_must_belong_to_certified_original_role(monkeypatch, parents):
    from src.data.history import sources
    monkeypatch.setattr(sources, 'load', lambda path: SimpleNamespace(
        role=lambda role: [sample('original')] if role == 'judge_training' else []))
    with pytest.raises(ConfigError, match='全部属于认证原训练'):
        data.certify(None, None, 120, kind=data.SEARCH_KIND, parent_case_ids=parents)


def test_generation_reconstructs_all_parent_ids_without_name(certified_selection, monkeypatch):
    directory, spec, cases = certified_selection
    parent, inherited, _, entries, layout = training.source(spec['proposal'])
    inherited = dict(inherited, kind=channel.KIND)
    save(parent / 'spec.json', inherited)
    spec.update(kind=data.SEARCH_KIND, selection=data.SEARCH_SELECTION,
                proposal=dict(spec['proposal'], kind=data.SEARCH_KIND))
    save(directory / 'proposal.json', spec['proposal'])
    for path in (parent / 'spec.json', directory / 'proposal.json'):
        spec['inputs'][str(path.resolve())] = sha256_file(path)
    save(directory / 'generation_spec.json', spec)
    parent_rows = [dict(case_id='entire-parent-pair')]
    monkeypatch.setattr(training, 'source', lambda value: (parent, inherited, parent_rows, entries, layout))
    proof, received = read(directory / 'isolation.json'), []
    def certify(*args, **kwargs):
        received.append(kwargs)
        return cases, proof
    monkeypatch.setattr(data, 'certify', certify)
    data.verify_generation(spec, cases)
    assert received == [dict(kind=data.SEARCH_KIND, parent_case_ids=['entire-parent-pair'])]
    inherited['kind'] = 'wiki_conflict_gbdt_v1'
    save(parent / 'spec.json', inherited)
    spec['inputs'][str((parent / 'spec.json').resolve())] = sha256_file(parent / 'spec.json')
    save(directory / 'generation_spec.json', spec)
    with pytest.raises(ConfigError, match='原训练条件'):
        data.verify(directory, spec)


@pytest.fixture
def search_supplement(search_pair, tmp_path, monkeypatch):
    p = search_pair
    monkeypatch.setattr(versions, 'PRIVATE', tmp_path)
    parent, directory = (tmp_path / 'judge_training' / name for name in ('search-parent', 'search-supplement'))
    for target in (parent, directory):
        target.mkdir(parents=True)
    source = {**config(), 'feature_llm': {'provider': 'codex_cli', 'model': 'fixture'},
              'runtime_sha256': 'd' * 64}
    inherited = dict(source, kind=channel.KIND, recipe=training.joint.RECIPE,
        feature_config=source['feature_llm'], inherited={'config': source},
        channel=channel.channel_document(make_layout((p.blind, p.metadata))))
    save(parent / 'spec.json', inherited)
    old_rows = [dict(case_id=f'old-{i}', blind=deepcopy(p.blind), metadata=p.metadata,
                     human_option='A' if i % 2 else 'B') for i in range(4)]
    rows = [dict(deepcopy(row), case_id='new-' + row['case_id']) for row in old_rows]
    def entries(items):
        return {row['case_id']: dict(status='ok', input_sha256=digest(row),
            features=observations(row['blind'], queries())) for row in items}
    old_entries, new_entries = entries(old_rows), entries(rows)
    layout = make_layout((p.blind, p.metadata))
    spec = dict(inherited, kind=data.SEARCH_KIND, training_sha256=digest(rows),
        proposal=dict(kind=data.SEARCH_KIND, source_study=parent.name, limit=4, change='content coverage'))
    save(directory / 'base_layout.json', layout)
    save(directory / 'features.json', {'entries': new_entries})
    monkeypatch.setattr(training, 'source', lambda value: (parent, inherited, old_rows, old_entries, layout))
    return SimpleNamespace(pair=p, parent=parent, inherited=inherited, directory=directory,
        spec=spec, rows=rows, entries=new_entries, old_rows=old_rows, old_entries=old_entries, layout=layout)


def test_fit_keeps_original_prefix_and_fixed_recipe_and_serves_search(search_supplement, monkeypatch):
    s, calls = search_supplement, []
    original = training.joint._refit
    def refit(recipe, left, right, labels):
        calls.append((deepcopy(recipe), left.copy(), right.copy(), labels.copy()))
        return original(recipe, left, right, labels)
    monkeypatch.setattr(training.joint, '_refit', refit)
    document, receipt = training.fit(s.directory, s.spec, s.rows, s.entries)
    expected = training.joint.matrices(s.old_rows, s.old_entries, s.layout, channel.CHANNEL)
    assert len(calls) == 1 and calls[0][0] == training.joint.RECIPE
    for actual, old in zip(calls[0][1:], expected):
        np.testing.assert_array_equal(actual[:len(s.old_rows)], old)
    assert document['dimensions'] == receipt['dimensions'] == len(s.layout['feature_names']) + 8
    assert receipt['training_pairs'] == 8 and not receipt['evaluation_used_for_fit']
    assert set(receipt['supplement_support']) == set(channel.FEATURE_NAMES)
    save(s.directory / 'scorer.json', document)
    assets = candidate.candidate_assets(s.directory, s.spec)
    assert assets['prompt.md'] == channel.prompt_template().encode()
    cfg = candidate.candidate_config(s.spec, {name: 'hash' for name in assets})
    assert cfg['wiki_search'] == config()['wiki_search']
    assert cfg['feature_channel'] == channel.CHANNEL and cfg['decision_policy'] == 'gbdt_only'
    assert not any(key.startswith('ownership_') for key in cfg)


def test_reconstruction_reauthenticates_search_with_frozen_library(search_supplement, monkeypatch):
    s, p = search_supplement, search_supplement.pair
    generation_spec = dict(s.spec, data_ref='d-0015')
    monkeypatch.setattr(versions, 'data_version_dir', lambda ref: s.directory / ref)
    monkeypatch.setattr(data, 'verify', lambda *args: ([p.f.case], RunSeal()))
    monkeypatch.setattr(training.audit, 'Evidence', lambda: SimpleNamespace(
        store=SimpleNamespace(db=SimpleNamespace(close=lambda: None))))
    monkeypatch.setattr(training.audit, 'lines', lambda path: [])
    monkeypatch.setattr(training.audit, 'generation_cache', lambda *args: nullcontext())
    monkeypatch.setattr(training.audit, 'generations', lambda *args: {})
    row = dict(case_id=p.f.case['case_id'], blind=search.original_blind(p.blind))
    monkeypatch.setattr(training.audit, 'training_rows', lambda *args, **kwargs: [deepcopy(row)])
    received = []
    actual = search.SearchBackground
    def background(cfg):
        received.append(deepcopy(cfg))
        return actual(cfg)
    monkeypatch.setattr(search, 'SearchBackground', background)
    spec, rows, _, _ = training.reconstructed_rows(s.directory, generation_spec)
    assert received[0]['wiki_search'] == spec['wiki_search'] == s.inherited['wiki_search']
    assert search.FIELD in rows[0]['blind']['background']
    result = search.search(rows[0]['blind'], dict(query='山地马拉松', top_k=3))
    assert result['results'][0]['card']['facts'][0]['kind'] == 'event'
