"""Wiki supplementation keeps source isolation and the existing serving matrix."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from src.data import judge_supplement as data
from src.infrastructure.cache import digest
from src.infrastructure.config import ConfigError, sha256_file
from src.infrastructure.storage import read_json as read, write_json as save
from src.iteration import citation_training as training, citation_candidate as candidate, versions
from src.judge.features import wiki_conflict_features as wiki
from test_citation_supplement import sample, certified_selection
from test_wiki_conflict_training import (wiki_study, inherited_study, offline_clients, study,
    bundle, case, layout, pair, background_pair)


def named_sample(key, *, reply='收到', context='@本人 请解释一下', chat='group'):
    return dict(sample(key, reply, chat), context=[dict(text=context, is_self=False, sender='对方')])


def test_named_training_strata_include_normal_quotes_and_self_references():
    forms = [dict(reply='[引用 本人：之前说的话] 好的'), dict(reply='我是本人，收到'),
             dict(context='@本人 请解释一下'), dict(context='本人已经来了')]
    rows = [named_sample(str(i), chat=chat, **form)
            for i, (chat, form) in enumerate((c, f) for c in ('group', 'private') for f in forms)]
    selected, proof = data.select(rows, [], [], 120, kind=data.WIKI_KIND, self_name='本人')
    assert len(selected) == len(proof['selected']) == 8
    changed = [dict(row, model_correct=False, probability=.99) for row in reversed(rows)]
    again, _ = data.select(changed, [], [], 120, kind=data.WIKI_KIND, self_name='本人')
    assert [r['case_id'] for r in selected] == [r['case_id'] for r in again]
    assert data.wiki_stratum(named_sample('unrelated', context='别人已经来了'), '本人') is None
    with pytest.raises(ConfigError, match='本人姓名'):
        data.select(rows, [], [], 120, kind=data.WIKI_KIND)


@pytest.mark.parametrize('conflict', ['same_question', 'answer_in_learning', 'learning_answer_exposed'])
@pytest.mark.parametrize('role', ['original', 'evaluation'])
def test_wiki_selection_preserves_bidirectional_event_isolation(conflict, role):
    protected, addition = named_sample('protected'), named_sample('addition')
    if conflict == 'same_question':
        addition['context_message_ids'] = ['earlier', 'protected-question']
    elif conflict == 'answer_in_learning':
        addition['context_message_ids'] = ['protected-answer', 'addition-question']
    else:
        addition['reply_message_ids'] = ['protected-question']
    selected, _ = data.select([addition, named_sample('safe')],
        [protected] if role == 'original' else [], [protected] if role == 'evaluation' else [],
        120, kind=data.WIKI_KIND, self_name='本人')
    assert [r['case_id'] for r in selected] == ['safe']


def test_parent_outside_original_role_is_rejected_before_selection(monkeypatch):
    from src.data.history import sources
    monkeypatch.setattr(sources, 'load', lambda path: SimpleNamespace(
        role=lambda role: [named_sample('original')] if role == 'judge_training' else []))
    with pytest.raises(ConfigError, match='全部属于认证原训练'):
        data.certify(None, None, 120, kind=data.WIKI_KIND, self_name='本人',
                     parent_case_ids=['original', 'unprotected-parent-pair'])


def test_generation_reconstructs_identity_and_complete_parent_ids(certified_selection, monkeypatch):
    directory, spec, cases = certified_selection
    parent, inherited, _, entries, layout = training.source(spec['proposal'])
    inherited = dict(inherited, kind=wiki.KIND, background={'self_name': '本人'})
    save(parent / 'spec.json', inherited)
    spec.update(kind=data.WIKI_KIND, selection=data.WIKI_SELECTION,
                proposal=dict(spec['proposal'], kind=data.WIKI_KIND))
    save(directory / 'proposal.json', spec['proposal'])
    for path in (parent / 'spec.json', directory / 'proposal.json'):
        spec['inputs'][str(path.resolve())] = sha256_file(path)
    save(directory / 'generation_spec.json', spec)
    parent_rows = [dict(case_id='entire-parent-pair')]
    monkeypatch.setattr(training, 'source', lambda value: (parent, inherited, parent_rows, entries, layout))
    proof = read(directory / 'isolation.json')
    received = []
    def certify(*args, **kwargs):
        received.append(kwargs)
        return cases, proof
    monkeypatch.setattr(data, 'certify', certify)
    data.verify_generation(spec, cases)
    assert received == [dict(kind=data.WIKI_KIND, self_name='本人', parent_case_ids=['entire-parent-pair'])]
    spec['proposal']['kind'] = data.KIND
    save(directory / 'proposal.json', spec['proposal'])
    spec['inputs'][str((directory / 'proposal.json').resolve())] = sha256_file(directory / 'proposal.json')
    save(directory / 'generation_spec.json', spec)
    with pytest.raises(ConfigError, match='原训练条件'):
        data.verify(directory, spec)


@pytest.fixture
def wiki_supplement(wiki_study, monkeypatch):
    parent, inherited, old_rows, old_entries, layout, _ = wiki_study
    directory = versions.PRIVATE / 'judge_training' / 'wiki-supplement'
    directory.mkdir()
    rows = [dict(deepcopy(r), case_id='new-' + r['case_id']) for r in old_rows]
    entries = {'new-' + key: dict(deepcopy(entry), input_sha256=digest(row))
               for (key, entry), row in zip(old_entries.items(), rows)}
    spec = dict(inherited, kind=data.WIKI_KIND, training_sha256=digest(rows),
        proposal=dict(kind=data.WIKI_KIND, source_study=parent.name, limit=4, change='Wiki coverage'))
    save(directory / 'base_layout.json', layout)
    save(directory / 'features.json', {'entries': entries})
    monkeypatch.setattr(training, 'source', lambda value: (parent, inherited, old_rows, old_entries, layout))
    return directory, spec, rows, entries, old_rows, old_entries, layout


def test_fit_appends_same_wiki_vectors_once_and_publishes_existing_channel(wiki_supplement, monkeypatch):
    directory, spec, rows, entries, old_rows, old_entries, layout = wiki_supplement
    calls = []
    original = training.joint._refit
    def refit(recipe, left, right, labels):
        calls.append((deepcopy(recipe), left.copy(), right.copy(), labels.copy()))
        return original(recipe, left, right, labels)
    monkeypatch.setattr(training.joint, '_refit', refit)
    document, receipt = training.fit(directory, spec, rows, entries)
    expected = training.joint.matrices(old_rows, old_entries, layout, wiki.CHANNEL)
    assert len(calls) == 1 and calls[0][0] == training.joint.RECIPE
    for actual, old in zip(calls[0][1:], expected):
        np.testing.assert_array_equal(actual[:len(old_rows)], old)
    assert document['dimensions'] == receipt['dimensions'] == len(layout['feature_names']) + 8
    assert set(receipt['supplement_support']) == set(wiki.FEATURE_NAMES)
    assert receipt['training_pairs'] == len(old_rows) + len(rows)
    save(directory / 'scorer.json', document)
    assets = candidate.candidate_assets(directory, spec)
    assert assets['prompt.md'] == wiki.prompt_template().encode()
    cfg = candidate.candidate_config(spec, {name: 'hash' for name in assets})
    assert cfg['feature_channel'] == wiki.CHANNEL and cfg['decision_policy'] == 'gbdt_only'
    assert not any(key.startswith('ownership_') for key in cfg)
    model = wiki.load_layout(layout)
    for index, row in enumerate(rows):
        left, right = wiki.option_vectors(model, entries[row['case_id']]['features'], row['blind'], row['metadata'])
        np.testing.assert_array_equal(left, calls[0][1][len(old_rows) + index])
        np.testing.assert_array_equal(right, calls[0][2][len(old_rows) + index])
