from copy import deepcopy
from contextlib import nullcontext
import inspect
from types import SimpleNamespace

import numpy as np
import pytest

from src.data import judge_supplement as data, judge_isolation as isolation
from src.infrastructure.cache import digest
from src.infrastructure.config import ConfigError, sha256_file
from src.infrastructure.storage import read_json as read, write_json as save
from src.iteration import citation_training as training, citation_ablation as probe, versions
from src.iteration import training_checkpoint
from src.iteration.materials.seals import RunSeal
from test_question_answer_isolation import record
from test_citation_ablation import (prepared_utterance, no_requests, additive_study, case,
    inherited_study, offline_clients, study, bundle, layout, pair, background_pair, sealed_failure)


def sample(key, text='你说的这句话', chat='group'):
    return dict(record(answer=key + '-answer', context_ids=[key + '-question']),
                case_id=key, human_reply=[text], chat_type=chat)


@pytest.mark.parametrize('conflict', ['same_question', 'answer_in_learning', 'learning_answer_exposed'])
@pytest.mark.parametrize('role', ['original', 'evaluation'])
def test_source_events_and_bidirectional_answer_exposure_are_excluded(conflict, role):
    protected, candidate = sample('protected'), sample('candidate')
    if conflict == 'same_question':
        candidate['context_message_ids'] = ['earlier', 'protected-question']
    elif conflict == 'answer_in_learning':
        candidate['context_message_ids'] = ['protected-answer', 'candidate-question']
    else:
        candidate['reply_message_ids'] = ['protected-question']
    selected, proof = data.select([candidate, sample('safe')],
        [protected] if role == 'original' else [], [protected] if role == 'evaluation' else [], 120)
    assert [row['case_id'] for row in selected] == ['safe']
    assert proof['excluded']['original_or_evaluation_overlap'] == 1


def test_selection_is_deterministic_stratified_and_does_not_use_model_outcomes():
    learning = [sample(str(i), text, chat) for i, (text, chat) in enumerate(
        (('我说了', 'group'), ('你说的', 'group'), ('我说了', 'private'),
         ('你说的', 'private'), ('[引用 名字：上次的话]', 'group'),
         ('[引用 名字：上次的话]', 'private')))]
    selected, proof = data.select(learning, [], [], 6)
    assert len(proof['selected']) == 6
    changed = [dict(row, model_correct=False, probability=.99) for row in reversed(learning)]
    again, _ = data.select(changed, [], [], 6)
    assert [row['case_id'] for row in selected] == [row['case_id'] for row in again]
    duplicate = dict(learning[0], case_id='different-window')
    selected, proof = data.select([learning[0], duplicate], [], [], 120)
    assert len(selected) == 1 and proof['excluded']['within_supplement_overlap'] == 1


@pytest.mark.parametrize('limit', [0, 121, True, 1.5])
def test_budget_is_checked_before_data_loading(limit):
    with pytest.raises(ConfigError, match='1–120'):
        data.certify(None, None, limit)


@pytest.fixture
def certified_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(versions, 'PRIVATE', tmp_path)
    directory = tmp_path / 'judge_training' / 'supplement'
    parent, original = (tmp_path / 'judge_training' / name for name in ('parent', 'original'))
    for target in (directory, parent, original):
        target.mkdir(parents=True)
    value = dict(kind=data.KIND, source_study='parent', limit=2, change='training coverage')
    inherited = dict(kind='utterance_attribution_gbdt_v1', data_ref='d-0015', generator_ref='g-0043',
                     proposal={'source_study': 'original'})
    save(parent / 'spec.json', inherited)
    save(original / 'spec.json', dict(kind='history_gbdt_training', data_ref='d-0015',
        generator_ref='g-0043', isolation_policy=isolation.SOURCE_POLICY))
    cases = [sample('new')]
    proof = dict(bindings={}, cases_sha256=digest(cases))
    for name, obj in (('proposal.json', value), ('sources.json', {'train': cases}), ('isolation.json', proof)):
        save(directory / name, obj)
    paths = [*(directory / n for n in ('proposal.json', 'sources.json', 'isolation.json')),
             parent / 'spec.json', original / 'spec.json']
    spec = dict(id=directory.name, kind=data.KIND, data_ref='d-0015', generator_ref='g-0043',
        dataset='training', selection=data.SELECTION, evaluation_used_for_fit=False, proposal=value,
        inputs={str(p.resolve()): sha256_file(p) for p in paths})
    save(directory / 'generation_spec.json', spec)
    monkeypatch.setattr(data, 'certify', lambda *args: (cases, proof))
    monkeypatch.setattr(training, 'source', lambda *args: (parent, inherited, [], {}, {}))
    monkeypatch.setattr(isolation, 'require_generator', lambda *args: None)
    monkeypatch.setattr(versions, 'data_version_dir', lambda ref: tmp_path / ref)
    monkeypatch.setattr(versions, 'generator_dir', lambda ref: tmp_path / ref)
    return directory, spec, cases


def test_permit_is_bound_to_complete_case_data_generator_and_source_files(certified_selection):
    directory, spec, cases = certified_selection
    sealed = data.verify_generation(spec, cases)
    permit = sealed.generation_permits[cases[0]['case_id']]
    permit.check(cases[0], versions.data_version_dir('d-0015'), versions.generator_dir('g-0043'))
    for changed in (dict(cases[0], human_reply=['改写答案']), sample('other')):
        with pytest.raises(ConfigError, match='不能跨题'):
            permit.check(changed, versions.data_version_dir('d-0015'), versions.generator_dir('g-0043'))
    with pytest.raises(ConfigError, match='不能跨题'):
        permit.check(cases[0], versions.data_version_dir('d-0018'), versions.generator_dir('g-0043'))
    save(directory / 'sources.json', {'train': []})
    with pytest.raises(ConfigError):
        permit.check(cases[0], versions.data_version_dir('d-0015'), versions.generator_dir('g-0043'))


@pytest.mark.parametrize('key,value', [('data_ref', 'd-0018'), ('generator_ref', 'g-0099'),
    ('dataset', 'development'), ('evaluation_used_for_fit', True), ('selection', 'other')])
def test_frozen_parent_conditions_cannot_change(certified_selection, key, value):
    directory, spec, _ = certified_selection
    spec[key] = value
    save(directory / 'generation_spec.json', spec)
    with pytest.raises(ConfigError, match='原训练条件'):
        data.verify(directory, spec)


@pytest.fixture
def supplemented(prepared_utterance, monkeypatch):
    fixture = prepared_utterance
    directory = versions.PRIVATE / 'judge_training' / 'supplement'
    directory.mkdir()
    rows = [dict(deepcopy(row), case_id='new-' + row['case_id']) for row in fixture.rows]
    entries = {'new-' + key: dict(deepcopy(entry), input_sha256=digest(row))
               for (key, entry), row in zip(fixture.entries.items(), rows)}
    spec = dict(fixture.spec, kind=data.KIND, training_sha256=digest(rows),
                proposal=dict(kind=data.KIND, source_study=fixture.study.name, limit=4, change='coverage'))
    save(directory / 'spec.json', spec)
    save(directory / 'training.json', {'rows': rows})
    save(directory / 'features.json', dict(training.audit.checkpoint(directory, spec, rows), entries=entries))
    monkeypatch.setattr(training, 'source', lambda value:
        (fixture.study, fixture.spec, fixture.rows, fixture.entries, fixture.layout))
    return fixture, directory, spec, rows, entries


def test_fitting_appends_only_real_new_pairs_with_unchanged_features_and_recipe(supplemented, monkeypatch):
    fixture, directory, spec, rows, entries = supplemented
    calls = []
    original = training.joint._refit
    def refit(recipe, left, right, labels):
        calls.append((deepcopy(recipe), left.copy(), right.copy(), labels.copy()))
        return original(recipe, left, right, labels)
    monkeypatch.setattr(training.joint, '_refit', refit)
    document, receipt = training.fit(directory, spec, rows, entries)
    expected = training.vectors(fixture.rows, fixture.entries, fixture.layout)
    assert len(calls) == 1 and calls[0][0] == training.joint.RECIPE
    for actual, old in zip(calls[0][1:], expected):
        np.testing.assert_array_equal(actual[:len(fixture.rows)], old)
    assert receipt['training_pairs'] == len(fixture.rows) + len(rows)
    assert document['dimensions'] == receipt['dimensions'] == len(fixture.layout['feature_names']) + 20
    assert not receipt['evaluation_used_for_fit']
    with pytest.raises(ConfigError, match='重复原训练'):
        training.fit(directory, spec, fixture.rows, fixture.entries)


@pytest.mark.parametrize('target', ['scorer.json', 'fit_receipt.json'])
def test_saved_model_and_matrix_receipt_must_reproduce(supplemented, monkeypatch, target):
    _, directory, spec, rows, entries = supplemented
    document, receipt = training.fit(directory, spec, rows, entries)
    save(directory / 'scorer.json', document)
    save(directory / 'fit_receipt.json', receipt)
    monkeypatch.setattr(training, 'verify_training', lambda *a, **kw: RunSeal())
    training.verified_fit(directory)
    changed = read(directory / target)
    changed['matrix_sha256' if target == 'fit_receipt.json' else 'dimensions'] = 'tampered'
    save(directory / target, changed)
    with pytest.raises(ConfigError, match='不能复现'):
        training.verified_fit(directory)


def test_supplement_comparison_preserves_failure_and_reports_production_separately(supplemented, monkeypatch):
    fixture, directory, spec, rows, entries = supplemented
    document, receipt = training.fit(directory, spec, rows, entries)
    monkeypatch.setattr(training, 'verified_fit', lambda path: (spec, document, receipt))
    sealed_failure(fixture)
    result = probe.run(fixture.directory, versions.PRIVATE / 'analysis' / 'supplement', supplement=directory)
    assert result['dimensions']['base'] == result['dimensions']['full']
    assert result['paired']['all']['total'] == 1
    assert result['against_production']['all']['total'] == 1
    assert result['against_production_coverage']['all']['population'] == 2
    assert result['coverage']['all']['failed'] == 1
    assert result['model_requests'] == 0 and not result['adoption_changed']


def test_generation_failure_prevents_fit_and_old_pairs_are_not_submitted(tmp_path, monkeypatch):
    from src.iteration import training as entrypoint
    cases = [sample('new')]
    save(tmp_path / 'sources.json', {'train': cases})
    monkeypatch.setattr(training, 'prepare', lambda path: {'id': 'supplement'})
    calls = []
    def generate(directory, spec, rows, workers, limit=0):
        calls.append(rows)
        return {'entries': {rows[0]['case_id']: {'status': 'failed'}}}
    monkeypatch.setattr(entrypoint, 'generate', generate)
    monkeypatch.setattr(training, 'fit', lambda *a: pytest.fail('cannot fit incomplete supplement'))
    with pytest.raises(ConfigError, match='生成预检未完成'):
        training.run(tmp_path, 4)
    assert calls == [cases]


@pytest.mark.parametrize('preflight_succeeds', [False, True])
def test_full_run_requires_eight_successful_generation_preflight_cases(tmp_path, monkeypatch, preflight_succeeds):
    from src.iteration import training as entrypoint
    cases = [sample(str(i)) for i in range(12)]
    save(tmp_path / 'sources.json', {'train': cases})
    monkeypatch.setattr(training, 'prepare', lambda path: {'id': 'supplement'})
    limits = []
    def generate(directory, spec, rows, workers, limit=0):
        limits.append(limit)
        return {'entries': {row['case_id']: {'status': 'ok'}
                            for row in rows[:8 if preflight_succeeds else 7]}}
    monkeypatch.setattr(entrypoint, 'generate', generate)
    monkeypatch.setattr(training, 'fit', lambda *a: pytest.fail('cannot fit incomplete supplement'))
    with pytest.raises(ConfigError, match='不剔除失败题' if preflight_succeeds else '生成预检未完成'):
        training.run(tmp_path, 4)
    assert limits == ([8, 0] if preflight_succeeds else [8])


def test_feature_checkpoint_rejects_tampering_before_fit(supplemented):
    _, directory, spec, rows, entries = supplemented
    checkpoint = read(directory / 'features.json')
    checkpoint['entries'][rows[0]['case_id']]['features_sha256'] = 'changed'
    save(directory / 'features.json', checkpoint)
    with pytest.raises(ConfigError, match='产出被修改'):
        training.audit.checkpoint(directory, spec, rows)


@pytest.mark.parametrize('archived', [False, True])
@pytest.mark.parametrize('rejected', [None, 'source', 'checkpoint'])
def test_cold_publication_restores_before_single_checkpoint(tmp_path, monkeypatch, archived, rejected):
    directory = tmp_path / 'study'
    entries = {'case': {'status': 'ok'}}
    for name, value in [('spec.json', {}), ('training.json', {'rows': []}),
                        ('features.json', {'entries': entries}),
                        ('scorer.json', {}), ('fit_receipt.json', {})]:
        save(directory / name, value)
    calls = []

    def checkpoint(*args):
        assert calls == ['restore']
        calls.append('checkpoint')
        if rejected == 'checkpoint':
            raise ConfigError('invalid checkpoint')
        return {'entries': entries}

    def verify(path, spec, rows, saved, *, complete):
        calls.append('restore')
        if rejected == 'source':
            raise ConfigError('invalid source')
        assert complete and saved == checkpoint(path, spec, rows)['entries']
        return RunSeal()

    def fit(*args):
        assert calls == ['restore', 'checkpoint']
        calls.append('fit')
        return {}, {}

    monkeypatch.setattr(training.audit, 'checkpoint', checkpoint)
    monkeypatch.setattr(training, 'verify_training', verify)
    monkeypatch.setattr(training, 'fit', fit)
    module, context = training, nullcontext()
    if archived:
        snapshot = tmp_path / 'archive'
        path = snapshot / 'src/iteration/citation_training.py'
        path.parent.mkdir(parents=True)
        source = inspect.getsource(training.verified_fit).replace(
            "entries = read(directory / 'features.json')['entries']",
            "entries = audit.checkpoint(directory, spec, rows)['entries']")
        path.write_text(source)
        save(snapshot / 'manifest.json', {'files': {
            'src/iteration/citation_training.py': sha256_file(path)}})
        namespace = dict(training.__dict__)
        exec(compile(source, str(path), 'exec'), namespace)
        namespace['__file__'] = str(path)
        module = SimpleNamespace(**namespace)
        context = training_checkpoint.supplement_fit(snapshot, directory, module)
    original = module.verified_fit
    with context:
        if rejected:
            with pytest.raises(ConfigError, match='invalid ' + rejected):
                module.verified_fit(directory)
        else:
            assert module.verified_fit(directory) == ({}, {}, {})
    assert calls == (['restore'] if rejected == 'source' else
                     ['restore', 'checkpoint'] if rejected else ['restore', 'checkpoint', 'fit'])
    assert module.verified_fit is original
    if archived:
        assert path.read_text() == source


@pytest.mark.parametrize('damage', ['foreign_module', 'changed_archive', 'missing_verifier'])
def test_cold_publication_transport_requires_archive_and_source_verifier(tmp_path, damage):
    path = tmp_path / 'src/iteration/citation_training.py'
    path.parent.mkdir(parents=True)
    path.write_text("def verified_fit(directory):\n"
                    "    entries = audit.checkpoint(directory, spec, rows)['entries']\n"
                    "    return entries\n")
    save(tmp_path / 'manifest.json', {'files': {
        'src/iteration/citation_training.py': sha256_file(path)}})
    module = SimpleNamespace(__file__=str(path))
    if damage == 'foreign_module':
        module.__file__ = __file__
    elif damage == 'changed_archive':
        path.write_text('changed')
    with pytest.raises(ConfigError, match='authenticated archive|verification order'):
        with training_checkpoint.supplement_fit(tmp_path, tmp_path / 'study', module):
            pytest.fail('unverified fit must not run')
