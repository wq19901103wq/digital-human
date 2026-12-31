"""Learned selection preserves frozen features, budgets and resumable comparisons."""
from copy import deepcopy
import json

import pytest

import pytest
pytest.importorskip('torch')  # 可选重依赖
pytest.importorskip('xgboost')  # 可选重依赖
from src.infrastructure.config import ConfigError
from src.generator.fewshot import learned_selection as selection
from src.generator.fewshot import provenance as learned_sources
from src.generator.fewshot import crosses
from src.generator.fewshot import extraction
from src.generator.fewshot import identity_crosses
from src.generator.fewshot.training import optimization as training
from src.iteration import branches, learned_gen, versions
from src.infrastructure.storage import read_json
from src.infrastructure.storage import write_json
from test_fewshot_ranker_training import record
from test_fewshot_selection import Renderer
from test_branches import tree as tree, isolated_legacy_provenance as isolated_legacy_provenance


def example(identity, i=1):
    return dict(record(i), id=identity)


@pytest.fixture
def saved_features(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from src.infrastructure.config import sha256_file
    from src.generator.fewshot import concern
    from src.generator.fewshot.features import context_view
    from src.data.history.sources import digest
    from src.iteration import pack_transport, runtime

    root = tmp_path / 'instance'
    data, candidate = root / 'data/d-test', root / 'generators/g-test'
    directory, output = root / 'experiments/smoke', root / 'analysis/features'
    source = tmp_path / 'source'
    code = source / 'src/frozen.py'
    code.parent.mkdir(parents=True)
    code.write_text('value = 1\n')
    data.mkdir(parents=True)
    for name in ('messages.jsonl', 'purposes.json', 'fewshot_pool.jsonl', 'report.json'):
        (data / name).write_text('{}')
    write_json(candidate / 'config.json', {'retriever': {}})
    write_json(candidate / 'ranker/model.json', {'model': 'frozen'})
    materials = {str(candidate): {str(path.relative_to(candidate)): sha256_file(path)
                                 for path in candidate.rglob('*') if path.is_file()}}
    spec = dict(kind='gen_ab', data_ref='d-test', candidate_ref='g-test', baseline_ref='g-base',
                learning_snapshot={'materials': materials})
    write_json(directory / 'spec.json', spec)
    write_json(directory / 'state.json', {'status': 'pending'})
    write_json(output / 'manifest.json', dict(data='d-test', base='g-base', name='branch',
                                             policy=learned_gen.POLICY))
    write_json(output / 'state.json', dict(experiment='smoke', candidate='g-test', branch='branch',
                                          status='needs_attention', error='previous failure'))
    calls, hooks = [], []
    class Client:
        def cache_identity(self):
            return {'model': 'frozen'}

        def run(self, prompt, schema):
            calls.append(prompt)
            if hooks:
                hooks.pop(0)()
            return json.dumps(dict(self_concern_state='concern',
                later_incoming_basis='reassurance_or_opinion', self_positions=[0], incoming_positions=[1]))

    selector = SimpleNamespace(client=Client(), cache=root / 'cache',
                               proof={'feature_identity': {'model': 'frozen'}})
    cases, tasks = [], {}
    for index in range(2):
        case = record(10 + index)
        case['context'][0].update(is_self=True, text=f'担心{index}')
        case['context'][1]['text'] = '会好的'
        cases.append(case)
        key, request = concern.task(context_view(case), selector.client.cache_identity())
        tasks[key] = request
    monkeypatch.setattr(versions, 'PRIVATE', root)
    monkeypatch.setattr(versions, 'generator_dir', lambda ref: candidate)
    monkeypatch.setattr(versions, 'data_version_dir', lambda ref: data)
    monkeypatch.setattr(versions, 'load_generator', lambda ref: {'config': read_json(candidate / 'config.json')})
    monkeypatch.setattr(learned_gen, 'ROOT', source)
    monkeypatch.setattr(learned_gen, 'LearnedSelector', lambda *args: selector)
    monkeypatch.setattr(learned_gen.datasets, 'rows_for', lambda value: cases)
    monkeypatch.setattr(runtime, 'require_current', lambda path: [code])
    binding, _, _ = learned_gen.recall_binding(spec, cases, {}, selector, data)
    checkpoint = output / 'features/recall_tasks.json'
    saved = dict(binding=binding, completed=len(cases), tasks=tasks)
    write_json(checkpoint, {**saved, 'payload_sha256': digest(saved)})

    def forbidden(*args, **kwargs):
        pytest.fail('feature completion must not recall, load history, prepare or advance')

    monkeypatch.setattr(pack_transport, 'history_memory_lane', forbidden)
    monkeypatch.setattr(learned_gen, 'open_session', forbidden)
    monkeypatch.setattr(learned_gen, 'prepare', forbidden)
    monkeypatch.setattr(branches, 'advance', forbidden)
    return SimpleNamespace(directory=directory, output=output, selector=selector, tasks=tasks,
        checkpoint=checkpoint, calls=calls, hooks=hooks, data=data, candidate=candidate, code=code,
        run=lambda: pack_transport.complete_saved_features(directory, output, 1))


def test_saved_features_only_fills_missing_cache_without_advancing(saved_features):
    from src.generator.fewshot import supplemental
    value = saved_features
    key, request = next(iter(value.tasks.items()))
    supplemental.extract_one(value.selector.cache, key, request, value.selector.client)
    saved_cache = (value.selector.cache / (key + '.json')).read_bytes()
    checkpoint = value.checkpoint.read_bytes()
    experiment_state = (value.directory / 'state.json').read_bytes()
    value.run()
    assert len(value.calls) == 2
    state = read_json(value.output / 'state.json')
    assert state['status'] == 'features_ready' and 'error' not in state
    progress = read_json(value.output / 'features/feature_progress.json')
    assert progress['completed'] == 2 and progress['reused'] == 1
    value.run()
    assert len(value.calls) == 2
    assert read_json(value.output / 'features/feature_progress.json')['reused'] == 2
    assert (value.selector.cache / (key + '.json')).read_bytes() == saved_cache
    assert value.checkpoint.read_bytes() == checkpoint
    assert (value.directory / 'state.json').read_bytes() == experiment_state


@pytest.mark.parametrize('changed', ['binding', 'payload', 'incomplete', 'task_key', 'client',
                                   'material', 'extra_material', 'source', 'code', 'manifest', 'state'])
def test_saved_features_rejects_changed_inputs_before_extraction(saved_features, monkeypatch, changed):
    from src.data.history.sources import digest
    value = saved_features
    saved = read_json(value.checkpoint)
    if changed == 'binding':
        saved['binding'] = 'changed'
    elif changed == 'incomplete':
        saved['completed'] -= 1
    elif changed == 'task_key':
        saved['tasks']['changed'] = saved['tasks'].pop(next(iter(saved['tasks'])))
    elif changed == 'client':
        key = next(iter(saved['tasks']))
        request = {**saved['tasks'].pop(key), 'client': {'model': 'other'}}
        saved['tasks'][digest(request)] = request
    elif changed in {'material', 'extra_material'}:
        path = value.candidate / ('ranker/model.json' if changed == 'material' else 'extra.json')
        write_json(path, {'changed': True})
    elif changed == 'source':
        (value.data / 'messages.jsonl').write_text('changed')
    elif changed == 'code':
        value.code.write_text('changed')
    elif changed in {'manifest', 'state'}:
        path = value.output / (changed + '.json')
        write_json(path, {**read_json(path), 'base': 'other', 'candidate': 'other'})
    saved.pop('payload_sha256')
    write_json(value.checkpoint, {**saved, 'payload_sha256': 'bad' if changed == 'payload' else digest(saved)})
    monkeypatch.setattr(learned_gen.extraction, 'run',
                        lambda *args, **kwargs: pytest.fail('must not extract changed inputs'))
    with pytest.raises(ConfigError):
        value.run()
    assert not value.calls


@pytest.mark.parametrize('target', ['output', 'directory'])
@pytest.mark.parametrize('during', [False, True])
def test_saved_features_honors_both_job_cancellations(saved_features, target, during):
    from src.iteration import control
    value = saved_features
    original_check = control.check
    path = getattr(value, target)
    if during:
        value.hooks.append(lambda: control.cancel(path))
    else:
        control.cancel(path)
    with pytest.raises(control.StopRequested):
        value.run()
    assert control.check is original_check
    assert len(value.calls) == int(during)
    assert not list(value.selector.cache.glob('*.json'))
    assert read_json(value.directory / 'state.json')['status'] == 'pending'


@pytest.mark.parametrize('target', ['output', 'directory'])
def test_saved_features_requires_exclusive_output_and_experiment(saved_features, target):
    from concurrent.futures import ThreadPoolExecutor
    from src.infrastructure.storage import LockBusy
    from src.infrastructure.storage import file_lock
    value = saved_features
    with file_lock(getattr(value, target) / '.run.lock', blocking=False), \
            ThreadPoolExecutor(max_workers=1) as executor:
        with pytest.raises(LockBusy):
            executor.submit(value.run).result(timeout=10)
    assert not value.calls


def test_saved_features_failure_preserves_cache_and_restores_control(saved_features):
    from src.iteration import control
    from src.generator.fewshot import supplemental
    value = saved_features
    key, request = next(iter(value.tasks.items()))
    supplemental.extract_one(value.selector.cache, key, request, value.selector.client)
    saved_cache = (value.selector.cache / (key + '.json')).read_bytes()
    original_check = control.check

    def fail():
        raise RuntimeError('temporary provider failure')

    value.hooks.extend([fail] * 3)
    with pytest.raises(ConfigError, match='incomplete'):
        value.run()
    assert read_json(value.output / 'state.json')['status'] == 'needs_attention'
    assert control.check is original_check
    assert (value.selector.cache / (key + '.json')).read_bytes() == saved_cache
    assert read_json(value.directory / 'state.json')['status'] == 'pending'
    value.run()
    assert len(value.calls) == 5


@pytest.mark.parametrize('target', ['data', 'candidate', 'code'])
def test_saved_features_rejects_source_changes_during_request(saved_features, target):
    value = saved_features
    path = {'data': value.data / 'messages.jsonl', 'candidate': value.candidate / 'ranker/model.json',
            'code': value.code}[target]
    value.hooks.append(lambda: path.write_text('changed'))
    with pytest.raises(ConfigError, match='incomplete'):
        value.run()
    assert len(value.calls) == 1
    assert not list(value.selector.cache.glob('*.json'))
    assert read_json(value.directory / 'state.json')['status'] == 'pending'


def test_serving_reads_frozen_transport_config(tmp_path, monkeypatch):
    identity = {'model': 'frozen'}
    config = {'provider': 'codex_cli', 'timeout_seconds': 360}
    seen = []
    class Client:
        def __init__(self, value):
            seen.append(value)
        def cache_identity(self):
            return identity
    monkeypatch.setattr(selection, 'CodexJudgeClient', Client)
    write_json(tmp_path / 'model.json', {})
    write_json(tmp_path / 'provenance.json', dict(feature_identity=identity,
        feature_config={'config': config, 'workers': 16}))
    selection.LearnedSelector(tmp_path, tmp_path / 'cache')
    assert seen == [config]


def test_runtime_evidence_relocation_keeps_hashes_and_data_paths(tmp_path, monkeypatch):
    from src.infrastructure.config import sha256_file
    source = tmp_path / 'original/src/scorer.py'
    source.parent.mkdir(parents=True)
    source.write_text('frozen')
    checksum = sha256_file(source)
    monkeypatch.setattr(learned_sources, 'ROOT', tmp_path / 'snapshot')
    expected = {'evidence_files': {str(tmp_path / 'snapshot/src/scorer.py'): checksum,
                                   '/data/samples.json': 'data'}}
    proof = {'evidence_files': {str(source): checksum, '/data/samples.json': 'data'}}
    assert learned_sources.source_evidence_view(expected, proof, ['src/scorer.py']) == proof
    source.write_text('changed')
    with pytest.raises(ConfigError, match='changed or missing'):
        learned_sources.source_evidence_view(expected, proof, ['src/scorer.py'])
    with pytest.raises(ConfigError, match='Invalid ranker runtime'):
        learned_sources.source_evidence_view(expected, proof, ['../samples.json'])


def test_deployment_pins_inference_without_rerunning_historical_training(monkeypatch):
    runtime = {name: 'frozen' for name in learned_sources.SERVING_RUNTIME}
    runtime['scripts/train_fewshot_ranker.py'] = 'old-training'
    monkeypatch.setattr(learned_sources, 'sha256_file', lambda path: 'frozen')
    assert learned_sources.serving_runtime({'runtime': runtime}) == {
        name: 'frozen' for name in learned_sources.SERVING_RUNTIME}
    runtime['src/generator/fewshot/schema.py'] = 'changed'
    with pytest.raises(ConfigError, match='feature/scoring runtime changed'):
        learned_sources.serving_runtime({'runtime': runtime})


@pytest.mark.parametrize('evaluation_data', ['original-data', 'new-data'])
def test_verification_reconstructs_original_data_before_current_guard(tmp_path, monkeypatch, evaluation_data):
    from src.infrastructure.config import sha256_file
    from src.iteration import material_compatibility
    from src.iteration.materials import validation
    deployed = tmp_path / 'generator'
    model = tmp_path / 'training/model'
    write_json(model.parent / 'manifest.json', dict(runtime={}))
    write_json(deployed / 'ranker/model.json', dict(weights=[1]))
    proof = dict(model_directory=str(model), data_ref='original-data', evidence_files={},
                 model_sha256=sha256_file(deployed / 'ranker/model.json'), information_end=20)
    proof_path = deployed / 'ranker/provenance.json'
    write_json(proof_path, proof)
    record = dict(asset_files=dict(next(iter(validation.GENERATOR_RECIPES.values()))),
                  information_end=20, evidence_files={})
    calls = []
    def reconstruct(directory, data, evidence):
        calls.append(('reconstruct', data))
        assert directory == str(model)
        assert evidence == proof['evidence_files']
        return proof
    def current(data, directory, loader):
        calls.append(('current', data))
        assert directory == deployed and loader is material_compatibility.ranker_sources
    monkeypatch.setattr(learned_sources, 'reconstruct', reconstruct)
    monkeypatch.setattr(material_compatibility, 'require_current', current)
    before = proof_path.read_bytes()
    learned_sources.verify(evaluation_data, deployed, record)
    assert calls == [('reconstruct', 'original-data')] + (
        [('current', 'new-data')] if evaluation_data != 'original-data' else [])
    assert proof_path.read_bytes() == before
    write_json(deployed / 'ranker/model.json', dict(weights=[2]))
    with pytest.raises(ConfigError, match='differs from completed source'):
        learned_sources.verify(evaluation_data, deployed, record)


def test_ranked_selection_budget_ties_and_duplicates():
    a, b = example('a'), example('b', 2)
    b['reply'] = ['different']
    duplicate = dict(a, id='copy')
    oversized = example('oversized')
    oversized['reply'] = ['x' * 5000]
    rows = [b, oversized, duplicate, a]
    chosen = selection.choose(rows, [1, 3, 1, 1], Renderer(), count=3, budget=1000)
    assert chosen == [a, b]
    block, _ = Renderer.render_selected([a])
    assert selection.choose([a], [1], Renderer(), count=1, budget=len(block)-1) == []
    with pytest.raises(ConfigError, match='Nonfinite'):
        selection.choose([a], [float('nan')], Renderer(), count=1, budget=1000)


def test_same_sender_selection_prioritizes_only_one_reference_within_budget():
    rows = [example(str(i), i + 1) for i in range(5)]
    for i, row in enumerate(rows):
        row['source_span']['chat_id'] = 'group'
        row['context_messages'][-1]['sender'] = 'peer' if i >= 3 else 'other'
        row['reply'] = [str(i)]
    options = dict(count=3, budget=2500)
    scores = [5, 4, 3, 2, 1]
    assert selection.choose(rows, scores, Renderer(), **options) == rows[:3]
    assert selection.choose(rows, scores, Renderer(), sender_scope=('group', 'peer'),
                            **options) == [rows[3], *rows[:2]]
    assert selection.choose(rows, scores, Renderer(), sender_scope=('elsewhere', 'peer'),
                            **options) == rows[:3]
    rows[3]['reply'] = ['x' * 5000]
    assert selection.choose(rows, scores, Renderer(), sender_scope=('group', 'peer'),
                            **options) == rows[:3]


def test_same_sender_priority_does_not_displace_higher_ranked_scenes():
    rows = [example(str(i), i + 1) for i in range(5)]
    for index, row in enumerate(rows):
        row['source_span']['chat_id'] = 'group'
        row['context_messages'][-1]['sender'] = 'peer' if index >= 2 else 'other'
        row['reply'] = [str(index)]
    scores = [5, 4, 3, 2, 1]
    options = dict(count=3, budget=5000, sender_scope=('group', 'peer'), sender_rank_limit=3)
    assert selection.choose(rows, scores, Renderer(), **options) == [rows[2], rows[0], rows[1]]
    rows[2]['context_messages'][-1]['sender'] = 'other'
    assert selection.choose(rows, scores, Renderer(), **options) == rows[:3]
    assert selection.choose(rows, scores, Renderer(), **dict(options, sender_scope=None)) == rows[:3]


def test_same_chat_selection_keeps_scores_within_scope_and_falls_back():
    rows = [example(str(i), i + 1) for i in range(6)]
    for i, row in enumerate(rows):
        row['source_span']['chat_id'] = 'elsewhere' if i in (0, 2) else 'group'
        row['context_messages'][-1]['sender'] = 'peer' if i >= 4 else 'other'
        row['reply'] = [str(i)]
    scores = [6, 5, 4, 3, 2, 1]
    options = dict(count=3, budget=5000, sender_scope=('group', 'peer'))
    assert selection.choose(rows, scores, Renderer(), **options) == [rows[4], rows[0], rows[1]]
    assert selection.choose(rows, scores, Renderer(), prefer_same_chat=True,
                            **options) == [rows[4], rows[1], rows[3]]
    options['count'] = 6
    assert selection.choose(rows, scores, Renderer(), prefer_same_chat=True,
                            **options) == [rows[i] for i in (4, 1, 3, 5, 0, 2)]
    rows[1]['reply'] = ['x' * 10000]
    rows[5] = dict(rows[4], id='duplicate')
    assert selection.choose(rows, scores, Renderer(), prefer_same_chat=True,
                            **options) == [rows[i] for i in (4, 3, 0, 2)]



@pytest.mark.parametrize('chat,ids,expected', [
    ('group', list(range(2, 8)), ['a', 'c']),
    ('group', list(range(3, 9)), ['a', 'c']),
    ('group', list(range(4, 10)), ['a', 'b', 'c']),
    ('other', list(range(2, 8)), ['a', 'b', 'c']),
    (None, list(range(2, 8)), ['a', 'b', 'c']),
    ('group', [0, 1], ['a', 'b', 'c']),
])
def test_selection_skips_overlapping_source_windows_but_keeps_distinct_scenes(chat, ids, expected):
    rows = [example(name, i) for i, name in enumerate(('a', 'b', 'c'), 1)]
    for row in rows:
        row['source_span']['chat_id'] = 'group'
        row['reply'] = [row['id']]
    rows[0]['context_message_ids'] = list(range(6))
    rows[1]['context_message_ids'] = ids
    rows[1]['source_span']['chat_id'] = chat
    rows[2]['context_message_ids'] = list(range(20, 26))
    details = []
    chosen = selection.choose(rows, [3, 2, 1], Renderer(), count=3, budget=5000, decisions=details)
    assert [row['id'] for row in chosen] == expected
    assert details[1]['decision'] == ('context_overlap' if 'b' not in expected else 'selected')
    assert selection.choose(rows, [3, 2, 1], Renderer(), count=3, budget=5000,
                            deduplicate_context=False) == rows


def test_context_overlap_respects_sender_priority_and_budget_rejections():
    rows = [example(name, i) for i, name in enumerate(('a', 'b', 'c'), 1)]
    for row in rows:
        row['source_span']['chat_id'] = 'group'
        row['reply'] = [row['id']]
        row['context_message_ids'] = list(range(6))
    rows[1]['context_messages'][-1]['sender'] = 'peer'
    rows[2]['context_message_ids'] = list(range(20, 26))
    options = dict(count=3, budget=5000, sender_scope=('group', 'peer'))
    assert selection.choose(rows, [3, 2, 1], Renderer(), **options) == rows[1:]
    rows[1]['reply'] = ['x' * 10000]
    assert selection.choose(rows, [3, 2, 1], Renderer(), **options) == [rows[0], rows[2]]


def test_recall_reuses_guard_and_strict_history(monkeypatch):
    target = dict(record(10), case_id='target')
    a, b, same_second = example('a'), example('b', 2), example('same')
    same_second['source_span']['end_timestamp'] = target['input_cutoff']['timestamp']
    calls = []
    class Retriever:
        def retrieve(self, **kwargs):
            calls.append(kwargs)
            return [a, b, same_second] if len(calls) == 1 else [b, a]
    monkeypatch.setattr(selection, 'eligible', lambda row, case: True)
    assert selection.recall(Retriever(), target) == [a, b]
    assert all(c['history_case'] is target and c['limit'] == 12 and
               c['exclude_ids'] == {'target'} for c in calls)
    monkeypatch.setattr(selection, 'eligible', lambda row, case: False)
    with pytest.raises(ConfigError, match='ineligible'):
        selection.recall(Retriever(), target)


def test_recall_source_overlap_filters_complete_examples_without_more_recall(monkeypatch):
    target = dict(record(10), case_id='target')
    overlapping, same_text, shared_context = [example(name, i) for i, name in
        enumerate(('overlapping', 'same-text', 'shared-context'), 1)]
    overlapping['reply_message_ids'] = ['earlier-bubble', *target['context_message_ids']]
    shared_context['context_message_ids'] = list(target['context_message_ids'])
    calls = []
    class Retriever:
        def retrieve(self, **kwargs):
            calls.append(kwargs)
            return [overlapping, same_text] if len(calls) % 2 else [shared_context, overlapping]
    monkeypatch.setattr(selection, 'eligible', lambda row, case: True)
    original = selection.recall(Retriever(), target)
    calls.clear()
    retained = selection.recall(Retriever(), target,
        source_overlap_policy=selection.SOURCE_OVERLAP_POLICY)
    assert retained == [row for row in original if row['id'] != 'overlapping']
    assert set(row['id'] for row in retained) == {'same-text', 'shared-context'}
    assert len(calls) == 2 and all(call['limit'] == 12 for call in calls)
    assert overlapping['reply'] == same_text['reply'] == ['yes', 'detail']
    # Retained rows have identical extraction keys and requests: no new feature cache identity.
    def tasks(rows):
        return extraction.prepare([dict(target_id='target', target=target,
            candidates=[dict(example=row) for row in rows])], {'model': 'frozen'})
    before_tasks, before_refs = tasks(original)
    after_tasks, after_refs = tasks(retained)
    assert all(before_tasks[key] == value for key, value in after_tasks.items())
    assert all(before_refs[key] == value for key, value in after_refs.items())
    # The policy never weakens the existing answer/future guard, even for rows it would remove.
    monkeypatch.setattr(selection, 'eligible', lambda row, case: row is not overlapping)
    with pytest.raises(ConfigError, match='ineligible'):
        selection.recall(Retriever(), target,
            source_overlap_policy=selection.SOURCE_OVERLAP_POLICY)


def test_recall_source_overlap_policy_rejects_unknown_configuration():
    class Retriever:
        def retrieve(self, **kwargs):
            pytest.fail('Invalid policy must fail before recall')
    with pytest.raises(ConfigError, match='Unsupported learned source overlap policy'):
        selection.recall(Retriever(), {}, source_overlap_policy='typo')


@pytest.mark.parametrize('identity', ['historical', 'online', 'self', 'missing_sender',
                                   'unknown_self', 'missing_chat', 'private'])
def test_same_sender_recall_adds_routes_only_for_confirmed_chat_identity(monkeypatch, identity):
    target = dict(record(10), case_id='target', chat_type='group')
    target['source_span']['chat_id'] = 'canonical-group'
    if identity == 'online':
        class Online(dict):
            _canonical_chat = 'canonical-group'
        target = Online(target)
        target.pop('source_span')
    elif identity == 'self':
        target['context'][-1]['is_self'] = True
    elif identity == 'missing_sender':
        target['context'][-1]['sender'] = ''
    elif identity == 'unknown_self':
        target['context'][-1].pop('is_self')
    elif identity == 'missing_chat':
        target['source_span'].pop('chat_id')
    elif identity == 'private':
        target['chat_type'] = 'private'
    a, extra, future = example('a'), example('extra', 2), example('future')
    future['source_span']['end_timestamp'] = target['input_cutoff']['timestamp']
    calls = []
    class Retriever:
        def retrieve(self, **options):
            calls.append(options)
            return [extra, future, a] if 'sender_scope' in options else [a]
    monkeypatch.setattr(selection, 'eligible', lambda row, case: True)
    active = identity in ('historical', 'online', 'private')
    assert selection.recall(Retriever(), target) == [a]
    assert len(calls) == 2 and all('sender_scope' not in call for call in calls)
    calls.clear()
    rows = selection.recall(Retriever(), target, same_sender_recall=selection.SAME_SENDER_RECALL)
    assert {row['id'] for row in rows} == ({'a', 'extra'} if active else {'a'})
    assert len(calls) == (4 if active else 2)
    if active:
        assert [call['query'] for call in calls[:2]] == [call['query'] for call in calls[2:]]
        assert all(call['sender_scope'] == ('canonical-group', 'person') for call in calls[2:])
        monkeypatch.setattr(selection, 'eligible', lambda row, case: row is not extra)
        with pytest.raises(ConfigError, match='ineligible'):
            selection.recall(Retriever(), target, same_sender_recall=selection.SAME_SENDER_RECALL)


@pytest.mark.parametrize('switches, message', [
    ({'learned': selection.POLICY, 'source_overlap_policy': 'typo'},
     'Unsupported learned source overlap policy'),
    ({'source_overlap_policy': selection.SOURCE_OVERLAP_POLICY},
     'source_overlap_policy requires learned few-shot selection'),
    ({'learned': selection.POLICY, 'same_sender_recall': 'typo'},
     'Unsupported learned same sender recall'),
    ({'same_sender_recall': selection.SAME_SENDER_RECALL},
     'same_sender_recall requires learned few-shot selection'),
    ({'same_sender_selection': 'typo'}, 'Unsupported learned same sender selection'),
    ({'same_sender_selection': selection.SAME_SENDER_SELECTION},
     'same_sender_selection requires learned same-sender recall without reranking'),
    ({'learned': selection.POLICY, 'same_sender_selection': selection.SAME_SENDER_SELECTION},
     'same_sender_selection requires learned same-sender recall without reranking'),
    ({'learned': selection.POLICY, 'same_sender_selection': selection.SAME_CHAT_SELECTION},
     'same_sender_selection requires learned same-sender recall without reranking'),
    ({'learned': selection.POLICY, 'same_sender_recall': selection.SAME_SENDER_RECALL,
      'same_sender_selection': selection.SAME_SENDER_SELECTION, 'reranker': True},
     'same_sender_selection requires learned same-sender recall without reranking'),
])
def test_generator_rejects_invalid_source_overlap_configuration(monkeypatch, switches, message):
    from src.generator import generator
    monkeypatch.setattr(generator, 'PersonaPromptBuilder', lambda *a, **kw: object())
    settings = {'evaluation': {'few_shots_per_case': 3, 'few_shots_char_budget': 2500}}
    with pytest.raises(ConfigError, match=message):
        generator.ReplyGenerator(settings, {'retriever': switches}, llm=None)


@pytest.mark.parametrize('policy', [None, selection.SOURCE_OVERLAP_POLICY])
@pytest.mark.parametrize('sender_policy', [None, selection.SAME_SENDER_RECALL])
@pytest.mark.parametrize('sender_selection', [None, selection.SAME_SENDER_SELECTION,
                                              selection.SAME_CHAT_SELECTION])
def test_generator_passes_source_overlap_policy_to_shared_recall(monkeypatch, policy, sender_policy,
                                                                sender_selection):
    from types import SimpleNamespace
    from src.generator.generator import ReplyGenerator
    target, rows = dict(record(10), case_id='target'), [example('a')]
    generator = ReplyGenerator.__new__(ReplyGenerator)
    generator.pipeline = None
    generator._builder = SimpleNamespace(identity=None)
    generator._cfg = {'retriever': {} if policy is None else {'source_overlap_policy': policy}}
    generator._example_context = None
    generator._cfg['retriever']['same_sender_recall'] = sender_policy
    generator._cfg['retriever']['same_sender_selection'] = sender_selection
    generator._retriever = Renderer()
    generator._max_shots, generator._budget = 3, 2500
    generator._selection, generator._reranker = None, None
    generator._check_sources = lambda: None
    calls = []
    def recall(retriever, case, *, source_overlap_policy, same_sender_recall):
        assert retriever is generator._retriever and case is target
        assert same_sender_recall == sender_policy
        calls.append(source_overlap_policy)
        return rows
    class Selector:
        def select(self, case, recalled, *, count, budget, retriever, check, **options):
            assert case is target and recalled is rows
            assert count == 3 and budget == 2500 and retriever is generator._retriever
            assert options == ({} if sender_selection is None else
                               {'same_sender_selection': sender_selection})
            check()
            return recalled
    generator._learned = Selector()
    monkeypatch.setattr(selection, 'recall', recall)
    assert generator._style_block(target) == Renderer.render_selected(rows, max_chars=2500)[0]
    assert calls == [policy]


def test_serving_features_match_training_and_ignore_target_answers():
    target, rows = dict(record(10), case_id='target'), [example('a'), example('b', 2)]
    groups = [dict(target_id='target', target=target, candidates=[{'example': r} for r in rows])]
    tasks, refs = extraction.prepare(groups, {'model': 'frozen'})
    assert len(tasks) == 5  # One target, two independent sides per historical example.
    assert 'TARGET_SECRET' not in json.dumps(tasks) and 'GENERATED_SECRET' not in json.dumps(tasks)
    values = {k: {field: 'unknown' for field in v['schema']['properties']} for k, v in tasks.items()}
    expected = []
    for row in training.assemble(groups, refs, values):
        row = crosses.expand(row)
        row['id_cross.chat_id'] = identity_crosses.pair(row, 'target.chat_id', 'example_context.chat_id')
        expected.append(row)
    assert selection.feature_rows(target, rows, refs, values) == expected
    changed = deepcopy(target)
    changed.update(human_reply=['other answer'], generated_reply=['other generation'], z=0)
    assert selection.feature_rows(changed, rows, refs, values) == expected


def test_local_serving_matches_training_without_constructing_feature_client(tmp_path, monkeypatch):
    from src.generator.fewshot import local_features
    target, rows = dict(record(10), case_id='target'), [example('a'), example('b', 2)]
    transform = {'local': local_features.VERSION}
    groups = [dict(target=target, candidates=[{'example': row} for row in rows], indices=[0, 1])]
    expected = local_features.assemble(groups)
    write_json(tmp_path / 'model.json', {'feature_transform': transform})
    write_json(tmp_path / 'provenance.json', {})
    def forbidden(*args, **kwargs):
        pytest.fail('local selection must not construct or call a feature model')
    monkeypatch.setattr(selection, 'CodexJudgeClient', forbidden)
    selector = selection.LearnedSelector(tmp_path, tmp_path / 'cache')
    assert selector.client is None and selector.uses_local_features
    assert selector.tasks(target, rows) == ({}, {})
    assert selection.feature_rows(target, rows, {}, {}, transform=transform) == expected
    changed = dict(target, human_reply=['secret'], generated_reply=['secret'], reply=['secret'])
    assert selection.feature_rows(changed, rows, {}, {}, transform=transform) == expected


def test_local_deployment_binds_its_feature_runtime(tmp_path, monkeypatch):
    from src.generator.fewshot import local_features
    runtime = {name: 'frozen' for name in learned_sources.SERVING_RUNTIME}
    local_path = 'src/generator/fewshot/local_features.py'
    runtime[local_path] = 'frozen'
    monkeypatch.setattr(learned_sources, 'sha256_file', lambda path: 'frozen')
    parent = dict(kind='local_fewshot_feature_comparison', feature_transform=local_features.VERSION,
                  runtime=runtime)
    child = dict(parent_sha256=selection.digest(parent), method='xgb_local',
                 feature_transform=local_features.VERSION)
    write_json(tmp_path / 'manifest.json', {'kind': 'cached_fewshot_architecture_comparison'})
    assert learned_sources.deployment_recipe(parent, child, tmp_path, tmp_path, set()) == {
        'local': local_features.VERSION}
    assert learned_sources.serving_runtime(parent)[local_path] == 'frozen'
    runtime[local_path] = 'changed'
    with pytest.raises(ConfigError, match='feature/scoring runtime changed'):
        learned_sources.serving_runtime(parent)
    child['parent_sha256'] = 'wrong'
    with pytest.raises(ConfigError, match='deployment recipe'):
        learned_sources.deployment_recipe(parent, child, tmp_path, tmp_path, set())


@pytest.fixture
def checked_selector(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from src.generator.fewshot import boosting

    source = {'valid': True}
    checks, scored = [], []

    def check():
        checks.append(source['valid'])
        if not source['valid']:
            raise ConfigError('feature source changed')

    class Client:
        def __init__(self):
            self.calls = []
            self.hook = None
            self.concern_replies = []

        def cache_identity(self):
            return {'model': 'synthetic-features'}

        def run(self, prompt, schema):
            self.calls.append((prompt, schema))
            if self.hook is not None:
                self.hook(prompt, schema)
            if 'self_concern_state' in schema['properties']:
                return self.concern_replies.pop(0) if self.concern_replies else 'invalid JSON'
            return json.dumps({name: 'unknown' for name in schema['properties']})

    client = Client()
    selector = selection.LearnedSelector.__new__(selection.LearnedSelector)
    selector.proof = {'feature_identity': client.cache_identity()}
    selector.model = {}
    selector.client = client
    selector.cache = tmp_path / 'features'
    target, rows = dict(record(10), case_id='target'), [example('a'), example('b', 2)]
    target['context'][0]['is_self'] = True
    for row in rows:
        row['context_messages'][0]['is_self'] = True

    def score(model, values):
        scored.append(values)
        return list(range(len(values)))

    monkeypatch.setattr(boosting, 'score_document', score)

    def select():
        return selector.select(target, rows, count=2, budget=2500,
                               retriever=Renderer, check=check)

    return SimpleNamespace(selector=selector, client=client, source=source,
                           checks=checks, scored=scored, select=select,
                           target=target, rows=rows)


def test_local_online_selection_uses_owner_view_and_shared_budget(checked_selector):
    from types import SimpleNamespace
    from src.data.online import OnlineCase
    from src.generator.fewshot import local_features
    value = checked_selector
    value.selector.model = {'feature_transform': {'local': local_features.VERSION}}
    views = []
    def view(case):
        views.append(case)
        return value.target
    owner = SimpleNamespace(feature_view=view, sources=SimpleNamespace(hashes={}))
    online = OnlineCase({}, owner, 'chat', [], None)
    selected = value.selector.select(online, value.rows, count=1, budget=2500,
                                    retriever=Renderer, check=lambda: value.checks.append(True))
    assert views == [online] and value.client.calls == []
    assert len(value.checks) == 2 and len(value.scored) == 1
    assert selected == selection.choose(value.rows, [0, 1], Renderer, count=1, budget=2500)
    value.source['valid'] = False
    with pytest.raises(ConfigError, match='feature source changed'):
        value.select()


@pytest.mark.parametrize('local', [False, True])
def test_same_sender_rank_limit_survives_online_feature_view(checked_selector, local):
    from types import SimpleNamespace
    from src.data.online import OnlineCase
    from src.generator.fewshot import local_features
    value = checked_selector
    target = value.target
    target['chat_type'] = 'group'
    target['source_span']['chat_id'] = 'feature-only-chat'
    target['context'][-1].update(sender='peer', is_self=False)
    for index, row in enumerate(value.rows):
        row['source_span']['chat_id'] = 'group'
        row['context_messages'][-1].update(sender='peer' if index == 0 else 'other', is_self=False)
    fields = deepcopy(target)
    fields.pop('source_span')
    owner = SimpleNamespace(feature_view=lambda case: target, sources=SimpleNamespace(hashes={}))
    online = OnlineCase(fields, owner, 'group', [], None)
    if local:
        value.selector.model = {'feature_transform': {'local': local_features.VERSION}}
    selected = value.selector.select(online, value.rows, count=1, budget=2500,
        retriever=Renderer, check=lambda: None, same_sender_selection=selection.SAME_SENDER_SELECTION)
    assert selected == [value.rows[1]]


@pytest.mark.parametrize('local', [False, True])
@pytest.mark.parametrize('identity', ['historical', 'online', 'private', 'self',
                                    'missing_sender', 'unknown_self', 'missing_chat'])
def test_same_chat_selection_scope_survives_online_feature_view(checked_selector, local, identity):
    from types import SimpleNamespace
    from src.data.online import OnlineCase
    from src.generator.fewshot import local_features
    value = checked_selector
    target = value.target
    target['chat_type'] = 'group'
    target['source_span']['chat_id'] = 'group'
    rows = [example(str(i), i + 1) for i in range(4)]
    for i, row in enumerate(rows):
        row['source_span']['chat_id'] = 'group' if i < 2 else 'elsewhere'
        row['context_messages'][-1]['sender'] = 'person' if i == 0 else 'other'
        row['reply'] = [str(i)]
    if local:
        value.selector.model = {'feature_transform': {'local': local_features.VERSION}}
    if identity == 'online':
        fields = deepcopy(target)
        fields.pop('source_span')
        target['source_span']['chat_id'] = 'feature-only-chat'
        owner = SimpleNamespace(feature_view=lambda case: target,
                                sources=SimpleNamespace(hashes={}))
        case = OnlineCase(fields, owner, 'group', [], None)
    else:
        case = target
        if identity == 'private':
            case['chat_type'] = 'private'
        elif identity == 'self':
            case['context'][-1]['is_self'] = True
        elif identity == 'missing_sender':
            case['context'][-1]['sender'] = ''
        elif identity == 'unknown_self':
            case['context'][-1].pop('is_self')
        elif identity == 'missing_chat':
            case['source_span'].pop('chat_id')
    if identity == 'unknown_self':
        with pytest.raises(ConfigError, match='Ranker context lacks speaker roles or text'):
            value.selector.select(case, rows, count=3, budget=5000, retriever=Renderer,
                check=lambda: None, same_sender_selection=selection.SAME_CHAT_SELECTION)
        return
    selected = value.selector.select(case, rows, count=3, budget=5000,
        retriever=Renderer, check=lambda: None, same_sender_selection=selection.SAME_CHAT_SELECTION)
    expected = (0, 1, 3) if identity in ('historical', 'online', 'private') else (3, 2, 1)
    assert selected == [rows[i] for i in expected]
    assert bool(value.client.calls) is not local


def test_local_precompute_skips_population_recall_and_model_requests(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from src.generator.fewshot import local_features
    monkeypatch.setattr(learned_gen.experiment, 'spec_of', lambda *a: {'data_ref': 'd-test'})
    monkeypatch.setattr(versions, 'data_version_dir', lambda *a: tmp_path)
    monkeypatch.setattr(versions, 'generator_dir', lambda *a: tmp_path)
    monkeypatch.setattr(versions, 'load_generator', lambda *a: {'config': {}})
    monkeypatch.setattr(learned_gen, 'LearnedSelector', lambda *a: SimpleNamespace(
        uses_local_features=True, model={'feature_transform': {'local': local_features.VERSION}}))
    def forbidden(*args, **kwargs):
        pytest.fail('local precompute must not enumerate history or request features')
    monkeypatch.setattr(learned_gen.datasets, 'rows_for', forbidden)
    monkeypatch.setattr(learned_gen, 'open_session', forbidden)
    monkeypatch.setattr(learned_gen.extraction, 'run', forbidden)
    learned_gen.precompute(tmp_path, 'g-test', tmp_path, 1)
    assert read_json(tmp_path / 'features/feature_progress.json') == dict(
        phase='complete', completed=0, total=0, model_requests=0,
        feature_transform={'local': local_features.VERSION})


def test_learned_feature_request_checks_before_success_cache_and_next_task(checked_selector):
    value = checked_selector
    value.client.hook = lambda *args: value.source.update(valid=False)
    with pytest.raises(ConfigError, match='feature source changed'):
        value.select()
    assert len(value.client.calls) == 1
    assert not list(value.selector.cache.glob('*.json'))
    assert value.scored == []
    assert value.selector.client is value.client
    value.source['valid'] = True
    value.client.hook = None
    assert value.select()


@pytest.mark.parametrize('stage', ['request', 'repair', 'repair-response'])
def test_learned_concern_requests_and_repairs_check_sources(checked_selector, monkeypatch, stage):
    from src.generator.fewshot import concern, supplemental
    value = checked_selector
    value.selector.model = {'feature_transform': {'self_concern': concern.VERSION}}
    if stage in ('request', 'repair-response'):
        def change_source(prompt, schema):
            concern_calls = sum('self_concern_state' in output['properties']
                                for _, output in value.client.calls)
            if 'self_concern_state' in schema['properties'] and concern_calls == (
                    1 if stage == 'request' else 2):
                value.source['valid'] = False

        value.client.hook = change_source
    else:
        original_failed = supplemental.failed

        def fail_and_change_source(*args):
            original_failed(*args)
            value.source['valid'] = False

        monkeypatch.setattr(supplemental, 'failed', fail_and_change_source)
    tasks, _ = value.selector.tasks(value.target, value.rows)
    with pytest.raises(ConfigError, match='feature source changed'):
        value.select()
    concern_calls = [schema for prompt, schema in value.client.calls
                     if 'self_concern_state' in schema['properties']]
    assert len(concern_calls) == (2 if stage == 'repair-response' else 1)
    assert all(not (value.selector.cache / (key + '.json')).exists()
               for key, task in tasks.items() if task['kind'] == concern.KIND)
    assert not list((value.selector.cache / 'repairs').rglob('*.json'))
    assert value.scored == []
    assert value.selector.client is value.client


def test_learned_concern_repair_preserves_selection_and_feature_cache_reuse(checked_selector):
    from src.generator.fewshot import concern
    value = checked_selector
    value.selector.model = {'feature_transform': {'self_concern': concern.VERSION}}
    tasks, _ = value.selector.tasks(value.target, value.rows)
    concern_tasks = [task for task in tasks.values() if task['kind'] == concern.KIND]
    repaired = json.dumps(dict(self_concern_state='unstated',
                              later_incoming_basis='no_relevant_input',
                              self_positions=[], incoming_positions=[]))
    value.client.concern_replies = ['invalid JSON', repaired] * len(concern_tasks)
    selected = value.select()
    calls = len(value.client.calls)
    assert selected
    assert calls == len(tasks) + len(concern_tasks)
    assert len(list((value.selector.cache / 'repairs').rglob('*.json'))) == len(concern_tasks)
    assert value.select() == selected
    assert len(value.client.calls) == calls
    assert value.selector.client is value.client


def test_learned_feature_cache_reuse_checks_batch_sources_before_scoring(checked_selector, monkeypatch):
    value = checked_selector
    selected = value.select()
    tasks, _ = value.selector.tasks(value.target, value.rows)
    saved = {key: (value.selector.cache / (key + '.json')).read_bytes() for key in tasks}
    calls = len(value.client.calls)
    assert calls == len(tasks)
    assert value.select() == selected
    assert len(value.client.calls) == calls
    value.scored.clear()
    original_cached = extraction.cached

    def cached_and_change_source(*args):
        result = original_cached(*args)
        value.source['valid'] = False
        return result

    monkeypatch.setattr(extraction, 'cached', cached_and_change_source)
    with pytest.raises(ConfigError, match='feature source changed'):
        value.select()
    assert value.scored == []
    assert len(value.client.calls) == calls
    assert {key: (value.selector.cache / (key + '.json')).read_bytes() for key in tasks} == saved


def test_learned_source_checks_scale_with_requests_not_cached_features(checked_selector):
    value = checked_selector
    selected = value.select()
    assert len(value.checks) == 3 + 2 * len(value.client.calls)
    value.checks.clear()
    assert value.select() == selected
    assert len(value.checks) == 3


def test_learned_cached_features_remain_cancellable(checked_selector, monkeypatch):
    from src.iteration import control
    value = checked_selector
    value.select()
    calls = len(value.client.calls)
    value.checks.clear()
    checks = []

    def cancelled():
        checks.append(True)
        if len(checks) == 3:
            raise control.StopRequested('cancelled')

    monkeypatch.setattr(control, 'check', cancelled)
    with pytest.raises(control.StopRequested, match='cancelled'):
        value.select()
    assert len(value.client.calls) == calls
    assert len(value.checks) == 1


def test_learned_cached_source_boundaries_are_independent_across_workers(checked_selector):
    from concurrent.futures import ThreadPoolExecutor
    value = checked_selector
    selected = value.select()
    calls = len(value.client.calls)

    def select_worker(worker_index):
        checks = []
        result = value.selector.select(value.target, value.rows, count=2, budget=2500,
            retriever=Renderer, check=lambda: checks.append(True))
        return result, len(checks)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(select_worker, range(2)))
    assert results == [(selected, 3), (selected, 3)]
    assert len(value.client.calls) == calls


def test_serving_action_crosses_require_explicit_model_transform(monkeypatch):
    from src.generator.fewshot import action_crosses
    target, rows = dict(record(10), case_id='target'), [example('a')]
    tasks, refs = extraction.prepare([dict(target_id='target', target=target,
        candidates=[dict(example=row) for row in rows])], {'model': 'frozen'})
    values = {key: {field: 'unknown' for field in task['schema']['properties']}
              for key, task in tasks.items()}
    old = selection.feature_rows(target, rows, refs, values)
    calls = []
    def expand(row):
        calls.append(row)
        return {**row, 'action_cross.test': 'added'}
    monkeypatch.setattr(action_crosses, 'expand', expand)
    assert selection.feature_rows(target, rows, refs, values,
        transform=learned_sources.TRANSFORM) == old
    assert calls == []
    assert selection.feature_rows(target, rows, refs, values,
        transform={**learned_sources.TRANSFORM, 'reply_action_crosses': action_crosses.VERSION}) == [
            {**row, 'action_cross.test': 'added'} for row in old]
    assert calls == old  # The new crosses follow, and retain, the existing semantic/identity crosses.
    with pytest.raises(ConfigError, match='Unsupported reply action feature transform'):
        selection.feature_rows(target, rows, refs, values,
            transform={'reply_action_crosses': 'unknown'})


@pytest.mark.parametrize('approved', [True, False])
@pytest.mark.parametrize('workers', [16, 48])
@pytest.mark.parametrize('source_policy', [None, selection.SOURCE_OVERLAP_POLICY])
def test_precompute_initializes_history_filter_before_recall(tmp_path, monkeypatch, approved, workers,
                                                          source_policy):
    from contextlib import contextmanager
    from types import SimpleNamespace
    from src.iteration.parallel import completed_map
    events = []
    active = []
    @contextmanager
    def lane(output):
        assert read_json(output / 'features/recall_progress.json')['phase'] == 'waiting_for_memory'
        active.append(True)
        try:
            yield
        finally:
            active.pop()
    class Retriever:
        def __init__(self, **kwargs):
            assert active == [True]
        def is_approved(self):
            events.append('history_ready')
            return approved
    selector = SimpleNamespace(cache=tmp_path, client=None, tasks=lambda *a: ({}, {}))
    def recall(retriever, case, *, source_overlap_policy, same_sender_recall):
        assert events == ['history_ready']
        assert source_overlap_policy == source_policy
        assert same_sender_recall is None
        events.append('recall')
        return []
    monkeypatch.setattr(learned_gen, 'open_session', Retriever)
    monkeypatch.setattr(learned_gen, 'LearnedSelector', lambda *a: selector)
    monkeypatch.setattr(learned_gen, 'recall', recall)
    monkeypatch.setattr(learned_gen, 'recall_binding', lambda *a: ('binding', [], []))
    monkeypatch.setattr(learned_gen.pack_transport, 'history_memory_lane', lane)
    monkeypatch.setattr(learned_gen.experiment, 'spec_of', lambda *a: {'data_ref': 'd-0001'})
    monkeypatch.setattr(versions, 'data_version_dir', lambda *a: tmp_path)
    monkeypatch.setattr(versions, 'generator_dir', lambda *a: tmp_path)
    monkeypatch.setattr(versions, 'load_generator', lambda *a: {
        'config': {'retriever': {'source_overlap_policy': source_policy}}})
    monkeypatch.setattr(learned_gen.datasets, 'rows_for', lambda *a: [{}])
    def extract(*args, **kwargs):
        assert not active
        assert kwargs['workers'] == workers
        assert sorted(completed_map(lambda x: x, range(50), workers)) == list(range(50))
        events.append('extract')
    monkeypatch.setattr(learned_gen.extraction, 'run', extract)
    monkeypatch.setattr(learned_gen.control, 'policy', lambda: {'max_active_requests': workers})
    if approved:
        learned_gen.precompute(tmp_path, 'g-test', tmp_path, workers)
        assert events == ['history_ready', 'recall', 'extract']
        progress = learned_gen.status(tmp_path)['recall']
        assert progress['phase'] == 'complete'
        assert progress['completed'] == progress['total'] == 1
    else:
        with pytest.raises(ConfigError, match='not approved'):
            learned_gen.precompute(tmp_path, 'g-test', tmp_path, workers)
        assert events == ['history_ready']
    with pytest.raises(ValueError, match='workers'):
        list(completed_map(str, [1], 17))
    with pytest.raises(ConfigError, match='concurrency limit'):
        learned_gen.precompute(tmp_path, 'g-test', tmp_path, workers + 1)


@pytest.mark.parametrize('fail', [False, True])
def test_history_phase_releases_archive_before_and_after_lane(tmp_path, monkeypatch, fail):
    from contextlib import contextmanager
    from types import SimpleNamespace
    events = []
    @contextmanager
    def lane(output):
        events.append('enter')
        try:
            yield
        finally:
            events.append('exit')
    monkeypatch.setattr(learned_gen.pack_transport, 'history_memory_lane', lane)
    monkeypatch.setattr(learned_gen.history_sources, '_load',
        SimpleNamespace(cache_clear=lambda: events.append('clear')))
    monkeypatch.setattr(learned_gen.gc, 'collect', lambda: events.append('gc'))
    def work():
        with learned_gen.history_phase(tmp_path):
            events.append('work')
            if fail:
                raise RuntimeError('failed recall')
    if fail:
        with pytest.raises(RuntimeError, match='failed recall'):
            work()
    else:
        work()
    assert events == ['clear', 'gc', 'enter', 'work', 'clear', 'gc', 'exit']


@pytest.mark.parametrize('changed', ['source', 'case', 'spec', 'snapshot', 'policy', 'feature', 'code'])
def test_recall_checkpoint_reuses_exact_inputs_and_invalidates_changes(tmp_path, monkeypatch, changed):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import weakref
    events, refs = [], []
    data = tmp_path / 'data'
    data.mkdir()
    for name in ('messages.jsonl', 'purposes.json', 'fewshot_pool.jsonl', 'report.json'):
        (data / name).write_text('{}')
    code = tmp_path / 'src/recall.py'
    code.parent.mkdir()
    code.write_text('original')
    spec = dict(data_ref='d-test', id='smoke', created='earlier', smoke=True, smoke_limit=2,
                branch_stage='smoke', record_contract={'case_ids': ['a', 'b']},
                fingerprint='smoke', data_snapshot={'case_count': 2, 'cases_sha256': 'smoke',
                                                  'history_policy': 'original'})
    cases, switches = [{'case_id': 'original'}], {}
    selector = SimpleNamespace(cache=tmp_path / 'cache', client=None,
                               proof={'feature_identity': {'model': 'frozen'}})
    request = {'kind': 'context', 'prompt': 'frozen', 'client': {'model': 'frozen'}}
    key = learned_gen.history_sources.digest(request)
    selector.tasks = lambda *args: ({key: request}, {})
    class Retriever:
        def __init__(self, **kwargs):
            events.append('construct')
            refs.append(weakref.ref(self))
        def is_approved(self):
            return True
    monkeypatch.setattr(learned_gen, 'ROOT', tmp_path)
    monkeypatch.setattr(learned_gen, 'open_session', Retriever)
    monkeypatch.setattr(learned_gen, 'LearnedSelector', lambda *args: selector)
    monkeypatch.setattr(learned_gen, 'recall', lambda *args, **kwargs: [])
    monkeypatch.setattr(learned_gen.experiment, 'spec_of', lambda *args: spec)
    monkeypatch.setattr(learned_gen.datasets, 'rows_for', lambda *args: cases)
    monkeypatch.setattr(versions, 'data_version_dir', lambda *args: data)
    monkeypatch.setattr(versions, 'generator_dir', lambda *args: tmp_path)
    monkeypatch.setattr(versions, 'load_generator', lambda *args: {'config': {'retriever': switches}})
    monkeypatch.setattr(learned_gen.pack_transport, 'history_memory_lane', lambda *args: nullcontext())
    monkeypatch.setattr(learned_gen.control, 'policy', lambda: {'max_active_requests': 1})
    def extract(tasks, *args, **kwargs):
        assert tasks == {key: request}
        assert all(ref() is None for ref in refs)
        events.append('extract')
    monkeypatch.setattr(learned_gen.extraction, 'run', extract)
    output = tmp_path / 'output'
    learned_gen.precompute(tmp_path, 'g-test', output, 1)
    learned_gen.precompute(tmp_path, 'g-test', output, 1)
    assert events == ['construct', 'extract', 'extract']
    # Smoke has a limited record contract, but precompute uses the same full
    # rows as development. Only stage bookkeeping changes: no second recall.
    events.clear()
    spec.update(id='development', created='later', smoke=False, smoke_limit=None,
                branch_stage='development', record_contract={'case_ids': ['a', 'b', 'c']},
                fingerprint='development', data_snapshot={'case_count': 1000,
                    'cases_sha256': 'development', 'history_policy': 'original'})
    learned_gen.precompute(tmp_path, 'g-test', output, 1)
    assert events == ['extract']
    if changed == 'source':
        (data / 'messages.jsonl').write_text('{"changed": true}')
    elif changed == 'case':
        cases[0]['case_id'] = 'changed'
    elif changed == 'spec':
        spec['dataset'] = 'different'
    elif changed == 'snapshot':
        spec['data_snapshot']['history_policy'] = 'changed'
    elif changed == 'policy':
        switches['source_overlap_policy'] = selection.SOURCE_OVERLAP_POLICY
    elif changed == 'feature':
        selector.proof['feature_identity'] = {'model': 'changed'}
    else:
        code.write_text('changed')
    learned_gen.precompute(tmp_path, 'g-test', output, 1)
    assert events == ['extract', 'construct', 'extract']
    checkpoint = output / 'features/recall_tasks.json'
    saved = read_json(checkpoint)
    saved['tasks'][key]['prompt'] = 'tampered'
    write_json(checkpoint, saved)
    with pytest.raises(ConfigError, match='checkpoint content changed'):
        learned_gen.precompute(tmp_path, 'g-test', output, 1)


def test_explicit_worker_limit_is_parallel_and_restored():
    from threading import Barrier, get_ident
    from src.iteration.parallel import completed_map, worker_limit
    barrier = Barrier(17)
    def work(item):
        barrier.wait(timeout=10)
        return get_ident()
    with pytest.raises(RuntimeError, match='restore'):
        with worker_limit(17):
            assert len(set(completed_map(work, range(17), 17))) == 17
            raise RuntimeError('restore')
    with pytest.raises(ValueError, match='workers'):
        list(completed_map(str, [1], 17))


@pytest.mark.usefixtures('isolated_legacy_provenance')
def test_frozen_candidate_resume_reuses_version_and_formal_stage(tree, monkeypatch, tmp_path):
    base = versions.load_pointers()['production_gen']
    cfg = deepcopy(versions.load_generator(base)['config'])
    cfg['retriever'] = {'enabled': True, 'learned': selection.POLICY}
    candidate = versions.create_generator_version(cfg, 'd-0001')
    def forbidden(*args, **kwargs):
        pytest.fail('A frozen candidate must not be redeployed or versioned')
    monkeypatch.setattr(learned_gen.learned_sources, 'deploy', forbidden)
    monkeypatch.setattr(versions, 'create_generator_version', forbidden)
    args = dict(candidate=candidate, base=base, name='frozen', data='d-0001', stage='fixed_test')
    output = tmp_path / 'workflow'
    assert learned_gen.prepare(output, **args) == candidate
    assert learned_gen.prepare(output, **args) == candidate
    state = read_json(tree / 'branches/frozen/state.json')
    proposal = read_json(tree / 'branches/frozen/revisions/v-0001.json')
    assert state['stage_limit'] == 'fixed_test'
    assert proposal['candidate_ref'] == candidate and proposal['development_ref'] == base
    assert proposal['basis']['data'] == 'd-0001'
    assert len(list((tree / 'branches/frozen/revisions').glob('*.json'))) == 1
    assert learned_gen.prepare(output, **{**args, 'stage': 'development'}) == candidate
    assert read_json(tree / 'branches/frozen/state.json')['stage_limit'] == 'development'
    assert learned_gen.prepare(output, **args) == candidate
    for changes in ({'base': candidate}, {'data': 'd-0002'}, {'stage': 'unknown'},
                    {'candidate': base}, {'model': tmp_path / 'model'}):
        with pytest.raises(ConfigError):
            learned_gen.prepare(output, **{**args, **changes})
    with pytest.raises(ConfigError, match='Production baseline changed'):
        learned_gen.prepare(tmp_path / 'other', **{**args, 'name': 'other', 'base': candidate})
    # A completed run can still be reopened after its production promotion.
    versions.save_pointers({**versions.load_pointers(), 'production_gen': candidate})
    assert learned_gen.prepare(output, **args) == candidate


@pytest.mark.usefixtures('isolated_legacy_provenance')
@pytest.mark.parametrize('from_branch', ['source', None])
def test_workflow_resume_keeps_one_revision_and_versions_ranker(tree, monkeypatch, tmp_path, from_branch):
    base = versions.load_pointers()['production_gen']
    basis = branches.basis()
    write_json(tree / 'branches/source/state.json', {'development': {'candidate_ref': base, 'basis': basis}})
    source = versions.generator_dir(base)
    def deploy(model, base_dir, data, output):
        import shutil
        output.mkdir(parents=True, exist_ok=True)
        for path in source.rglob('*'):
            dest = output / path.relative_to(source)
            if path.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
            else:
                shutil.copyfile(path, dest)
        write_json(output / 'ranker/model.json', {'model': 'trained'})
        write_json(output / 'ranker/provenance.json', {'model_directory': str(model.resolve())})
        return output
    monkeypatch.setattr(learned_gen.learned_sources, 'deploy', deploy)
    monkeypatch.setattr(branches, '_accepted_source', lambda name, *a: {
        'candidate_ref': base, 'basis': basis, 'branch': name})
    args = dict(model=tmp_path / 'model', base=base, source_branch=from_branch, name='learned', data='d-0001')
    first = learned_gen.prepare(tmp_path / 'workflow', **args)
    assert learned_gen.prepare(tmp_path / 'workflow', **args) == first
    assert len(list((tree / 'branches/learned/revisions').glob('*.json'))) == 1
    assert read_json(versions.generator_dir(first) / 'ranker/model.json') == {'model': 'trained'}
    cfg = versions.load_generator(first)['config']
    assert cfg['llm'] == versions.load_generator(base)['config']['llm']
    assert cfg['retriever'] == {'enabled': True, 'learned': selection.POLICY}
    branches.submit('unrelated', 'gen', 'separate experiment', overrides={'llm': {'model': 'other'}})
    jobs = branches.advance('learned')
    assert jobs and all('learned' in job['id'] for job in jobs)
    assert read_json(tree / 'branches/unrelated/state.json')['rounds'] == []
    with pytest.raises(ConfigError, match='Existing branch differs'):
        learned_gen.prepare(tmp_path / 'other', **{**args, 'base': first})
    # A source's production promotion changes its basis, but the existing
    # model run can still resume the exact candidate frozen by its proposal.
    output = tmp_path / 'workflow'
    manifest_bytes = (output / 'manifest.json').read_bytes()
    write_json(tree / 'branches/source/state.json', {'development': {
        'candidate_ref': base, 'basis': {**basis, 'production_gen': 'g-old'}}})
    def forbidden(*args, **kwargs):
        pytest.fail('Frozen resume must not redeploy the ranker or create a version')
    monkeypatch.setattr(learned_gen.learned_sources, 'deploy', forbidden)
    monkeypatch.setattr(versions, 'create_generator_version', forbidden)
    frozen = dict(candidate=first, base=base, name='learned', data='d-0001')
    assert learned_gen.prepare(output, **frozen) == first
    assert learned_gen.prepare(output, **frozen, stage='fixed_test') == first
    assert read_json(tree / 'branches/learned/state.json')['stage_limit'] == 'fixed_test'
    assert (output / 'manifest.json').read_bytes() == manifest_bytes
    for changes in ({'base': first}, {'candidate': base}, {'name': 'missing'},
                    {'data': 'd-0002'}, {'stage': 'invalid'}):
        with pytest.raises(ConfigError):
            learned_gen.prepare(output, **{**frozen, **changes})
