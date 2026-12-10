"""Cross-study reuse must preserve source draws and target sampling boundaries."""
import copy
import json
from types import SimpleNamespace

import pytest

from src.infrastructure import cache, tracing
from src.infrastructure.config import ConfigError, sha256_file
from src.infrastructure.storage import write_json as save
from src.iteration import training_feature_reuse as transport, training_evidence as audit
from src.judge.features import response_role_features as role


@pytest.fixture
def study(tmp_path, monkeypatch):
    source, target = (tmp_path / 'judge_training' / name for name in ('source', 'target'))
    store = cache.get_store(tmp_path / '.cache')
    monkeypatch.setattr(audit, 'SavedCache', lambda: SimpleNamespace(get=store.get, db=SimpleNamespace(close=lambda: None)))
    config = dict(provider='codex_cli', model='synthetic', reasoning_effort='low', codex_cli_version='fixture')
    row = dict(case_id='one', blind={'context': 'same input'})
    features = {part: {'observed': part} for part in ('base', 'response_role')}
    parts = {part: dict(prompt=part, schema={'type': 'object'}, parser=json.loads, expected=value,
                       developer=None if part == 'base' else {'role': 'developer', 'content': 'role instructions'})
             for part, value in features.items()}
    monkeypatch.setattr(role, 'request_parts', lambda blind, result: parts)
    context = dict(dataset='training', experiment_id='source', experiment_path=str(source), case_id='one',
                   round=0, sample_epoch='shared-v1', epoch='1', branch='training')
    events, identities, keys = [], {}, {}
    for part, value in parts.items():
        identity = dict(prompt=value['prompt'], schema=value['schema'], client={**config, 'adapter': 'fixture'})
        if value['developer']:
            identity['client']['judge_instructions'] = value['developer']
        raw = json.dumps(value['expected'])
        key = cache.memo_key('llm_request', identity, context)
        store.remember(key, 'llm_request', identity, context, lambda: raw)
        events.extend([
            dict(kind='feature_part', status='ok', request={'part': part}, response={'parsed': value['expected']}),
            dict(kind='cache_lookup', data={'key': key, 'layer': 'llm_request'}),
            dict(kind='codex', status='ok', request=dict(prompt=value['prompt'], schema=value['schema'], config=config),
                 response={'text': raw})])
        identities[part], keys[part] = identity, key
    operation = dict(kind='feature_extraction', branch='training', round=0, status='ok', events=events,
                     cache_policy=dict(enabled=True, sample_epoch='shared-v1', epoch='1'))
    trace = dict(case_id='one', case={'blind': row['blind']}, status='ok', operations=[operation])
    save(source / 'spec.json', dict(kind=role.KIND, feature_channel=role.CHANNEL, feature_config=config))
    save(source / 'training.json', {'rows': [row]})
    save(source / 'features.json', {'entries': {'one': dict(status='ok', input_sha256=cache.digest(row),
         features=features, features_sha256=cache.digest(features), trace_ref='source-trace')}})
    save(source / 'traces/source-trace.json', trace)
    spec = dict(kind='utterance_attribution_gbdt_v1', feature_config=config,
                inherited=dict(source_study='source', source_spec_sha256=sha256_file(source / 'spec.json')))
    save(target / 'spec.json', spec)
    return SimpleNamespace(source=source, target=target, spec=spec, rows=[row], store=store, keys=keys,
                           identities=identities, trace=trace)


def scope(study, **changes):
    trace = dict(case_id=changes.pop('case_id', 'one'), trace_ref='target-trace',
                 versions={'dataset': changes.pop('dataset', 'training')})
    return cache.scope(study.target, trace, dict(branch='training', round=changes.pop('round', 0)), 0, changes)


def test_exact_reuse_records_real_origin_and_target_use(study, monkeypatch):
    reuse = transport.Reuse(study.target, study.spec, study.rows)
    notes = []
    monkeypatch.setattr(tracing, 'note', lambda kind, data: notes.append((kind, data)))
    def forbidden():
        pytest.fail('a reusable request reached the model')
    with scope(study):
        for part, identity in study.identities.items():
            assert json.loads(reuse.memo(cache.memo, 'llm_request', identity, forbidden)) == {'observed': part}
    hits = [data for kind, data in notes if kind == 'cache_hit']
    assert {hit['key'] for hit in hits} == set(study.keys.values())
    assert all(hit['origin']['experiment_id'] == 'source' for hit in hits)
    with study.store.connect() as db:
        uses = db.execute("SELECT hit,context FROM uses ORDER BY id DESC LIMIT 2").fetchall()
    assert all(row['hit'] == 1 and json.loads(row['context'])['experiment_id'] == 'target' for row in uses)
    assert len(transport.Reuse(study.target, study.spec, study.rows).sources) == 2


@pytest.mark.parametrize('change', ['model', 'adapter', 'judge_instructions', 'prompt', 'schema',
                                  'case_id', 'round', 'sample_epoch', 'epoch', 'dataset', 'part'])
def test_identity_or_sampling_change_never_reuses(study, monkeypatch, change):
    reuse = transport.Reuse(study.target, study.spec, study.rows)
    identity, kwargs = copy.deepcopy(study.identities['response_role']), {}
    if change in ('model', 'adapter', 'judge_instructions'):
        identity['client'][change] = 'changed'
    elif change in ('prompt', 'schema'):
        identity[change] = 'changed'
    elif change == 'part':
        identity['prompt'] = 'utterance_attribution'
    elif change == 'epoch':
        monkeypatch.setenv('DH_CACHE_EPOCH', '2')
    else:
        kwargs[change] = 1 if change == 'round' else 'changed'
    with scope(study, **kwargs):
        assert reuse.memo(cache.memo, 'llm_request', identity, lambda: 'fresh') == 'fresh'


def test_existing_target_result_has_priority(study):
    reuse = transport.Reuse(study.target, study.spec, study.rows)
    with scope(study):
        identity = study.identities['base']
        assert cache.memo('llm_request', identity, lambda: 'target result') == 'target result'
        assert reuse.memo(cache.memo, 'llm_request', identity, lambda: pytest.fail('model')) == 'target result'


def test_target_disappearing_between_lookup_and_lock_cannot_resample(study):
    reuse = transport.Reuse(study.target, study.spec, study.rows)
    with scope(study):
        identity = study.identities['base']
        cache.memo('llm_request', identity, lambda: 'existing target')
        def racing_original(layer, value, produce, *, valid=None):
            with study.store.connect() as db:
                db.execute('DELETE FROM entries')
            return cache.memo(layer, value, produce, valid=valid)
        with pytest.raises(ConfigError, match='refusing resampling'):
            reuse.memo(racing_original, 'llm_request', identity, lambda: pytest.fail('resampled'))


@pytest.mark.parametrize('change', ['missing', 'value', 'identity', 'origin', 'invalid'])
def test_accepted_source_failure_never_resamples(study, change):
    reuse = transport.Reuse(study.target, study.spec, study.rows)
    key = study.keys['base']
    with study.store.connect() as db:
        if change == 'missing':
            db.execute('DELETE FROM entries WHERE key=?', (key,))
        elif change == 'value':
            value = json.dumps({'changed': True})
            db.execute('UPDATE entries SET value=?,value_sha=? WHERE key=?',
                       (cache.canonical(value), cache.digest(value), key))
        elif change in ('identity', 'origin'):
            db.execute('UPDATE entries SET ' + change + '=? WHERE key=?', ('{}', key))
    with scope(study), pytest.raises(ConfigError):
        reuse.memo(cache.memo, 'llm_request', study.identities['base'], lambda: pytest.fail('resampled'),
                   valid=(lambda value: False) if change == 'invalid' else None)
    if change == 'missing':
        with pytest.raises(ConfigError, match='disappeared or changed'):
            transport.Reuse(study.target, study.spec, study.rows)


def test_unavailable_before_acceptance_can_request_but_miss_does_not_prove_value(study):
    with study.store.connect() as db:
        db.execute('DELETE FROM entries WHERE key=?', (study.keys['base'],))
    reuse = transport.Reuse(study.target, study.spec, study.rows)
    with scope(study):
        assert reuse.memo(cache.memo, 'llm_request', study.identities['base'], lambda: 'fresh') == 'fresh'


def test_lookup_with_different_actual_response_is_rejected(study):
    study.trace['operations'][0]['events'][2]['response']['text'] = 'unrelated response'
    save(study.source / 'traces/source-trace.json', study.trace)
    with pytest.raises(ConfigError, match='matching actual response'):
        transport.Reuse(study.target, study.spec, study.rows)


def test_source_trace_change_stops_runtime_reuse(study):
    reuse = transport.Reuse(study.target, study.spec, study.rows)
    save(study.source / 'traces/source-trace.json', {'changed': True})
    with scope(study), pytest.raises(ConfigError):
        reuse.memo(cache.memo, 'llm_request', study.identities['base'], lambda: pytest.fail('resampled'))


@pytest.mark.parametrize('kind,prepared', [
    ('utterance_attribution_gbdt_v1', True), ('wiki_conflict_gbdt_v1', True),
    ('wiki_conflict_gbdt_v1', False)])
def test_install_verifies_first_and_restores_hooks_on_failure(study, tmp_path, monkeypatch, kind, prepared):
    study.spec['kind'] = kind
    save(study.target / 'spec.json', study.spec)
    save(study.target / 'proposal.json', {'kind': kind})
    if not prepared:
        (study.target / 'spec.json').unlink()
    snapshot = tmp_path / 'runtime'
    archived = snapshot / 'src/iteration/materials/validation.py'
    archived.parent.mkdir(parents=True)
    archived.write_text('# authenticated validation fixture\n')
    save(snapshot / 'manifest.json', {'files': {'src/iteration/materials/validation.py': sha256_file(archived)}})
    order = []
    def verify(*args, **kwargs):
        order.append('verified')
        return 'seal'
    validation = SimpleNamespace(__file__=str(archived), verify_training=verify)
    original_reuse, original_memo = transport.Reuse, cache.memo
    def prepare(*args):
        assert order == ['verified']
        return original_reuse(*args)
    monkeypatch.setattr(transport, 'Reuse', prepare)
    with pytest.raises(RuntimeError, match='stop'):
        with transport.install(snapshot, validation, study.target):
            # Initial preparation freezes the spec after entering transport.
            if not prepared:
                save(study.target / 'spec.json', study.spec)
            assert validation.verify_training(study.target, study.spec, study.rows) == 'seal'
            with scope(study):
                assert json.loads(cache.memo('llm_request', study.identities['base'], lambda: pytest.fail('model')))
                added = {**study.identities['base'], 'prompt': 'wiki_conflict'}
                assert cache.memo('llm_request', added, lambda: 'new observation') == 'new observation'
            raise RuntimeError('stop')
    assert validation.verify_training is verify and cache.memo is original_memo
