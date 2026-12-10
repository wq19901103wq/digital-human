"""End-to-end clean training provenance and forged GBDT rejection checks."""
import json
import shutil
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from scripts.offline_demo import run, SyntheticChat, SyntheticJudge
from src.infrastructure.cache import digest
from src.infrastructure.config import ConfigError
from src.infrastructure.config import sha256_file
from src.iteration import gbdt_evidence as audit, pack_transport, runtime, training_evidence, versions
from src.iteration.materials import validation as learning_guard
from src.judge import corrected_v1 as rt
from src.judge.gbdt import option_vectors

pytest.importorskip('xgboost')


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2))


@pytest.fixture(scope='module')
def trained(tmp_path_factory, request):
    from scripts import offline_demo
    output = tmp_path_factory.mktemp('gbdt-source') / 'demo'
    original = offline_demo.history.plan
    def plan(rows, **kwargs):
        kwargs['train_total'] = getattr(request, 'param', 4)
        return original(rows, **kwargs)
    with patch.object(offline_demo.history, 'plan', plan):
        result = run(output)
    return output, result


@pytest.fixture
def candidate(trained, tmp_path, monkeypatch):
    output, result = trained
    private = output / 'instances/demo'
    for key, value in dict(PRIVATE=private, DATA_ROOT=private/'data', GEN_ROOT=private/'generators',
                            JUDGE_ROOT=private/'judges', POINTERS_PATH=private/'pointers.json').items():
        monkeypatch.setattr(versions, key, value)
    monkeypatch.setenv('DH_SETTINGS_FILE', str(output / 'settings.yaml'))
    monkeypatch.setattr(training_evidence, 'build_clients', lambda settings, cfg: SyntheticChat(cfg))
    source = private / 'judge_training/synthetic-training'
    source_spec = audit.read(source / 'spec.json')
    arm = 'candidate'
    sweep = private / 'judge_training' / tmp_path.name
    recipe = dict(id='small-gbdt', kind='gbdt', objective='rank:pairwise', n_estimators=2,
        max_depth=1, learning_rate=.1, reg_lambda=1., reg_alpha=0., min_child_weight=0.,
        subsample=1., colsample_bytree=1., tree_method='hist', n_jobs=1, random_state=0)
    historical_code = tmp_path / 'historical_code.py'
    historical_code.write_text(f'value = {tmp_path.name!r}\n')
    spec = dict(kind='paired_classifier_sweep', dataset='development', adoption_allowed=False,
        source=str(source), source_sha256=sha256_file(source/'spec.json'), arms=[arm],
        recipes=[recipe], packages={'xgboost': audit.importlib.metadata.version('xgboost')},
        inputs={**source_spec['inputs'], str(source/'spec.json'): sha256_file(source/'spec.json'),
                str(historical_code): sha256_file(historical_code)},
        **{key: source_spec[key] for key in ('data_ref','generator_ref','feature_configs','training_total')})
    save(sweep / 'spec.json', spec)
    rows = audit.read(source / arm / 'training.json')['rows']
    entries = audit.read(source / arm / 'features.json')['entries']
    template = rt.load_formal_judge(source / 'model_template.json')
    pairs = [option_vectors(template, entries[r['case_id']]['features'], r['blind'], r['metadata']) for r in rows]
    a, b = np.stack([p[0] for p in pairs]), np.stack([p[1] for p in pairs])
    y = np.array([r['human_option'] == 'A' for r in rows], dtype=float)
    model_path = sweep / arm / 'models/small-gbdt.json'
    receipt_path = sweep / arm / 'receipts/small-gbdt.json'
    manifest_path = sweep / arm / 'training_source.json'
    paths = [source / arm / name for name in ('spec.json','training.json','features.json','correction.json','candidate.json')]
    manifest = dict(study_sha256=sha256_file(sweep/'spec.json'), arm=arm,
        inputs={str(p.resolve()): sha256_file(p) for p in paths},
        training_matrix_sha256=digest(dict(case_ids=[r['case_id'] for r in rows], a=a.tolist(), b=b.tolist(), y=y.tolist())),
        dimensions=a.shape[1], training_total=len(rows), evaluation_used_for_fit=False)
    save(manifest_path, manifest)
    save(model_path, audit._refit(recipe, a, b, y))
    save(receipt_path, dict(identity=digest(dict(training=manifest, recipe=recipe)), model_sha256=sha256_file(model_path)))
    original = private / 'judges' / result['judge_ref']
    directory = tmp_path / 'candidate'
    directory.mkdir()
    for p in original.iterdir():
        if p.is_file():
            shutil.copyfile(p, directory / p.name)
    shutil.copyfile(model_path, directory / 'scorer.json')
    save(directory/'scorer_source.json', dict(schema=1, kind='paired_gbdt_v1', study=sweep.name, arm=arm, recipe_id=recipe['id']))
    proof_paths = [sweep/'spec.json', manifest_path, model_path, receipt_path, source/'model_template.json',
                   *paths, *runtime.verify_inputs(spec['inputs'])]
    record = audit.read(original / 'learning.json')
    record['asset_files'].update({n: sha256_file(directory/n) for n in ('scorer.json','scorer_source.json')})
    record['evidence_files'].update({str(p.resolve()): sha256_file(p) for p in proof_paths})
    save(directory/'learning.json', record)
    cfg = audit.read(original/'config.json')
    cfg.update(decision_policy='gbdt_only', scorer_file='scorer.json')
    cfg['assets'].update({n: sha256_file(directory/n) for n in ('scorer.json','scorer_source.json','learning.json')})
    save(directory/'config.json', cfg)
    return dict(directory=directory, original=original, study=source, source_spec=source_spec,
        arm=arm, model_path=model_path, receipt_path=receipt_path, manifest_path=manifest_path,
        a=a, b=b, y=y, recipe=recipe, historical_code=historical_code)


def check(c):
    return learning_guard.require_materials(c['source_spec']['data_ref'], [c['directory']])


def resign(c):
    """A forged self-attestation must never substitute for reconstruction."""
    d = c['directory']
    record = audit.read(d/'learning.json')
    record['asset_files'] = {n: sha256_file(d/n) for n in record['asset_files']}
    record['evidence_files'] = {p: sha256_file(Path(p)) for p in record['evidence_files']}
    save(d/'learning.json', record)
    cfg = audit.read(d/'config.json')
    cfg['assets'] = {n: sha256_file(d/n) for n in cfg['assets']}
    save(d/'config.json', cfg)


def test_clean_gbdt_reconstructs_source_without_requests(candidate, monkeypatch):
    from src.judge import corrected
    monkeypatch.setattr(corrected.CodexJudgeClient, 'run', lambda *a, **kw: pytest.fail('no model requests allowed'))
    before = versions.POINTERS_PATH.read_bytes()
    assert check(candidate)['promotion_eligible'] is True
    assert versions.POINTERS_PATH.read_bytes() == before


@pytest.mark.parametrize('render', ['legacy', 'speaker_roster_v1'])
@pytest.mark.parametrize('ownership', [False, True])
def test_context_render_extension_preserves_frozen_sources(candidate, monkeypatch, render, ownership):
    from src.judge import corrected
    monkeypatch.setattr(corrected.CodexJudgeClient, 'run', lambda *args, **kwargs: pytest.fail('no model requests allowed'))
    directory = candidate['directory']
    config = audit.read(directory/'config.json')
    config['context_render'] = render
    if ownership:
        config['ownership_correction'] = 'context_owner_shift_v1'
    save(directory/'config.json', config)
    paths = [versions.POINTERS_PATH, *directory.iterdir(), *candidate['original'].iterdir(),
             *map(Path, audit.read(directory/'learning.json')['evidence_files'])]
    before = {path: path.read_bytes() for path in paths if path.is_file()}
    assert check(candidate)['promotion_eligible'] is True
    assert all(path.read_bytes() == contents for path, contents in before.items())


@pytest.mark.parametrize('render', [None, 'unknown', '', True, 0, {}, []])
def test_context_render_extension_rejects_unsupported_values(candidate, render):
    directory = candidate['directory']
    config = audit.read(directory/'config.json')
    config['context_render'] = render
    save(directory/'config.json', config)
    with pytest.raises(ConfigError, match='GBDT context rendering policy is unsupported'):
        check(candidate)


@pytest.mark.parametrize('policy', ['context_owner_shift_v1', 'context_owner_shift_verified_v2', 'unknown'])
def test_ownership_extension_keeps_original_training_guard(candidate, policy):
    d = candidate['directory']
    cfg = audit.read(d/'config.json')
    cfg['ownership_correction'] = policy
    save(d/'config.json', cfg)
    if policy == 'unknown':
        with pytest.raises(ConfigError):
            check(candidate)
    else:
        assert check(candidate)['promotion_eligible'] is True
        cfg['feature_llm']['model'] = 'changed'
        save(d/'config.json', cfg)
        with pytest.raises(ConfigError):
            check(candidate)


@pytest.mark.parametrize('policy', ['joint_response_features_v1', 'unknown'])
def test_contribution_extension_preserves_training_guard(candidate, policy):
    d = candidate['directory']
    cfg = audit.read(d/'config.json')
    cfg.update(ownership_correction='context_owner_shift_v1', contribution_correction=policy)
    save(d/'config.json', cfg)
    if policy == 'unknown':
        with pytest.raises(ConfigError):
            check(candidate)
    else:
        assert check(candidate)['promotion_eligible'] is True
        cfg['feature_llm']['model'] = 'changed'
        save(d/'config.json', cfg)
        with pytest.raises(ConfigError):
            check(candidate)


@pytest.mark.parametrize('damage', [None, 'archive', 'missing_binding', 'data', 'weights'])
def test_archived_code_compatibility_preserves_guard(candidate, damage):
    c, d = candidate, candidate['directory']
    code = c['historical_code']
    expected = sha256_file(code)
    runtime.archive_inputs({str(code): expected})
    code.unlink()
    before = {p: p.read_bytes() for p in [d/'learning.json', d/'config.json', versions.POINTERS_PATH]}
    record = audit.read(d/'learning.json')
    if damage == 'archive':
        (versions.PRIVATE/'evidence_blobs'/expected).write_text('changed')
    elif damage == 'missing_binding':
        record['evidence_files'].pop(str(code))
    elif damage == 'data':
        c['manifest_path'].write_text('{}')
    elif damage == 'weights':
        (d/'scorer.json').write_text('{}')
    original = audit.verify
    with pack_transport.archived_gbdt_paths(audit, runtime), pack_transport.archived_gbdt_paths(audit, runtime):
        args = (d, record, c['original'], c['study'], c['source_spec'], c['arm'])
        if damage:
            with pytest.raises(ConfigError):
                audit.verify(*args)
        else:
            assert check(c)['promotion_eligible'] is True
    assert audit.verify is original
    assert all(p.read_bytes() == value for p, value in before.items())


@pytest.mark.parametrize('operation', ['verify', 'bind', 'execution_seal', 'require_materials'])
def test_adoption_learning_uses_verified_archives(candidate, monkeypatch, operation):
    from src.iteration import gates
    c = candidate
    code = c['historical_code']
    expected = sha256_file(code)
    runtime.archive_inputs({str(code): expected})
    code.unlink()
    if operation != 'require_materials':
        # Exercise real reconstruction through each entrypoint without creating
        # an unrelated experiment. Material creation uses its actual signature.
        monkeypatch.setattr(learning_guard, operation, lambda spec: check(c))
    original = audit.verify
    if operation == 'require_materials':
        action = lambda: gates.require_learning_materials(c['source_spec']['data_ref'], [c['directory']])
    elif operation == 'execution_seal':
        action = lambda: gates.learning_execution_seal({})
    else:
        action = lambda: getattr(gates, operation + '_learning')({})
    action()
    assert audit.verify is original
    (versions.PRIVATE / 'evidence_blobs' / expected).write_text('corrupt')
    with pytest.raises(ConfigError):
        action()
    assert audit.verify is original


@pytest.mark.parametrize('damage', [False, True])
def test_baseline_migration_uses_verified_archives(candidate, monkeypatch, damage):
    from src.iteration import baseline
    c = candidate
    code = c['historical_code']
    expected = sha256_file(code)
    runtime.archive_inputs({str(code): expected})
    code.unlink()
    original_lookup = versions.judge_dir
    monkeypatch.setattr(versions, 'judge_dir', lambda ref: (
        {'dir': c['directory']} if ref == 'archived-test' else original_lookup(ref)))
    before = versions.POINTERS_PATH.read_bytes()
    frozen = {name: (c['directory']/name).read_bytes() for name in ('learning.json', 'config.json')}
    receipt = baseline.prepare(c['source_spec']['data_ref'], c['source_spec']['generator_ref'],
                               'archived-test', reason='test archived migration')
    assert versions.POINTERS_PATH.read_bytes() == before
    if damage:
        (versions.PRIVATE/'evidence_blobs'/expected).write_text('corrupt')
        with pytest.raises(ConfigError):
            baseline.apply(receipt.stem)
        assert versions.POINTERS_PATH.read_bytes() == before
    else:
        assert baseline.apply(receipt.stem)['production_judge'] == 'archived-test'
    assert all((c['directory']/name).read_bytes() == value for name, value in frozen.items())


@pytest.mark.parametrize('render', [None, 'speaker_roster_v1'])
@pytest.mark.parametrize('part', ['feature_model', 'unknown_config', 'reference', 'origin', 'cutoff', 'arm', 'missing_evidence'])
def test_forged_learning_or_feature_source_rejected(candidate, part, render):
    c, d = candidate, candidate['directory']
    if render is not None:
        config = audit.read(d/'config.json')
        config['context_render'] = render
        save(d/'config.json', config)
    if part == 'feature_model':
        cfg = audit.read(d/'config.json')
        cfg['feature_llm']['model'] = 'different-model'
        save(d/'config.json', cfg)
    elif part == 'unknown_config':
        config = audit.read(d/'config.json')
        config['unknown_config'] = True
        save(d/'config.json', config)
    elif part in ('reference', 'origin'):
        save(d/('reference.json' if part == 'reference' else 'source_judge.json'), {})
    elif part == 'arm':
        value = audit.read(d/'scorer_source.json')
        value['arm'] = 'different-arm'
        save(d/'scorer_source.json', value)
    else:
        value = audit.read(d/'learning.json')
        if part == 'cutoff':
            value['information_end'] = 0
        else:
            value['evidence_files'].pop(str(c['receipt_path'].resolve()))
        save(d/'learning.json', value)
    resign(c)
    with pytest.raises(ConfigError):
        check(c)


@pytest.mark.parametrize('render', [None, 'speaker_roster_v1'])
@pytest.mark.parametrize('part', ['matrix', 'evaluation_flag', 'receipt', 'weights'])
def test_forged_fit_even_with_resigned_hashes_rejected(candidate, part, render):
    c = candidate
    if render is not None:
        config = audit.read(c['directory']/'config.json')
        config['context_render'] = render
        save(c['directory']/'config.json', config)
    if part in ('matrix', 'evaluation_flag'):
        value = audit.read(c['manifest_path'])
        value['training_matrix_sha256' if part == 'matrix' else 'evaluation_used_for_fit'] = 'forged' if part == 'matrix' else True
        save(c['manifest_path'], value)
    elif part == 'receipt':
        value = audit.read(c['receipt_path'])
        value['identity'] = '0'*64
        save(c['receipt_path'], value)
    else:
        altered = audit._refit({**c['recipe'], 'n_estimators': 3}, c['a'], c['b'], c['y'])
        altered['recipe'] = c['recipe']
        save(c['model_path'], altered)
        shutil.copyfile(c['model_path'], c['directory']/'scorer.json')
        value = audit.read(c['receipt_path'])
        value['model_sha256'] = sha256_file(c['model_path'])
        save(c['receipt_path'], value)
    resign(c)
    with pytest.raises(ConfigError, match='GBDT'):
        check(c)


@pytest.mark.parametrize('mode', ['corrected_pairwise', 'rpa_corrected_pairwise'])
def test_direct_gbdt_preserves_source_mode_alias(candidate, monkeypatch, mode):
    from src.iteration import gbdt_training
    directory = candidate['directory']
    config = audit.read(directory / 'config.json')
    config['mode'] = mode
    monkeypatch.setattr(versions, 'judge_dir', lambda source_ref: {'config': config, 'dir': directory})
    plan = gbdt_training.normalize(dict(kind=gbdt_training.KIND,
        data_ref=candidate['source_spec']['data_ref'],
        generator_ref=candidate['source_spec']['generator_ref'], source_judge='synthetic-gbdt',
        change='retrain the inherited paired GBDT without changing its policy'))
    assert plan['judge_policy']['mode'] == mode
    assert plan['recipe'] == candidate['recipe']


@pytest.fixture
def direct_study(candidate, monkeypatch, tmp_path, request):
    from src.iteration import gbdt_training, training, training_operations
    source = candidate['directory']
    config = audit.read(source / 'config.json')
    config.update(context_render='speaker_roster_v1',
                  ownership_correction='context_owner_shift_verified_v2')
    assets = {path.name: path.read_bytes() for path in source.iterdir()
              if path.is_file() and path.name not in ('config.json', 'meta.json')}
    ref = versions.create_judge_version(config, {'origin': 'synthetic-gbdt'}, assets=assets)
    monkeypatch.setattr(training_operations, 'build_clients', lambda settings, cfg: SyntheticChat(cfg))
    monkeypatch.setattr(training, 'CodexJudgeClient', SyntheticJudge)
    monkeypatch.setattr(training_operations, 'CodexJudgeClient', SyntheticJudge)
    plan = dict(kind=gbdt_training.KIND, data_ref=candidate['source_spec']['data_ref'],
        generator_ref=candidate['source_spec']['generator_ref'], source_judge=ref,
        change='retrain the inherited paired GBDT without changing its policy')
    if getattr(request, 'param', None) == 'source_question_answer_disjoint_v1':
        from src.data import judge_isolation
        from src.iteration import material_compatibility
        plan['isolation_policy'] = judge_isolation.SOURCE_POLICY
        monkeypatch.setattr(judge_isolation, 'require_generator', lambda spec:
            learning_guard.require_materials(spec['data_ref'], [versions.generator_dir(spec['generator_ref'])]))
        def bound_sources(directory, bindings, *, detailed=False):
            marker = directory / 'learning.json'
            bindings[str(marker.resolve())] = sha256_file(marker)
            return {}, plan['data_ref']
        monkeypatch.setattr(material_compatibility, 'ranker_sources', bound_sources)
    directory = training.submit('direct-' + tmp_path.name, plan)
    return directory, ref


@pytest.mark.parametrize('damaged', [False, True])
def test_direct_gbdt_submission_reuses_verified_source_archives(candidate, tmp_path, damaged):
    from src.iteration import gbdt_training, training
    directory = candidate['directory']
    config = audit.read(directory / 'config.json')
    assets = {path.name: path.read_bytes() for path in directory.iterdir()
              if path.is_file() and path.name not in ('config.json', 'meta.json')}
    source_ref = versions.create_judge_version(config, {'origin': 'synthetic-gbdt'}, assets=assets)
    source = versions.judge_dir(source_ref)['dir']
    frozen = {name: (source / name).read_bytes() for name in ('config.json', 'learning.json')}
    pointers = versions.POINTERS_PATH.read_bytes()
    code = candidate['historical_code']
    expected = sha256_file(code)
    runtime.archive_inputs({str(code): expected})
    code.unlink()
    plan = dict(kind=gbdt_training.KIND, data_ref=candidate['source_spec']['data_ref'],
        generator_ref=candidate['source_spec']['generator_ref'], source_judge=source_ref,
        change='retrain with the certified historical source')
    name = 'direct-archive-' + tmp_path.name
    if damaged:
        (versions.PRIVATE / 'evidence_blobs' / expected).write_text('corrupt')
        with pytest.raises(ConfigError):
            training.submit(name, plan)
        assert not (versions.PRIVATE / 'judge_training' / name).exists()
    else:
        study = training.submit(name, plan)
        assert audit.read(study / 'state.json')['status'] == 'needs_attention'
        assert audit.read(study / 'proposal.json')['source_judge'] == source_ref
    assert versions.POINTERS_PATH.read_bytes() == pointers
    assert all((source / name).read_bytes() == contents for name, contents in frozen.items())


def test_direct_gbdt_prepare_freezes_only_learning_materials(direct_study):
    from src.iteration import training
    directory, _ = direct_study
    for name in ('memory_lane.json', '.run.lock', '.state.lock', '.profile.json.lock'):
        (directory / name).write_text('operational state')
    spec = training.prepare(directory)
    own_inputs = {name for name in spec['inputs'] if Path(name).parent == directory}
    assert own_inputs == {str(path) for path in runtime.training_material_paths(directory)}


@pytest.mark.parametrize('direct_study', [None, 'source_question_answer_disjoint_v1'], indirect=True)
@pytest.mark.parametrize('legacy_bookkeeping', [False, True])
def test_direct_gbdt_held_preflight_resume_certifies_without_adoption(direct_study, legacy_bookkeeping):
    from src.iteration import gbdt_training, training
    directory, source = direct_study
    before = versions.POINTERS_PATH.read_bytes()
    if legacy_bookkeeping:
        spec = training.prepare(directory)
        for name in ('memory_lane.json', '.run.lock', '.state.lock', '.profile.json.lock'):
            path = directory / name
            path.write_text('original operational state')
            spec['inputs'][str(path)] = sha256_file(path)
            path.write_text('changed operational state')
        save(directory / 'spec.json', spec)
    original_spec = (directory / 'spec.json').read_bytes() if legacy_bookkeeping else None
    assert {'kind': 'training', 'id': directory.name} not in training.pending()
    training.run(directory.name, workers=2, preflight_only=True)
    assert audit.read(directory / 'state.json')['status'] == 'needs_attention'
    assert audit.read(directory / 'preflight_audit.json')['status'] == 'passed'
    assert not (directory / gbdt_training.ARM / 'scorer.json').exists()
    assert not (directory / 'development').exists()
    assert not (directory / 'audit.json').exists()
    saved = SyntheticJudge.calls
    training.run(directory.name, workers=2, preflight_only=True)
    assert SyntheticJudge.calls == saved
    with learning_guard.verified_materials():
        training.run(directory.name, workers=2)
        ref = audit.read(directory / 'audit.json')['candidates'][gbdt_training.ARM]
        policy, recipe = gbdt_training.inherited(source)
        actual, fitted_recipe = gbdt_training.inherited(ref)
        assert actual == policy and fitted_recipe == recipe
        assert versions.POINTERS_PATH.read_bytes() == before
        if legacy_bookkeeping:
            assert (directory / 'spec.json').read_bytes() == original_spec
        learning_guard.require_materials(audit.read(directory / 'spec.json')['data_ref'], [versions.judge_dir(ref)['dir']])
        (directory / gbdt_training.ARM / 'features.json').write_text('{}')
        with pytest.raises(ConfigError, match='变化'):
            learning_guard.require_materials(audit.read(directory / 'spec.json')['data_ref'], [versions.judge_dir(ref)['dir']])


def test_direct_gbdt_rejects_policy_only_derivation(direct_study, tmp_path):
    from src.iteration import gbdt_training, training
    directory, _ = direct_study
    training.run(directory.name, workers=2)
    ref = audit.read(directory / 'audit.json')['candidates'][gbdt_training.ARM]
    original = versions.judge_dir(ref)['dir']
    for field, value in (('context_render', 'legacy'), ('ownership_correction', 'context_owner_shift_v1'),
                         ('feature_llm', {'model': 'changed'}), ('decision_policy', 'hybrid')):
        derived = tmp_path / field
        shutil.copytree(original, derived)
        (derived / 'config.json').chmod(0o644)
        config = audit.read(derived / 'config.json')
        config[field] = value
        save(derived / 'config.json', config)
        with pytest.raises(ConfigError, match='direct GBDT candidate policy'):
            learning_guard.require_materials(audit.read(directory / 'spec.json')['data_ref'], [derived])


@pytest.mark.parametrize('field', ['judge_policy', 'recipe', 'feature_configs', 'packages'])
def test_direct_gbdt_rejects_policy_recipe_or_environment_change(direct_study, field):
    from src.iteration import gbdt_training, training
    directory, _ = direct_study
    spec = training.prepare(directory)
    if field == 'judge_policy':
        spec[field]['context_render'] = 'legacy'
    elif field == 'recipe':
        spec[field]['n_estimators'] += 1
    elif field == 'packages':
        spec[field]['xgboost'] = 'other-version'
    else:
        spec[field][gbdt_training.ARM]['model'] = 'other-model'
    with pytest.raises(ConfigError, match='changed'):
        gbdt_training.validate_spec(spec)


def test_direct_gbdt_rejects_partial_or_cross_role_training(direct_study):
    from src.iteration import gbdt_training, training
    directory, _ = direct_study
    spec = training.prepare(directory)
    row = dict(case_id='foreign', split='development')
    with pytest.raises(ConfigError, match='training rows'):
        gbdt_training.matrices(directory, [row], {})
    with pytest.raises(ConfigError, match='partial training'):
        gbdt_training.fit_candidate(directory, spec, gbdt_training.ARM, [], {})


@pytest.fixture
def failed_training(direct_study):
    from src.iteration import training
    directory, _ = direct_study
    training.run(directory.name, workers=2, preflight_only=True)
    spec = audit.read(directory / 'spec.json')
    cases = audit.read(directory / 'sources.json')['train']
    generated = training.generate(directory, spec, cases, workers=2)
    complete_rows = training_evidence.training_rows(cases, generated, spec.get('judge_policy'))
    failed = next(case['case_id'] for case in reversed(cases)
                  if case['case_id'] not in spec['preflight_case_ids'])
    generated['entries'][failed].update(status='failed', error='synthetic refusal')
    save(directory / 'generations.json', generated)
    return directory, spec, cases, failed, complete_rows


@pytest.mark.parametrize('trained', [6], indirect=True)
def test_approved_failed_generation_finishes_without_retry_or_reblinding(failed_training):
    from src.iteration import gbdt_training, training, training_operations, training_selection
    directory, spec, cases, failed, complete_rows = failed_training
    frozen = {name: (directory / name).read_bytes() for name in
              ('spec.json', 'sources.json', 'generations.json', 'inherited/preflight.json')}
    pointers = versions.POINTERS_PATH.read_bytes()
    rows = [row for row in complete_rows if row['case_id'] != failed]
    with pytest.raises(ConfigError, match='unapproved partial training'):
        training_selection.require_rows(directory, spec, rows)
    approved = training_selection.accept(directory.name, [failed], 'user approved the valid pairs')
    assert training_selection.accept(directory.name, [failed], approved['reason']) == approved
    assert approved['planned_cases'] == 6 and len(approved['training_case_ids']) == 5
    with patch.object(training_operations.ReplyGenerator, 'generate', side_effect=AssertionError('unexpected retry')):
        training.generate(directory, spec, cases, workers=2)
    calls = SyntheticJudge.calls
    training.run(directory.name, workers=2)
    assert SyntheticJudge.calls - calls == 1
    result = audit.read(directory / 'audit.json')
    assert result['status'] == 'passed'
    assert (result['training_planned'], result['training_actual']) == (6, 5)
    assert digest(audit.read(directory / 'inherited/training.json')['rows']) == digest(rows)
    ref = result['candidates'][gbdt_training.ARM]
    learning_guard.require_materials(spec['data_ref'], [versions.judge_dir(ref)['dir']])
    assert directory / training_selection.FILENAME in gbdt_training.proof_paths(directory, 'inherited')
    assert all((directory / name).read_bytes() == content for name, content in frozen.items())
    assert versions.POINTERS_PATH.read_bytes() == pointers
    assert audit.read(directory / 'state.json')['adopted'] is False


@pytest.mark.parametrize('trained', [6], indirect=True)
@pytest.mark.parametrize('damage', ['exclude_success', 'missing_entry', 'selection_order', 'changed_generation'])
def test_training_selection_rejects_unapproved_or_changed_inputs(failed_training, damage):
    from src.iteration import training_selection
    directory, spec, cases, failed, _ = failed_training
    if damage == 'exclude_success':
        with pytest.raises(ConfigError, match='exactly the failed'):
            training_selection.accept(directory.name, [cases[0]['case_id']], 'user approval')
        return
    if damage == 'missing_entry':
        generated = audit.read(directory / 'generations.json')
        del generated['entries'][failed]
        save(directory / 'generations.json', generated)
        with pytest.raises(ConfigError, match='missing, duplicate or unplanned'):
            training_selection.accept(directory.name, [failed], 'user approval')
        return
    approved = training_selection.accept(directory.name, [failed], 'user approval')
    if damage == 'selection_order':
        approved['training_case_ids'].reverse()
        save(directory / training_selection.FILENAME, approved)
    else:
        generated = audit.read(directory / 'generations.json')
        generated['entries'][failed]['error'] = 'changed failure'
        save(directory / 'generations.json', generated)
    with pytest.raises(ConfigError, match='changed'):
        training_selection.load(directory, spec)


@pytest.mark.parametrize('trained', [6], indirect=True)
def test_training_selection_transport_authenticates_and_restores(failed_training, tmp_path, monkeypatch):
    import importlib
    import sys
    from types import ModuleType
    from src.iteration import training_selection, training_selection_transport
    directory, spec, _, failed, _ = failed_training
    training_selection.accept(directory.name, [failed], 'user approval')
    snapshot = tmp_path / 'archive'
    owners, manifest = {}, {}
    for name in ('training', 'training_operations', 'training_evidence', 'gbdt_training'):
        original = importlib.import_module('src.iteration.' + name)
        relative = 'src/iteration/' + name + '.py'
        path = snapshot / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original.__file__, path)
        manifest[relative] = sha256_file(path)
        owner = ModuleType(original.__name__)
        owner.__dict__.update(original.__dict__, __file__=str(path))
        owners[name] = owner
        monkeypatch.setitem(sys.modules, owner.__name__, owner)
    save(snapshot / 'manifest.json', {'files': manifest})
    originals = {name: getattr(owner, 'run' if name == 'training' else
                 'generate' if name == 'training_operations' else
                 'generations' if name == 'training_evidence' else 'fit_candidate')
                 for name, owner in owners.items()}
    with pytest.raises(RuntimeError, match='exit transport'):
        with training_selection_transport.install(snapshot, runtime, directory):
            assert owners['training'].run is not originals['training']
            assert owners['training'].run.__kwdefaults__ == {'preflight_only': False}
            with pytest.raises(ConfigError, match='approved generation selection'):
                owners['gbdt_training'].fit_candidate(directory, spec, 'inherited', [], {})
            raise RuntimeError('exit transport')
    assert owners['training'].run is originals['training']
    assert owners['training_operations'].generate is originals['training_operations']
    assert owners['training_evidence'].generations is originals['training_evidence']
    assert owners['gbdt_training'].fit_candidate is originals['gbdt_training']
    assert sys.modules['src.iteration.training_selection'] is training_selection
    receipts = [audit.read(path) for path in (directory / 'recall_transport_overrides').glob('*.json')]
    assert len(receipts) == 1 and receipts[0]['selection_sha256'] == sha256_file(directory / training_selection.FILENAME)
    (snapshot / 'src/iteration/training.py').write_text('changed archive')
    with pytest.raises(ConfigError, match='authenticated archive'):
        with training_selection_transport.install(snapshot, runtime, directory):
            pytest.fail('changed archive accepted')


def test_direct_gbdt_dependency_closure_covers_learned_generator(direct_study):
    from src.generator.fewshot import provenance
    from src.iteration import gbdt_training, training
    directory, _ = direct_study
    training.run(directory.name, workers=2)
    spec = audit.read(directory / 'spec.json')
    generator = versions.GEN_ROOT / 'g-9000'
    model = generator / 'ranker/model.json'
    save(model, {})
    save(generator / 'config.json', {})
    proof = dict(model_directory=str(generator / 'ranker'), data_ref=spec['data_ref'],
                 evidence_files={str(model): sha256_file(model)})
    save(generator / 'ranker/provenance.json', proof)
    save(generator / 'learning.json', {'asset_files': {'ranker/provenance.json': 'test'}})
    spec['generator_ref'] = generator.name
    save(directory / 'spec.json', spec)
    ref = audit.read(directory / 'audit.json')['candidates'][gbdt_training.ARM]
    target = versions.judge_dir(ref)['dir']
    closure = learning_guard.dependencies(spec['data_ref'], [target])
    key = (str((generator / 'ranker').resolve()), spec['data_ref'], provenance.digest(proof['evidence_files']))
    assert key in closure[1]
    assert directory not in closure[0] and generator in closure[0]
    assert directory / 'spec.json' in closure[2]
    assert directory / gbdt_training.ARM / 'features.json' in closure[2]
    assert set(directory.glob('traces/*.json')) <= set(closure[2])
    assert 'xgboost' in closure[3]


def test_training_preflight_transport_is_exclusive(monkeypatch, tmp_path):
    captured = []
    monkeypatch.setattr(runtime, 'verify', lambda path: tmp_path)
    monkeypatch.setattr(pack_transport, 'snapshot_generation', lambda snapshot, module: 'few_shot')
    monkeypatch.setattr(pack_transport.subprocess, 'call', lambda argv, **kwargs: captured.append(argv) or 0)
    pack_transport.launch(tmp_path, instance='demo', job='train', workers=2, seconds=360,
                          kind='training', training_preflight_only=True)
    assert '--training-preflight-only' in captured[0]
    for incompatible in ({'kind': 'experiment'}, {'kind': 'training', 'time_slice_seconds': 30},
                         {'kind': 'training', 'cache_only': True}):
        with pytest.raises(ValueError):
            pack_transport.launch(tmp_path, instance='demo', job='train', workers=2, seconds=360,
                                  training_preflight_only=True, **incompatible)
