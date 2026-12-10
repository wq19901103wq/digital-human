"""Instance-configured history training, from material construction to audited candidates."""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np

from src.infrastructure import cache
from src.infrastructure import tracing
from src.infrastructure.config import ConfigError
from src.infrastructure.config import ROOT
from src.infrastructure.config import load_settings
from src.infrastructure.config import settings_path
from src.infrastructure.config import sha256_file
from src.data.history.sources import load
from ..judge import lr_retrain as lr, corrected_v1 as rt
from ..judge.corrected import CodexJudgeClient, MODE, RUNTIME_PATH, blind_case
from . import branches, control, datasets, experiment, runtime, task_state, versions
from .materials import GENERATOR_RECIPES, GENERIC_JUDGE_TEMPLATE, GENERIC_PROFILE
from .materials import validation
from . import training_evidence as audit, training_operations as operations
from src.infrastructure.storage import file_lock
from src.infrastructure.storage import write_json
from src.infrastructure.storage import read_json as read
from src.infrastructure.storage import write_once_json as save_once

TEMPLATES = ROOT / 'prompts/mechanical'
PERSONA = (TEMPLATES / 'persona.md').read_text()
SCENARIOS = {p.name: p.read_text() for p in (TEMPLATES / 'scenarios').glob('*.md')}
DEFAULT_RECIPE = dict(fit_intercept=False, C=1., penalty='l2', solver='lbfgs',
                      max_iter=5000, tol=1e-4, random_state=0)


def blob(value):
    return json.dumps(value, ensure_ascii=False, indent=2).encode()


def hashes(paths):
    return {str(p.resolve()): sha256_file(p) for p in paths}


def mechanical_generator(data_ref, config, recipe='mechanical'):
    """Create a source-free generator snapshot; retrieval still uses verified history."""
    if recipe not in GENERATOR_RECIPES:
        raise ConfigError('unknown reviewed generator recipe')
    assets = GENERATOR_RECIPES[recipe]
    sources = {name: (ROOT / 'prompts' / recipe / name
                      if (ROOT / 'prompts' / recipe / name).is_file()
                      else TEMPLATES / name) for name in assets}
    if any(not p.is_file() or sha256_file(p) != assets[name] for name, p in sources.items()):
        raise ConfigError('reviewed generator instruction recipe changed')
    identity = config if recipe == 'mechanical' else {'config': config, 'recipe': recipe}
    directory = versions.PRIVATE / 'material_recipes' / cache.digest(identity)
    directory.mkdir(parents=True, exist_ok=True)
    for name, p in sources.items():
        target = directory / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.read_bytes() != p.read_bytes():
            raise ConfigError('mechanical instruction recipe changed')
        target.write_bytes(p.read_bytes())
    save_once(directory / 'learning.json', {'schema': 2, 'verified': True, 'information_end': 0,
        'asset_files': assets,
        'evidence_files': hashes([directory / 'persona.md', *(directory / 'scenarios').glob('*.md')])})
    return versions.create_generator_version(config, data_ref, source_dir=directory)


def generator_with_prompt_recipe(data_ref, base_ref, recipe):
    """Replace reviewed instructions while retaining the frozen ranker evidence.

    This is a prompt experiment, not another deployment of a historical ranker.
    Validate its archived evidence rather than reconstructing a new deployment
    against today's training implementation.
    """
    from .materials.seals import MaterialSeal
    with validation.verified_materials():
        base = versions.generator_dir(base_ref)
        seal = MaterialSeal(base)
        validation.require_materials(data_ref, [base])
        config = read(base / 'config.json')
        prompt_ref = mechanical_generator(data_ref,
            {'llm': config['llm'], 'retriever': {'enabled': False}}, recipe=recipe)
        prompt = versions.generator_dir(prompt_ref)
        validation.require_materials(data_ref, [prompt])
        inherited, instructions = (read(d / 'learning.json') for d in (base, prompt))
        directory = versions.PRIVATE / 'material_recipes' / cache.digest(
            {'base': versions.generator_behavior(config, base), 'recipe': recipe,
             'instructions': instructions['asset_files']})
        for name in inherited['asset_files'].keys() | instructions['asset_files'].keys():
            source = prompt if name in instructions['asset_files'] else base
            target = directory / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, target)
        save_once(directory / 'learning.json', {**inherited,
            'asset_files': {**inherited['asset_files'], **instructions['asset_files']},
            'evidence_files': {**inherited['evidence_files'], **instructions['evidence_files']}})
        seal.check()
        candidate_ref = versions.create_generator_version(config, data_ref, source_dir=directory)
        validation.require_materials(data_ref, [versions.generator_dir(candidate_ref)])
        return candidate_ref


def mechanical_judge(config):
    from ..judge.judge import DEFAULT_TEMPLATE_PATH
    validation.require_default_judge_template(DEFAULT_TEMPLATE_PATH)
    directory = versions.PRIVATE / 'material_recipes' / cache.digest({'judge': config})
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'prompt.md'
    if path.exists() and path.read_bytes() != DEFAULT_TEMPLATE_PATH.read_bytes():
        raise ConfigError('generic judge instructions changed')
    path.write_bytes(DEFAULT_TEMPLATE_PATH.read_bytes())
    record = {'schema': 2, 'verified': True, 'information_end': 0,
              'asset_files': {'prompt.md': GENERIC_JUDGE_TEMPLATE}, 'evidence_files': hashes([path])}
    return versions.create_judge_version({'mode': 'pairwise_llm', 'llm': config,
        'prompt_sha256': sha256_file(path)}, {'origin': 'generic_instructions'},
        assets={'prompt.md': path.read_bytes(), 'learning.json': blob(record)})


def context_schema(cases, config=None):
    names, members = Counter(), Counter()
    for case in cases:
        _, meta = blind_case(case, [], [], config=config)
        if meta['relationship'] == 'group':
            names[str(meta['group_name'])] += 1
            members.update((str(meta['source_chat_id']), str(s)) for s in meta['recent_speakers'][:3] if s != '__self__')
    return {'known_group_names': sorted(n for n, c in names.items() if c >= 5),
            'known_group_members': [list(m) for m, c in sorted(members.items()) if c >= 8]}


def model_template(cases, recipe=None, config=None):
    recipe = recipe or DEFAULT_RECIPE
    schema = context_schema(cases, config)
    dummy = {**dict.fromkeys(rt.INTEGER_FIELDS, 0), **dict.fromkeys(rt.BOOLEAN_FIELDS, False),
             **{k: v[0] for k, v in rt.ENUM_FIELDS.items()}}
    _, names = rt.vectorize_boolean_option(dummy)
    option_names = [*names, *rt.OBSERVABLE_OPTION_BOOLEAN_NAMES, *rt.GROUP_PATTERN_OPTION_BOOLEAN_NAMES]
    _, meta = blind_case(cases[0], [], [], config=config)
    context, context_names = rt.vectorize_context_booleans(meta, schema)
    vector, names = rt.expand_boolean_option_with_refined_context(np.zeros(len(option_names)), option_names,
                                                                  context, context_names)
    return {'schema_version': 1, 'selected_model_name': 'symmetric_logistic_refined_boolean_crosses',
        'feature_system': {'context_schema': schema, 'option_feature_names': option_names,
                          'context_feature_names': context_names, 'linear_input_feature_count': len(names)},
        'final_model': {'model': 'LogisticRegression', 'input_feature_count': len(names),
                        'feature_names': names, 'coefficients': vector.tolist(), **recipe}}


def clean_prompt(reference, profile):
    prompt = rt.build_shared_single_case_prompt({}, reference, profile)
    prompt = prompt.replace('<blind_case>\n{}\n</blind_case>', '<blind_case>\n{{case}}\n</blind_case>')
    return prompt.replace('参考资料来自与测试聊天隔离的 2026-04-01 前真人聊天，以及用户确认的本人事实。',
        '参考示例仅来自本次开发时间边界之前的可核验历史聊天，不含留出聊天或额外个人事实。')


@versions.transaction
def submit(name, plan):
    branches._name(name)
    from . import citation_training
    if plan.get('kind') in citation_training.KINDS:
        return citation_training.submit(name, plan)
    from src.judge.scoring.identity_channels import KINDS
    if plan.get('kind') in KINDS:
        from .identity_training import submit as submit_joint
        return submit_joint(name, plan)
    from . import gbdt_training
    direct_gbdt = plan.get('kind') == gbdt_training.KIND
    if direct_gbdt:
        plan = gbdt_training.normalize(plan)
        gbdt_training.require_source(plan)
    required = {'data_ref', 'generator_ref', 'feature_configs', 'scoring', 'change'}
    if not required <= plan.keys() or not str(plan['change']).strip():
        raise ConfigError('training requires explicit data, generator, feature models, scoring and human change')
    if not plan['feature_configs']:
        raise ConfigError('at least one feature arm is required')
    for arm in plan['feature_configs']:
        branches._name(arm)
        if arm in {'development', 'comparison', 'generator_source'}:
            raise ConfigError('reserved training arm name')
    recipe = plan['recipe'] if direct_gbdt else {**DEFAULT_RECIPE, **plan.get('recipe', {})}
    if not direct_gbdt and (set(recipe) != set(DEFAULT_RECIPE) or recipe['fit_intercept'] is not False):
        raise ConfigError('unsupported fitting recipe; the stored model has no intercept')
    if plan.get('branch_name') and plan.get('candidate_arm') not in plan['feature_configs']:
        raise ConfigError('branch submission requires the human-selected candidate arm')
    directory = versions.PRIVATE / 'judge_training' / name
    if directory.exists():
        raise ConfigError('study already exists; resume the same frozen study')
    directory.mkdir(parents=True)
    save_once(directory / 'proposal.json', {**plan, 'recipe': recipe})
    runtime.freeze(directory)
    held = plan.get('queue', True) is False
    task_state.update(directory, 'held' if held else 'queued', status='needs_attention' if held else 'queued')
    return directory


def prepare(directory):
    from . import gbdt_training
    if (directory / 'spec.json').exists():
        spec = read(directory / 'spec.json')
        runtime.verify_inputs(spec['inputs'])
        if spec['kind'] == gbdt_training.KIND:
            gbdt_training.validate_spec(spec)
        return spec
    plan = read(directory / 'proposal.json')
    direct_gbdt = plan.get('kind') == gbdt_training.KIND
    data_ref = plan['data_ref']
    data = versions.data_version_dir(data_ref)
    history = load(data)
    train, dev = history.role('judge_training'), history.role('judge_development')
    if len(train) < 2 or not dev:
        raise ConfigError('training needs at least two cases and a disjoint development set')
    # Representative preflight cases are followed by the remaining frozen order.
    if direct_gbdt:
        train = gbdt_training.representative_order(train, plan['preflight_count'])
    else:
        first = [next(c for c in train if c['chat_type'] == kind) for kind in sorted({c['chat_type'] for c in train})]
        train = first + [c for c in train if c['case_id'] not in {r['case_id'] for r in first}]
    from src.data.judge_isolation import study_mode, certify, require_generator
    mode = study_mode(plan) if direct_gbdt else None
    if direct_gbdt:
        require_generator(plan)
    else:
        validation.require_materials(data_ref, [versions.generator_dir(plan['generator_ref'])])
    if mode is not None:
        save_once(directory / 'isolation.json', certify(data, versions.generator_dir(plan['generator_ref']),
                                                       policy=mode['policy']))
    reference_ids = plan.get('reference_case_ids', [])
    if mode is not None and reference_ids:
        raise ConfigError('题答隔离训练不引入额外静态参考')
    known = {c['case_id']: c for c in history.role('gen_learning') + train}
    if len(reference_ids) != len(set(reference_ids)) or not set(reference_ids) <= known.keys():
        raise ConfigError('static reference IDs must belong to verified learning purposes')
    examples, spans = [], []
    for cid in reference_ids:
        c = known[cid]
        span = c['source_span']
        examples.append({'relationship': c['chat_type'], 'context': [m['text'] for m in c['context']],
                         'human_reply': c['human_reply']})
        spans.append({**span, 'message_ids': c['context_message_ids'] + c['reply_message_ids'],
                      'information_end': span['end_timestamp']})
    reference = {'facts': [], 'examples': examples}
    information_end = max(c['source_span']['end_timestamp'] for c in train + [known[c] for c in reference_ids])
    save_once(directory / 'sources.json', {'train': train, 'development': dev})
    save_once(directory / 'reference.json', reference)
    profile_path = directory / 'profile.json'
    profile_path.write_bytes((TEMPLATES / 'profile.json').read_bytes())
    if sha256_file(profile_path) != GENERIC_PROFILE:
        raise ConfigError('unreviewed generic profile')
    save_once(directory / 'model_template.json', model_template(train,
        DEFAULT_RECIPE if direct_gbdt else plan['recipe'], plan.get('judge_policy')))
    (directory / 'prompt.md').write_text(clean_prompt(reference, read(profile_path)))
    save_once(directory / 'source_audit.json', {'reference_spans': spans,
        'training_information_end': information_end, 'data_ref': data_ref})
    material_files = runtime.training_material_paths(directory)
    gen = versions.generator_dir(plan['generator_ref'])
    source_files = []
    if direct_gbdt:
        source = versions.judge_dir(plan['source_judge'])['dir']
        source_files = [path for path in source.rglob('*') if path.is_file()]
    role_files = [datasets.case_path(data, role) for role in
                  ('judge_training', 'judge_development', 'fixed_test')]
    if mode is not None and 'population_file' in mode:
        role_files.append(data / mode['population_file'])
    if mode is not None:
        role_files.extend(Path(name) for name in read(directory / 'isolation.json')['bindings'])
    inputs = hashes([*history.files, *role_files, *material_files, *[p for p in gen.rglob('*') if p.is_file()],
                     *source_files, *[p for p in runtime.files(ROOT) if p.suffix == '.py'], settings_path()])
    spec = {'id': directory.name, 'kind': gbdt_training.KIND if direct_gbdt else 'history_lr_training', 'dataset': 'training',
        'data_ref': data_ref, 'generator_ref': plan['generator_ref'], 'source_judge': plan.get('source_judge'),
        'training_total': len(train), 'evaluation_total': len(dev), 'inputs': inputs,
        'purpose_snapshot': datasets.snapshot(data), 'recipe': plan['recipe'],
        'feature_configs': plan['feature_configs'], 'scoring': plan['scoring'],
        'information_end': information_end, 'protocol': experiment._protocol_snapshot(load_settings()),
        'created': time.strftime('%Y-%m-%d %H:%M:%S'), 'adoption_allowed': False}
    if direct_gbdt:
        import importlib.metadata
        spec.update(judge_policy=plan['judge_policy'],
            packages={'xgboost': importlib.metadata.version('xgboost')},
            preflight_case_ids=[case['case_id'] for case in train[:plan['preflight_count']]])
        if mode is not None:
            spec['isolation_policy'] = mode['policy']
    runtime.archive_inputs(inputs)
    save_once(directory / 'spec.json', spec)
    evidence = audit.Evidence()
    try:
        audit.sources(directory, spec, evidence)
    finally:
        evidence.store.db.close()
    return spec


def generate(directory, spec, rows, workers, limit=0):
    snapshot = {'cases': rows, 'retrieval_excluded_ids_by_chat':
                {c['source_message_id'].rpartition(':')[0]: [] for c in rows}}
    return operations.generate(directory, spec, snapshot, workers, limit)


def preflight(directory, spec, train, workers=2):
    from .materials.seals import RunSeal, runtime_inputs
    count = len(spec.get('preflight_case_ids', train[:2]))
    generated = generate(directory, spec, train, workers, count)
    rows = [r for r in audit.training_rows(train, generated, spec.get('judge_policy'))
            if r['case_id'] in {c['case_id'] for c in train[:count]}]
    if len(rows) != count:
        raise ConfigError('generation preflight incomplete')
    for arm, config in spec['feature_configs'].items():
        target = directory / arm
        path = target / 'preflight.json'
        value = read(path) if path.exists() else {'identity': cache.digest(spec), 'entries': {}}
        if value['identity'] != cache.digest(spec):
            raise ConfigError('preflight identity changed')
        seal = runtime_inputs(RunSeal(files=runtime.verify_inputs(spec['inputs'])))
        def one(row):
            seal.check()
            trace = tracing.CaseTrace(target, {'case_id': row['case_id'], 'blind': row['blind']}, spec)
            with trace.operation('feature_extraction', 'training', 0, {}):
                features = lr.extract(CodexJudgeClient(config), row['blind'], seal.check)
            seal.check()
            trace.finish('ok')
            return row['case_id'], {'status': 'ok', 'input_sha256': cache.digest(row),
                'trace_ref': trace.ref, 'features': features, 'features_sha256': cache.digest(features)}
        pending_rows = [row for row in rows if row['case_id'] not in value['entries']]
        if not operations._run_pending(target, 'preflight', rows, pending_rows, value, path, one, seal, workers):
            raise ConfigError('feature preflight incomplete')
    evidence = audit.Evidence()
    try:
        selected = audit.sources(directory, spec, evidence)
        pool = {r['id']: r for r in audit.lines(versions.data_version_dir(spec['data_ref']) / 'fewshot_pool.jsonl')}
        with audit.generation_cache(evidence, directory):
            outputs = audit.generations(directory, spec, selected['train'], pool, evidence, False)
        for arm in spec['feature_configs']:
            audit.training(directory, spec, train, outputs, arm, evidence, False)
    finally:
        evidence.store.db.close()
    write_json(directory / 'preflight_audit.json', {'status': 'passed', 'spec_sha256': sha256_file(directory / 'spec.json')})


def train_arm(directory, spec, arm, rows, workers):
    target = directory / arm
    fspec = {**spec, 'id': directory.name + '-' + arm, 'feature_config': spec['feature_configs'][arm],
             'training_sha256': cache.digest(rows)}
    save_once(target / 'spec.json', fspec)
    save_once(target / 'training.json', {'rows': rows})
    if not (target / 'features.json').exists():
        checkpoint = audit.checkpoint(target, fspec, rows)
        checkpoint['entries'] = read(target / 'preflight.json')['entries']
        write_json(target / 'features.json', checkpoint)
    if not operations.train_features(target, fspec, rows, workers, 0):
        raise ConfigError('features incomplete; fitting a smaller set is forbidden')
    from . import gbdt_training
    if spec['kind'] == gbdt_training.KIND:
        ref = gbdt_training.fit_candidate(directory, spec, arm, rows, audit.checkpoint(target, fspec, rows)['entries'])
        validation.require_materials(spec['data_ref'], [versions.judge_dir(ref)['dir']])
        task_state.update(target, 'finished', status='finished', candidate_ref=ref)
        return ref
    artifact = target / 'correction.json'
    if not artifact.exists():
        task_state.update(target, 'fitting', total=len(rows))
        fitted = lr.fit(rows, audit.checkpoint(target, fspec, rows)['entries'], directory / 'model_template.json')
        result = read(directory / 'model_template.json')
        result['final_model']['coefficients'] = fitted.coef_[0].tolist()
        result['training'] = {'cases': len(rows), 'training_sha256': cache.digest(rows),
            'features_sha256': sha256_file(target / 'features.json'), 'evaluation_used_for_fit': False,
            'data_ref': spec['data_ref'], 'feature_config': fspec['feature_config'], 'recipe': spec['recipe']}
        save_once(artifact, result)
    if not (target / 'candidate.json').exists():
        assets = {name: (directory / name).read_bytes() for name in ('prompt.md', 'profile.json', 'reference.json')}
        assets['correction.json'] = artifact.read_bytes()
        assets['source_judge.json'] = blob({'origin': 'history_lr_v1', 'study': directory.name, 'arm': arm})
        assets['learning.json'] = blob({'schema': 2, 'verified': True, 'information_end': spec['information_end'],
            'asset_files': {k: hashlib.sha256(v).hexdigest() for k, v in assets.items()},
            'evidence_files': hashes([directory / 'spec.json', directory / 'source_audit.json', directory / 'sources.json',
                                      target / 'training.json', target / 'features.json', artifact])})
        cfg = {'mode': MODE, 'llm': spec['scoring']['initial'], 'feature_llm': fspec['feature_config'],
            'runtime_sha256': sha256_file(RUNTIME_PATH), 'correction_threshold': spec['scoring']['correction_threshold'],
            'decision_policy': spec['scoring']['decision_policy'],
            'assets': {k: hashlib.sha256(v).hexdigest() for k, v in assets.items() if k != 'prompt.md'},
            'prompt_sha256': hashlib.sha256(assets['prompt.md']).hexdigest()}
        ref = versions.create_judge_version(cfg, {'origin': 'history_lr_v1', 'study': directory.name}, assets=assets)
        save_once(target / 'candidate.json', {'judge_ref': ref, 'artifact_sha256': sha256_file(artifact)})
    ref = read(target / 'candidate.json')['judge_ref']
    validation.require_materials(spec['data_ref'], [versions.judge_dir(ref)['dir']])
    task_state.update(target, 'finished', status='finished', candidate_ref=ref)
    return ref


def pending():
    return [{'kind': 'training', 'id': p.parent.name} for p in sorted((versions.PRIVATE / 'judge_training').glob('*/proposal.json'))
            if read(p.parent / 'state.json').get('status') not in ('finished', 'needs_attention')]


def run(name, workers=2, *, preflight_only=False):
    from .training_selection import require_rows
    directory = versions.PRIVATE / 'judge_training' / branches._name(name)
    with file_lock(directory / '.run.lock', blocking=False), control.job(directory):
        try:
            runtime.require_current(directory)
            # A cache store must exist even before the independent read-only preflight audit.
            cache.get_store(versions.PRIVATE / '.cache')
            from . import citation_training
            if read(directory / 'proposal.json').get('kind') in citation_training.KINDS:
                return citation_training.run(directory, workers, preflight_only=preflight_only)
            from src.judge.scoring.identity_channels import KINDS
            if read(directory / 'proposal.json').get('kind') in KINDS:
                from .identity_training import run as run_joint
                return run_joint(directory, workers, preflight_only=preflight_only)
            task_state.update(directory, 'preparing')
            spec = prepare(directory)
            selected = read(directory / 'sources.json')
            task_state.update(directory, 'preflight')
            preflight(directory, spec, selected['train'], workers)
            if preflight_only:
                task_state.update(directory, 'preflight_complete', status='needs_attention',
                    reason='training_preflight_only', adopted=False)
                return
            task_state.update(directory, 'generating')
            outputs = generate(directory, spec, selected['train'], workers)
            rows = audit.training_rows(selected['train'], outputs, spec.get('judge_policy'))
            require_rows(directory, spec, rows)
            refs = {}
            for arm in spec['feature_configs']:
                task_state.update(directory, 'training', current_arm=arm)
                refs[arm] = train_arm(directory, spec, arm, rows, workers)
            task_state.update(directory, 'generating_development')
            dev_spec = {**spec, 'dataset': 'development'}
            dev = generate(directory / 'development', dev_spec, selected['development'], workers)
            if any(dev['entries'].get(c['case_id'], {}).get('status') != 'ok' for c in selected['development']):
                raise ConfigError('development generation incomplete')
            pack_rows = [{**c, 'ai_replies': dev['entries'][c['case_id']]['replies']} for c in selected['development']]
            pack_ref = 'pack-calibration-' + name
            save_once(versions.PRIVATE / 'judge_eval' / pack_ref / 'pack.json', {
                'data_ref': spec['data_ref'], 'c0_gen_version': spec['generator_ref'], 'rows': pack_rows,
                'generation_proof': validation.pack_proof(dev_spec, pack_rows)})
            task_state.update(directory, 'independent_audit')
            for ref in refs.values():
                validation.require_materials(spec['data_ref'], [versions.judge_dir(ref)['dir']])
            evidence = audit.Evidence()
            try:
                pool = {r['id']: r for r in audit.lines(versions.data_version_dir(spec['data_ref']) / 'fewshot_pool.jsonl')}
                with audit.generation_cache(evidence, directory / 'development'):
                    audit.generations(directory / 'development', dev_spec, selected['development'], pool, evidence, True)
            finally:
                evidence.store.db.close()
            save_once(directory / 'audit.json', {'status': 'passed', 'candidates': refs,
                'spec_sha256': sha256_file(directory / 'spec.json'), 'development_pack': pack_ref,
                'training_planned': spec['training_total'], 'training_actual': len(rows)})
            plan = read(directory / 'proposal.json')
            if plan.get('branch_name'):
                try:
                    receipt = directory / 'branch_submission.json'
                    if not receipt.exists():
                        proposal = branches.submit(plan['branch_name'], 'judge', plan['change'],
                            candidate_ref=refs[plan['candidate_arm']], development_pack=pack_ref,
                            validation_pack=plan.get('validation_pack'))
                        save_once(receipt, {'branch': plan['branch_name'], 'revision': proposal['revision'],
                                            'candidate_ref': refs[plan['candidate_arm']]})
                    elif read(receipt)['candidate_ref'] != refs[plan['candidate_arm']]:
                        raise ConfigError('prior branch handoff differs from the frozen candidate')
                except ConfigError as exc:
                    task_state.update(directory, 'baseline_review', status='needs_attention',
                                      reason=str(exc), candidates=refs, audit='passed')
                    return
            task_state.update(directory, 'finished', status='finished', candidates=refs, adopted=False,
                              training_planned=spec['training_total'], training_actual=len(rows))
        except control.StopRequested:
            raise
        except operations.FeatureEnvironmentUnavailable as exc:
            task_state.update(directory, 'stopped', status='needs_attention',
                              reason='feature_environment_unavailable', error=f'{type(exc).__name__}: {exc}')
            raise
        except BaseException as exc:
            task_state.update(directory, 'stopped', status='stopped', error=f'{type(exc).__name__}: {exc}')
            raise
