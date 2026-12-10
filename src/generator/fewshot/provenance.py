"""Bind a completed ranker to reconstructed historical supervision for deployment."""
from pathlib import Path
import shutil

from src.infrastructure.config import ROOT
from src.infrastructure.config import sha256_file
from src.iteration import versions
from src.infrastructure.storage import read_json
from src.infrastructure.storage import write_json
from src.generator.history import eligible
from src.data.history.sources import digest
from src.data.history.sources import load
from src.data.history.sources import require
from src.data.history.sources import stamp
from .runtime_layout import FROZEN_NAMES, LEGACY_PREFIX, PREFIX, RELOCATED, SERVING_RUNTIME
from .runtime_layout import execution_files, relocated_file

TRANSFORM = dict(semantic='local_crosses_v2', chat_id_pair=True,
                 identity_crosses='identity_crosses_v1')
_verified = {}


def serving_runtime(manifest):
    """Pin code used for inference; completed training is not executed again."""
    bound = manifest['runtime']
    legacy = any(name.startswith(LEGACY_PREFIX) for name in bound)
    modern = any(PREFIX + name + '.py' in bound for name in FROZEN_NAMES[1:])
    require(legacy != modern, 'Ranker feature/scoring runtime is missing or mixed')
    prefix = LEGACY_PREFIX if legacy else PREFIX
    names = tuple(prefix + Path(name).name for name in SERVING_RUNTIME)
    transform = manifest.get('feature_transform', {})
    if isinstance(transform, str):
        from .local_features import VERSION
        require(transform == VERSION, 'Unsupported local feature transform')
        names += (PREFIX + 'local_features.py',)
        transform = {}
    if transform.get('reply_action_crosses'):
        from src.generator.fewshot.action_crosses import VERSION
        require(manifest['feature_transform']['reply_action_crosses'] == VERSION,
                'Unsupported ranker action transform')
        names += (prefix + 'action_crosses.py',)
    if transform.get('self_concern'):
        from src.generator.fewshot.concern import VERSION
        require(manifest['feature_transform']['self_concern'] == VERSION,
                'Unsupported ranker concern transform')
        names += (prefix + 'concern.py', prefix + 'supplemental.py')
    paths = {name: ROOT / RELOCATED.get(name, name) for name in names}
    require(all(name in bound and path.is_file() and not path.is_symlink()
                and sha256_file(path) == bound[name] for name, path in paths.items()),
            'Ranker feature/scoring runtime changed from training')
    return {name: bound[name] for name in names}


def historical_runtime(manifest, evidence=None):
    """Retain deployment-time training evidence; inference is pinned separately."""
    from src.iteration.runtime import evidence_path
    logical = {}
    for name in manifest['runtime']:
        key = str(ROOT / name)
        if evidence is None:
            path = relocated_file(ROOT, name) or ROOT / name
            logical[key] = sha256_file(path) if path.is_file() else manifest['runtime'][name]
            continue
        aliases = [p for p in evidence if p == key or p.endswith('/' + name)]
        require(len(aliases) == 1, 'Ranker runtime evidence differs from deployment')
        logical[key] = evidence[aliases[0]]
    actual = {evidence_path(name, checksum) for name, checksum in logical.items()}
    return logical, actual


def deployment_recipe(parent, child, reference, model_dir, dependencies):
    """Recognize the old recipe or a crossed model bound to that exact control."""
    require(child['parent_sha256'] == digest(parent),
            'Unsupported ranker deployment recipe')
    if parent['kind'] == 'local_fewshot_feature_comparison':
        from .local_features import VERSION
        require(child['method'] == 'xgb_local' and
                child['feature_transform'] == parent['feature_transform'] == VERSION and
                read_json(reference / 'manifest.json')['kind'] == 'cached_fewshot_architecture_comparison',
                'Unsupported ranker deployment recipe')
        return {'local': VERSION}
    require(child['method'] == 'xgb_chat_pair', 'Unsupported ranker deployment recipe')
    if parent['kind'] == 'cached_fewshot_architecture_comparison':
        require(child['feature_transform'] == TRANSFORM, 'Unsupported ranker deployment recipe')
        return TRANSFORM
    from src.generator.fewshot.training.action_comparison import KIND
    from src.generator.fewshot.action_crosses import TRANSFORM as action_transform
    from src.generator.fewshot.training.concern_comparison import KIND as concern_kind
    from src.generator.fewshot.concern import TRANSFORM as concern_transform
    transforms = {KIND: action_transform, concern_kind: concern_transform}
    transform = transforms.get(parent['kind'])
    require(transform is not None and child['feature_transform'] ==
            parent['feature_transform'] == transform, 'Unsupported ranker deployment recipe')
    control = reference / 'xgb_chat_pair'
    control_manifest = _completed(control, dependencies)
    reference_manifest = read_json(reference / 'manifest.json')
    require(reference_manifest['kind'] == 'cached_fewshot_architecture_comparison' and
            control_manifest['parent_sha256'] == digest(reference_manifest) and
            control_manifest['method'] == 'xgb_chat_pair' and
            control_manifest['feature_transform'] == TRANSFORM,
            'Action control recipe differs')
    for name in ('model', 'training'):
        require(parent[f'control_{name}_sha256'] == child[f'control_{name}_sha256'] ==
                sha256_file(control / f'{name}.json'), 'Action control artifact differs')
    model, original = (read_json(p / 'model.json') for p in (model_dir, control))
    detail, original_detail = (read_json(p / 'training.json') for p in (model_dir, control))
    require(model['kind'] == original['kind'] == 'fewshot_pairwise_xgboost_v1' and
            not model.get('supervision') and not original.get('supervision') and
            original['feature_transform'] == TRANSFORM and
            model['recipe'] == original['recipe'] == detail['selected_recipe'] ==
            original_detail['selected_recipe'] and model['rounds'] == original['rounds'] ==
            detail['selected_rounds'] == original_detail['selected_rounds'],
            'Action model changed labels, recipe or stopping rounds')
    if parent['kind'] == concern_kind:
        verify_concern(parent, model_dir.parent, dependencies)
    return transform


def verify_concern(parent, directory, dependencies):
    """Reconstruct independent supplemental views from the original frozen data."""
    from src.generator.fewshot import concern
    from src.generator.fewshot.training.architecture_comparison import feature_rows
    from src.generator.fewshot.training.report import load_completed
    source = Path(parent['source'])
    manifest, groups, observations, _, _, _ = load_completed(source)
    identity = manifest['features']['client']
    tasks, refs = concern.prepare(groups, identity)
    expected = dict(client=identity, request_keys_sha256=digest(sorted(tasks)), count=len(tasks))
    require(parent['features'] == expected, 'Concern feature request binding differs')
    names = ('supplemental_tasks.json', 'supplemental_values.json', 'feature_matrix.json')
    dependencies.update(directory/name for name in names)
    require(read_json(directory/names[0]) == tasks, 'Concern views differ from original contexts')
    values = read_json(directory/names[1])
    require(set(values) == set(tasks), 'Concern extracted context coverage differs')
    for key, request in tasks.items():
        concern.validate(values[key], request)
    raw = feature_rows(read_json(source/'feature_matrix.json')['rows'], True)
    rows = [concern.expand(row, *(values[key] for key in refs[(obs['target_id'], obs['example_id'])]))
            for row, obs in zip(raw, observations)]
    require(read_json(directory/names[2]) == dict(manifest_sha256=digest(parent), rows=rows),
            'Concern training matrix differs from independent contexts')


def _completed(directory, dependencies):
    """Read completion bindings without requiring historical code to be current."""
    manifest = read_json(directory / 'manifest.json')
    done = read_json(directory / 'completed.json')
    require(done['manifest_sha256'] == digest(manifest), 'Ranker completion manifest changed')
    dependencies.update({directory / 'manifest.json', directory / 'completed.json'})
    for name, checksum in done['artifacts'].items():
        path = directory / name
        require(path.resolve().is_relative_to(directory) and sha256_file(path) == checksum,
                'Completed ranker artifact changed')
        dependencies.add(path)
    return manifest


def reconstruct(model_dir, data_ref, runtime_evidence=None):
    """Validate once per dependency stamp set; no fitting or model requests."""
    from src.iteration.materials import seals
    from src.iteration.runtime import evidence_path
    from src.generator.fewshot.training.report import load_completed
    from src.generator.fewshot.training.samples import teacher_overlap
    model_dir = Path(model_dir).resolve()
    RunSeal = seals.RunSeal
    key = (str(model_dir), data_ref, digest(runtime_evidence))
    if key in _verified:
        saved, result = _verified[key]
        for path, saved_stamp in saved.items():
            require(stamp(path) == saved_stamp,
                    f'Ranker evidence changed after loading: {path}')
        return result
    # Capture dependencies before reading; the directory list excludes mutable logs/caches.
    parent = model_dir.parent
    parent_path = parent / 'manifest.json'
    early = RunSeal(files=[parent_path])
    parent_manifest = read_json(parent_path)
    runtime_hashes, runtime_paths = historical_runtime(parent_manifest, runtime_evidence)
    source, reference = (Path(parent_manifest[k]).resolve() for k in ('source', 'reference'))
    source_path = source / 'manifest.json'
    source_seal = RunSeal(files=[source_path])
    inventory = Path(read_json(source_path)['inventory']).resolve()
    data = versions.data_version_dir(data_ref)
    paths = {parent_path, *data.glob('*.json'), data / 'messages.jsonl', data / 'fewshot_pool.jsonl'}
    for directory in (source, reference, parent):
        paths.update(p for p in directory.rglob('*.json') if 'logs' not in p.parts)
    paths.update(inventory / name for name in ('manifest.json', 'inventory.json', 'labeling/manifest.json'))
    paths.update((inventory / 'targets').glob('*.json'))
    paths.update((inventory / 'labeling/observations').glob('*.json'))
    labeling = read_json(inventory / 'labeling/manifest.json')
    require(labeling['data'] == data_ref, 'Ranker supervision data differs from original source')
    teacher = versions.judge_dir(labeling['teacher'])['dir']
    teacher_seal = RunSeal([teacher])
    teacher_record = read_json(teacher / 'learning.json')
    paths.update(p for p in teacher.rglob('*') if p.is_file())
    paths.update(evidence_path(p, h) for p, h in teacher_record['evidence_files'].items())
    executing = execution_files(ROOT)
    seal = RunSeal(files=paths | runtime_paths | executing)
    dependencies = set(paths)
    child = _completed(model_dir, dependencies)
    parent_manifest = _completed(parent, dependencies)
    source_manifest = _completed(source, dependencies)
    ref = _completed(reference, dependencies)
    transform = deployment_recipe(parent_manifest, child, reference, model_dir, dependencies)
    require(parent_manifest['source_manifest_sha256'] == digest(source_manifest) and
        parent_manifest['source_completed_sha256'] == sha256_file(source / 'completed.json') and
        parent_manifest['reference_completed_sha256'] == sha256_file(reference / 'completed.json') and
        ref['source_manifest_sha256'] == digest(source_manifest) and
        ref['source_completed_sha256'] == sha256_file(source / 'completed.json') and
        parent_manifest['dataset'] == ref['dataset'] == source_manifest['dataset'], 'Ranker lineage differs')
    serving = serving_runtime(parent_manifest)
    model = read_json(model_dir / 'model.json')
    require(model['feature_transform'] == transform, 'Model transform differs from training')
    _, groups, _, summary, _, _ = load_completed(source)
    history = load(data)
    canonical = {c['case_id']: c for role in ('gen_learning', 'gen_optimization') for c in history.role(role)}
    end = 0
    for group in groups:
        target = group['target']
        require(canonical.get(group['target_id']) == target, 'Ranker training target differs from historical role')
        end = max(end, target['source_span']['end_timestamp'])
        for entry in group['candidates']:
            example = entry['example']
            history.validate(example, example=True)
            require(eligible(example, target), 'Ranker example includes current answer or future information')
            end = max(end, example['source_span']['end_timestamp'])
    overlap, _ = teacher_overlap(history, [g['target'] for g in groups], teacher)
    require(all(not row[k] for row in overlap['targets'] for k in
        ('same_teacher_training_case', 'answer_in_teacher_training', 'answer_in_teacher_references')),
        'Ranker targets overlap teacher supervision')
    # The user approved the existing teacher for offline nonoverlapping supervision.
    # Its information cutoff still applies to the later formal generator evaluation.
    end = max(end, overlap['summary']['teacher_information_end'])
    require(end < min(c['input_cutoff']['timestamp'] for c in history.role('development')),
            'Ranker learning includes development answers or future information')
    config = read_json(source / 'transport.json')
    dependencies.add(source / 'transport.json')
    result = dict(schema=1, recipe='completed_pairwise_xgb_v1', model_directory=str(model_dir),
        data_ref=data_ref, feature_config=config, feature_identity=source_manifest['features']['client'],
        feature_transform=transform, serving_runtime=serving, information_end=end, samples=summary,
        model_sha256=sha256_file(model_dir / 'model.json'),
        evidence_files={**{str(p): sha256_file(p) for p in sorted(dependencies)}, **runtime_hashes})
    early.check()
    source_seal.check()
    teacher_seal.check()
    seal.check()
    _verified[key] = ({p: stamp(p) for p in dependencies | runtime_paths | executing}, result)
    return result


def deploy(model_dir, base_dir, data_ref, output):
    from src.iteration.materials import seals
    from src.iteration.materials import validation
    base_dir, output = Path(base_dir), Path(output)
    base_seal = seals.MaterialSeal(base_dir)
    validation.require_materials(data_ref, [base_dir])
    inherited = read_json(base_dir / 'learning.json')
    prompt_assets = {k: v for k, v in inherited['asset_files'].items() if not k.startswith('ranker/')}
    require(prompt_assets in validation.GENERATOR_RECIPES.values(), 'Expected approved mechanical generator prompts')
    parent = read_json(Path(model_dir).parent / 'manifest.json')
    inventory = Path(read_json(Path(parent['source']) / 'manifest.json')['inventory'])
    origin = read_json(inventory / 'labeling/manifest.json')['data']
    proof = reconstruct(model_dir, origin)
    require(inherited['information_end'] <= proof['information_end'],
            'Base materials exceed new ranker information cutoff')
    for name in prompt_assets:
        dest = output / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(base_dir / name, dest)
    (output / 'ranker').mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(model_dir) / 'model.json', output / 'ranker/model.json')
    write_json(output / 'ranker/provenance.json', proof)
    assets = dict(prompt_assets, **{name: sha256_file(output / name)
                  for name in ('ranker/model.json', 'ranker/provenance.json')})
    write_json(output / 'learning.json', dict(schema=2, verified=True,
        information_end=proof['information_end'], asset_files=assets,
        evidence_files={**inherited['evidence_files'], **proof['evidence_files']}))
    base_seal.check()
    validation.require_materials(data_ref, [output])
    return output


def source_evidence_view(expected, proof, names):
    """Match relocated executable paths by exact bytes; keep data paths pinned."""
    from src.iteration.runtime import evidence_path
    evidence = dict(expected['evidence_files'])
    original = proof['evidence_files']
    for name in names:
        path = Path(name)
        require(not path.is_absolute() and '..' not in path.parts and path.suffix == '.py',
                'Invalid ranker runtime evidence path')
        actual = str(ROOT / name)
        if actual in original:
            continue
        checksum = evidence.pop(actual)
        aliases = [key for key, value in original.items()
                   if key.endswith('/' + name) and value == checksum]
        require(len(aliases) == 1, 'Ranker runtime evidence differs from deployment')
        evidence_path(aliases[0], checksum)
        require(aliases[0] not in evidence or evidence[aliases[0]] == checksum,
                'Conflicting ranker runtime evidence')
        evidence[aliases[0]] = checksum
    return {**expected, 'evidence_files': evidence}


def verify(data_ref, directory, record):
    from src.iteration.materials import validation
    proof = read_json(directory / 'ranker/provenance.json')
    expected = reconstruct(proof['model_directory'], proof['data_ref'], proof['evidence_files'])
    manifest = read_json(Path(proof['model_directory']).parent / 'manifest.json')
    expected = source_evidence_view(expected, proof, manifest['runtime'])
    require(proof == expected and sha256_file(directory / 'ranker/model.json') == proof['model_sha256'],
            'Deployed ranker differs from completed source')
    prompt_assets = {k: v for k, v in record['asset_files'].items() if not k.startswith('ranker/')}
    require(prompt_assets in validation.GENERATOR_RECIPES.values() and
        record['information_end'] == proof['information_end'] and
        all(record['evidence_files'].get(k) == v for k, v in proof['evidence_files'].items()),
        'Deployed ranker learning evidence is incomplete')
    if proof['data_ref'] != data_ref:
        from src.iteration.material_compatibility import ranker_sources
        from src.iteration.material_compatibility import require_current
        require_current(data_ref, directory, ranker_sources)
