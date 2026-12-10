"""materials.validation receipt v6 语义测试（S11）。

与旧适配器 v5（tests/test_disk_history.py / test_material_reuse.py 的对应
receipt 语义）保持一致的 minimal 对应集，夹具模式复用 test_disk_history 的
“临时数据目录 + 缓存根在 .cache 下”结构：

- 暖索引/暖收据复用：内容未变时二次进入不重新全量核验（跨 context 秒级复用）；
- 收据损坏/符号链接 → fail-closed 拒绝（材料核验缓存）；
- 来源/材料/数据清单变化 → 重新全量核验（旧适配器对来源变化直接拒绝；
  v6 对静态依赖变化走重新核验语义，与 test_changed_persistent_inventory_requires_validation 一致）；
- 全量核验失败不发布收据。
"""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.infrastructure.config import ConfigError
from src.infrastructure.config import ROOT, sha256_file
from src.iteration import versions
from src.iteration.materials import validation
from src.iteration.materials.seals import InputSeal, MaterialSeal, RunSeal, runtime_inputs


def test_single_output_example_recipe_changes_only_schema_example():
    original = ROOT / 'prompts/conversation_rhythm/persona.md'
    candidate = ROOT / 'prompts/conversation_rhythm_single_example/persona.md'
    assert candidate.read_text() == original.read_text().replace(
        '{"replies":["第一条消息","第二条消息"]}', '{"replies":["回复内容"]}')
    assert validation.GENERATOR_RECIPES['conversation_rhythm_single_example'] == {
        **validation.GENERATOR_RECIPES['conversation_rhythm'],
        'persona.md': sha256_file(candidate),
    }


def test_role_continuity_recipe_preserves_single_example_prompt():
    original = ROOT / 'prompts/conversation_rhythm_single_example/persona.md'
    candidate = ROOT / 'prompts/conversation_rhythm_role_continuity/persona.md'
    block = (
        '<role_continuity>\n'
        '输出前核对一次角色延续：上一轮是谁在提问、担心、提议或讲自己的情况，本轮就从你本人所处的位置接话。'
        '本人被安慰时，回应对方的安慰，不要无依据地转成劝对方；'
        '他人自述的经历或条件，不要顺手写成本人的自述。'
        '对方提供了新信息时，可以自然改变看法，不必机械坚持原话。'
        '只输出回复，不输出核对过程。\n</role_continuity>\n'
    )
    assert candidate.read_text() == original.read_text().replace('<output_schema>', block + '<output_schema>')
    assert validation.GENERATOR_RECIPES['conversation_rhythm_role_continuity'] == {
        **validation.GENERATOR_RECIPES['conversation_rhythm_single_example'],
        'persona.md': sha256_file(candidate),
    }


@pytest.fixture
def materials(tmp_path, monkeypatch):
    data_root = tmp_path / 'data'
    monkeypatch.setattr(versions, 'DATA_ROOT', data_root)
    for name in ('current', 'original'):
        directory = data_root / name
        directory.mkdir(parents=True)
        (directory / 'manifest.json').write_text('{}')
    directory = tmp_path / 'generator'
    directory.mkdir()
    (directory / 'prompt.md').write_text('mechanical')
    (directory / 'learning.json').write_text(json.dumps({'asset_files': {'prompt.md': 'fixed'},
                                                         'evidence_files': {}}))
    calls = []

    def full(data_ref, directories, role='development'):
        calls.append((data_ref, tuple(directories), role))
        return {'promotion_eligible': True,
                'assets': [{'asset': directory.name, 'verified': True} for directory in directories],
                'reason': 'verified test materials'}

    # v6 路径：patch 一律指向 materials.validation 真实模块属性（设计 §4）。
    monkeypatch.setattr(validation, 'require_materials', full)
    monkeypatch.setattr(validation, 'GENERATOR_RECIPES', {'mechanical': {'prompt.md': 'fixed'}})
    return SimpleNamespace(directory=directory, data=data_root, calls=calls)


def receipt_file(tmp_path):
    root = tmp_path / '.cache' / 'material-validation'
    files = list(root.glob('*.json'))
    assert len(files) == 1
    return files[0]


def test_receipt_warm_reuse_across_contexts(materials):
    with validation.verified_materials():
        first = validation.require_materials('current', [materials.directory])
        expected = json.loads(json.dumps(first))
        first['assets'].clear()
        # 同一 context 内复用：返回深拷贝审计。
        assert validation.require_materials('current', [materials.directory]) == expected
    with validation.verified_materials():
        # 跨 context 复用收据：不再全量核验。
        assert validation.require_materials('current', [materials.directory]) == expected
    assert materials.calls == [('current', (materials.directory.absolute(),), 'development')]


@pytest.fixture
def settings_materials(materials, tmp_path, monkeypatch):
    from src.infrastructure.cache import digest
    from src.infrastructure.config import settings_path
    from src.iteration.materials import asset_reuse

    source = tmp_path / 'config' / 'settings-test.yaml'
    source.parent.mkdir()
    source.write_text('workers: 4\n')
    manifest = dict(files={'config/settings-test.yaml': sha256_file(source),
                           'src/generator/fewshot/__init__.py': 'a' * 64},
                    settings_sha256=sha256_file(source))
    private = tmp_path / 'instance'
    snapshot = private / 'runtimes' / digest(manifest)
    snapshot.mkdir(parents=True)
    (snapshot / 'manifest.json').write_text(json.dumps(manifest))
    active = snapshot / 'settings.snapshot.yaml'
    active.write_bytes(source.read_bytes())
    monkeypatch.setattr(asset_reuse, 'ROOT', tmp_path)
    monkeypatch.setattr(versions, 'PRIVATE', private)
    monkeypatch.setenv('DH_SETTINGS_FILE', str(source))
    original = validation.dependencies

    def dependencies(data_ref, directories):
        data, rankers, files, packages = original(data_ref, directories)
        return data, rankers, [*files, settings_path()], packages

    monkeypatch.setattr(validation, 'dependencies', dependencies)
    with validation.verified_materials():
        validation.require_materials('current', [materials.directory])
    monkeypatch.setenv('DH_SETTINGS_FILE', str(active))
    return SimpleNamespace(source=source, active=active, snapshot=snapshot)


@pytest.mark.parametrize('changed', ['unchanged', 'before', 'during'])
def test_promotion_reuses_existing_receipt_without_rebuilding_training_evidence(
        materials, settings_materials, monkeypatch, changed):
    from contextlib import nullcontext
    from src.iteration import pack_transport
    from src.iteration.materials import asset_reuse

    monkeypatch.setattr(validation, '__file__',
                        str(settings_materials.snapshot / 'src/iteration/materials/validation.py'))
    monkeypatch.setattr(pack_transport, 'load_external_module', lambda *args: asset_reuse)
    original_record = validation.seal_record
    rechecks = []

    def full(*args, **kwargs):
        rechecks.append('full')
        raise ConfigError('材料必须重新核验')

    monkeypatch.setattr(validation, 'require_materials', full)
    if changed == 'before':
        (materials.directory / 'prompt.md').write_text('changed before adoption')
    outcome = (nullcontext() if changed == 'unchanged' else
               pytest.raises(ConfigError, match='材料必须重新核验' if changed == 'before' else '运行中学习材料变化'))
    with outcome:
        with pack_transport.promotion_materials(settings_materials.snapshot):
            assert validation.require_materials('current', [materials.directory])['promotion_eligible']
            if changed == 'during':
                (materials.directory / 'prompt.md').write_text('changed during adoption')
                validation.require_materials('current', [materials.directory])
    assert rechecks == (['full'] if changed == 'before' else [])
    assert len(materials.calls) == 1
    assert validation.require_materials is full
    assert validation.seal_record is original_record


def test_settings_snapshot_reuses_source_receipt_and_watches_actual_input(materials, settings_materials):
    with validation.verified_materials():
        validation.require_materials('current', [materials.directory])
        settings_materials.active.write_text('workers: 2\n')
        with pytest.raises(ConfigError, match='冻结输入变化'):
            validation.require_materials('current', [materials.directory])
    assert len(materials.calls) == 1


@pytest.mark.parametrize('changed', ['source_stamp', 'source_bytes', 'snapshot_bytes', 'other_input'])
def test_settings_alias_does_not_hide_dependency_changes(materials, settings_materials, tmp_path,
                                                        monkeypatch, changed):
    if changed == 'source_stamp':
        settings_materials.source.write_bytes(settings_materials.source.read_bytes())
    elif changed == 'source_bytes':
        settings_materials.source.write_text('workers: 2\n')
    elif changed == 'snapshot_bytes':
        settings_materials.active.write_text('workers: 2\n')
    else:
        other = tmp_path / 'other.yaml'
        other.write_bytes(settings_materials.source.read_bytes())
        monkeypatch.setenv('DH_SETTINGS_FILE', str(other))
    if changed == 'snapshot_bytes':
        with validation.verified_materials(), pytest.raises(ConfigError, match='配置输入变化'):
            validation.require_materials('current', [materials.directory])
        assert len(materials.calls) == 1
    else:
        with validation.verified_materials():
            validation.require_materials('current', [materials.directory])
        assert len(materials.calls) == 2


def test_settings_alias_rejects_changed_manifest(materials, settings_materials):
    path = settings_materials.snapshot / 'manifest.json'
    document = json.loads(path.read_text())
    document['settings_sha256'] = '0' * 64
    path.write_text(json.dumps(document))
    with validation.verified_materials(), pytest.raises(ConfigError, match='配置快照身份变化'):
        validation.require_materials('current', [materials.directory])
    assert len(materials.calls) == 1


def test_material_combinations_reuse_individual_receipts(materials, tmp_path):
    from shutil import copytree

    other = tmp_path / 'other-generator'
    copytree(materials.directory, other)
    with validation.verified_materials():
        first = validation.require_materials('current', [materials.directory, other])
        reordered = validation.require_materials('current', [other, materials.directory])
        singleton = validation.require_materials('current', [materials.directory])
        duplicated = validation.require_materials('current', [other, other])
    with validation.verified_materials():
        assert validation.require_materials('current', [other, materials.directory]) == reordered
    assert first == dict(singleton, assets=singleton['assets'] + duplicated['assets'][:1])
    assert reordered == dict(first, assets=list(reversed(first['assets'])))
    assert duplicated == dict(singleton, assets=[{'asset': other.name, 'verified': True}] * 2)
    assert materials.calls == [('current', (directory.absolute(),), 'development')
                               for directory in (materials.directory, other)]


def test_uncacheable_material_does_not_disable_other_receipts(materials, tmp_path, monkeypatch):
    from shutil import copytree

    other = tmp_path / 'uncacheable-generator'
    copytree(materials.directory, other)
    original = validation.dependencies

    def dependencies(data_ref, directories):
        if other in directories:
            return None
        return original(data_ref, directories)

    monkeypatch.setattr(validation, 'dependencies', dependencies)
    with validation.verified_materials():
        validation.require_materials('current', [materials.directory, other])
        validation.require_materials('current', [materials.directory, other])
    with validation.verified_materials():
        validation.require_materials('current', [other, materials.directory])
    assert materials.calls.count(('current', (materials.directory.absolute(),), 'development')) == 1
    assert materials.calls.count(('current', (other.absolute(),), 'development')) == 3


def test_reused_material_in_different_combination_still_checks_changes(materials, tmp_path):
    from shutil import copytree

    other = tmp_path / 'other-generator'
    copytree(materials.directory, other)
    with validation.verified_materials():
        validation.require_materials('current', [materials.directory, other])
        (other / 'prompt.md').write_text('changed')
        with pytest.raises(ConfigError):
            validation.require_materials('current', [other, materials.directory])
    assert len(materials.calls) == 2


def test_combination_does_not_hide_failed_asset_validation(materials, tmp_path, monkeypatch):
    from shutil import copytree

    other = tmp_path / 'invalid-generator'
    copytree(materials.directory, other)
    original = validation.require_materials

    def full(data_ref, directories, role='development'):
        if other in directories:
            raise ConfigError('invalid provenance')
        return original(data_ref, directories, role)

    monkeypatch.setattr(validation, 'require_materials', full)
    with validation.verified_materials(), pytest.raises(ConfigError, match='invalid provenance'):
        validation.require_materials('current', [materials.directory, other])
    with validation.verified_materials():
        validation.require_materials('current', [materials.directory])
    assert len(materials.calls) == 1
    receipt_file(tmp_path)


@pytest.mark.parametrize('invalid', ['corrupt', 'symlink'])
def test_invalid_receipt_fails_closed(materials, tmp_path, invalid):
    with validation.verified_materials():
        validation.require_materials('current', [materials.directory])
    path = receipt_file(tmp_path)
    if invalid == 'corrupt':
        path.write_text('{}')
    else:
        target = path.with_suffix('.saved')
        path.rename(target)
        path.symlink_to(target)
    with validation.verified_materials(), pytest.raises(ConfigError, match='材料核验缓存'):
        validation.require_materials('current', [materials.directory])
    assert len(materials.calls) == 1


@pytest.mark.parametrize('changed', ['material', 'data'])
def test_changed_dependencies_require_revalidation(materials, tmp_path, changed):
    with validation.verified_materials():
        validation.require_materials('current', [materials.directory])
    paths = {'material': materials.directory / 'prompt.md',
             'data': materials.data / 'current' / 'manifest.json'}
    paths[changed].write_text('changed')
    with validation.verified_materials():
        # 变化依赖 → 收据不匹配，重新全量核验并发布新收据（不 fail-closed）。
        validation.require_materials('current', [materials.directory])
    assert len(materials.calls) == 2
    receipt_file(tmp_path)  # 新收据已发布


def test_failed_full_validation_does_not_publish_receipt(materials, tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise ConfigError('invalid provenance')

    monkeypatch.setattr(validation, 'require_materials', fail)
    with validation.verified_materials(), pytest.raises(ConfigError, match='invalid provenance'):
        validation.require_materials('current', [materials.directory])
    assert not list((tmp_path / '.cache' / 'material-validation').glob('*.json'))


def test_receipt_key_is_scoped_by_data_role_and_directories(materials, tmp_path):
    with validation.verified_materials():
        validation.require_materials('current', [materials.directory])
        validation.require_materials('current', [materials.directory], 'fixed_test')
        validation.require_materials('original', [materials.directory])
    # 三个 (data_ref, role/directories) 组合各自独立收据。
    assert len(list((tmp_path / '.cache' / 'material-validation').glob('*.json'))) == 3
    assert len(materials.calls) == 3


def test_receipt_with_removed_ranker_paths_requires_full_validation(tmp_path, monkeypatch):
    import hashlib
    from src.generator.fewshot import provenance
    from src.generator.fewshot.runtime_layout import LEGACY_PREFIX
    from src.iteration.materials.seals import RunSeal
    key = {'mode': validation.MODE}
    ranker_key = ('model', 'data', 'digest')
    seal = RunSeal()
    missing = str(tmp_path / LEGACY_PREFIX / 'features.py')
    payload = dict(key=key, seal=validation.seal_record(seal), environment={},
        cache_rows=[], rankers=[dict(key=ranker_key, stamps={missing: [1, 2, 3]})], audit={})
    path = tmp_path / 'receipt.json'
    path.write_text(json.dumps(dict(payload=payload,
        sha256=hashlib.sha256(validation.canonical(payload).encode()).hexdigest())))
    monkeypatch.setattr(provenance, '_verified', {})
    monkeypatch.setattr(validation, 'check_stamps', lambda stamps: pytest.fail('do not drop missing stamps and reuse'))
    assert validation.read_receipt(path, key, seal, [ranker_key], {}, lambda rows: None) is None
    assert provenance._verified == {}


@pytest.mark.parametrize('helper', (
    'report', 'dataset', 'labels', 'samples', 'runtime_sources',
    'action_comparison', 'concern_comparison', 'architecture_comparison',
    'identity_comparison', 'comparison', 'discovery', 'neural_sweep',
    'neural_models', 'optimization', 'logistic',
))
def test_changed_reconstruction_helper_blocks_persisted_receipt_reuse(tmp_path, monkeypatch, helper):
    from src.data.history.sources import stamp
    from src.generator.fewshot import provenance
    from src.generator.fewshot.runtime_layout import execution_files, PREFIX
    from src.iteration.materials.seals import RunSeal
    paths = execution_files(tmp_path)
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('sealed')
    ranker_key = ('model', 'data', 'digest')
    record = ({path: stamp(path) for path in paths}, {'verified': True})
    monkeypatch.setattr(provenance, '_verified', {ranker_key: record})
    seal = RunSeal()
    key = {'mode': validation.MODE}
    receipt = tmp_path / 'receipt.json'
    validation.write_receipt(receipt, key, seal, [ranker_key], {}, {}, {})
    provenance._verified.clear()
    assert validation.read_receipt(receipt, key, seal, [ranker_key], {}, lambda rows: None) is not None
    assert provenance._verified == {ranker_key: record}
    provenance._verified.clear()
    (tmp_path / PREFIX / 'training' / (helper + '.py')).write_text('changed')
    assert validation.read_receipt(receipt, key, seal, [ranker_key], {}, lambda rows: None) is None
    assert provenance._verified == {}


@pytest.fixture
def ranker_materials(materials, tmp_path, monkeypatch):
    from src.data.history.sources import stamp
    from src.generator.fewshot import provenance

    source = tmp_path / 'ranker-input.json'
    source.write_text('original')
    ranker_key = ('model', 'data', 'digest')
    monkeypatch.setattr(provenance, '_verified', {})
    original_dependencies = validation.dependencies
    original_full = validation.require_materials

    def dependencies(data_ref, directories):
        data, rankers, files, packages = original_dependencies(data_ref, directories)
        return data, [*rankers, ranker_key], files, packages

    def full(*args, **kwargs):
        result = original_full(*args, **kwargs)
        provenance._verified[ranker_key] = ({source: stamp(source)}, {'verified': True})
        return result

    monkeypatch.setattr(validation, 'dependencies', dependencies)
    monkeypatch.setattr(validation, 'require_materials', full)
    with validation.verified_materials():
        validation.require_materials('current', [materials.directory])
    return source

@pytest.mark.parametrize('valid', [True, False])
def test_stale_ranker_receipt_requires_successful_full_validation(
        materials, ranker_materials, tmp_path, monkeypatch, valid):
    source = ranker_materials
    path = receipt_file(tmp_path)
    previous = path.read_bytes()
    source.write_text('changed')
    if not valid:
        def fail(*args, **kwargs):
            materials.calls.append('rejected')
            raise ConfigError('invalid ranker provenance')
        monkeypatch.setattr(validation, 'require_materials', fail)
        with validation.verified_materials(), pytest.raises(ConfigError, match='invalid ranker provenance'):
            validation.require_materials('current', [materials.directory])
        assert path.read_bytes() == previous
    else:
        with validation.verified_materials():
            assert validation.require_materials('current', [materials.directory])['promotion_eligible']
        assert path.read_bytes() != previous
        with validation.verified_materials():
            assert validation.require_materials('current', [materials.directory])['promotion_eligible']
    assert len(materials.calls) == 2


@pytest.mark.parametrize('changed', ['restore', 'reuse'])
def test_ranker_changes_during_validation_still_fail_closed(
        materials, ranker_materials, monkeypatch, changed):
    if changed == 'restore':
        original = validation.restore_ranker_record

        def restore(item):
            record = original(item)
            ranker_materials.write_text('changed during restore')
            return record

        monkeypatch.setattr(validation, 'restore_ranker_record', restore)
        with validation.verified_materials(), pytest.raises(ConfigError, match='Ranker 依赖变化'):
            validation.require_materials('current', [materials.directory])
    else:
        with validation.verified_materials():
            validation.require_materials('current', [materials.directory])
            ranker_materials.write_text('changed during reuse')
            with pytest.raises(ConfigError, match='Ranker 依赖变化'):
                validation.require_materials('current', [materials.directory])
    assert len(materials.calls) == 1


def input_materials(tmp_path, monkeypatch, evidence_count=1):
    from src.iteration import runtime
    data = tmp_path / 'data-input'
    model = tmp_path / 'model-input'
    data.mkdir()
    model.mkdir()
    (data / 'messages.jsonl').write_text('frozen data')
    (model / 'model.json').write_text('frozen model')
    evidence = [tmp_path / f'evidence-{index}.json' for index in range(evidence_count)]
    for path in evidence:
        path.write_text('historical proof')
    (model / 'learning.json').write_text(json.dumps({
        'evidence_files': {str(path): 'bound digest' for path in evidence}}))
    monkeypatch.setattr(runtime, 'evidence_path', lambda path, digest: Path(path))
    return SimpleNamespace(data=data, model=model, evidence=evidence)


@pytest.mark.parametrize('evidence_count', [0, 64])
def test_runtime_inputs_work_does_not_grow_with_provenance(tmp_path, monkeypatch, evidence_count):
    from src.data.history import sources
    inputs = input_materials(tmp_path, monkeypatch, evidence_count)
    full = RunSeal([inputs.data, inputs.model], [inputs.model / 'model.json'])
    full.check()
    original_stamp, calls = sources.stamp, []

    def record_stamp(path):
        calls.append(path)
        return original_stamp(path)

    monkeypatch.setattr(sources, 'stamp', record_stamp)
    watch = runtime_inputs(full)
    assert calls == []
    expected = {inputs.data / 'messages.jsonl', inputs.model / 'model.json', inputs.model / 'learning.json'}
    assert set(watch.files) == expected
    monkeypatch.setattr(Path, 'rglob', lambda *args: pytest.fail('runtime must not enumerate directories'))
    watch.check()
    watch.check()
    assert len(calls) == 2 * len(expected)
    assert set(calls) == expected


def test_runtime_inputs_exclude_historical_proof_but_entry_seal_keeps_it(tmp_path, monkeypatch):
    inputs = input_materials(tmp_path, monkeypatch)
    full = MaterialSeal(inputs.model)
    full.check()
    watch = runtime_inputs(full)
    inputs.evidence[0].write_text('historical proof changed')
    watch.check()
    with pytest.raises(ConfigError, match='学习证据变化'):
        full.check()


@pytest.mark.parametrize('directory', ['data', 'model'])
@pytest.mark.parametrize('change', ['write', 'delete', 'symlink'])
def test_runtime_inputs_reject_changed_direct_files(tmp_path, monkeypatch, directory, change):
    inputs = input_materials(tmp_path, monkeypatch)
    full = RunSeal([inputs.data, inputs.model])
    full.check()
    watch = runtime_inputs(full)
    path = inputs.data / 'messages.jsonl' if directory == 'data' else inputs.model / 'model.json'
    if change == 'write':
        path.write_text('changed direct input')
    elif change == 'delete':
        path.unlink()
    else:
        target = tmp_path / 'replacement'
        target.write_bytes(path.read_bytes())
        path.unlink()
        path.symlink_to(target)
    with pytest.raises(ConfigError):
        watch.check()


def test_entry_seal_rejects_missing_proof(tmp_path, monkeypatch):
    inputs = input_materials(tmp_path, monkeypatch)
    inputs.evidence[0].unlink()
    with pytest.raises(ConfigError, match='来源缺失'):
        MaterialSeal(inputs.model)


def test_runtime_inputs_support_independently_loaded_archive(tmp_path):
    from src.data.history.sources import stamp
    from src.iteration.pack_transport import load_external_module
    from src.iteration.materials import seals
    path = tmp_path / 'input.json'
    path.write_text('frozen')
    archived = load_external_module('_test_archived_input_seals', Path(seals.__file__))
    original = archived.InputSeal({path: stamp(path)})
    original.generation_permits = {'case': object()}
    watch = runtime_inputs(original)
    assert isinstance(watch, InputSeal)
    assert watch.files == original.files
    assert watch.generation_permits is original.generation_permits
    watch.check()
    assert runtime_inputs(watch) is watch
    path.write_text('changed input')
    with pytest.raises(ConfigError):
        watch.check()


def test_runtime_inputs_reject_conflicting_captured_stamps(tmp_path):
    from src.data.history.sources import stamp
    path = tmp_path / 'model.json'
    path.write_text('frozen')
    full = SimpleNamespace(files={path: ('old stamp',)}, materials=[
        SimpleNamespace(directory=tmp_path, stamps={'model.json': stamp(path)})])
    with pytest.raises(ConfigError):
        runtime_inputs(full)


@pytest.mark.parametrize('during_verification', [False, True])
def test_execution_seal_keeps_entry_verification_and_returns_direct_watch(tmp_path, monkeypatch, during_verification):
    from src.iteration import gates, runtime
    inputs = input_materials(tmp_path, monkeypatch)
    monkeypatch.setattr(versions, 'PRIVATE', tmp_path)
    monkeypatch.setattr(versions, 'data_version_dir', lambda ref: inputs.data)
    monkeypatch.setattr(runtime, 'require_current', lambda directory: [])
    monkeypatch.setattr(gates, 'judge_templates', lambda spec: [])
    calls = []

    def verify(spec):
        calls.append(spec)
        if during_verification:
            inputs.evidence[0].write_text('proof changed during validation')

    monkeypatch.setattr(validation, 'verify', verify)
    spec = dict(id='experiment', data_ref='data', kind='gen_eval',
                learning_snapshot={'materials': [str(inputs.model)]})
    if during_verification:
        with pytest.raises(ConfigError, match='学习证据变化'):
            validation.execution_seal(spec)
    else:
        watch = validation.execution_seal(spec)
        assert isinstance(watch, InputSeal)
        watch.check()
        (inputs.data / 'messages.jsonl').write_text('changed data')
        with pytest.raises(ConfigError, match='冻结输入变化'):
            watch.check()
    assert calls == [spec]


def test_generation_verifies_role_before_returning_direct_watch(tmp_path, monkeypatch):
    from src.data.history import sources
    inputs = input_materials(tmp_path, monkeypatch)
    case = {'case_id': 'allowed'}
    roles = []

    def role(name):
        roles.append(name)
        return [case]

    monkeypatch.setattr(versions, 'data_version_dir', lambda ref: inputs.data)
    monkeypatch.setattr(versions, 'generator_dir', lambda ref: inputs.model)
    monkeypatch.setattr(sources, 'load', lambda directory: SimpleNamespace(role=role))
    frozen = {'role': 'development'}
    monkeypatch.setattr(validation, 'snapshot', lambda *args: frozen)
    monkeypatch.setattr(validation, 'same_materials', lambda expected, actual: expected == actual)
    spec = dict(data_ref='data', generator_ref='generator', dataset='development', learning_snapshot=frozen)
    watch = validation.verify_generation(spec, [case])
    assert isinstance(watch, InputSeal)
    watch.check()
    with pytest.raises(ConfigError, match='不属于冻结'):
        validation.verify_generation(spec, [{'case_id': 'unapproved'}])
    assert roles == ['judge_development', 'judge_development']


def test_archive_transport_converts_only_after_success_and_restores(tmp_path, monkeypatch):
    from src.iteration.pack_transport import runtime_inputs_transport
    inputs = input_materials(tmp_path, monkeypatch)
    events = []

    def entry():
        full = RunSeal([inputs.data, inputs.model])
        full.check()
        events.append('verified')
        return full

    class Model:
        def __init__(self, fail=False):
            self._material_seal = entry()
            if fail:
                raise ConfigError('initialization rejected')

    original_init = Model.__init__
    archive = SimpleNamespace(execution_seal=entry, verify_generation=entry)
    with pytest.raises(RuntimeError, match='stop transport'):
        with runtime_inputs_transport(archive, runtime_inputs, Model):
            for make in (archive.execution_seal, archive.verify_generation):
                assert isinstance(make(), InputSeal)
            model = Model()
            assert isinstance(model._material_seal, InputSeal)
            model._material_seal.check()
            with pytest.raises(ConfigError, match='initialization rejected'):
                Model(fail=True)
            raise RuntimeError('stop transport')
    assert events == ['verified'] * 4
    assert archive.execution_seal is archive.verify_generation is entry
    assert Model.__init__ is original_init


def test_judge_factory_converts_after_initialization(tmp_path, monkeypatch):
    from src.judge import judge as factory
    inputs = input_materials(tmp_path, monkeypatch)
    full = MaterialSeal(inputs.model)
    full.check()
    model = SimpleNamespace(_material_seal=full)
    monkeypatch.setattr(factory, '_build_judge', lambda settings, info: model)
    assert factory.build_judge({}, {}) is model
    assert isinstance(model._material_seal, InputSeal)
    model._material_seal.check()


@pytest.mark.parametrize('has_ownership_alias', [False, True])
def test_modern_judge_transport_preserves_entry_and_bounds_runtime_checks(
        tmp_path, monkeypatch, has_ownership_alias):
    from contextlib import contextmanager
    from src.data.history import sources
    from src.infrastructure import tracing
    from src.iteration import pack_transport, runtime
    from src.iteration.pack_transport import install_modern_judge_input_transport
    from src.iteration.transport_profile import TransportProfile
    from src.judge.corrected import CorrectedJudge

    original_evidence_path = runtime.evidence_path
    inputs = input_materials(tmp_path, monkeypatch)
    evidence = inputs.evidence[0]
    expected = sha256_file(evidence)
    inputs.model.joinpath('learning.json').write_text(json.dumps({
        'evidence_files': {str(evidence): expected}}))
    monkeypatch.setattr(runtime, 'evidence_path', original_evidence_path)
    reads = []

    def read(path):
        reads.append(path)
        return sha256_file(path)

    monkeypatch.setattr(runtime, 'sha256_file', read)
    original_stamp = sources.stamp
    original_step = tracing.step
    original_run_check = RunSeal.check
    original_material_check = MaterialSeal.check
    original_judge_check = CorrectedJudge._check_sources
    original_judge_operation = CorrectedJudge.is_ai
    entries = []

    def entry():
        seal = RunSeal([inputs.data, inputs.model])
        seal.check()
        entries.append('verified')
        return seal

    def initialize(self):
        self._material_seal = entry()

    @contextmanager
    def instrument(profile, package):
        yield

    monkeypatch.setattr(validation, 'execution_seal', entry)
    monkeypatch.setattr(validation, 'verify_generation', entry)
    monkeypatch.setattr(CorrectedJudge, '__init__', initialize)
    ownership_path = ROOT / 'src/judge/ownership.py'
    original_is_file = Path.is_file
    original_import_module = pack_transport.importlib.import_module
    imported_modules = []

    def is_file(path):
        if path == ownership_path:
            return has_ownership_alias
        return original_is_file(path)

    def import_module(name, package=None):
        if name == 'src.iteration.shares':
            imported_modules.append(name)
        if name == 'src.judge.ownership':
            imported_modules.append(name)
            return SimpleNamespace()
        return original_import_module(name, package)

    monkeypatch.setattr(Path, 'is_file', is_file)
    monkeypatch.setattr(pack_transport.importlib, 'import_module', import_module)
    driver = SimpleNamespace(__file__=validation.__file__, fewshot_profile_instrument=instrument)
    install_modern_judge_input_transport(ROOT, tmp_path, driver)
    assert imported_modules == ['src.iteration.shares',
                                *(['src.judge.ownership'] if has_ownership_alias else [])]
    profile = TransportProfile(tmp_path / 'profile.json', {})
    with pytest.raises(RuntimeError, match='stop transport'):
        with driver.fewshot_profile_instrument(profile, None):
            watches = [validation.execution_seal(), validation.verify_generation(),
                       CorrectedJudge()._material_seal]
            assert reads == [evidence]
            assert runtime.evidence_path(str(evidence), expected) == evidence
            assert reads == [evidence]
            evidence.write_text('changed historical proof')
            with pytest.raises(ConfigError, match='frozen input changed'):
                runtime.evidence_path(str(evidence), expected)
            assert reads == [evidence, evidence]
            with monkeypatch.context() as checks:
                checks.setattr(Path, 'rglob', lambda *args: pytest.fail('runtime must not enumerate provenance'))
                for watch in watches:
                    assert type(watch).__name__ == 'InputSeal'
                    watch.check()
                inputs.model.joinpath('model.json').write_text('changed direct input')
                with pytest.raises(ConfigError, match='冻结输入变化'):
                    watches[-1].check()
            raise RuntimeError('stop transport')
    assert entries == ['verified'] * 3
    assert validation.execution_seal is validation.verify_generation is entry
    assert CorrectedJudge.__init__ is initialize
    assert runtime.sha256_file is read
    assert sources.stamp is original_stamp
    assert tracing.step is original_step
    assert RunSeal.check is original_run_check
    assert MaterialSeal.check is original_material_check
    assert CorrectedJudge._check_sources is original_judge_check
    assert CorrectedJudge.is_ai is original_judge_operation
    assert profile.metrics['runtime_input_check']['count'] == 4
    assert profile.metrics['evidence_digest_full']['count'] == 2
    assert profile.metrics['evidence_digest_reused']['count'] == 3
    receipt = json.loads(next((tmp_path / 'runtime_input_transport_overrides').glob('*.json')).read_text())
    assert receipt['runtime_ref'] == ROOT.name
    assert receipt['runtime_input_seals_sha256'] == sha256_file(ROOT / 'src/iteration/materials/seals.py')
    assert receipt['evidence_watch_policy'] == 'full_provenance_at_entry_direct_inputs_at_effect_boundaries_v4'


def test_training_features_uses_direct_watch_after_reconstruction(tmp_path, monkeypatch):
    from src.iteration import training_operations
    inputs = input_materials(tmp_path, monkeypatch)
    full = RunSeal([inputs.data, inputs.model])
    full.check()
    directory = tmp_path / 'training'
    directory.mkdir()
    monkeypatch.setattr(training_operations, 'checkpoint', lambda *args: {'entries': {}})
    monkeypatch.setattr(validation, 'verify_training', lambda *args: full)

    def run_pending(directory, phase, rows, pending, value, path, execute, seal, workers):
        assert isinstance(seal, InputSeal)
        monkeypatch.setattr(Path, 'rglob', lambda *args: pytest.fail('training must not enumerate provenance'))
        seal.check()
        return True

    monkeypatch.setattr(training_operations, '_run_pending', run_pending)
    assert training_operations.train_features(directory, {'feature_config': {}}, [], 1, 0)


def test_saved_draw_replay_uses_direct_watch(tmp_path, monkeypatch):
    from src.iteration import draw_replay
    inputs = input_materials(tmp_path, monkeypatch)
    frozen = {'path': str(tmp_path / 'manifest.json'), 'sha256': 'bound'}
    monkeypatch.setattr(draw_replay, 'sha256_file', lambda path: 'bound')
    monkeypatch.setattr(draw_replay, 'manifest', lambda *args: (frozen, {}))
    monkeypatch.setattr(draw_replay, 'source_info', lambda manifest: {'dir': inputs.model})
    case = {'case_id': 'allowed'}
    replay = draw_replay.SavedDrawReplay(frozen, {'rows': [case]}, {}, {})
    assert isinstance(replay.source_seal, InputSeal)
    replay.memo[('allowed', 0)] = {'verified_draw': True}
    monkeypatch.setattr(Path, 'rglob', lambda *args: pytest.fail('replay must not enumerate provenance'))
    assert replay.get(case, 0, None) == {'verified_draw': True}
