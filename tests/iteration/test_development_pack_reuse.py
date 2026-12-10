"""Rebind complete development replies only through an authenticated fixed-only refresh."""
from copy import deepcopy

import pytest

from src.infrastructure.config import ConfigError, sha256_file
from src.infrastructure.storage import read_json, write_json
from src.iteration import branch_packs, datasets, generation_reuse as reuse, versions
from src.iteration.materials import validation
from src.iteration.materials.seals import RunSeal


@pytest.fixture
def frozen_pack(tmp_path, monkeypatch):
    monkeypatch.setattr(versions, 'PRIVATE', tmp_path)
    monkeypatch.setattr(versions, 'DATA_ROOT', tmp_path / 'data')
    cases = [dict(case_id=str(i), context=['history'], human_reply=['human']) for i in range(2)]
    import json
    for ref in ('d-1', 'd-2'):
        directory = tmp_path / 'data' / ref
        directory.mkdir(parents=True)
        path = directory / 'judge_dev_pool.jsonl'
        path.write_text(''.join(json.dumps(case) + '\n' for case in cases))
        write_json(directory / 'manifest.json', {'id': ref})
        write_json(directory / 'purposes.json', {'roles': {'judge_development': {
            'file': path.name, 'sha256': sha256_file(path), 'total': len(cases)}}})
    source_recipe = dict(kind='history_gbdt_training', data_ref='d-1', dataset='development',
                         generator_ref='g-1', inputs={'old': 'frozen'})
    rows = [dict(case, ai_replies=['saved ' + case['case_id']]) for case in cases]
    pack = dict(data_ref='d-1', c0_gen_version='g-1', rows=rows,
                generation_proof=validation.pack_proof(source_recipe, rows))
    path = tmp_path / 'judge_eval' / 'old' / 'pack.json'
    write_json(path, pack)
    calls = []
    def verify_generation(spec, selected):
        assert spec == source_recipe and selected == cases
        calls.append('source proof')
        return RunSeal()
    monkeypatch.setattr(validation, 'verify_generation', verify_generation)
    # The fixed-only ancestry authenticator has separate real-data regression coverage.
    def compatible(parent, child, *, required=False):
        assert required and (parent, child) == ('d-1', 'd-2')
        calls.append('fixed-only ancestry')
        return True
    monkeypatch.setattr(datasets, 'fixed_refresh_compatible', compatible)
    recipe = dict(kind='judge_pack', data_ref='d-2', generator_ref='g-1',
                  dataset='development', purpose='judge_development')
    return recipe, cases, pack, path, calls


def test_reuses_every_reply_in_order_and_authenticates_source(frozen_pack):
    recipe, cases, pack, path, calls = frozen_pack
    before = path.read_bytes()
    recipe['generation_reuse'] = reuse.prepare_pack(recipe, cases, 'old')
    restored, files = reuse.load(recipe, cases)
    assert list(restored) == [case['case_id'] for case in cases]
    assert [row['result']['replies'] for row in restored.values()] == [r['ai_replies'] for r in pack['rows']]
    assert files == [path] and path.read_bytes() == before
    assert calls == ['source proof', 'fixed-only ancestry'] * 2
    reuse.verify_rows(recipe, cases, pack['rows'])
    changed = deepcopy(pack['rows'])
    changed[0]['ai_replies'] = ['changed']
    with pytest.raises(ConfigError, match='复用回复被替换'):
        reuse.verify_rows(recipe, cases, changed)


@pytest.mark.parametrize('damage', ['generator', 'dataset', 'purpose', 'kind', 'order', 'subset',
                                   'answer', 'target_list', 'proof', 'unrelated_data', 'source_changed'])
def test_rejects_changed_conditions_or_unproven_source(frozen_pack, monkeypatch, damage):
    recipe, cases, pack, path, _ = frozen_pack
    if damage in ('generator', 'dataset', 'purpose', 'kind'):
        recipe[{'generator': 'generator_ref'}.get(damage, damage)] = 'different'
    elif damage == 'order':
        cases = list(reversed(cases))
    elif damage == 'subset':
        cases = cases[:1]
    elif damage == 'answer':
        cases = deepcopy(cases)
        cases[0]['human_reply'] = ['changed']
    elif damage == 'target_list':
        target = versions.DATA_ROOT / 'd-2' / 'judge_dev_pool.jsonl'
        target.write_text('')
    elif damage == 'proof':
        pack['generation_proof']['rows_sha256'] = 'changed'
        write_json(path, pack)
    elif damage == 'unrelated_data':
        def reject(*args, **kwargs):
            raise ConfigError('not a fixed-only child')
        monkeypatch.setattr(datasets, 'fixed_refresh_compatible', reject)
    else:
        recipe['generation_reuse'] = reuse.prepare_pack(recipe, cases, 'old')
        path.write_text(path.read_text() + ' ')
        with pytest.raises(ConfigError, match='来源回复包变化'):
            reuse.load(recipe, cases)
        return
    with pytest.raises(ConfigError):
        reuse.prepare_pack(recipe, cases, 'old')


@pytest.mark.parametrize('kwargs', [dict(kind='validation', reuse_pack='old'),
                                   dict(reuse_generations='exp', reuse_pack='old')])
def test_builder_rejects_ambiguous_reuse(monkeypatch, kwargs):
    monkeypatch.setattr(versions, 'load_pointers', lambda: {})
    with pytest.raises(ConfigError, match='开发回复包复用'):
        branch_packs.prepare_initial(**kwargs)
