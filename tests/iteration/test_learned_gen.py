"""The independent branch runner can reuse features without a preparation pass."""
from contextlib import nullcontext
import json
from unittest.mock import create_autospec

import pytest

from src.infrastructure.storage import write_json
from src.iteration import learned_gen
from src.iteration import experiment, versions
from src.infrastructure.config import ConfigError
from tests.iteration.test_branches import tree, isolated_legacy_provenance


@pytest.mark.parametrize('on_demand', [False, True])
def test_feature_mode_keeps_branch_progression_and_retry_resume(tmp_path, monkeypatch, on_demand):
    private = tmp_path / 'instance'
    output = tmp_path / 'run'
    write_json(private / 'branches/test/state.json', {'rounds': ['r-0001']})
    monkeypatch.setattr(learned_gen.versions, 'PRIVATE', private)
    monkeypatch.setattr(learned_gen, 'history_phase', lambda _: nullcontext())
    monkeypatch.setattr(learned_gen, 'prepare', lambda *a, **kw: 'g-candidate')
    advances = iter(['smoke', 'development', 'development', 'development_accepted'])
    phases = []

    def advance(name, *, waiting=None):
        assert name == 'test'
        phase = next(advances)
        phases.append(phase)
        return [] if phase == 'development_accepted' else [{'kind': 'experiment', 'id': phase}]

    monkeypatch.setattr(learned_gen.branches, 'advance', advance)
    monkeypatch.setattr(learned_gen.branches, 'round_of', lambda _: {'phase': phases[-1]})
    monkeypatch.setattr(learned_gen.experiment, 'load_experiment', lambda name: private / name)
    monkeypatch.setattr(learned_gen.experiment, 'spec_of', lambda _: {'candidate_ref': 'g-candidate'})
    monkeypatch.setattr(learned_gen.experiment, 'state_of', lambda _: {})
    prepared = []
    monkeypatch.setattr(learned_gen, 'precompute', lambda *a: prepared.append(a))
    launches = []
    codes = iter([0, 1, 0])

    def launch(directory, **kwargs):
        launches.append((directory, kwargs))
        return next(codes)

    monkeypatch.setattr(learned_gen.pack_transport, 'launch', launch)
    result = learned_gen.run(output, base='g-base', name='test', data='d-test',
                            candidate='g-candidate', workers=8, feature_workers=2,
                            features_on_demand=on_demand)
    assert result['status'] == 'development_accepted'
    assert result['features_on_demand'] is on_demand
    assert [path.name for path, _ in launches] == ['smoke', 'development', 'development']
    assert all(kw['workers'] == 8 and kw['seconds'] == 360 for _, kw in launches)
    assert len(prepared) == (0 if on_demand else 3)
    assert all(args[1:] == ('g-candidate', output.resolve(), 2) for args in prepared)


def test_cli_passes_on_demand_option(tmp_path, monkeypatch):
    from scripts import evaluate_learned_fewshot as cli
    monkeypatch.setattr(cli.sys, 'argv', ['evaluate_learned_fewshot.py', 'run',
        '--instance', 'example-agent', '--output', str(tmp_path), '--candidate', 'g-candidate',
        '--base', 'g-base', '--name', 'test', '--data', 'd-test', '--features-on-demand'])
    monkeypatch.setattr(cli.versions, 'switch_instance', lambda _: None)
    run = create_autospec(cli.learned_gen.run, return_value=None)
    monkeypatch.setattr(cli.learned_gen, 'run', run)
    cli.main()
    assert run.call_args.kwargs['features_on_demand'] is True


@pytest.mark.usefixtures('isolated_legacy_provenance')
def test_shared_identity_correction_pins_conditions_and_preserves_results(tree):
    source = experiment.create_gen_experiment('development', 'exclude role conflicts',
        overrides={'retriever': {'relation_conflict_policy': 'exclude_semantic_role_conflict_v6'}},
        exp_id='original')
    before = (source / 'spec.json').read_bytes()
    pointers = versions.load_pointers()
    spec = experiment.spec_of(source)
    corrected = experiment.create_identity_corrected_experiment('original', 'corrected', '小王')
    new = experiment.spec_of(corrected)
    assert (source / 'spec.json').read_bytes() == before
    assert versions.load_pointers() == pointers
    assert new['adoption_allowed'] is False
    for key in ('data_ref', 'judge_ref', 'protocol', 'config_diff', 'data_snapshot', 'record_contract'):
        assert new[key] == spec[key]
    for side in ('baseline_ref', 'candidate_ref'):
        old_cfg = versions.load_generator(spec[side])['config']
        new_cfg = versions.load_generator(new[side])['config']
        assert new_cfg == {**old_cfg, 'context_identity': 'named-self-v1', 'self_name': '小王'}
    checkpoint = corrected / 'traces/retained.txt'
    checkpoint.parent.mkdir()
    checkpoint.write_text('successful request')
    assert experiment.create_identity_corrected_experiment('original', 'corrected', '小王') == corrected
    assert checkpoint.read_text() == 'successful request'
    with pytest.raises(ConfigError, match='resume inputs'):
        experiment.create_identity_corrected_experiment('original', 'corrected', '小李')


@pytest.mark.usefixtures('isolated_legacy_provenance')
@pytest.mark.parametrize('change', ['judge', 'data', 'implementation'])
def test_identity_correction_rejects_changed_comparison_materials(tree, monkeypatch, change):
    source = experiment.create_gen_experiment('development', 'model change',
        overrides={'llm': {'model': 'm1'}}, exp_id='original')
    spec = experiment.spec_of(source)
    if change == 'judge':
        path = versions.judge_dir(spec['judge_ref'])['dir'] / 'prompt.md'
        path.chmod(0o644)
        path.write_text('changed judge')
    elif change == 'data':
        path = versions.data_version_dir(spec['data_ref']) / 'dev_pool.jsonl'
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]['context'][0]['text'] = '变更问题'
        path.write_text('\n'.join(json.dumps(row) for row in rows))
    else:
        original_materials = experiment.gates.materials
        def changed_materials(spec):
            result = original_materials(spec)
            result['implementation']['judge/judge.py'] = 'different'
            return result
        monkeypatch.setattr(experiment.gates, 'materials', changed_materials)
    with pytest.raises(ConfigError):
        experiment.create_identity_corrected_experiment('original', 'corrected', '小王')
    assert not (tree / 'experiments/corrected/spec.json').exists()


def test_corrected_runner_resumes_one_pinned_experiment_without_branch_advance(tmp_path, monkeypatch):
    output, directory = tmp_path / 'output', tmp_path / 'experiment'
    monkeypatch.setattr(learned_gen, 'history_phase', lambda _: nullcontext())
    monkeypatch.setattr(experiment, 'create_identity_corrected_experiment', lambda *a: directory)
    monkeypatch.setattr(experiment, 'load_experiment', lambda _: directory)
    monkeypatch.setattr(experiment, 'spec_of', lambda _: {'baseline_ref': 'g-a', 'candidate_ref': 'g-b'})
    launches = []
    monkeypatch.setattr(experiment, 'state_of', lambda _: {
        'status': 'finished' if len(launches) >= 2 else 'running'})
    def launch(path, **kw):
        launches.append(path)
        return 1 if len(launches) == 1 else 0
    monkeypatch.setattr(learned_gen.pack_transport, 'launch', launch)
    monkeypatch.setattr(learned_gen.branches, 'advance', lambda *a: pytest.fail('must not rebase'))
    for _ in range(2):
        result = learned_gen.run_identity_corrected(output, identity_source='original',
            self_name='小王', name='corrected')
        assert result['status'] == 'finished'
    assert launches == [directory, directory]


def test_cli_routes_shared_identity_correction(tmp_path, monkeypatch):
    from scripts import evaluate_learned_fewshot as cli
    monkeypatch.setattr(cli.sys, 'argv', ['evaluate_learned_fewshot.py', 'run',
        '--instance', 'example-agent', '--output', str(tmp_path), '--identity-source', 'original',
        '--name', 'corrected', '--self-name', '小王'])
    monkeypatch.setattr(cli.versions, 'switch_instance', lambda _: None)
    calls = []
    monkeypatch.setattr(cli.learned_gen, 'run_identity_corrected', lambda *a, **kw: calls.append(kw))
    cli.main()
    assert calls[0]['identity_source'] == 'original' and calls[0]['self_name'] == '小王'
