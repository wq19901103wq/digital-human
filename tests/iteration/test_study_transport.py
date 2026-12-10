"""Creation in a training archive must retain the original binding and gates."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from src.iteration import study_transport as transport


def test_training_plan_must_bind_the_selected_parent(tmp_path):
    plan = tmp_path / 'plan.json'
    plan.write_text(json.dumps({'source_study': 'parent'}))
    options = dict(name='supplement', plan=str(plan))
    assert transport.command_arguments('parent', 'train', options) == (
        'iterate_branches.py', ['train', '--name', 'supplement', '--plan', str(plan)])
    with pytest.raises(ValueError, match='source study'):
        transport.command_arguments('other', 'train', options)
    with pytest.raises(ValueError, match='absolute'):
        transport.command_arguments('parent', 'train', dict(name='supplement', plan='plan.json'))


@pytest.mark.parametrize('action,options', [
    ('worker', {}), ('publish', {'data': 'd-0001', 'override': 'changed'}),
    ('compare', {'pack': 'p', 'candidate': 'j', 'workers': 2}),
    ('compare', {'pack': 'p', 'candidate': 'j', 'workers': 2, 'timeout_seconds': 360, 'baseline': 'j0'}),
    ('build', {'candidate': 'j', 'workers': 2, 'sample': 10}),
    ('training-report', {'output': '/analysis/report', 'skip_verification': True}),
])
def test_route_has_no_arbitrary_command_or_scoring_override(action, options):
    with pytest.raises(ValueError):
        transport.command_arguments('study', action, options)


def test_fixed_build_always_reuses_original_and_does_not_draw_new_cases():
    assert transport.command_arguments('s', 'build', dict(candidate='j-0002', workers=2)) == (
        'evaluate_judge.py', ['build', '--kind', 'validation', '--reuse-original-fixed',
                              '--candidate', 'j-0002', '--workers', '2'])


def test_training_report_rejects_relative_output():
    with pytest.raises(ValueError, match='absolute output'):
        transport.command_arguments('study', 'training-report', {'output': 'report'})


def test_completion_binds_plan_candidate_and_explicit_settings(tmp_path):
    plan = tmp_path / 'continuation-plan.json'
    settings = tmp_path / 'settings.yaml'
    settings.write_text('evaluation: {}')
    plan.write_text(json.dumps(dict(study='sol', candidate='j-0050', settings_file=str(settings))))
    options = dict(plan=str(plan), candidate='j-0050', settings_file=str(settings))
    assert transport.command_arguments('sol', 'complete-study', options) == (
        'evaluate_judge.py', ['complete-study', '--plan', str(plan)])
    assert transport.settings_file(tmp_path, 'complete-study', options) == settings
    with pytest.raises(ValueError, match='bind'):
        transport.command_arguments('luna', 'complete-study', options)
    with pytest.raises(ValueError, match='arguments'):
        transport.command_arguments('sol', 'complete-study', dict(options, workers=8))


def test_completion_is_loaded_with_archive_dependencies():
    from src.iteration import pack_transport, experiment
    module = pack_transport.load_external_module('src.iteration._study_evaluation',
        Path(transport.__file__).with_name('study_evaluation.py'))
    assert module.experiment is experiment


@pytest.mark.parametrize('kind', ['contribution', 'ownership', 'ownership_text', 'implicit_attribution', 'unsupported', 'continuation', 'clarification', 'repetition'])
def test_holdout_is_an_explicit_boolean_offline_option(kind):
    script, args = transport.command_arguments('study', 'training-report',
        {'output': '/analysis/report', f'{kind}_holdout': True})
    assert script == 'evaluate_judge.py' and args[-1] == f'--{kind.replace("_", "-")}-holdout'
    with pytest.raises(ValueError, match='boolean'):
        transport.command_arguments('study', 'training-report',
            {'output': '/analysis/report', f'{kind}_holdout': 'yes'})


@pytest.mark.parametrize('flags', [dict(contribution_holdout=True, ownership_holdout=True),
    dict(ownership_holdout=True, ownership_text_holdout=True),
    dict(implicit_attribution_holdout=True, ownership_holdout=True),
    dict(unsupported_holdout=True, implicit_attribution_holdout=True),
    dict(continuation_holdout=True, unsupported_holdout=True),
    dict(clarification_holdout=True, continuation_holdout=True),
    dict(repetition_holdout=True, clarification_holdout=True)])
def test_frozen_transport_rejects_two_simultaneous_holdout_comparisons(flags):
    with pytest.raises(ValueError, match='mutually exclusive'):
        transport.command_arguments('study', 'training-report',
            dict(output='/analysis/report', **flags))


@pytest.mark.parametrize('kind', ['contribution', 'ownership', 'ownership_text', 'implicit_attribution', 'unsupported', 'continuation', 'clarification', 'repetition'])
def test_holdout_helpers_load_under_the_frozen_transport_aliases(kind):
    from src.iteration import pack_transport
    root = Path(transport.__file__).parents[1]
    isolation = pack_transport.load_external_module('src.data._contribution_holdout_isolation',
        root / 'data/judge_holdout.py')
    crosses = pack_transport.load_external_module(f'src.judge.features._{kind}_crosses',
        root / f'judge/features/{kind}_crosses.py')
    assert callable(isolation.chat_holdout)
    assert callable(crosses.option_additions)


def test_depth_report_transport_preserves_the_single_recipe_change():
    assert transport.command_arguments('study', 'training-report',
        dict(output='/analysis/report', candidate_max_depth=3)) == ('evaluate_judge.py',
        ['training-report', '--study', 'study', '--output', '/analysis/report',
         '--candidate-max-depth', '3'])


@pytest.mark.parametrize('flags', [dict(candidate_max_depth=0), dict(candidate_max_depth=True),
    dict(candidate_max_depth='3'), dict(candidate_max_depth=3, contribution_holdout=True),
    dict(candidate_max_depth=3, ownership_text_holdout=True),
    dict(candidate_max_depth=3, implicit_attribution_holdout=True),
    dict(candidate_max_depth=3, unsupported_holdout=True),
    dict(candidate_max_depth=3, continuation_holdout=True),
    dict(candidate_max_depth=3, clarification_holdout=True),
    dict(candidate_max_depth=3, repetition_holdout=True)])
def test_depth_report_transport_rejects_invalid_or_combined_changes(flags):
    with pytest.raises(ValueError):
        transport.command_arguments('study', 'training-report', dict(output='/analysis/report', **flags))


def test_training_report_imports_only_metrics_from_current_code():
    from src.iteration import citation_training, identity_ablation, pack_transport
    report = pack_transport.load_external_module('src.iteration._study_training_report',
                                                Path(transport.__file__).with_name('training_report.py'))
    # The name's package must resolve dependencies from the interpreter's
    # authenticated src package, rather than a second checkout's src tree.
    assert report.training is citation_training
    assert report.reporting is identity_ablation


def test_candidate_must_belong_to_selected_study(tmp_path, monkeypatch):
    from src.iteration import versions
    (tmp_path / 'source_judge.json').write_text(json.dumps({'study': 'parent'}))
    monkeypatch.setattr(versions, 'judge_dir', lambda ref: {'dir': tmp_path})
    transport.require_candidate_study('parent', 'compare', {'candidate': 'j-0002'})
    with pytest.raises(ValueError, match='belong'):
        transport.require_candidate_study('other', 'build', {'candidate': 'j-0002'})


def test_launch_is_a_new_interpreter_with_frozen_settings(tmp_path, monkeypatch):
    from src.iteration import pack_transport, runtime, versions
    private = tmp_path / 'instances' / 'example-agent'
    snapshot = private / 'runtimes' / 'archive'
    monkeypatch.setattr(versions, 'PRIVATE', private)
    verified = []
    monkeypatch.setattr(runtime, 'verify', lambda path: verified.append(path) or snapshot)
    monkeypatch.setattr(pack_transport, 'connection_env_file', lambda: '/connection.env')
    calls = []
    monkeypatch.setattr(transport.subprocess, 'call', lambda cmd, **kw: calls.append((cmd, kw)) or 75)
    assert transport.launch('study', 'publish', {'data': 'd-0001'}) == 75
    assert verified == [private / 'judge_training/study/runtime.json']
    command, kwargs = calls[0]
    assert command[:3] == [sys.executable, '-B', '-u']
    assert command[3] == str(Path(transport.__file__).resolve())
    assert kwargs['cwd'] == snapshot
    assert kwargs['env']['DH_SETTINGS_FILE'] == str(snapshot / 'settings.snapshot.yaml')
    assert kwargs['env']['DH_INSTANCES_ROOT'] == str(private.parent)
    assert kwargs['env']['DH_ENV_FILE'] == '/connection.env'


def test_explicit_settings_affect_only_new_comparison_protocol(tmp_path, monkeypatch):
    from src.infrastructure.config import load_settings
    from src.iteration.experiment import _protocol_snapshot
    settings = Path(__file__).parents[2] / 'config/settings-v8.yaml'
    options = dict(pack='p', candidate='j-0002', workers=2, timeout_seconds=360,
                   settings_file=str(settings))
    _, argv = transport.command_arguments('study', 'compare', options)
    assert '--settings-file' not in argv
    selected = transport.settings_file(tmp_path, 'compare', options)
    monkeypatch.setenv('DH_SETTINGS_FILE', str(selected))
    protocol = _protocol_snapshot(load_settings())
    assert protocol['flip_extra_rounds'] == 0
    assert protocol['formal_min_net_win_rate'] == .009
    assert protocol['fixed_entry_min_net_win_rate'] == .009
    assert transport.settings_file(tmp_path, 'publish', {}) == tmp_path / 'settings.snapshot.yaml'
    with pytest.raises(ValueError, match='absolute file'):
        transport.settings_file(tmp_path, 'compare', dict(settings_file='relative.yaml'))


def test_depth_publication_command_does_not_accept_other_recipe_parameters():
    options = dict(data='d-0001', name='depth3', candidate_max_depth=3)
    assert transport.command_arguments('study', 'publish-depth', options)[1] == [
        'prepare-depth-candidate', '--study', 'study', '--data', 'd-0001',
        '--name', 'depth3', '--candidate-max-depth', '3']
    with pytest.raises(ValueError):
        transport.command_arguments('study', 'publish-depth', {**options, 'learning_rate': .1})


@pytest.mark.parametrize('action,options', [
    ('publish', '{"data":"d-0001"}'),
    ('training-report', '{"output":"/analysis/report"}'),
])
def test_tampered_archive_is_rejected_before_import(tmp_path, action, options):
    marker = tmp_path / 'executed'
    original = 'raise RuntimeError("original snapshot")\n'
    manifest = {'files': {'src/__init__.py': hashlib.sha256(original.encode()).hexdigest()}}
    encoded = json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()
    snapshot = tmp_path / hashlib.sha256(encoded).hexdigest()
    (snapshot / 'src').mkdir(parents=True)
    (snapshot / 'manifest.json').write_text(json.dumps(manifest))
    (snapshot / 'src/__init__.py').write_text(f'from pathlib import Path\nPath({str(marker)!r}).touch()\n')
    result = subprocess.run([sys.executable, '-B', transport.__file__, '--snapshot', str(snapshot),
        '--instance', 'example-agent', '--study', 'study', '--action', action,
        '--options', options], capture_output=True, text=True)
    assert result.returncode != 0
    assert 'runtime source changed' in result.stderr
    assert not marker.exists()
