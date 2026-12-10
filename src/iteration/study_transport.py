"""Run study-bound commands in their authenticated training archive.

This bootstrap deliberately imports only the standard library until the archive
has been authenticated. It does not relax feature-channel or material bindings.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import importlib.util
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import uuid
from unittest.mock import patch


def command_arguments(study, action, options):
    fields = {
        'train': ({'name', 'plan'}, set()),
        'publish': ({'data'}, set()),
        'publish-depth': ({'data', 'name', 'candidate_max_depth'}, set()),
        'compare': ({'pack', 'candidate', 'workers', 'timeout_seconds'},
                    {'change', 'time_slice_seconds', 'preflight_cases', 'settings_file'}),
        'build': ({'candidate', 'workers'}, set()),
        'complete-study': ({'plan', 'candidate', 'settings_file'}, set()),
        'training-report': ({'output'}, {'contribution_holdout', 'ownership_holdout',
                                       'ownership_text_holdout', 'candidate_max_depth',
                                       'implicit_attribution_holdout', 'unsupported_holdout',
                                       'continuation_holdout', 'clarification_holdout', 'repetition_holdout',
                                       'self_continuation_holdout', 'self_continuation_targets'}),
    }
    if action not in fields or not isinstance(options, dict):
        raise ValueError('unsupported frozen study command')
    required, optional = fields[action]
    if not required <= options.keys() or options.keys() - required - optional:
        raise ValueError('invalid frozen study command arguments')
    if action == 'train':
        path = Path(options['plan'])
        if not path.is_absolute():
            raise ValueError('frozen training plan must use an absolute path')
        proposal = json.loads(path.read_text())
        if proposal.get('source_study') != study:
            raise ValueError('training plan must bind the selected source study')
        return 'iterate_branches.py', ['train', '--name', options['name'], '--plan', str(path)]
    if action == 'complete-study':
        path = Path(options['plan'])
        if not path.is_absolute():
            raise ValueError('study continuation must use an absolute plan path')
        plan = json.loads(path.read_text())
        if (plan.get('study') != study or plan.get('candidate') != options['candidate']
                or plan.get('settings_file') != options['settings_file']):
            raise ValueError('study continuation must bind the selected study, candidate and settings')
        return 'evaluate_judge.py', ['complete-study', '--plan', str(path)]
    if action == 'publish':
        return 'evaluate_judge.py', ['prepare-wiki-supplement', '--study', study,
                                     '--data', options['data']]
    if action == 'publish-depth':
        depth = options['candidate_max_depth']
        if type(depth) is not int or depth < 1:
            raise ValueError('candidate max depth must be a positive integer')
        return 'evaluate_judge.py', ['prepare-depth-candidate', '--study', study,
            '--data', options['data'], '--name', options['name'], '--candidate-max-depth', str(depth)]
    if action == 'training-report':
        output = Path(options['output'])
        if not output.is_absolute():
            raise ValueError('frozen training report must use an absolute output path')
        flags = ('contribution_holdout', 'ownership_holdout', 'ownership_text_holdout',
                 'implicit_attribution_holdout', 'unsupported_holdout', 'continuation_holdout',
                 'clarification_holdout', 'repetition_holdout', 'self_continuation_holdout')
        for flag in flags:
            if type(options.get(flag, False)) is not bool:
                raise ValueError('holdout must be boolean')
        depth = options.get('candidate_max_depth')
        targets = options.get('self_continuation_targets')
        if depth is not None and (type(depth) is not int or depth < 1):
            raise ValueError('candidate max depth must be a positive integer')
        if sum(options.get(flag, False) for flag in flags) + (depth is not None) + (targets is not None) > 1:
            raise ValueError('holdout comparisons are mutually exclusive')
        args = ['training-report', '--study', study, '--output', str(output)]
        if options.get('contribution_holdout'):
            args.append('--contribution-holdout')
        if options.get('ownership_holdout'):
            args.append('--ownership-holdout')
        if options.get('ownership_text_holdout'):
            args.append('--ownership-text-holdout')
        if options.get('implicit_attribution_holdout'):
            args.append('--implicit-attribution-holdout')
        if options.get('unsupported_holdout'):
            args.append('--unsupported-holdout')
        if options.get('continuation_holdout'):
            args.append('--continuation-holdout')
        if options.get('clarification_holdout'):
            args.append('--clarification-holdout')
        if options.get('repetition_holdout'):
            args.append('--repetition-holdout')
        if options.get('self_continuation_holdout'):
            args.append('--self-continuation-holdout')
        if targets is not None:
            args.extend(['--self-continuation-targets', targets])
        if depth is not None:
            args.extend(['--candidate-max-depth', str(depth)])
        return 'evaluate_judge.py', args
    args = ['compare'] if action == 'compare' else ['build', '--kind', 'validation', '--reuse-original-fixed']
    for key, value in options.items():
        if value is not None and key != 'settings_file':
            args.extend(['--' + key.replace('_', '-'), str(value)])
    return 'evaluate_judge.py', args


def settings_file(snapshot, action, options):
    selected = options.get('settings_file')
    if selected is None:
        return Path(snapshot) / 'settings.snapshot.yaml'
    path = Path(selected)
    if action not in {'compare', 'complete-study'} or not path.is_absolute() or not path.is_file():
        raise ValueError('explicit comparison settings must be an existing absolute file')
    return path


def require_candidate_study(study, action, options):
    if action not in {'compare', 'build', 'complete-study'}:
        return
    from src.infrastructure.storage import read_json
    from src.iteration import versions
    candidate = versions.judge_dir(options['candidate'])['dir']
    if read_json(candidate / 'source_judge.json').get('study') != study:
        raise ValueError('candidate must belong to the selected frozen study')


def launch(study, action, options):
    from src.infrastructure.config import valid_name
    from src.iteration import pack_transport, runtime, versions
    study = valid_name(study)
    command_arguments(study, action, options)
    require_candidate_study(study, action, options)
    directory = versions.PRIVATE / 'judge_training' / study
    snapshot = runtime.verify(directory / 'runtime.json')
    return subprocess.call([sys.executable, '-B', '-u', str(Path(__file__).resolve()),
        '--snapshot', str(snapshot), '--instance', versions.PRIVATE.name,
        '--study', study, '--action', action, '--options', json.dumps(options, ensure_ascii=False)],
        cwd=snapshot, env={**os.environ,
            'DH_ENV_FILE': pack_transport.connection_env_file(),
            'DH_INSTANCES_ROOT': str(versions.PRIVATE.parent),
            'DH_SETTINGS_FILE': str(settings_file(snapshot, action, options))})


def execute(transport, snapshot, directory, action, options):
    from src.generator import fewshot
    from src.infrastructure.config import sha256_file
    from src.infrastructure.storage import read_json, write_once_json
    from src.iteration import gbdt_evidence, pack_transport, runtime, versions
    from src.iteration.materials import validation
    from src.iteration.transport_profile import TransportProfile

    script, arguments = command_arguments(directory.name, action, options)
    require_candidate_study(directory.name, action, options)
    operation_id = uuid.uuid4().hex
    report_path = Path(__file__).with_name('training_report.py')
    report_evidence = ({'report_module_sha256': sha256_file(report_path)}
                       if action == 'training-report' else {})
    if action == 'complete-study':
        report_evidence = {name + '_sha256': sha256_file(Path(__file__).with_name(name + '.py'))
                           for name in ('study_evaluation', 'scheduler')}
    write_once_json(directory / 'study_transports' / (operation_id + '.json'), dict(
        schema=1, operation=action, arguments=arguments, runtime=read_json(directory / 'runtime.json'),
        settings_file=str(settings_file(snapshot, action, options)),
        settings_sha256=sha256_file(settings_file(snapshot, action, options)),
        bootstrap_sha256=sha256_file(Path(__file__)),
        worker_bootstrap_sha256=sha256_file(Path(transport.__file__)), **report_evidence))
    profile = TransportProfile(directory / 'transport_profiles' / (operation_id + '.json'),
        dict(kind='frozen_study_command', action=action, study=directory.name))
    # Nested workers continue using the current, recorded transport adapters;
    # the command and every scoring/training import still come from the archive.
    transport.__package__ = 'src.iteration'
    with ExitStack() as stack:
        stack.enter_context(profile)
        stack.enter_context(transport.archived_runtime_paths(runtime))
        stack.enter_context(transport.archived_gbdt_paths(gbdt_evidence, runtime))
        stack.enter_context(validation.verified_materials(profile=profile))
        stack.enter_context(transport.citation_recipe_transport(snapshot, directory,
            include_candidate=action != 'training-report'))
        if action == 'training-report':
            # Offline reporting and the explicit pure ablation helpers may be
            # current; training/scoring still resolve to the authenticated archive.
            report = transport.load_external_module('src.iteration._study_training_report', report_path)
            checkpoint = transport.load_external_module('_digital_human_study_checkpoint',
                Path(__file__).with_name('training_checkpoint.py'))
            stack.enter_context(checkpoint.supplement_fit(snapshot, directory, report.training))
            budget = transport.load_external_module('_digital_human_study_budget',
                Path(__file__).with_name('worker_budget.py'))
            kwargs = {}
            targets = options.get('self_continuation_targets')
            if (targets is not None or options.get('candidate_max_depth') is not None or any(options.get(flag) for flag in
                   ('contribution_holdout', 'ownership_holdout', 'ownership_text_holdout',
                    'implicit_attribution_holdout', 'unsupported_holdout', 'continuation_holdout',
                    'clarification_holdout', 'repetition_holdout', 'self_continuation_holdout'))):
                root = Path(__file__).parents[1]
                isolation = transport.load_external_module('src.data._contribution_holdout_isolation',
                    root / 'data/judge_holdout.py')
                if options.get('candidate_max_depth') is not None:
                    kwargs = dict(candidate_max_depth=options['candidate_max_depth'], holdout_module=isolation)
                elif targets is not None:
                    kwargs = dict(self_continuation_targets=Path(targets), holdout_module=isolation)
                else:
                    kind = ('self_continuation' if options.get('self_continuation_holdout') else
                            'repetition' if options.get('repetition_holdout') else
                            'clarification' if options.get('clarification_holdout') else
                            'continuation' if options.get('continuation_holdout') else
                            'unsupported' if options.get('unsupported_holdout') else
                            'implicit_attribution' if options.get('implicit_attribution_holdout') else
                            'ownership_text' if options.get('ownership_text_holdout') else
                            'ownership' if options.get('ownership_holdout') else 'contribution')
                    if kind == 'self_continuation':
                        for dependency in ('repetition_crosses', 'clarification_crosses'):
                            name = f'src.judge.features.{dependency}'
                            reader = transport.load_external_module(name, root / f'judge/features/{dependency}.py')
                            stack.enter_context(patch.dict(sys.modules, {name: reader}))
                    module = 'self_continuation_v3' if kind == 'self_continuation' else kind
                    crosses = transport.load_external_module(f'src.judge.features._{module}_crosses',
                        root / f'judge/features/{module}_crosses.py')
                    kwargs = {f'{kind}_holdout': True, 'contribution_modules': (isolation, crosses)}
            with budget.limited(directory, max_requests=0, seconds=None), profile.span('frozen_study_training_report'):
                report.run(directory, options['output'], **kwargs)
            label = '训练及内部留出指标' if kwargs else '离线训练指标（独立验证未评估）'
            print(f'{label}: {Path(options["output"]) / "report.md"}')
            return
        driver = transport.load_external_module('_digital_human_study_driver',
                                                snapshot / 'src/iteration/pack_transport.py')
        adapter = transport.install_judge_transport(snapshot, directory, driver)
        transport.install_modern_recall_transport(snapshot, directory, driver)
        stack.enter_context(driver.fewshot_profile_instrument(profile, fewshot))
        stack.enter_context(transport.training_connection_transport('training', adapter))
        stack.enter_context(transport.relation_response_transport(snapshot, directory))
        stack.enter_context(transport.identity_xml_transport(snapshot, directory))
        stack.enter_context(transport.citation_share_transport(snapshot, directory))
        stack.enter_context(transport.identity_channel_transport(snapshot, directory))
        stack.enter_context(transport.learning_source_transport(snapshot, directory))
        stack.enter_context(transport.wiki_evidence_transport(snapshot, directory))
        stack.enter_context(patch.object(pack_transport, 'launch', transport.launch))
        if action == 'complete-study':
            continuation = transport.load_external_module('src.iteration._study_evaluation',
                Path(__file__).with_name('study_evaluation.py'))
            scheduler = transport.load_external_module('src.iteration._study_scheduler',
                Path(__file__).with_name('scheduler.py'))
            with profile.span('frozen_study_complete-study'):
                code = continuation.run_formal(options['plan'], scheduler=scheduler, transport=transport)
            raise SystemExit(code)
        stack.enter_context(patch.object(sys, 'argv', [str(snapshot / 'scripts' / script),
            '--instance', versions.PRIVATE.name, *arguments]))
        if action in {'train', 'publish', 'publish-depth'}:
            budget = transport.load_external_module('_digital_human_study_budget',
                Path(__file__).with_name('worker_budget.py'))
            stack.enter_context(budget.limited(directory, max_requests=0, seconds=None))
        with profile.span('frozen_study_' + action):
            if action == 'publish-depth':
                from src.iteration.citation_candidate import create
                print(create(directory.name, options['data'], recipe_study=options['name'],
                             candidate_max_depth=options['candidate_max_depth']), flush=True)
            else:
                runpy.run_path(sys.argv[0], run_name='__main__')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--instance', required=True)
    parser.add_argument('--study', required=True)
    parser.add_argument('--action', choices=['train', 'publish', 'publish-depth', 'compare', 'build', 'training-report', 'complete-study'], required=True)
    parser.add_argument('--options', type=json.loads, required=True)
    args = parser.parse_args()
    if any(name == 'src' or name.startswith('src.') for name in sys.modules):
        raise RuntimeError('frozen study bootstrap requires an isolated interpreter')
    path = Path(__file__).with_name('pack_transport.py')
    spec = importlib.util.spec_from_file_location('_digital_human_study_transport', path)
    transport = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(transport)
    os.environ.setdefault('DH_ENV_FILE', transport.connection_env_file())
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    snapshot = args.snapshot.resolve()
    os.environ['DH_SETTINGS_FILE'] = str(settings_file(snapshot, args.action, args.options))
    with transport.authenticated_snapshot_imports(snapshot):
        from src.infrastructure.config import valid_name
        from src.iteration import runtime, versions
        versions.switch_instance(valid_name(args.instance))
        directory = versions.PRIVATE / 'judge_training' / valid_name(args.study)
        if runtime.verify(directory / 'runtime.json').resolve() != snapshot:
            raise ValueError('study command must use its recorded runtime')
        if transport.snapshot_generation(snapshot, runtime) != 'fewshot':
            raise ValueError('study creation requires a modern authenticated archive')
        execute(transport, snapshot, directory, args.action, args.options)


if __name__ == '__main__':
    main()
