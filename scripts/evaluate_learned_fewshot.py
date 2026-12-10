#!/usr/bin/env python3
"""Evaluate a learned selector against a development or production generator baseline."""
import argparse
import json
import os
from pathlib import Path
import sys

# XGBoost model deserialization uses OpenMP before its saved nthread setting
# takes effect. Keep local numeric work bounded; request workers remain parallel.
os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.iteration import experiment, learned_gen, pack_transport, versions
from src.infrastructure.storage import read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['run', 'start', 'status', 'features', 'profile'])
    parser.add_argument('--instance', required=True)
    parser.add_argument('--output', type=Path, required=True)
    selector = parser.add_mutually_exclusive_group()
    selector.add_argument('--model', type=Path)
    selector.add_argument('--candidate', help='Reuse an immutable learned generator version')
    parser.add_argument('--base')
    parser.add_argument('--source-branch', help='Accepted development source; omit to use the current production baseline')
    parser.add_argument('--name')
    parser.add_argument('--data')
    parser.add_argument('--identity-source', help='Original full development experiment to correct on both sides')
    parser.add_argument('--self-name', help='Explicit account name for the shared identity correction')
    parser.add_argument('--stage', choices=['development', 'fixed_test'],
                        help='Change the maximum evaluation stage for this branch')
    parser.add_argument('--smoke', action=argparse.BooleanOptionalAction, help='Enable smoke before development')
    parser.add_argument('--auto-adopt', action=argparse.BooleanOptionalAction,
                        help='Allow adoption when the enabled stage meets its existing gates')
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--feature-workers', type=int,
                        help='Feature extraction concurrency, bounded by the instance resource policy')
    parser.add_argument('--features-on-demand', action='store_true',
                        help='Use the normal per-case feature cache without a full-population precompute pass')
    parser.add_argument('--timeout', type=float, default=360)
    parser.add_argument('--cases', type=int, default=3, help='Development cases for a generation profile')
    parser.add_argument('--repeats', type=int, default=1, help='Paired generation profile repetitions')
    args = parser.parse_args()
    versions.switch_instance(args.instance)
    if args.command == 'profile':
        if not all((args.base, args.candidate, args.data)) or any((args.model, args.name,
                args.source_branch, args.identity_source, args.self_name)):
            parser.error('profile requires base, candidate and data; use a separate output directory')
        from src.iteration.generation_profile import run
        result = run(args.output, base=args.base, candidate=args.candidate,
                     data=args.data, cases=args.cases, repeats=args.repeats)
    elif args.command == 'status':
        result = learned_gen.status(args.output)
    elif args.command == 'features':
        if any((args.model, args.candidate, args.base, args.source_branch, args.name, args.data,
                args.identity_source, args.self_name)):
            parser.error('features reuses the existing output; no new comparison inputs allowed')
        state = read_json(args.output / 'state.json')
        directory = experiment.load_experiment(state['experiment'])
        code = pack_transport.launch(directory, instance=args.instance, job=directory.name,
            workers=args.feature_workers if args.feature_workers is not None else args.workers,
            seconds=args.timeout, kind='features', feature_output=args.output)
        if code:
            raise SystemExit(code)
        result = learned_gen.status(args.output)
    else:
        if args.identity_source:
            if not all((args.name, args.self_name)) or any((args.base, args.data, args.model,
                    args.candidate, args.source_branch, args.stage == 'fixed_test', args.feature_workers)) or \
                    args.smoke is not None or args.auto_adopt is not None:
                parser.error('identity-source requires name/self-name and inherits all comparison conditions')
        elif args.self_name:
            parser.error('self-name requires identity-source')
        elif not all((args.base, args.name, args.data)) or not (args.model or args.candidate):
            parser.error('run/start requires base, name, data and either model or candidate')
        if args.candidate and args.source_branch:
            parser.error('source-branch requires model; candidate compares against production')
        if not 1 <= args.workers <= 16 or not 0 < args.timeout <= 3600:
            parser.error('workers must be within 1–16; timeout must be within (0, 3600]')
        if args.command == 'start':
            result = learned_gen.launch(args.output, ['run', *sys.argv[2:]])
        elif args.identity_source:
            result = learned_gen.run_identity_corrected(args.output, identity_source=args.identity_source,
                self_name=args.self_name, name=args.name, workers=args.workers, timeout=args.timeout)
        else:
            options = vars(args).copy()
            for key in ('command', 'instance', 'output', 'identity_source', 'self_name',
                        'cases', 'repeats'):
                options.pop(key)
            result = learned_gen.run(args.output, **options)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
