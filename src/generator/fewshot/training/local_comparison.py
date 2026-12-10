"""Offline local-feature ablation against a completed semantic XGBoost control."""
from pathlib import Path
import json
import platform
import time

import xgboost

from src.infrastructure.config import ROOT, sha256_file
from src.infrastructure.storage import atomic_write, file_lock, read_json, write_once_json
from src.data.history.sources import digest, require
from src.generator.fewshot import boosting, local_features
from .comparison import evaluate
from .identity_comparison import completed, predictions, seal
from .report import load_completed
from .runtime_sources import runtime_files


def render(value):
    lines = ['# Local few-shot feature comparison', '',
        'Same frozen observations, labels, chronological split and XGBoost recipes. '
        'Hyperparameters are selected inside fit. Zero new LLM requests.', '']
    for name, result in value['methods'].items():
        lines += [f'## {name}', '', '```json',
            json.dumps({k: v for k, v in result['validation'].items() if k != 'contexts'},
                       ensure_ascii=False, indent=2), '```', '']
    lines += ['## Local performance', '', '```json',
        json.dumps(value['performance'], indent=2), '```', '',
        'Feature timing covers local view preparation and pair construction; scoring includes '
        'one model load and the complete batch. These are not end-to-end online latencies.', '',
        'Development ablation on previously inspected validation data. Labels measure single-example '
        'generation, not combined few-shot replies. This does not authorize production adoption.']
    return '\n'.join(lines) + '\n'


def run(source, reference, output):
    source, reference, output = (Path(p).resolve() for p in (source, reference, output))
    require(output not in (source, reference), 'Use a new local comparison output')
    started = time.monotonic()
    with file_lock(output/'.run.lock', blocking=False):
        manifest, groups, observations, summary, _, baseline = load_completed(source)
        ref = read_json(reference/'manifest.json')
        require(ref['kind'] == 'cached_fewshot_architecture_comparison' and
                ref['source_manifest_sha256'] == digest(manifest) and
                ref['source_completed_sha256'] == sha256_file(source/'completed.json') and
                ref['dataset'] == manifest['dataset'] and completed(reference, ref),
                'Semantic control is not bound to this source')
        control = predictions(reference/'xgb_chat_pair', observations)
        paths = {*runtime_files(), Path(__file__), Path(local_features.__file__),
                 ROOT/'scripts/train_fewshot_ranker.py'}
        sources = {str(p.relative_to(ROOT)): sha256_file(p) for p in sorted(paths)}
        recipes = boosting.recipes()
        binding = dict(schema=1, kind='local_fewshot_feature_comparison', source=str(source),
            source_manifest_sha256=digest(manifest), source_completed_sha256=sha256_file(source/'completed.json'),
            reference=str(reference), reference_completed_sha256=sha256_file(reference/'completed.json'),
            dataset=manifest['dataset'], feature_transform=local_features.VERSION,
            xgb_recipes=recipes, runtime=sources,
            libraries=dict(python=platform.python_version(), xgboost=xgboost.__version__))
        write_once_json(output/'manifest.json', binding)
        if completed(output, binding):
            return read_json(output/'report.json')
        directory = output/'xgb_local'
        method_binding = dict(parent_sha256=digest(binding), method='xgb_local',
                              feature_transform=local_features.VERSION)
        write_once_json(directory/'manifest.json', method_binding)
        if not completed(directory, method_binding):
            print('Building local features; no LLM requests', flush=True)
            tick = time.monotonic()
            rows = local_features.assemble(groups)
            feature_seconds = time.monotonic() - tick
            print(f'Fitting local XGBoost on {len(rows)} pairs', flush=True)
            model, scores, detail = boosting.train(groups, observations, rows, recipes)
            model['feature_transform'] = dict(local=local_features.VERSION)
            tick = time.monotonic()
            boosting.score_document(model, rows)
            score_seconds = time.monotonic() - tick
            performance = dict(pairs=len(rows), contexts=len(groups), feature_seconds=feature_seconds,
                feature_ms_per_pair=feature_seconds*1000/max(1, len(rows)),
                batch_scoring_seconds_including_load=score_seconds)
            write_once_json(directory/'model.json', model)
            write_once_json(directory/'training.json', detail)
            write_once_json(directory/'performance.json', performance)
            write_once_json(directory/'predictions.json', dict(rows=[dict(r, logit=float(s))
                for r, s in zip(observations, scores, strict=True)]))
            seal(directory, method_binding, ['model.json', 'training.json', 'performance.json', 'predictions.json'])
        methods = dict(xgb_semantic_saved=evaluate(observations, control, baseline),
                       xgb_local=evaluate(observations, predictions(directory, observations), baseline))
        require(all(sha256_file(ROOT/name) == sha for name, sha in sources.items()),
                'Comparison code changed during fitting')
        value = dict(status='complete', manifest_sha256=digest(binding), samples=summary, methods=methods,
            training=read_json(directory/'training.json'), performance=read_json(directory/'performance.json'),
            seconds=time.monotonic()-started, new_model_requests=0,
            scope='offline development ablation; original single-example labels; no production adoption')
        write_once_json(output/'report.json', value)
        atomic_write(output/'REPORT.md', render(value))
        artifacts = [f'xgb_local/{name}' for name in ('manifest.json', 'completed.json', 'model.json',
                     'training.json', 'performance.json', 'predictions.json')]
        seal(output, binding, [*artifacts, 'report.json', 'REPORT.md'])
        return value
