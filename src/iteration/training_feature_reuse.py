"""Exact, evidenced reuse of inherited training requests across study partitions.

Loaded by the live archive transport. Archived inputs and cache identities are
unchanged; a hit keeps its original key/origin and records the new consumer.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import time
import uuid


def signature(cache, identity, context):
    return cache.digest(dict(identity=identity, **{name: context[name] for name in
        ('case_id', 'round', 'sample_epoch', 'epoch')}))


def fingerprint(row):
    from src.infrastructure import cache
    return {**{name: row[name] for name in ('key', 'layer', 'value_sha')},
            'identity_sha256': cache.digest(row['identity']), 'origin_sha256': cache.digest(row['origin'])}


class Reuse:
    def __init__(self, directory, spec, rows):
        from src.infrastructure import cache
        from src.infrastructure.config import sha256_file
        from src.infrastructure.storage import read_json, write_once_json
        from src.iteration import training_evidence as audit
        from src.iteration.materials.seals import RunSeal, runtime_inputs
        from src.judge.features import response_role_features as role

        self.directory = Path(directory).resolve()
        binding = spec['inherited']
        name = binding['source_study']
        audit.require(Path(name).name == name and name not in ('.', '..'), 'invalid reuse source study')
        source = self.directory.parent / name
        direct = [source / name for name in ('spec.json', 'training.json', 'features.json')]
        initial = RunSeal(files=direct)
        prior = read_json(direct[0])
        if spec.get('kind') == 'wiki_search_gbdt_v1':
            from src.judge.wiki_search import original_blind
            rows = [{**row, 'blind': original_blind(row['blind'])} for row in rows]
        audit.require(sha256_file(direct[0]) == binding['source_spec_sha256']
            and prior['kind'] == role.KIND and prior['feature_channel'] == role.CHANNEL
            and prior['feature_config'] == spec['feature_config']
            and read_json(direct[1]) == {'rows': rows}, 'inherited training reuse binding differs')
        entries = read_json(direct[2])['entries']
        receipt_path = self.directory / 'training_feature_reuse.json'
        saved = read_json(receipt_path) if receipt_path.exists() else None
        self.sources = {}
        self.guards = {}
        evidence = audit.Evidence()
        try:
            for row in rows:
                cid = row['case_id']
                entry = entries.get(cid, {})
                if entry.get('status') != 'ok':
                    continue
                audit.require(entry['input_sha256'] == cache.digest(row)
                    and entry['features_sha256'] == cache.digest(entry['features']),
                    'inherited feature checkpoint differs')
                ref = entry['trace_ref']
                audit.require(Path(ref).name == ref, 'invalid inherited trace reference')
                trace_path = source / 'traces' / (ref + '.json')
                guard = RunSeal(files=[trace_path])
                trace = read_json(trace_path)
                audit.require(trace['case_id'] == cid and trace['status'] == 'ok'
                    and trace['case']['blind'] == row['blind'] and len(trace['operations']) == 1,
                    'inherited feature trace differs')
                operation = trace['operations'][0]
                audit.require((operation['kind'], operation['branch'], operation['round'], operation['status'])
                    == ('feature_extraction', 'training', 0, 'ok'), 'invalid inherited operation')
                parts = role.request_parts(row['blind'], entry['features'])
                groups = {}
                current = None
                for event in operation['events']:
                    if event['kind'] == 'feature_part':
                        current = event['request']['part']
                        audit.require(current in parts and current not in groups
                            and event['status'] == 'ok'
                            and event['response'] == {'parsed': parts[current]['expected']},
                            'inherited feature part differs')
                        groups[current] = []
                    elif current is not None:
                        groups[current].append(event)
                audit.require(tuple(groups) == tuple(parts), 'inherited request parts differ')
                for part, events in groups.items():
                    expected = parts[part]
                    for event in events:
                        if event['kind'] not in ('cache_hit', 'cache_lookup'):
                            continue
                        # A lookup alone proves nothing. The certified part output,
                        # request and (for a miss) actual response must also agree.
                        cached = evidence.cache_entry(event, cid, 0)
                        if cached is None:
                            continue
                        identity = cached['identity']
                        origin = cached['origin']
                        policy = operation['cache_policy']
                        audit.require(cached['layer'] == 'llm_request'
                            and identity['prompt'] == expected['prompt']
                            and identity['schema'] == expected['schema']
                            and identity['client'].get('judge_instructions') == expected['developer']
                            and all(identity['client'].get(k) == spec['feature_config'][k] for k in
                                    ('provider', 'model', 'reasoning_effort', 'codex_cli_version'))
                            and origin['dataset'] == 'training'
                            and all(origin[k] == policy[k] for k in ('sample_epoch', 'epoch'))
                            and expected['parser'](cached['value']) == expected['expected'],
                            'inherited cached response differs from actual feature part')
                        if event['kind'] == 'cache_lookup':
                            audit.require(any(e['kind'] == 'codex' and e.get('status') == 'ok'
                                and e['request'] == dict(prompt=expected['prompt'], schema=expected['schema'],
                                                         config=spec['feature_config'])
                                and e['response']['text'] == cached['value'] for e in events),
                                'inherited cache miss lacks matching actual response')
                        key = signature(cache, identity, origin)
                        if saved is not None and key not in saved['sources']:
                            continue  # Never expand an already accepted sampling set.
                        audit.require(key not in self.sources or self.sources[key] == fingerprint(cached),
                                      'ambiguous inherited request')
                        self.sources[key] = fingerprint(cached)
                        self.guards[key] = runtime_inputs(guard)
                guard.check()
        finally:
            evidence.store.db.close()
        initial.check()
        receipt = dict(schema=1, policy='exact_inherited_training_requests_v1',
            source_study=name, source_spec_sha256=binding['source_spec_sha256'],
            source_training_sha256=sha256_file(direct[1]), source_features_sha256=sha256_file(direct[2]),
            target_spec_sha256=sha256_file(self.directory / 'spec.json'), sources=self.sources)
        if saved is not None:
            audit.require(saved == receipt, 'accepted training reuse source disappeared or changed')
        else:
            write_once_json(receipt_path, receipt)
        self.inputs = runtime_inputs(initial)
        self.receipt = runtime_inputs(RunSeal(files=[receipt_path]))

    def memo(self, original, layer, identity, produce, *, valid=None):
        from src.infrastructure import cache
        from src.infrastructure.config import ConfigError
        from src.iteration.control import check

        check()
        current = cache._scope.get()
        if (layer != 'llm_request' or identity is None or not current or not current['enabled']
                or current['context'].get('dataset') != 'training'
                or current['context'].get('branch') != 'training'
                or current['context'].get('experiment_path') != str(self.directory)):
            return original(layer, identity, produce, valid=valid)
        context, store = current['context'], current['store']
        key = signature(cache, identity, context)
        source = self.sources.get(key)
        if source is None:
            return original(layer, identity, produce, valid=valid)
        self.inputs.check()
        self.receipt.check()
        self.guards[key].check()
        def unavailable():
            raise ConfigError('accepted training cache source unavailable; refusing resampling')

        target = store.get(cache.memo_key(layer, identity, context))
        if target is not None and (valid is None or valid(target['value'])):
            # The target may disappear before original acquires its key lock.
            # Preserve its draw or stop; never pass a real model callback here.
            return original(layer, identity, unavailable, valid=valid)

        def unchanged(value):
            # remember calls this under the original key's lock. Check metadata as
            # well as value, so replacement cannot pass by retaining valid JSON.
            row = store.get(source['key'])
            if (row is None or fingerprint(row) != source
                    or cache.digest(value) != source['value_sha']
                    or (valid is not None and not valid(value))):
                unavailable()
            return True

        return store.remember(source['key'], layer, identity, context, unavailable, valid=unchanged)


@contextmanager
def install(snapshot, validation, directory):
    from src.infrastructure import cache
    from src.infrastructure.config import ConfigError, sha256_file
    from src.infrastructure.storage import read_json, write_once_json

    directory = Path(directory).resolve()
    path = directory / 'spec.json'
    # A first preflight prepares spec.json inside the context. Install before
    # that happens so its inherited requests use the same certified source.
    binding_path = path if path.exists() else directory / 'proposal.json'
    if (not binding_path.exists() or read_json(binding_path).get('kind') not in
            ('utterance_attribution_gbdt_v1', 'wiki_conflict_gbdt_v1', 'wiki_search_gbdt_v1')):
        yield
        return
    snapshot = Path(snapshot).resolve()
    relative = 'src/iteration/materials/validation.py'
    archived = snapshot / relative
    manifest = read_json(snapshot / 'manifest.json')['files']
    if (Path(validation.__file__).resolve() != archived
            or sha256_file(archived) != manifest.get(relative)):
        raise ConfigError('training reuse requires authenticated archive validation')
    original_verify, original_memo = validation.verify_training, cache.memo
    reuse = None

    def verify(target, spec, rows, *args, **kwargs):
        nonlocal reuse
        seal = original_verify(target, spec, rows, *args, **kwargs)
        if Path(target).resolve() == directory and reuse is None:
            reuse = Reuse(directory, spec, rows)
            write_once_json(directory / 'training_reuse_transports' / (uuid.uuid4().hex + '.json'),
                dict(schema=1, policy='exact_inherited_training_requests_v1', runtime_ref=snapshot.name,
                     implementation_sha256=sha256_file(Path(__file__)),
                     archive_validation_sha256=sha256_file(archived),
                     accepted_requests=len(reuse.sources), request_identity='unchanged', created_at=time.time()))
        return seal

    def memo(layer, identity, produce, *, valid=None):
        if reuse is None:
            return original_memo(layer, identity, produce, valid=valid)
        return reuse.memo(original_memo, layer, identity, produce, valid=valid)

    validation.verify_training, cache.memo = verify, memo
    try:
        yield
    finally:
        validation.verify_training, cache.memo = original_verify, original_memo
