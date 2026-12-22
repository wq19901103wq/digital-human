import argparse
import os
from pathlib import Path

import pytest

from src.data.history.sources import digest
from src.infrastructure.config import ConfigError
from src.infrastructure.storage import read_json
from src.iteration import offline_judge, versions
from src.judge.scoring.jev import adapter
from src.bootstrap.judge_archive import rpa


def test_checkpoint_only_missing_and_fail_closed(tmp_path):
    one, two, three = (dict(data=n) for n in range(3))
    a, b, c = map(digest, (one, two, three))
    inputs = {a: one, b: two, c: three}
    score = dict(logits=[1, -1], margin=2)
    cache = offline_judge.ScoreCache(tmp_path, 'same')
    cache.include({a: score})

    def interrupted(todo):
        assert set(todo) == {b, c}
        yield b, score
        raise InterruptedError

    with pytest.raises(InterruptedError):
        cache.resolve(inputs, interrupted, adapter.validate)
    cache = offline_judge.ScoreCache(tmp_path, 'same')
    cache.include({a: score})
    assert cache.resolve(inputs, lambda todo: [(k, score) for k in todo], adapter.validate) == dict.fromkeys(inputs, score)
    assert cache.counts == dict(archive=1, resumed=1, computed=1)
    changed = offline_judge.ScoreCache(tmp_path, 'different')
    with pytest.raises(ConfigError):
        changed.resolve({b: two}, lambda todo: [], adapter.validate)
    with pytest.raises(ConfigError):
        cache.resolve({b: one}, None, adapter.validate)


@pytest.mark.parametrize('legacy', [False, True])
def test_shared_judge_process_compatibility(tmp_path, monkeypatch, legacy):
    from types import SimpleNamespace
    from src.infrastructure.storage import write_json
    from src.judge.scoring.jev import runtime
    from src.judge.features import citation_features as channel

    layout = dict(context_schema=dict(known_group_members=[], known_group_names=[]), feature_names=['item'])
    frozen = channel.channel_document(layout, provenance=False)
    frozen['code'] = {'shared.py': 'historical'}
    frozen['inherited_channel']['code'] = {'transport.py': 'historical'}
    write_json(tmp_path / 'base_layout.json', layout)
    write_json(tmp_path / 'feature_channel.json', frozen)
    cfg = dict(mode='jev_mlx', extractor={'feature_llm': {}}, assets={'base_layout.json': 'layout'},
               runtime=dict(model_sha256='model'))
    if legacy:
        cfg['implementation'] = {'runtime.py': 'older', 'no-longer-present.py': 'older'}
    monkeypatch.setattr(runtime.codex_transport, 'client', lambda config: object())
    monkeypatch.setattr(runtime, 'Background', lambda config: None)
    monkeypatch.setattr(runtime, 'LocalJudge', lambda *args: SimpleNamespace(_material_seal=None))
    judge = runtime.SharedJudge(dict(config=cfg, dir=tmp_path))
    assert judge.channel == frozen
    different = runtime.SharedJudge(dict(config=dict(cfg, score_protocol='another'), dir=tmp_path))
    assert different.cache.directory != judge.cache.directory
    from src.judge.scoring.jev import combined
    joint = runtime.SharedJudge(dict(config=dict(cfg, extraction_protocol=combined.PROTOCOL), dir=tmp_path))
    assert joint.extractor is combined and judge.extractor is channel
    assert joint.cache.directory != judge.cache.directory
    with pytest.raises(ConfigError, match='未知 JEV'):
        runtime.SharedJudge(dict(config=dict(cfg, extraction_protocol='bad'), dir=tmp_path))
    frozen['inherited_channel']['prompt_template'] += ' changed'
    write_json(tmp_path / 'feature_channel.json', frozen)
    with pytest.raises(ConfigError, match='冻结通道'):
        runtime.SharedJudge(dict(config=cfg, dir=tmp_path))


def test_offline_commands_and_silence():
    for compatibility in (True, False):
        parser = argparse.ArgumentParser()
        offline_judge.register(parser.add_subparsers(), compatibility=compatibility)
        assert parser.parse_args(['offline-judge']).func is offline_judge.command
    metrics = rpa.summarize([dict(reason='judged', points=[0, 1]), dict(reason='silence', points=[0, 0]),
                             dict(reason='missing_record', points=None), dict(reason='training_context', points=None)])
    assert (metrics['net_win_confirmed'], metrics['pairs'], metrics['failures'], metrics['excluded']) == (1, 2, 1, 1)


@pytest.mark.skipif(not os.environ.get('DH_OFFLINE_JUDGE_INSTANCE'), reason='requires local score archive')
def test_local_archive_and_shared_scorer(tmp_path, monkeypatch):
    versions.switch_instance(os.environ['DH_OFFLINE_JUDGE_INSTANCE'])
    pointers = versions.load_pointers()
    original = adapter.LocalJudge.complete
    calls = []

    def cached(judge):
        calls.append(judge)
        missing = set(judge.inputs) - judge.cache.saved.keys()
        if missing:
            pytest.fail(f'{len(missing)} unexpected misses, no bulk inference permitted')
        original(judge)

    monkeypatch.setattr(adapter.LocalJudge, 'complete', cached)
    samples = {}
    bind = adapter.LocalJudge.bind

    def capture(judge, case, replies, mapping, parsed):
        key = bind(judge, case, replies, mapping, parsed)
        samples.setdefault(case['chat_type'], (case, replies, mapping, parsed, key))
        return key

    monkeypatch.setattr(adapter.LocalJudge, 'bind', capture)
    work, spec, result, config, assets = offline_judge.run(prepare=True)
    assert versions.load_pointers() == pointers
    assert result['thresholds_met'] and result['scope'] == 'offline'
    fixed = result['fixed']
    assert result['cache']['computed'] == 0 and result['cache']['archive'] == fixed['metrics']['judged']
    assert fixed['verdict'] == 'local_pass'
    judge, = calls
    profile = judge.profile
    receipts = Path(profile['sources']).glob('*/jev-fixed-rpa-*.local.json')
    saved = [r for p in receipts if (r := read_json(p))['development'] == result['development']['experiment']
             and r['policy'] == fixed['policy'] and r['archive_sha256'] == fixed['archive_sha256']]
    assert len(saved) == 1
    if saved[0]['rows'] != read_json(fixed['receipt'])['rows']:
        pytest.fail('fixed rows differ from the archived receipt')
    print('offline', result['development'], result['cache'], fixed['metrics'], result['scope'])
    with pytest.raises(ConfigError):
        judge.is_ai({}, ['changed'])
    from src.infrastructure import cache
    from src.infrastructure.storage import write_json
    from src.iteration import gates
    from src.judge.judge import build_judge
    from src.judge.features import citation_features as channel
    directory = tmp_path / 'judges' / 'candidate'
    directory.mkdir(parents=True)
    for name, blob in assets.items():
        (directory / name).write_bytes(blob)
    write_json(directory / 'config.json', config)
    gates.require_learning_materials(spec['data_ref'], [directory], 'fixed_test')
    live = build_judge({}, dict(config=config, dir=directory))
    memo = cache.memo
    for kind in ('group', 'private'):
        case, replies, mapping, parsed, key = samples[kind]

        def draw(layer, identity, produce, **kwargs):
            if layer == 'blind_order':
                return mapping['candidate_option'] == 'A'
            return memo(layer, identity, produce, **kwargs)

        def archived(client, blind, check):
            if blind != mapping['blind_case']:
                pytest.fail('shared extraction input changed')
            return parsed

        monkeypatch.setattr(cache, 'memo', draw)
        monkeypatch.setattr(channel, 'extract', archived)
        identified = live.is_ai(case, replies)
        assert identified == judge.is_ai(case, replies)
        assert live.is_ai(case, replies) == identified
        score = read_json(live.cache.directory / (key + '.json'))['score']
        assert score['logits'] == pytest.approx(judge.scores[key]['logits'], abs=0.1)
        print('paired scorer', kind, 'margin', score['margin'], 'archived', judge.scores[key]['margin'])
    assert live.cache.counts == dict(archive=0, computed=2, resumed=2)
    assert versions.load_pointers() == pointers
