"""Full-generation timing must not accidentally compare cached replies."""
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from src.infrastructure.config import ConfigError
from src.infrastructure.storage import write_json
from src.iteration import generation_profile as profile


@pytest.mark.parametrize('initially_enabled', [True, False])
@pytest.mark.parametrize('fail', [True, False])
def test_bulk_initialization_restores_gc(monkeypatch, initially_enabled, fail):
    state = {'enabled': initially_enabled}
    monkeypatch.setattr(profile.gc, 'isenabled', lambda: state['enabled'])
    monkeypatch.setattr(profile.gc, 'disable', lambda: state.update(enabled=False))
    monkeypatch.setattr(profile.gc, 'enable', lambda: state.update(enabled=True))

    def initialize():
        with profile.bulk_initialization():
            with profile.bulk_initialization():
                assert not state['enabled']
            assert not state['enabled']
            if fail:
                raise RuntimeError('initialization failed')

    if fail:
        with pytest.raises(RuntimeError, match='initialization failed'):
            initialize()
    else:
        initialize()
    assert state['enabled'] == initially_enabled


def test_startup_trace_cancels_on_initialization_failure(tmp_path, monkeypatch):
    events = []
    monkeypatch.setattr(profile.faulthandler, 'dump_traceback_later',
                        lambda seconds, file: events.append((seconds, file)))
    monkeypatch.setattr(profile.faulthandler, 'cancel_dump_traceback_later',
                        lambda: events.append('cancel'))
    with pytest.raises(RuntimeError, match='initialization failed'):
        with profile.startup_trace(tmp_path):
            assert not events[0][1].closed
            raise RuntimeError('initialization failed')
    assert events[0][0] == 60 and events[0][1].closed
    assert events[1] == 'cancel'


def test_profile_shares_history_without_building_an_index(tmp_path, monkeypatch):
    from src.generator import generator

    opened, closed = [], []
    gc_enabled = profile.gc.isenabled()
    session = SimpleNamespace(close=lambda: closed.append(True))

    def open_session(*, path, index_policy):
        assert not profile.gc.isenabled()
        opened.append((path, index_policy))
        return session

    monkeypatch.setattr(profile.fewshot, 'open_session', open_session)
    monkeypatch.setattr(profile.shared_history, 'PinnedRetriever',
                        lambda original, path, inputs: original(path=path))
    original = generator.open_session
    with profile.prepared_history({}):
        assert generator.open_session(tmp_path) is generator.open_session(tmp_path)
        assert profile.gc.isenabled() == gc_enabled
    assert opened == [(tmp_path.resolve(), 'use_if_present')]
    assert closed == [True]
    assert generator.open_session is original


@pytest.mark.parametrize('initially_enabled', [True, False])
def test_history_open_restores_gc_on_failure(tmp_path, monkeypatch, initially_enabled):
    from src.generator import generator

    state = {'enabled': initially_enabled}
    monkeypatch.setattr(profile.gc, 'isenabled', lambda: state['enabled'])
    monkeypatch.setattr(profile.gc, 'disable', lambda: state.update(enabled=False))
    monkeypatch.setattr(profile.gc, 'enable', lambda: state.update(enabled=True))

    def fail(**kwargs):
        assert not state['enabled']
        raise RuntimeError('history unavailable')

    monkeypatch.setattr(profile.fewshot, 'open_session', fail)
    monkeypatch.setattr(profile.shared_history, 'PinnedRetriever',
                        lambda original, path, inputs: original(path=path))
    original = generator.open_session
    with pytest.raises(RuntimeError, match='history unavailable'):
        with profile.prepared_history({}):
            generator.open_session(tmp_path)
    assert state['enabled'] == initially_enabled
    assert generator.open_session is original


def test_background_prepared_once_and_patch_restored(tmp_path, monkeypatch):
    from src.generator import background
    from src.generator.context import wiki_tools

    checks, creations = [], []
    class Background:
        def check(self):
            checks.append(True)

    def create(*args):
        creations.append(args)
        return Background()

    monkeypatch.setattr(wiki_tools, 'Background', Background)
    monkeypatch.setattr(background, 'create_background', create)
    config = {'background': {'policy': next(iter(wiki_tools.POLICIES))}}
    share, history = {'dir': tmp_path}, object()
    spans = SimpleNamespace(span=lambda name: nullcontext())
    with profile.shared_background(spans):
        first = background.create_background(config, share, history)
        assert background.create_background(dict(config), share, history) is first
        assert checks == [True]
        with pytest.raises(ConfigError, match='inputs differ'):
            background.create_background(config, share, object())
        with pytest.raises(ConfigError, match='inputs differ'):
            background.create_background(dict(config, self_name='changed'), share, history)
        with pytest.raises(ConfigError, match='inputs differ'):
            background.create_background(config, {'dir': tmp_path / 'changed'}, history)
    assert len(creations) == 1 and background.create_background is create
    with profile.shared_background(spans):
        assert background.create_background(config, share, history) is not first
    assert len(creations) == 2


def test_background_reuse_preserves_input_checks(tmp_path, monkeypatch):
    from src.generator import background
    from src.generator.context import wiki_tools

    class Background:
        def check(self):
            raise RuntimeError('Wiki changed')

    monkeypatch.setattr(wiki_tools, 'Background', Background)
    original = lambda *args: Background()
    monkeypatch.setattr(background, 'create_background', original)
    config = {'background': {'policy': next(iter(wiki_tools.POLICIES))}}
    share, history = {'dir': tmp_path}, object()
    with pytest.raises(RuntimeError, match='Wiki changed'):
        with profile.shared_background(SimpleNamespace(span=lambda name: nullcontext())):
            background.create_background(config, share, history)
            background.create_background(config, share, history)
    assert background.create_background is original


def test_history_is_copied_but_current_target_is_cold(tmp_path, monkeypatch):
    source = tmp_path / 'shared'
    for key in ('target', 'context', 'reply'):
        write_json(source / (key + '.json'), {'key': key})
    tasks = {key: {} for key in ('target', 'context', 'reply')}
    selector = SimpleNamespace(cache=source, tasks=lambda *args:
        (tasks, {('case', 'example'): ('target', 'context', 'reply')}))
    monkeypatch.setattr(profile.extraction, 'cached', lambda directory, key, request: {'valid': True})
    result = profile.seed_history(selector, {}, [], tmp_path / 'trial')
    assert result['target_cold'] == 1 and result['history_hot'] == 2
    assert sorted(path.stem for path in (tmp_path / 'trial').iterdir()) == ['context', 'reply']
    assert (source / 'target.json').exists()


def test_missing_history_stops_before_any_model_call(tmp_path, monkeypatch):
    selector = SimpleNamespace(cache=tmp_path, tasks=lambda *args:
        ({'target': {}, 'history': {}}, {('case', 'example'): ('target', 'history', 'history')}))
    monkeypatch.setattr(profile.extraction, 'cached', lambda *args: None)
    with pytest.raises(ConfigError, match='Historical feature cache incomplete'):
        profile.seed_history(selector, {}, [], tmp_path / 'trial')


def test_full_generation_includes_prompt_and_preserves_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(profile.pack_transport, 'fewshot_profile_instrument', lambda *args: nullcontext())
    class Generator:
        _learned = SimpleNamespace(client=None)

        def build_prompt(self, case):
            profile.tracing.note('retrieval', {'selected_ids': ['example']})

        def generate(self, case):
            assert profile.cache._scope.get() is None
            self.build_prompt(case)
            return dict(replies=['reply'], latency_ms=0)

    result = profile.measure(Generator(), {}, tmp_path / 'timing.json', {'side': 'candidate'})
    assert result['selected_ids'] == [['example']]
    assert result['metrics']['generation_total']['count'] == 1
    assert result['metrics']['build_prompt']['count'] == 1
    assert result['metrics']['generation_total']['total_seconds'] > 0
    assert result['result']['latency_ms'] == 0


def test_partial_pairs_do_not_claim_savings():
    row = dict(status='complete', side='candidate', case_id='a', repeat=0,
               metrics={'generation_total': {'total_seconds': 2}})
    result = profile.summarize([row], 2)
    assert result['status'] == 'incomplete'
    assert result['paired_cases'] == 0
    assert result['median_seconds_saved'] is None
    baseline = dict(row, side='baseline', metrics={'generation_total': {'total_seconds': 20}})
    result = profile.summarize([row, baseline], 2)
    assert result['median_seconds_saved'] == 18
    assert result['quality_conclusion'] == 'not_measured'


def test_case_selection_interleaves_without_timing_filter():
    rows = [dict(case_id=str(i), chat_type=kind) for i, kind in
            enumerate(('group', 'group', 'private', 'group', 'private'))]
    assert [row['case_id'] for row in profile.select_cases(rows, 3)] == ['0', '2', '1']
