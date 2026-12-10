"""Lexical recall, source isolation, and indexed/in-memory equivalence."""
import inspect
from collections import Counter

import pytest

from _reference_few_shot import few_shot
from leakage_support import historical
from src.generator.fewshot import rank

import json
from pathlib import Path

from src.generator import disk_history
from src.generator.fewshot import (InMemoryRecallEngine, RecallSession,
                                   SqliteIndexedRecallEngine, open_session)


def _example(identity, context, reply, *, group=False, chat_id='chat-a',
             reply_shape='single', semantic_profile=None, situation_tags=None,
             situation_profile=None, provenance='before_automation_cutoff'):
    row = {
        'id': identity,
        'context': [f'朋友: {text}' for text in context],
        'context_messages': [{'sender': '朋友', 'text': text} for text in context],
        'reply': list(reply),
        'relationship': 'group' if group else 'private',
        'chat_id': chat_id,
        'chat_name': '某群' if group else '某友',
        'reply_shape': reply_shape,
        'source_provenance': provenance,
    }
    if semantic_profile:
        row['semantic_profile'] = semantic_profile
    if situation_tags:
        row['situation_tags'] = situation_tags
    if situation_profile:
        row['situation_profile'] = situation_profile
    return row


def _synthetic_rows():
    return [
        _example('praise-1', ['你今天怎么这么牛逼'], ['少来，别捧了'], reply_shape='laugh',
                 semantic_profile={'incoming_act': 'handling_praise', 'response_move': 'deflect'}),
        _example('praise-2', ['羡慕你们这些大佬'], ['我们也就混口饭']),
        _example('question-1', ['晚上吃火锅还是烧烤？'], ['还是火锅吧']),
        _example('question-2', ['为什么你每次都迟到'], ['路上太堵了']),
        _example('vent-1', ['烦死了今天又被领导批了'], ['抱抱，辛苦了'],
                 semantic_profile={'incoming_act': 'handling_vent', 'response_move': 'comfort'}),
        _example('share-1', ['https://example.com 看这个'], ['哈哈这也能行'],
                 semantic_profile={'incoming_act': 'receiving_share', 'response_move': 'comment'}),
        _example('tease-1', ['你可真行，又装起来了'], ['哈哈哪有'],
                 semantic_profile={'incoming_act': 'hostile_teasing', 'response_move': 'playful_counter'}),
        _example('invite-1', ['周末一起出来玩吗？'], ['来啊，去哪']),
        _example('presence-1', ['在吗'], ['在呢']),
        _example('sparse-ok', ['好的'], ['嗯']),
        _example('gap-1', ['听朋友说他技术不太行'], ['真的假的？谁说的']),
        _example('multi-1', ['第一句铺垫一下', '第二句再补充一点信息', '所以你怎么看'], ['我觉得还行', '你呢'],
                 reply_shape='multi'),
        _example('loc-1', ['人呢？到哪了'], ['快到了']),
        _example('group-1', ['群里说这个'], ['看到了'], group=True, chat_id='chat-g'),
        _example('group-2', ['@小李 你来吗'], ['来了'], group=True, chat_id='chat-g'),
        _example('untrusted-1', ['这条不应入库'], ['嗯'], provenance='model_generated'),
        # 重复 ID：两行内容不同，验证首个同 ID 行缓存语义与桶成员资格。
        _example('dup-1', ['重复编号第一行'], ['第一版回复']),
        _example('dup-1', ['重复编号第二行内容不一样'], ['第二版回复'], reply_shape='laugh'),
    ]


PARITY_QUERIES = [
    '在吗',
    '卧槽',
    '你今天怎么这么牛逼',
    '晚上一起吃火锅吗？',
    '烦死了今天好累',
    'https://foo.bar 看这个',
    '你可真行',
    '好的',
    '听同学说他水平不太行',
    '人呢？到哪了',
    '第一句铺垫\n第二句补充\n周末一起出来玩吗',
    '',
]

def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    return Path(path)


@pytest.fixture
def synthetic_pool(tmp_path):
    return _write_jsonl(tmp_path / 'plain' / 'pool.jsonl', _synthetic_rows())


def _old_retriever(pool_path, *, render_path=None, prioritize_latest_turn=False):
    retriever = few_shot.PersonaFewShotRetriever(path=pool_path, render_path=render_path)
    retriever.prioritize_latest_turn = prioritize_latest_turn
    return retriever


def _new_session(pool_path, *, render_path=None, prioritize_latest_turn=False):
    flags = {'prioritize_latest_turn': True} if prioritize_latest_turn else None
    return open_session(pool_path, render_path=render_path, flags=flags,
                        index_policy='use_if_present')


@pytest.mark.parametrize('query', PARITY_QUERIES)
@pytest.mark.parametrize('is_group', [False, True])
def test_recall_keeps_candidates_without_conversation_rules(synthetic_pool, query, is_group):
    session = _new_session(synthetic_pool)
    options = dict(query=query, chat_name='某群' if is_group else '某友',
                   is_group=is_group, limit=100, include_retrieval_features=True)
    expected = session.retrieve(**options)
    eligible_rows = [row for row in session.pool.rows
                     if (row.get('relationship') == 'group') == is_group]
    assert Counter(row['id'] for row in expected) == Counter(row['id'] for row in eligible_rows)
    for row in expected:
        trace = row['retrieval_features']
        assert trace['production_profile_compatibility'] == 0
        assert not trace['production_diversity_filter_active']
        assert not trace['production_candidate_pool_sparse_portable']
    assert session.retrieve(**options, use_situation=False, diversity_prefix_size=1,
                            interaction_context='handling_praise') == expected
    excluded = {expected[0]['id']} if expected else set()
    actual_ids = [row['id'] for row in session.retrieve(**options, exclude_ids=excluded)]
    assert actual_ids == [row['id'] for row in expected if row['id'] not in excluded]
    if expected:
        modified = session.retrieve(**options)
        modified[0]['context'].append('污染')
        assert session.retrieve(**options) == expected


@pytest.mark.parametrize('flag', [
    'enable_clarification', 'enable_precise_situation',
    'prioritize_latest_turn', 'prefer_response_move_before_relevance',
    'prefer_same_chat_after_situation', 'avoid_concrete_examples_for_sparse_query',
])
def test_retired_heuristics_require_frozen_runtime(synthetic_pool, flag):
    with pytest.raises(ValueError, match='Retired heuristic flags'):
        open_session(synthetic_pool, flags={flag: True})


def test_lexical_ranking_keeps_reply_shapes_and_exclusions(tmp_path):
    rows = [_example(f'id-{position:03}', ['相同上下文'], ['相同回复'],
                     reply_shape='laugh' if position < 12 else 'multi',
                     semantic_profile={'incoming_act': 'praise',
                                       'response_move': 'deflect'})
            for position in range(20)]
    session = _new_session(_write_jsonl(tmp_path / 'pool.jsonl', list(reversed(rows))))
    options = dict(query='相同上下文', chat_name='', is_group=False, limit=12)
    assert [row['id'] for row in session.retrieve(**options)] == [
        row['id'] for row in rows[:12]]
    assert [row['id'] for row in session.retrieve(**options, exclude_ids={'id-000'})] == [
        row['id'] for row in rows[1:13]]
    assert session.retrieve(**{**options, 'limit': 0}) == []


def test_ranked_candidates_preserve_full_stable_order_and_compute_keys_once():
    scored = [(-float((position * 37) % 31), f'id-{position % 7}', {'position': position})
              for position in range(2048)]
    expected = sorted(scored, key=lambda item: item[:2])
    calls = Counter()

    def key(item):
        calls[item[2]['position']] += 1
        return item[:2]

    actual = list(rank._ranked_candidates(scored, key))
    assert len(actual) == len(expected)
    assert all(selected is original for selected, original in zip(actual, expected))
    assert calls == Counter({position: 1 for position in range(len(scored))})


def test_ranked_candidates_consume_prefix_in_stable_order():
    scored = [(-float(position % 31), f'id-{position % 7}', {'position': position})
              for position in range(2048)]
    expected = sorted(scored, key=lambda item: item[:2])
    ordered = rank._ranked_candidates(scored, lambda item: item[:2])
    actual = [next(ordered) for unused in range(12)]
    assert actual == expected[:12]
    assert list(ordered) == expected[12:]


@pytest.mark.parametrize('score', [float('nan'), float('inf'), -float('inf')])
def test_ranked_candidates_keep_sort_semantics_for_nonfinite_scores(score):
    scored = [(-float(position % 31), f'id-{position % 7}', {'position': position})
              for position in range(256)]
    scored[129] = (score, 'nonfinite', {'position': 129})
    expected = sorted(scored, key=lambda item: item[:2])

    actual = list(rank._ranked_candidates(scored, lambda item: item[:2]))
    assert all(selected is original for selected, original in zip(actual, expected))


def test_recall_session_is_approved_parity(tmp_path):
    rows = _synthetic_rows()
    pool = _write_jsonl(tmp_path / 'approved' / 'pool.jsonl', rows)
    import hashlib
    report = {'review_status': 'approved',
              'examples_sha256': hashlib.sha256(pool.read_bytes()).hexdigest()}
    pool.with_name('report.json').write_text(json.dumps(report), encoding='utf-8')
    old = few_shot.PersonaFewShotRetriever(path=pool)
    new = open_session(pool, index_policy='use_if_present')
    assert old.is_approved() == new.is_approved() is True
    # 审批状态降级 → 两侧一致 False。
    pool.with_name('report.json').write_text(json.dumps({'review_status': 'pending'}),
                                             encoding='utf-8')
    old2 = few_shot.PersonaFewShotRetriever(path=pool)
    new2 = open_session(pool, index_policy='use_if_present')
    assert old2.is_approved() is False
    assert new2.is_approved() is False
    # 内容哈希不符 → 两侧一致 False（新会话在 load 时绑定来源，判定仍一致）。
    pool.with_name('report.json').write_text(json.dumps(report), encoding='utf-8')
    with pool.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(_example('extra-1', ['追加一行'], ['嗯']), ensure_ascii=False) + '\n')
    old3 = few_shot.PersonaFewShotRetriever(path=pool)
    new3 = open_session(pool, index_policy='use_if_present')
    assert old3.is_approved() is False
    assert new3.is_approved() is False


def test_recall_session_render_selected_parity(tmp_path):
    pool_path = _write_jsonl(tmp_path / 'plain' / 'pool.jsonl', _synthetic_rows())
    render_rows = []
    for row in _synthetic_rows()[:6]:
        render_rows.append({
            'id': row['id'], 'source_provenance': 'explicit_human_marker',
            'context_messages': [{'sender': '朋友', 'text': f"渲染版-{row['context_messages'][0]['text']}"}],
            'reply_messages': [{'sender': '我', 'text': '渲染版回复'}],
        })
    render_path = _write_jsonl(tmp_path / 'plain' / 'render.jsonl', render_rows)
    old = _old_retriever(pool_path, render_path=render_path)
    new = _new_session(pool_path, render_path=render_path)
    rows = old.retrieve(query='在吗', chat_name='某友', is_group=False, limit=4)
    assert rows
    for max_chars in (200, 800, 2500):
        assert new.render_selected(rows, max_chars=max_chars) == \
            old.render_selected(rows, max_chars=max_chars)
    assert RecallSession.render(rows, max_chars=2500) == \
        few_shot.PersonaFewShotRetriever.render(rows, max_chars=2500)


def _history_fixture(tmp_path):
    return historical(tmp_path / 'data')


@pytest.mark.parametrize('indexed', [False, True])
@pytest.mark.parametrize('changed', ['messages.jsonl', 'purposes.json', 'fewshot_pool.jsonl', 'report.json'])
def test_history_approval_reuses_validated_pool_and_rejects_source_changes(tmp_path, monkeypatch, indexed, changed):
    from src.generator.history import HistoryError

    fixture = _history_fixture(tmp_path)
    path = fixture.directory / 'fewshot_pool.jsonl'
    if indexed:
        open_session(path, index_policy='build').close()
    sources = prepare.load_history_sources(fixture.directory)
    calls = []
    original = sources.validate

    def validate(row, *, example=False):
        calls.append(example)
        return original(row, example=example)

    monkeypatch.setattr(sources, 'validate', validate)
    session = open_session(path, index_policy='use_if_present')
    try:
        expected = [] if indexed else [True] * len(fixture.examples)
        assert calls == expected
        assert session.is_approved() is True
        assert session.is_approved() is True
        assert calls == expected
        source = fixture.directory / changed
        source.write_text(source.read_text() + '\n')
        with pytest.raises(HistoryError, match='运行中历史输入发生变化'):
            session.is_approved()
        assert calls == expected
    finally:
        session.close()


@pytest.mark.parametrize('indexed', [False, True])
def test_prepared_render_reuses_certification_but_rejects_mutations(tmp_path, monkeypatch, indexed):
    from copy import deepcopy
    from src.generator.history import HistoryError

    fixture = _history_fixture(tmp_path)
    path = fixture.directory / 'fewshot_pool.jsonl'
    if indexed:
        open_session(path, index_policy='build').close()
    session = open_session(path, index_policy='use_if_present')
    try:
        rows = session.retrieve(**_history_kwargs(fixture.cases[-1], 3),
                                include_retrieval_features=True)
        assert rows
        source = session.pool.history_sources
        original = source.validate
        validations, queries = [], []

        def validate(row, *, example=False):
            validations.append(row)
            return original(row, example=example)

        monkeypatch.setattr(source, 'validate', validate)
        if indexed:
            session._engine._reader.connection.set_trace_callback(queries.append)
        expected = session.render(rows)
        assert session.render_selected(rows) == expected
        assert session.render_selected(deepcopy(rows)) == expected
        assert not validations and not queries
        assert session.pool._render_examples.stats['hits'] >= len(rows)

        changed = deepcopy(rows)
        changed[0]['context_messages'][0]['text'] += 'changed'
        with pytest.raises(HistoryError, match='来源'):
            session.render_selected(changed)
        assert len(validations) == 1
        foreign = {**rows[0], 'id': 'outside-this-pool'}
        with pytest.raises(HistoryError, match='样本编号'):
            session.render_selected([foreign])
        assert len(validations) == 2
        source_file = fixture.directory / 'messages.jsonl'
        source_file.write_text(source_file.read_text() + '\n')
        with pytest.raises(HistoryError, match='运行中历史输入发生变化'):
            session.render_selected(rows)
        assert len(validations) == 2
    finally:
        session.close()


def test_history_pool_initial_load_rejects_tampered_reply_with_rebound_hash(tmp_path):
    import hashlib
    from src.generator.history import HistoryError

    fixture = _history_fixture(tmp_path)
    fixture.examples[0]['reply'] = ['篡改的回复']
    path = _write_jsonl(fixture.directory / 'fewshot_pool.jsonl', fixture.examples)
    report_path = path.with_name('report.json')
    report = json.loads(report_path.read_text())
    report['examples_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    report_path.write_text(json.dumps(report))
    with pytest.raises(HistoryError, match='历史文本、说话人或答案与来源不符'):
        open_session(path, index_policy='use_if_present')


def _eligibility_engine(tmp_path, **limits):
    import sqlite3
    from types import SimpleNamespace

    from src.generator.disk_history import BoundedReader

    source = tmp_path / 'eligibility.jsonl'
    source.touch()
    connection = sqlite3.connect(':memory:', check_same_thread=False)
    connection.executescript('''
        CREATE TABLE examples(position INTEGER PRIMARY KEY, id TEXT, chat TEXT,
                              end_timestamp REAL, end_index INTEGER, order_verified INTEGER);
        CREATE TABLE example_messages(message_id TEXT, position INTEGER,
                                      PRIMARY KEY(message_id, position));
        CREATE INDEX example_ids ON examples(id, position);
        CREATE INDEX example_times ON examples(end_timestamp);
        CREATE INDEX example_chats ON examples(chat);
    ''')
    rows = []
    for position, (identity, chat, timestamp, end, verified) in enumerate([
            ('duplicate', 'chat', 1, 1, True), ('duplicate', 'other', 4, 1, True),
            ('future', 'other', 3, 1, True), ('equal', 'chat', 2, 2, True),
            ('target', 'chat', 1, 1, True), ('after-index', 'chat', 2, 3, True),
            ('other-chat', 'other', 2, 1, True), ('unverified', 'chat', 2, 1, False)]):
        row = dict(id=identity, source_span=dict(chat_id=chat, end_timestamp=timestamp,
                   end=end, order_verified=verified), annotation_scope='example_only',
                   context_message_ids=['target' if identity == 'target' else f'context-{position}'],
                   reply_message_ids=[f'reply-{position}'])
        rows.append(row)
        connection.execute('INSERT INTO examples VALUES (?,?,?,?,?,?)',
                           (position, identity, chat, timestamp, end, int(verified)))
        connection.executemany('INSERT INTO example_messages VALUES (?,?)',
                               [(identity, position) for identity in
                                row['context_message_ids'] + row['reply_message_ids']])
    reader = BoundedReader(source, connection)
    engine = SqliteIndexedRecallEngine(reader, **limits)
    case = dict(input_cutoff=dict(timestamp=2, index=1, order_verified=True),
                source_span=dict(chat_id='chat'), context_message_ids=['context'],
                reply_message_ids=['target'])
    return engine, SimpleNamespace(rows=rows, history_policy='complete_before_input_v1'), case


def test_indexed_eligibility_cache_reuses_routes_without_caching_explicit_exclusions(tmp_path, monkeypatch):
    from types import SimpleNamespace

    engine, pool, case = _eligibility_engine(tmp_path)
    calls = []
    original = engine._reader.excluded_ids
    monkeypatch.setattr(engine._reader, 'excluded_ids',
                        lambda *args: calls.append(args) or original(*args))
    try:
        first = engine.excluded_ids(pool, SimpleNamespace(history_case=case, exclude_ids={'first'}))
        assert 'duplicate' not in first
        first.add('pollution')
        second = engine.excluded_ids(pool, SimpleNamespace(history_case=case, exclude_ids={'second'}))
        assert second == InMemoryRecallEngine().excluded_ids(
            pool, SimpleNamespace(history_case=case, exclude_ids={'second'}))
        assert not {'first', 'pollution'} & second
        assert len(calls) == 1
    finally:
        engine.close()


@pytest.mark.parametrize('changed', [
    dict(input_cutoff=dict(timestamp=3, index=1, order_verified=True)),
    dict(input_cutoff=dict(timestamp=2, index=2, order_verified=True)),
    dict(input_cutoff=dict(timestamp=2, index=1, order_verified=False)),
    dict(input_cutoff=dict(timestamp=2, index=1, order_verified=1)),
    dict(source_span=dict(chat_id='other')),
    dict(history_excluded_chat_ids=['chat']),
    dict(reply_message_ids=['reply-0']),
])
def test_indexed_eligibility_cache_keys_every_sql_boundary(tmp_path, monkeypatch, changed):
    from types import SimpleNamespace

    engine, pool, case = _eligibility_engine(tmp_path)
    calls = []
    original = engine._reader.excluded_ids
    monkeypatch.setattr(engine._reader, 'excluded_ids',
                        lambda *args: calls.append(args) or original(*args))
    try:
        for boundary in (case, {**case, **changed}, {**case, **changed}):
            query = SimpleNamespace(history_case=boundary, exclude_ids={'explicit'})
            assert engine.excluded_ids(pool, query) == InMemoryRecallEngine().excluded_ids(pool, query)
        assert len(calls) == 2
    finally:
        engine.close()


def test_indexed_eligibility_cache_hit_still_validates_case_and_reader_lifetime(tmp_path):
    from types import SimpleNamespace
    from src.generator.history import HistoryError

    engine, pool, case = _eligibility_engine(tmp_path)
    query = SimpleNamespace(history_case=case, exclude_ids=None)
    engine.excluded_ids(pool, query)
    query.history_case = {**case, 'context_message_ids': []}
    with pytest.raises(HistoryError):
        engine.excluded_ids(pool, query)
    query.history_case = case
    engine._reader.close()
    with pytest.raises(ValueError, match='closed'):
        engine.excluded_ids(pool, query)
    engine.close()
    assert not engine._eligibility_cache and engine._eligibility_cache_bytes == 0


@pytest.mark.parametrize('limits', [dict(eligibility_cache_entries=0),
                                   dict(eligibility_cache_bytes=0),
                                   dict(eligibility_cache_bytes=1)])
def test_indexed_eligibility_cache_disabled_or_oversized_uses_original_sql(tmp_path, monkeypatch, limits):
    from types import SimpleNamespace

    engine, pool, case = _eligibility_engine(tmp_path, **limits)
    calls = []
    original = engine._reader.excluded_ids
    monkeypatch.setattr(engine._reader, 'excluded_ids',
                        lambda *args: calls.append(args) or original(*args))
    try:
        query = SimpleNamespace(history_case=case, exclude_ids=None)
        expected = InMemoryRecallEngine().excluded_ids(pool, query)
        assert engine.excluded_ids(pool, query) == engine.excluded_ids(pool, query) == expected
        assert len(calls) == 2
        assert not engine._eligibility_cache and engine._eligibility_cache_bytes == 0
    finally:
        engine.close()


def test_indexed_eligibility_cache_remembers_budget_rejection_without_retaining_ids(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    engine, pool, case = _eligibility_engine(tmp_path)
    query = SimpleNamespace(history_case=case, exclude_ids=None)
    expected = engine.excluded_ids(pool, query)
    key, (identities, size) = next(iter(engine._eligibility_cache.items()))
    engine._eligibility_cache_limit = size - sys.getsizeof(identities) - sum(map(sys.getsizeof, identities))
    engine._eligibility_cache.clear()
    engine._eligibility_cache_bytes = 0
    calls = []
    original = engine._remember_eligibility
    monkeypatch.setattr(engine, '_remember_eligibility',
                        lambda *args: calls.append(args) or original(*args))
    try:
        assert engine.excluded_ids(pool, query) == engine.excluded_ids(pool, query) == expected
        assert len(calls) == 1
        assert engine._eligibility_cache[key] == (None, engine._eligibility_cache_limit)
        assert engine._eligibility_cache_bytes <= engine._eligibility_cache_limit
    finally:
        engine.close()


def test_indexed_eligibility_cache_rejects_large_sets_without_measuring_each_id(tmp_path, monkeypatch):
    from types import SimpleNamespace

    class UnmeasurableIdentity(str):
        def __sizeof__(self):
            raise AssertionError('oversized identity set should not be measured')

    engine, pool, case = _eligibility_engine(tmp_path, eligibility_cache_bytes=1024)
    query = SimpleNamespace(history_case=case, exclude_ids={'explicit'})
    excluded = {UnmeasurableIdentity(f'identity-{position}') for position in range(128)}
    calls = []
    monkeypatch.setattr(engine._reader, 'excluded_ids',
                        lambda *args: calls.append(args) or set(excluded))
    try:
        assert engine.excluded_ids(pool, query) == engine.excluded_ids(pool, query) == excluded | {'explicit'}
        assert len(calls) == 2
        assert len(engine._eligibility_cache) == 1
        assert next(iter(engine._eligibility_cache.values()))[0] is None
        assert engine._eligibility_cache_bytes <= engine._eligibility_cache_limit
    finally:
        engine.close()


def test_indexed_eligibility_cache_stops_measuring_as_soon_as_budget_is_exceeded(tmp_path, monkeypatch):
    from types import SimpleNamespace

    measured = []
    class LargeIdentity(str):
        def __sizeof__(self):
            measured.append(self)
            return 2048

    engine, pool, case = _eligibility_engine(tmp_path, eligibility_cache_bytes=1024)
    query = SimpleNamespace(history_case=case, exclude_ids={'explicit'})
    excluded = {LargeIdentity(f'identity-{position}') for position in range(4)}
    calls = []
    monkeypatch.setattr(engine._reader, 'excluded_ids',
                        lambda *args: calls.append(args) or set(excluded))
    try:
        assert engine.excluded_ids(pool, query) == engine.excluded_ids(pool, query) == excluded | {'explicit'}
        assert len(calls) == 2 and len(measured) == 1
        assert next(iter(engine._eligibility_cache.values()))[0] is None
        assert engine._eligibility_cache_bytes <= engine._eligibility_cache_limit
    finally:
        engine.close()


def test_indexed_eligibility_cache_uses_prepared_length_to_reject_without_measuring_ids(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    class UnmeasurableIdentity(str):
        def __sizeof__(self):
            raise AssertionError('prepared length bound should reject before measuring IDs')

    engine, pool, case = _eligibility_engine(tmp_path, eligibility_cache_bytes=1024)
    pool._minimum_identity_length = 256
    query = SimpleNamespace(history_case=case, exclude_ids={'explicit'})
    excluded = {UnmeasurableIdentity(f'{position:0256x}') for position in range(4)}
    assert len(excluded) * (sys.getsizeof('') + sys.getsizeof((None,)) - sys.getsizeof(())) < 1024
    calls = []
    monkeypatch.setattr(engine._reader, 'excluded_ids',
                        lambda *args: calls.append(args) or set(excluded))
    try:
        assert engine.excluded_ids(pool, query) == engine.excluded_ids(pool, query) == excluded | {'explicit'}
        assert len(calls) == 2
        assert next(iter(engine._eligibility_cache.values()))[0] is None
        assert engine._eligibility_cache_bytes <= engine._eligibility_cache_limit
    finally:
        engine.close()


@pytest.mark.parametrize('identities', [[], ['duplicate', 'duplicate', 7], ['中文', '😀', 'ascii']])
def test_prepared_minimum_identity_length_is_normalized_and_read_only(tmp_path, identities):
    rows = [_example(identity, ['普通陈述'], ['嗯'], group=position % 2 == 0)
            for position, identity in enumerate(identities)]
    session = _new_session(_write_jsonl(tmp_path / 'pool.jsonl', rows))
    try:
        assert session.pool._minimum_identity_length == min((len(str(identity)) for identity in identities), default=0)
        with pytest.raises(TypeError, match='深只读'):
            session.pool._minimum_identity_length = 100
    finally:
        session.close()


@pytest.mark.parametrize('limits', [dict(eligibility_cache_entries=-1),
                                   dict(eligibility_cache_bytes=-1),
                                   dict(eligibility_cache_entries=0.5)])
def test_indexed_eligibility_cache_rejects_invalid_limits(limits):
    with pytest.raises(ValueError, match='nonnegative integers'):
        SqliteIndexedRecallEngine(None, **limits)


@pytest.mark.parametrize('limit', ['entries', 'bytes'])
def test_indexed_eligibility_cache_enforces_lru_and_byte_budget(tmp_path, monkeypatch, limit):
    from types import SimpleNamespace

    engine, pool, case = _eligibility_engine(tmp_path, eligibility_cache_entries=2)
    calls = []
    original = engine._reader.excluded_ids
    monkeypatch.setattr(engine._reader, 'excluded_ids',
                        lambda *args: calls.append(args) or original(*args))
    try:
        boundaries = [case, {**case, 'source_span': dict(chat_id='other')},
                      {**case, 'history_excluded_chat_ids': ['other']}]
        for boundary in boundaries[:2]:
            engine.excluded_ids(pool, SimpleNamespace(history_case=boundary, exclude_ids=None))
        if limit == 'bytes':
            engine._eligibility_cache_limit = engine._eligibility_cache_bytes
            engine._eligibility_cache_entries = 8
        for boundary in (boundaries[0], boundaries[2], boundaries[1]):
            query = SimpleNamespace(history_case=boundary, exclude_ids=None)
            assert engine.excluded_ids(pool, query) == InMemoryRecallEngine().excluded_ids(pool, query)
            assert engine._eligibility_cache_bytes <= engine._eligibility_cache_limit
            assert len(engine._eligibility_cache) <= engine._eligibility_cache_entries
        assert len(calls) == 4
    finally:
        engine.close()


def test_indexed_eligibility_cache_is_thread_safe_and_returns_independent_sets(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    engine, pool, case = _eligibility_engine(tmp_path)
    def retrieve(position):
        query = SimpleNamespace(history_case=case, exclude_ids={f'explicit-{position}'})
        result = engine.excluded_ids(pool, query)
        assert result == InMemoryRecallEngine().excluded_ids(pool, query)
        result.add(f'pollution-{position}')
    try:
        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(retrieve, range(32)))
        query = SimpleNamespace(history_case=case, exclude_ids=None)
        assert engine.excluded_ids(pool, query) == InMemoryRecallEngine().excluded_ids(pool, query)
        assert len(engine._eligibility_cache) == 1
        assert engine._eligibility_cache_bytes == next(iter(engine._eligibility_cache.values()))[1]
    finally:
        engine.close()


def test_indexed_eligibility_cache_hit_does_not_bypass_session_source_validation(tmp_path, monkeypatch):
    from src.generator.history import HistoryError

    fixture = _history_fixture(tmp_path)
    session = open_session(fixture.directory / 'fewshot_pool.jsonl', index_policy='build')
    options = _history_kwargs(fixture.cases[-1], 3)
    try:
        session.retrieve(**options)
        assert session._engine._eligibility_cache
        def changed_source(*args):
            raise HistoryError('changed source')
        monkeypatch.setattr(session._pool.history_sources, 'validate', changed_source)
        with pytest.raises(HistoryError, match='changed source'):
            session.retrieve(**options)
    finally:
        session.close()


def _visible_overlap_fixture(tmp_path, *, group=False):
    """真实数据形态夹具：后一例的上文包含前一例的回复消息 ID。

    真实 d-0015 数据 30 题等价对比的 10 题“少选”差异根因是 recall 配方两侧
    后过滤不一致（exclude_reply_in_context_v1 只在一边套用），而非检索实现
    偏差；本夹具合成同形数据（目标题上文回望到早段示例的本人回复），锁住
    learned_selection.recall 两路策略在旧类与新包 RecallSession 上逐字节
    一致，且 visible 过滤确实作用于两路同一选择集。
    """
    from types import SimpleNamespace

    from src.data import history_build as history
    from src.infrastructure.config import sha256_file
    from src.infrastructure.storage import write_json

    directory = tmp_path / 'data'
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / 'manifest.json', {'id': directory.name})

    def message(offset, self_, text):
        return {'chat_id': 'chat-0', 'chat_type': 'group' if group else 'private', 'source_chat_id': 'source-0',
                'chat_name': '例子', 'sender': '本人' if self_ else '朋友', 'is_self': self_,
                'text': text, 'timestamp': 100000 + offset}

    messages = [
        message(0, False, '出来吃饭吗'),    # 早段示例 E 的上文
        message(60, True, '好啊一起去'),     # E 的回复；将出现在目标题的上文里
        message(7200, False, '最近忙吗'),    # 新会话开始（超出 context_gap）
        message(7260, False, '项目上线了吧'),
        message(7320, False, '周末打球吗'),
        message(7380, True, '可以啊'),       # 目标题回复；上文回望包含 E 的回复
    ]
    examples = history.examples(messages)
    cases = [history.as_case(e) for e in examples]
    history.write_rows(directory / 'messages.jsonl', messages)
    history.write_rows(directory / 'fewshot_pool.jsonl', examples)
    purpose = {'history_policy': 'complete_before_input_v1', 'roles': {},
               'protocol': {'development_start': 130000, 'acceptance_start': 160000,
                            'unseen_chat_ids': []}}
    write_json(directory / 'purposes.json', purpose)
    write_json(directory / 'report.json', {'review_status': 'approved',
               'history_policy': purpose['history_policy'],
               'examples_sha256': sha256_file(directory / 'fewshot_pool.jsonl')})
    target = cases[-1]
    overlapped = next(e for e in examples
                      if set(e['reply_message_ids']) & set(target['context_message_ids']))
    return SimpleNamespace(directory=directory, target=target,
                           overlapped_id=str(overlapped['id']))


def _history_kwargs(case, size):
    messages = case['context']
    return dict(
        query='\n'.join(str(m.get('text', '')) for m in messages[-size:]),
        chat_name=str(case.get('chat_name', '')),
        is_group=case.get('chat_type') == 'group',
        limit=12,
        exclude_ids={str(case.get('case_id', ''))},
        history_case=case,
        current_context_messages=[{'sender': str(m.get('sender', '')),
                                   'text': str(m.get('text', ''))} for m in messages],
    )


@pytest.mark.parametrize('recall_context', [None, 'incoming_turn_v1'])
def test_recall_session_history_pool_indexed_parity(tmp_path, recall_context):
    from src.generator.history import HistoryError, eligible

    fixture = _history_fixture(tmp_path)
    path = fixture.directory / 'fewshot_pool.jsonl'
    memory = open_session(path, index_policy='use_if_present', recall_context=recall_context)
    indexed = open_session(path, index_policy='build', recall_context=recall_context)
    assert isinstance(memory._engine, InMemoryRecallEngine)
    assert isinstance(indexed._engine, SqliteIndexedRecallEngine)
    try:
        assert memory.is_approved() and indexed.is_approved()
        for case in fixture.cases:
            for size in (3, 1):
                options = _history_kwargs(case, size)
                for traced in (False, True):
                    actual = indexed.retrieve(**options, include_retrieval_features=traced)
                    assert actual == memory.retrieve(**options, include_retrieval_features=traced)
                    assert all(eligible(row, case) for row in actual)
        for session in (memory, indexed):
            with pytest.raises(HistoryError):
                session.retrieve(query='问题', chat_name='例子', is_group=False)
    finally:
        memory.close()
        indexed.close()


@pytest.mark.parametrize('index_policy', ['use_if_present', 'build'])
@pytest.mark.parametrize('sender_policy', [None, 'same_chat_latest_sender_v1'])
def test_learned_recall_keeps_visible_reply_isolation(tmp_path, index_policy, sender_policy):
    from src.generator.fewshot.learned_selection import SOURCE_OVERLAP_POLICY, recall

    fixture = _visible_overlap_fixture(tmp_path, group=True)
    session = open_session(fixture.directory / 'fewshot_pool.jsonl', index_policy=index_policy)
    try:
        plain = recall(session, fixture.target, same_sender_recall=sender_policy)
        excluded = recall(session, fixture.target, source_overlap_policy=SOURCE_OVERLAP_POLICY,
                          same_sender_recall=sender_policy)
        assert fixture.overlapped_id in {str(row['id']) for row in plain}
        assert fixture.overlapped_id not in {str(row['id']) for row in excluded}
        assert [str(row['id']) for row in excluded] == [
            str(row['id']) for row in plain if str(row['id']) != fixture.overlapped_id]
    finally:
        session.close()


def test_sender_scope_filters_before_top_k_and_keeps_canonical_chat_boundary(tmp_path):
    rows = []
    for i in range(30):
        row = _example(str(i), ['晚上吃饭吗' if i else '改天聚聚'], ['行'], group=True)
        row['source_span'] = {'chat_id': 'other-group' if i > 13 else 'current-group'}
        row['context_messages'][-1].update(is_self=False, sender='甲' if i == 0 or i > 13 else '乙')
        rows.append(row)
    session = open_session(_write_jsonl(tmp_path / 'plain' / 'pool.jsonl', rows))
    options = dict(query='晚上吃饭吗', chat_name='某群', is_group=True, limit=12)
    try:
        assert '0' not in {row['id'] for row in session.retrieve(**options)}
        assert [row['id'] for row in session.retrieve(**options,
            sender_scope=('current-group', '甲'))] == ['0']
        assert session.retrieve(**options, sender_scope=('unknown-group', '甲')) == []
    finally:
        session.close()


def test_open_session_index_policy_matrix(tmp_path):
    fixture = _history_fixture(tmp_path)
    pool = fixture.directory / 'fewshot_pool.jsonl'
    # 干净缺失 + use_if_present → 内存引擎（不落盘）。
    session = open_session(pool, index_policy='use_if_present')
    assert isinstance(session._engine, InMemoryRecallEngine)
    # build → 构建并挂索引引擎；二次打开秒级复用。
    built = open_session(pool, index_policy='build')
    assert isinstance(built._engine, SqliteIndexedRecallEngine)
    built.close()
    reopened = open_session(pool, index_policy='use_if_present')
    assert isinstance(reopened._engine, SqliteIndexedRecallEngine)
    reopened.close()
    # 校验和不符（sqlite 在、manifest 被篡改）→ 拒绝。
    cache = tmp_path / '.cache' / 'disk-history'
    manifest = next(cache.glob('*.json'))
    manifest.write_text(json.dumps({'identity': 'x', 'sha256': 'y'}), encoding='utf-8')
    with pytest.raises(ValueError, match='checksum mismatch'):
        open_session(pool, index_policy='build')
    # 发布不完整（sqlite 缺失、manifest 保留）→ 拒绝。
    target = next(cache.glob('*.sqlite3'))
    target.unlink()
    with pytest.raises(ValueError, match='incomplete'):
        open_session(pool, index_policy='build')
    # 未知策略 → 拒绝。
    with pytest.raises(ValueError, match='索引策略'):
        open_session(pool, index_policy='bogus')


def test_open_session_plain_pool_never_indexes(tmp_path):
    pool = synthetic_pool = _write_jsonl(tmp_path / 'plain' / 'pool.jsonl', _synthetic_rows())
    session = open_session(pool, index_policy='build')
    assert isinstance(session._engine, InMemoryRecallEngine)
    assert not (tmp_path / '.cache').exists()


def test_session_exposes_controlled_identity_attributes_for_adapter_cache_key(tmp_path):
    """vars() 公共身份面与旧 PersonaFewShotRetriever 一致：适配器层 retrieval_cache
    的 vars(retriever._original) 键扫描对 open_session 产物继续显式稳定（设计 §6）。"""
    pool_path = _write_jsonl(tmp_path / 'plain' / 'pool.jsonl', _synthetic_rows())
    session = open_session(pool_path, flags=dict(enable_clarification=False),
                           index_policy='use_if_present')
    try:
        old = {name for name in vars(few_shot.PersonaFewShotRetriever(pool_path))
               if not name.startswith('_')}
        public = {name: value for name, value in vars(session).items()
                  if not name.startswith('_')}
        assert set(public) == old
        assert public['path'] == Path(pool_path) and public['render_path'] is None
        assert public['history_policy'] is None and session._history_sources is None
        assert public['enable_clarification'] is False
        assert public['enable_information_gap_response_move'] is False
    finally:
        session.close()


# ---------------------------------------------------------------------------
# 修复批次 2（2026-10-03 codex 复审）：
# I4 重复 ID 的惰性画像绑定语义 / I9 索引水合路径 / I10 PreparedPool 深只读。
# ---------------------------------------------------------------------------

from src.generator.fewshot import prepare


def _duplicate_id_rows():
    """同 ID 两行、情境标签与画像均不同（显式 tags/profile），见 I4。"""
    return [
        _example('dup-i4', ['普通陈述一句'], ['嗯'], reply_shape='single',
                 situation_tags=['praise'],
                 situation_profile={'expected_response_move': 'deflect_or_playfully_accept'}),
        # 桶只命中第二行：唯一带 question 标签的同 ID 行。
        _example('dup-i4', ['另一个普通陈述'], ['好吧'], reply_shape='laugh',
                 situation_tags=['question'],
                 situation_profile={'expected_response_move': 'direct_answer'}),
        _example('other-i4', ['周末一起出来玩吗？'], ['来啊']),
    ]


@pytest.mark.parametrize('with_rows', [False, True])
def test_prepared_group_ids_are_normalized_unique_and_read_only(tmp_path, with_rows):
    rows = (_duplicate_id_rows() + [
        _example(7, ['普通陈述'], ['嗯']),
        _example('7', ['不同陈述'], ['好']),
        _example('group-id', ['群聊陈述'], ['嗯'], group=True),
    ]) if with_rows else []
    pool = _new_session(_write_jsonl(tmp_path / 'pool.jsonl', rows)).pool
    for is_group in (False, True):
        expected = frozenset(str(row['id']) for row in pool._rows_by_group.get(is_group, []))
        actual = pool._row_ids_by_group.get(is_group, frozenset())
        assert actual == expected
        assert isinstance(actual, frozenset)
    with pytest.raises(TypeError):
        pool._row_ids_by_group[False] = frozenset()
    with pytest.raises(AttributeError):
        pool._row_ids_by_group.get(False, frozenset()).add('injected')


def test_retrieval_features_do_not_add_group_scans(tmp_path, monkeypatch):
    session = _new_session(_write_jsonl(tmp_path / 'pool.jsonl', _duplicate_id_rows()))
    group_rows = session.pool._rows_by_group[False]
    scans = []

    def track_iteration(rows):
        if rows is group_rows:
            scans.append(None)
        return list.__iter__(rows)

    monkeypatch.setattr(prepare.FrozenList, '__iter__', track_iteration)
    options = dict(query='这是为什么啊', chat_name='某友', is_group=False, limit=4)
    plain = session.retrieve(**options)
    count = len(scans)
    scans.clear()
    traced = session.retrieve(**options, include_retrieval_features=True)
    assert [row['id'] for row in traced] == [row['id'] for row in plain]
    assert len(scans) == count == 1


@pytest.mark.parametrize('query', ['', '你今天怎么这么牛逼'])
@pytest.mark.parametrize('indexed', [False, True])
def test_score_counts_query_terms_once_without_changing_order(tmp_path, monkeypatch, query, indexed):
    rows = [_example(identity, ['普通陈述'], ['嗯']) for identity in ('id-3', 'id-1', 'id-2')]
    pool_path = _write_jsonl(tmp_path / 'pool.jsonl', rows)
    new = _new_session(pool_path)
    expected = new.retrieve(query=query, chat_name='某友', is_group=False, use_situation=False,
                            include_retrieval_features=True)
    value_calls = []
    original = rank.score_and_select

    class CountingCounter(Counter):
        def values(self):
            value_calls.append(None)
            return super().values()

    def score(pool, context, candidates, indexed_features=None, row_caches=None,
              latest_profile_cache=None):
        context.query_terms = CountingCounter(context.query_terms)
        return original(pool, context, candidates, indexed_features, row_caches,
                        latest_profile_cache=latest_profile_cache)

    def features(pool, query_terms):
        return {str(row['id']): (
            sum(min(count, pool._terms_by_id[str(row['id'])].get(term, 0))
                for term, count in query_terms.items()),
            len(' '.join(row['context'])),
        ) for row in pool.rows}

    monkeypatch.setattr(rank, 'score_and_select', score)
    if indexed:
        monkeypatch.setattr(new._engine, 'term_features', features)
    request = dict(query=query, chat_name='某友', is_group=False, use_situation=False,
                   include_retrieval_features=True)
    assert new.retrieve(**request) == expected
    assert value_calls == [None]


def test_pool_streams_and_freezes_each_row_once(tmp_path, monkeypatch):
    from pathlib import Path
    from src.generator.fewshot import prepare

    rows = [_example('first', ['在吗'], ['在']), _example('second', ['去哪'], ['家里'])]
    pool_path = _write_jsonl(tmp_path / 'pool.jsonl', rows)
    read_text, loads, freeze = Path.read_text, prepare.json.loads, prepare._freeze_value
    events = []

    def guarded_read(path, *args, **kwargs):
        assert path != pool_path, '池正文不得整文件读入'
        return read_text(path, *args, **kwargs)

    def decode(line, *args, **kwargs):
        value = loads(line, *args, **kwargs)
        if isinstance(value, dict) and 'id' in value:
            events.append(('decode', value['id']))
        return value

    def frozen(value):
        if type(value) is dict and 'id' in value:
            events.append(('freeze', value['id']))
        return freeze(value)

    monkeypatch.setattr(Path, 'read_text', guarded_read)
    monkeypatch.setattr(prepare.json, 'loads', decode)
    monkeypatch.setattr(prepare, '_freeze_value', frozen)
    pool = prepare.PreparedPool.load(pool_path)
    assert events == [('decode', 'first'), ('freeze', 'first'),
                      ('decode', 'second'), ('freeze', 'second')]
    assert pool.rows[0] is pool._rows_by_group[False][0]


def test_prepared_pool_is_deep_read_only(tmp_path):
    """I10：池属性赋值/行修改/映射写入一律抛错或被拒。"""
    pool_path = _write_jsonl(tmp_path / 'plain' / 'pool.jsonl', _synthetic_rows())
    session = _new_session(pool_path)
    pool = session.pool
    assert isinstance(pool.rows, tuple)
    with pytest.raises(TypeError, match='深只读'):
        pool.history_policy = 'complete_before_input_v1'
    with pytest.raises(TypeError, match='深只读'):
        pool.enable_clarification = True
    with pytest.raises(TypeError, match='深只读'):
        pool._frozen = False
    row = pool.rows[0]
    with pytest.raises(TypeError):
        row['id'] = 'changed'
    with pytest.raises(TypeError):
        row['injected'] = True
    with pytest.raises(AttributeError):
        row.update({'id': 'changed'})
    with pytest.raises(TypeError):
        pool._terms_by_id['x'] = Counter()
    with pytest.raises(TypeError):
        pool._rows_by_group[False] = []
    with pytest.raises(TypeError):
        pool.flags['enable_clarification'] = False
    with pytest.raises(AttributeError):
        row.injected = True


def test_prepared_pool_nested_structures_are_deep_read_only(tmp_path):
    """I10 深只读：行内嵌套 dict/list、桶成员列表、特征 Counter 的写/增/删全抛错。"""
    pool_path = _write_jsonl(tmp_path / 'plain' / 'pool.jsonl', _synthetic_rows())
    pool = _new_session(pool_path).pool
    row = pool.rows[0]
    # 行内嵌套 list：改/增/删一律 TypeError。
    with pytest.raises(TypeError, match='冻结列表'):
        row['reply'].clear()
    with pytest.raises(TypeError, match='冻结列表'):
        row['context'].append('注入')
    with pytest.raises(TypeError, match='冻结列表'):
        row['context'][0] = '改写'
    with pytest.raises(TypeError, match='冻结列表'):
        del row['reply'][0]
    with pytest.raises(TypeError, match='冻结列表'):
        row['context'] += ['绕过 iadd']
    # 行内嵌套 dict（isinstance dict 语义保留，但写入被拒）。
    profiled = next(r for r in pool.rows if 'semantic_profile' in r)
    assert isinstance(profiled['semantic_profile'], dict)
    with pytest.raises(TypeError, match='冻结映射'):
        profiled['semantic_profile']['incoming_act'] = 'tampered'
    with pytest.raises(TypeError, match='冻结映射'):
        profiled['semantic_profile'].update({'incoming_act': 'tampered'})
    with pytest.raises(TypeError, match='冻结映射'):
        profiled['semantic_profile'].pop('incoming_act')
    # 桶成员与 _rows 是同一批行代理：经桶写同样被拒，桶本身也不可增删。
    bucket_row = pool._rows_by_group[False][0]
    with pytest.raises(TypeError):
        bucket_row['id'] = 'changed'
    with pytest.raises(TypeError, match='冻结列表'):
        pool._rows_by_group[False].append({'id': '注入'})
    with pytest.raises(TypeError, match='冻结列表'):
        pool._rows_by_group[False].pop()
    # 特征 Counter（只读映射视图）：外层与内层写入均拒绝。
    terms = pool._terms_by_id[str(row['id'])]
    with pytest.raises(TypeError):
        terms['注入词'] = 99
    with pytest.raises(AttributeError):
        terms.update({'注入词': 99})
    with pytest.raises(TypeError):
        pool._terms_by_id['注入id'] = Counter()
    with pytest.raises(TypeError):
        pool._latest_profiles_by_id[str(row['id'])]['expected_response_move'] = 'tampered'
    # 冻结不破坏正常只读语义（list/dict 身份与相等）。
    assert isinstance(row['context'], list) and isinstance(row['reply'], list)
    assert row['reply'] == [value for value in row['reply']]


def test_retrieve_returns_fully_thawed_plain_containers(tmp_path):
    """I10 返回边界：retrieve 返回递归解冻后的普通 list/dict，修改不回流污染共享池。"""
    pool_path = _write_jsonl(tmp_path / 'plain' / 'pool.jsonl', _synthetic_rows())
    session = _new_session(pool_path)
    request = dict(query='在吗', chat_name='某友', is_group=False, limit=4)
    rows = session.retrieve(**request)
    assert rows and all(type(row) is dict for row in rows)
    for row in rows:
        assert all(type(value) in (dict, list) or not isinstance(value, (dict, list))
                   for value in row.values())
        assert all(type(value) is dict for value in row.values() if isinstance(value, dict))
    tampered = session.retrieve(**request)
    tampered[0]['context'].append('随意修改')
    tampered[0]['reply'].clear()
    tampered[0].setdefault('semantic_profile', {})['incoming_act'] = 'tampered'
    expected = _new_session(pool_path).retrieve(**request)
    assert session.retrieve(**request) == expected


def test_returned_row_nested_mutation_does_not_leak_between_retrieves(tmp_path):
    """I10：两次 retrieve 之间经返回行修改嵌套 list/dict 不影响第二次结果。"""
    pool_path = _write_jsonl(tmp_path / 'plain' / 'pool.jsonl', _synthetic_rows())
    session = _new_session(pool_path)
    request = dict(query='在吗', chat_name='某友', is_group=False, limit=4)
    expected = session.retrieve(**request)
    assert expected
    tampered = session.retrieve(**request)
    tampered[0]['context'].append('污染嵌套列表')
    tampered[0]['reply'].clear()
    if 'semantic_profile' in tampered[0]:
        tampered[0]['semantic_profile']['incoming_act'] = 'tampered'
    again = session.retrieve(**request)
    assert again == expected
    # 新会话（缓存冷启动）与驻留缓存会话一致：惰性缓存不引入漂移。
    fresh = _new_session(pool_path)
    assert fresh.retrieve(**request) == expected


def test_open_session_second_open_hydrates_from_index_without_memory_load(tmp_path, monkeypatch):
    """I9：二次 open_session 走水合路径——不执行内存 _load（单遍 sqlite 恢复），
    水合状态与内存装载逐字节一致。"""
    fixture = _history_fixture(tmp_path)
    pool_path = fixture.directory / 'fewshot_pool.jsonl'
    first = open_session(pool_path, index_policy='build')
    assert isinstance(first._engine, SqliteIndexedRecallEngine)
    first.close()
    calls = []
    original_load = prepare.PreparedPool._load

    def spy(self):
        calls.append(self.path)
        return original_load(self)

    monkeypatch.setattr(prepare.PreparedPool, '_load', spy)
    second = open_session(pool_path, index_policy='use_if_present')
    try:
        assert isinstance(second._engine, SqliteIndexedRecallEngine)
        assert calls == []  # 水合路径：内存装载未被调用
        memory = prepare.PreparedPool.load(pool_path)
        assert [dict(row) for row in second.pool.rows] == [dict(row) for row in memory.rows]
        for name in disk_history.FEATURES:
            assert dict(getattr(second.pool, name)) == dict(getattr(memory, name))
        for name in disk_history.BUCKETS:
            assert ({key: [dict(row) for row in members]
                     for key, members in getattr(second.pool, name).items()}
                    == {key: [dict(row) for row in members]
                        for key, members in getattr(memory, name).items()})
        # 水合池逐题输出与内存池一致。
        memory_session = RecallSession(memory, InMemoryRecallEngine())
        for case in fixture.cases[:2]:
            for size in (3, 1):
                kwargs = _history_kwargs(case, size)
                assert second.retrieve(**kwargs) == memory_session.retrieve(**kwargs)
    finally:
        second.close()


def test_hydrated_pool_retrieve_matches_memory_pool(tmp_path):
    """I9：水合会话与内存会话逐题输出（含 trace/render）一致。"""
    fixture = _history_fixture(tmp_path)
    pool_path = fixture.directory / 'fewshot_pool.jsonl'
    open_session(pool_path, index_policy='build').close()
    hydrated = open_session(pool_path, index_policy='use_if_present')
    memory_session = open_session(pool_path, index_policy='use_if_present')
    # use_if_present 且索引已存在 → 水合；临时移除索引强制内存装载对照。
    assert isinstance(hydrated._engine, SqliteIndexedRecallEngine)
    cache = tmp_path / '.cache' / 'disk-history'
    saved = tmp_path / 'index-saved'
    saved.mkdir()
    for path in cache.iterdir():
        path.rename(saved / path.name)
    try:
        memory_session = open_session(pool_path, index_policy='use_if_present')
        assert isinstance(memory_session._engine, InMemoryRecallEngine)
    finally:
        for path in saved.iterdir():
            path.rename(cache / path.name)
    try:
        assert hydrated.pool._row_ids_by_group == memory_session.pool._row_ids_by_group
        assert hydrated.pool._minimum_identity_length == memory_session.pool._minimum_identity_length
        for case in fixture.cases:
            for size in (3, 1):
                kwargs = _history_kwargs(case, size)
                assert hydrated.retrieve(**kwargs) == memory_session.retrieve(**kwargs)
                assert hydrated.retrieve(**{**kwargs, 'include_retrieval_features': True}) == \
                    memory_session.retrieve(**{**kwargs, 'include_retrieval_features': True})
                rows = hydrated.retrieve(**kwargs)
                assert hydrated.render_selected(rows) == memory_session.render_selected(rows)
    finally:
        hydrated.close()
        memory_session.close()


def test_reference_fallback_materializes_real_file(tmp_path, monkeypatch):
    """模拟无归档（干净 checkout / CI）：退路把 pin 住的源码物化到真实文件，
    模块 __file__ 指向它，inspect.getsource 与磁盘适配器 sha256_file(__file__)
    都可用（占位路径在这两处都会炸）。"""
    import sys
    from pathlib import Path

    import _reference_few_shot as reference
    from src.infrastructure.config import sha256_file

    root = tmp_path  # 该根下没有 instances/ 归档树 → 强制走兜底
    assert not reference.archived_few_shot_path(root).is_file()
    target = reference.cached_few_shot_path(root)
    monkeypatch.delitem(sys.modules, 'src.generator.few_shot', raising=False)
    module = reference.load_reference_few_shot(root)
    try:
        assert Path(module.__file__).resolve() == target.resolve()
        assert sha256_file(Path(module.__file__)) == reference.ARCHIVED_FEW_SHOT_SHA256
        assert 'class PersonaFewShotRetriever' in inspect.getsource(module)
    finally:
        sys.modules['src.generator.few_shot'] = reference.few_shot


def test_incoming_turn_recall_ignores_old_topic_and_keeps_complete_context(tmp_path):
    from src.generator.fewshot.prepare import PreparedPool

    old_topic = _example('old-topic', ['今天累了想聊两句', '好', '地址发我'], ['稍等'])
    old_topic['context_messages'] = [
        {'text': '今天累了想聊两句', 'is_self': False},
        {'text': '好', 'is_self': True}, {'text': '地址发我', 'is_self': False}]
    relevant = _example('relevant', ['别的事', '嗯', '有点累', '想聊两句'], ['咋啦'])
    relevant['context_messages'] = [
        {'text': '别的事', 'is_self': False}, {'text': '嗯', 'is_self': True},
        {'text': '有点累', 'is_self': False}, {'text': '想聊两句', 'is_self': False}]
    path = _write_jsonl(tmp_path / 'pool.jsonl', [old_topic, relevant])
    baseline = open_session(path, index_policy='use_if_present')
    candidate = open_session(path, index_policy='use_if_present', recall_context='incoming_turn_v1')
    options = dict(query='今天累了想聊两句', chat_name='', is_group=False, limit=1)
    assert baseline.retrieve(**options)[0]['id'] == 'old-topic'
    assert candidate.retrieve(**options)[0] == relevant
    assert candidate.pool._terms_by_id['relevant'] == Counter(rank._terms('有点累 想聊两句'))
    assert candidate.pool._recall_lengths_by_id['relevant'] == len('有点累 想聊两句')
    with pytest.raises(TypeError):
        candidate.pool._recall_lengths_by_id['relevant'] = 0
    assert candidate.pool._recall_text({'context_messages': [{'text': '不明身份'}]}) == ''
    assert candidate.pool._recall_text({'context_messages': [{'text': '本人话', 'is_self': True}]}) == ''
    with pytest.raises(ValueError, match='recall_context'):
        PreparedPool(path, recall_context='unknown')


def test_incoming_turn_index_binding_and_hydration(tmp_path):
    from src.generator.fewshot.recall_engines import index_binding

    fixture = _visible_overlap_fixture(tmp_path)
    path = fixture.directory / 'fewshot_pool.jsonl'
    baseline = open_session(path, index_policy='use_if_present')
    memory = open_session(path, index_policy='use_if_present', recall_context='incoming_turn_v1')
    built = open_session(path, index_policy='build', recall_context='incoming_turn_v1')
    built.close()
    indexed = open_session(path, index_policy='use_if_present', recall_context='incoming_turn_v1')
    try:
        assert index_binding(memory.pool) != index_binding(baseline.pool)
        assert isinstance(indexed._engine, SqliteIndexedRecallEngine)
        assert indexed.pool._recall_lengths_by_id == memory.pool._recall_lengths_by_id
        assert indexed.retrieve(**_history_kwargs(fixture.target, 1)) == memory.retrieve(**_history_kwargs(fixture.target, 1))
        target = next(row for row in indexed.pool.rows if row['id'] == fixture.target['case_id'])
        assert indexed.pool._recall_lengths_by_id[str(target['id'])] == len('最近忙吗 项目上线了吧 周末打球吗')
    finally:
        baseline.close()
        memory.close()
        indexed.close()


@pytest.mark.parametrize('policy', ['paired_bge_v1', 'paired_same_chat_bge_v1',
                                    'paired_same_chat_rank_union_bge_v1', 'paired_rank_union_bge_v1'])
def test_paired_dense_same_chat_scope_precedes_scoring(tmp_path, monkeypatch, policy):
    import numpy as np
    from src.generator.fewshot import dense_recall

    rows = [_example('same', ['甲'], ['乙']),
            _example('other', ['丙'], ['丁'], chat_id='chat-b'),
            _example('uncovered', ['戊'], ['己'])]
    for row in rows:
        row['context_messages'] = [{'text': text, 'is_self': False} for text in row['context']]
    calls = []
    class Backend:
        def identity(self):
            return {'assets': 'frozen'}
        def score(self, query, texts):
            calls.append(list(texts))
            return np.array([{'朋友: 甲': .5, '乙': .5, '朋友: 丙': .99, '丁': .99,
                              '朋友: 戊': .9}.get(text, np.nan) for text in texts]), {}
    monkeypatch.setattr(dense_recall, 'configured', lambda *args: Backend())
    session = open_session(_write_jsonl(tmp_path / 'pool.jsonl', rows),
        recall_context='incoming_turn_v1', dense_recall={
            'policy': policy, 'index': 'local', 'model': 'local', 'identity': {'assets': 'frozen'}})
    options = dict(query='来话', response_query='接话', chat_name='', chat_id='chat-a',
                   is_group=False, limit=1)
    try:
        result = session.retrieve(**options)
        cross_chat = policy in ('paired_bge_v1', 'paired_rank_union_bge_v1')
        assert result == [rows[1] if cross_chat else rows[0]]
        if not cross_chat:
            assert calls == [['朋友: 甲', '朋友: 戊'], ['乙', '己']]
            assert session.retrieve(**options, exclude_ids={'same'}) == []
            calls.clear()
            assert session.retrieve(**{**options, 'chat_id': 'absent'}) == []
            assert session.retrieve(**{**options, 'chat_id': ''}) == []
            assert calls == []
    finally:
        session.close()


def test_dense_incoming_recall_uses_semantics_and_excludes_uncovered_turns(tmp_path, monkeypatch):
    import numpy as np
    from src.generator.fewshot import dense_recall
    from src.infrastructure.config import ConfigError

    rows = [_example('semantic', ['难搞哦'], ['咋啦']),
            _example('lexical', ['今天有点烦'], ['晚安']),
            _example('partial', ['难搞哦', '未覆盖'], ['说说']),
            _example('unknown-role', ['难搞哦'], ['哦'])]
    for row in rows[:-1]:
        row['context_messages'] = [{'text': text, 'is_self': False} for text in row['context']]
    # Texts in this fixture are opaque model inputs; scores stand in for a local encoder.
    calls = []
    class Backend:
        def identity(self):
            return {'assets': 'frozen'}
        def score(self, query, texts):
            calls.append(list(texts))
            return np.array([{'朋友: 难搞哦': .9, '朋友: 今天有点烦': .1}.get(text, np.nan)
                             for text in texts]), {}
    monkeypatch.setattr(dense_recall, 'configured', lambda *args: Backend())
    path = _write_jsonl(tmp_path / 'pool.jsonl', rows)
    config = {'policy': 'incoming_bge_v1', 'index': 'local', 'model': 'local',
              'identity': {'assets': 'frozen'}}
    session = open_session(path, index_policy='use_if_present',
                           recall_context='incoming_turn_v1', dense_recall=config)
    options = dict(query='今天有点烦', chat_name='', is_group=False, limit=3)
    result = session.retrieve(**options)
    assert [row['id'] for row in result] == ['semantic', 'lexical']
    assert result[0] == rows[0]  # Complete source context, not a rewritten excerpt.
    result[0]['context'].append('污染')
    assert [row['id'] for row in session.retrieve(**options, exclude_ids={'semantic', 'partial'})] == ['lexical']
    assert calls[-1] == ['朋友: 今天有点烦']
    assert session.retrieve(**{**options, 'limit': 0}) == []
    assert len(calls) == 2
    with pytest.raises(ConfigError, match='assets differ'):
        open_session(path, index_policy='use_if_present', recall_context='incoming_turn_v1',
                     dense_recall={**config, 'identity': {}})



def test_paired_dense_recall_compares_both_sides_and_keeps_complete_examples(tmp_path, monkeypatch):
    import numpy as np
    from src.generator.fewshot import dense_recall
    from src.infrastructure.config import ConfigError

    rows = [_example('fit', ['甲', '乙'], ['丙', '丁']),
            _example('wrong-action', ['戊'], ['己']),
            _example('uncovered-reply', ['庚'], ['辛']),
            _example('uncovered-incoming', ['壬'], ['癸'])]
    for row in rows:
        row['context_messages'] = [{'text': text, 'is_self': False} for text in row['context']]
    calls = []
    class Backend:
        def identity(self):
            return {'assets': 'frozen'}
        def score(self, query, texts):
            calls.append((query, list(texts)))
            scores = ({'朋友: 甲': .8, '朋友: 乙': .6, '朋友: 戊': .99, '朋友: 庚': .95}
                      if query == '来话' else {'丙': .9, '丁': .9, '己': .1, '癸': .9})
            return np.array([scores.get(text, np.nan) for text in texts]), {}
    monkeypatch.setattr(dense_recall, 'configured', lambda *args: Backend())
    config = {'policy': 'paired_bge_v1', 'index': 'local', 'model': 'local',
              'identity': {'assets': 'frozen'}}
    session = open_session(_write_jsonl(tmp_path / 'pool.jsonl', rows),
                           recall_context='incoming_turn_v1', dense_recall=config)
    options = dict(query='来话', response_query='接话', chat_name='', is_group=False, limit=4)
    result = session.retrieve(**options)
    assert [row['id'] for row in result] == ['fit', 'wrong-action']
    assert result[0] == rows[0]
    assert calls == [('来话', ['朋友: 甲', '朋友: 乙', '朋友: 戊', '朋友: 庚', '朋友: 壬']),
                     ('接话', ['丙', '丁', '己', '辛', '癸'])]
    features = session.retrieve(**options, include_retrieval_features=True)[0]['retrieval_features']
    assert features['production_final_score'] == pytest.approx(.8)
    events = {}
    monkeypatch.setattr(dense_recall.tracing, 'note', lambda kind, data: events.update({kind: data}))
    targets = tuple(row['id'] for row in rows) + ('absent',)
    diagnosed = session.retrieve(**{**options, 'limit': 1}, diagnostic_ids=targets)
    assert diagnosed == result[:1]
    details = events['fewshot_dense_diagnostics']
    assert details['fit']['rank'] == 1 and details['fit']['within_limit']
    assert details['wrong-action']['rank'] == 2 and not details['wrong-action']['within_limit']
    assert not details['uncovered-reply']['reply_covered']
    assert not details['uncovered-incoming']['incoming_covered']
    assert 'rank' not in details['uncovered-incoming']
    assert not events['fewshot_recall_diagnostics']['absent']['source_qualified']
    assert events['fewshot_recall_diagnostics']['fit']['candidate']
    session.retrieve(**options, exclude_ids={'fit'}, diagnostic_ids=targets)
    assert events['fewshot_recall_diagnostics']['fit']['excluded']
    assert 'fit' not in events['fewshot_dense_diagnostics']
    assert [row['id'] for row in session.retrieve(**options, exclude_ids={'fit'})] == ['wrong-action']
    assert session.retrieve(**{**options, 'limit': 0}) == []
    with pytest.raises(ConfigError, match='response_query'):
        session.retrieve(**{**options, 'response_query': None})


@pytest.mark.parametrize('policy', ['paired_same_chat_rank_union_bge_v1', 'paired_rank_union_bge_v1'])
def test_paired_rank_union_recovers_each_channel_without_cutting_replies(tmp_path, monkeypatch, policy):
    import numpy as np
    from src.generator.fewshot import dense_recall

    rows = [_example('incoming', ['甲'], ['乙']),
            _example('reply', ['丙'], ['丁', '戊']),
            _example('balanced-a', ['己'], ['庚']),
            _example('balanced-b', ['辛'], ['壬'])]
    for row in rows:
        if policy == 'paired_rank_union_bge_v1' and row['id'] == 'reply':
            row['chat_id'] = 'chat-b'
        row['context_messages'] = [{'text': text, 'is_self': False} for text in row['context']]
    class Backend:
        def identity(self):
            return {'assets': 'frozen'}
        def score(self, query, texts):
            values = {'朋友: 甲': .99, '乙': .1, '朋友: 丙': .1, '丁': .99, '戊': .97,
                      '朋友: 己': .8, '庚': .8, '朋友: 辛': .7, '壬': .7}
            return np.array([values[text] for text in texts]), {}
    monkeypatch.setattr(dense_recall, 'configured', lambda *args: Backend())
    path = _write_jsonl(tmp_path / 'pool.jsonl', rows)
    options = dict(query='来话', response_query='接话', chat_name='', chat_id='chat-a',
                   is_group=False, limit=2)
    config = {'index': 'local', 'model': 'local', 'identity': {'assets': 'frozen'}}
    baseline = open_session(path, recall_context='incoming_turn_v1',
        dense_recall={**config, 'policy': ('paired_bge_v1' if policy == 'paired_rank_union_bge_v1'
                                         else 'paired_same_chat_bge_v1')})
    candidate = open_session(path, recall_context='incoming_turn_v1',
        dense_recall={**config, 'policy': policy})
    try:
        assert [row['id'] for row in baseline.retrieve(**options)] == ['balanced-a', 'balanced-b']
        assert candidate.retrieve(**options) == rows[:2]
        assert candidate.retrieve(**options) == rows[:2]  # Deterministic channel tie.
        assert candidate.retrieve(**options, exclude_ids={'incoming'}) == [rows[2], rows[1]]
    finally:
        baseline.close()
        candidate.close()


def test_paired_incoming_max_recovers_mixed_turn_without_cropping_or_partial_coverage(tmp_path, monkeypatch):
    import numpy as np
    from src.generator.fewshot import dense_recall

    rows = [_example('fit', ['earlier-topic', 'relevant'], ['reply']),
            _example('other-a', ['other-a'], ['reply-a']),
            _example('other-b', ['other-b'], ['reply-b']),
            _example('partial', ['relevant', 'uncovered'], ['reply'])]
    for row in rows:
        row['context_messages'] = [{'text': text, 'is_self': False} for text in row['context']]
    class Backend:
        def identity(self):
            return {'assets': 'frozen'}
        def score(self, query, texts):
            values = {'朋友: earlier-topic': .0, '朋友: relevant': .99,
                      '朋友: other-a': .7, '朋友: other-b': .6,
                      'reply': .8, 'reply-a': .9, 'reply-b': .85}
            return np.array([values.get(text, np.nan) for text in texts]), {}
    monkeypatch.setattr(dense_recall, 'configured', lambda *args: Backend())
    path = _write_jsonl(tmp_path / 'pool.jsonl', rows)
    options = dict(query='incoming', response_query='response', chat_name='', is_group=False, limit=2)
    assets = {'index': 'local', 'model': 'local', 'identity': {'assets': 'frozen'}}
    baseline = open_session(path, recall_context='incoming_turn_v1',
        dense_recall={**assets, 'policy': 'paired_rank_union_bge_v1'})
    candidate = open_session(path, recall_context='incoming_turn_v1',
        dense_recall={**assets, 'policy': 'paired_incoming_max_rank_union_bge_v1'})
    try:
        assert baseline.retrieve(**options) == rows[1:3]
        assert candidate.retrieve(**options) == [rows[1], rows[0]]
        assert candidate.retrieve(**{**options, 'limit': 4}) == [rows[1], rows[0], rows[2]]
        assert candidate.retrieve(**options, exclude_ids={'fit'}) == rows[1:3]
    finally:
        baseline.close()
        candidate.close()
