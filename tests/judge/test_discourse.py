from src.judge.scoring.jev import adapter


def test_position_and_context_in_judge_state():
    from src.judge.features.discourse import features

    case = dict(context=[dict(sender='甲', text='晴朗', is_self=False),
                         dict(sender='乙', text='风车', is_self=True)])
    state = adapter.state(case, ['晴朗呀', '然而今天有风车！[引用 甲：落叶]'])
    signals = features(state, ['晴朗', '风车', '落叶'], ['然而'])
    assert signals['晴朗']['other'] and signals['晴朗']['opening']
    assert not signals['晴朗']['closing']
    assert signals['风车']['self'] and not signals['风车']['other']
    assert signals['风车']['contrast'] and signals['风车']['closing']
    assert not any(signals['落叶'].values())
    assert state == adapter.state(case, state['draft'])


def test_markers_do_not_cross_bubbles_or_quotes():
    from src.judge.features.discourse import features

    data = dict(messages=[dict(speaker='p1', text='[引用 甲：花瓶]')], draft=[
        '晴', '朗', '花「引用：甲：风车」瓶', '[引用 甲：[微笑]风车]花瓶？', '风车轮子风车'])
    signals = features(data, ['晴朗', '风车', '花瓶'], ['然而'])
    assert not any(signals['晴朗'].values())
    assert signals['花瓶']['count'] == 1 and not signals['花瓶']['other']
    assert signals['花瓶']['question'] and not signals['花瓶']['closing']
    assert signals['风车']['count'] == 2 and not signals['风车']['opening']
    assert not signals['风车']['contrast']


def test_later_bubble_and_same_clause_are_distinct():
    from src.judge.features.discourse import features

    data = dict(messages=[], draft=['下雪啦', '然而 风车，花瓶'])
    row = features(data, ['风车', '花瓶'], ['然而'])
    assert row['风车']['later'] and row['风车']['contrast']
    assert row['花瓶']['later'] and not row['花瓶']['contrast']



def test_nested_quotes_and_truncated_messages_are_not_authored_text():
    from src.judge.features.discourse import features

    state = dict(messages=[dict(speaker='p1', text='[引用 甲：[[微笑]] 山川]')], draft=[
        '[引用 甲：[图片[1]] 风车]山川', '「引用：乙：「举例」 风车」', '[引用 乙：[[图片] 风车'])
    out = features(state, ['风车', '山川'], [])
    assert not any(out['风车'].values())
    assert out['山川']['count'] == 1 and not out['山川']['other']
