"""Repetition observations distinguish authors without turning into vetoes."""
from copy import deepcopy
from html import escape

import numpy as np
import pytest

from src.judge.features import repetition_crosses as crosses


def blind(rows, a, b=()):
    history = ''.join(f'<message role="{role}">{escape(text)}</message>' for role, text in rows)
    return dict(relationship='group', option_A=list(a), option_B=list(b),
                context_original=[f'<conversation_history>{history}</conversation_history>'])


def test_sources_self_precedence_symmetry_and_label_independence():
    value = blind([
        ('self', '我（2021-01-05 14:00）：先等等'),
        ('other', 'P1 甲（2021-01-05 14:01）：先等等'),
        ('other', 'P2 乙（2021-01-05 14:02）：先等等'),
        ('other', 'P1 甲（2021-01-05 14:03）：好戏开场'),
        ('other', 'P2 乙（2021-01-05 14:04）：好戏开场'),
        ('other', 'P1 甲（2021-01-05 14:05）：笑死'),
    ], ['先等等', '好戏开场', '笑死', '新话'], ['新话'])
    original = deepcopy(value)
    a, b = crosses.option_additions({}, value)
    np.testing.assert_allclose(a, [.25, .5, .25])
    np.testing.assert_array_equal(b, [0, 0, 0])
    assert value == original
    value['option_A'], value['option_B'] = value['option_B'], value['option_A']
    value.update(human_option='A', winner='B')
    reverse = crosses.option_additions(dict(human_option='B', verdict='AI'), value)
    np.testing.assert_array_equal(reverse[0], b)
    np.testing.assert_array_equal(reverse[1], a)


def test_quotes_do_not_become_authored_bodies_and_prefix_suffix_survive():
    value = blind([
        ('self', '我（2021-01-05 14:00）：省吃俭用[引用 P1（甲）：刚发工资[图片]]三十年'),
        ('self', '[引用 甲：引用里才有]'),
        ('self', '[引用 甲：没结束的引用'),
    ], ['省吃俭用[引用 乙：另一引用]三十年'], ['引用里才有', '没结束的引用'])
    a, b = crosses.option_additions({}, value)
    np.testing.assert_array_equal(a, [1, 0, 0])
    np.testing.assert_array_equal(b, [0, 0, 0])


@pytest.mark.parametrize('speakers,expected', [
    (['P1 甲', 'P1 改名了'], 0),
    (['P1 甲', 'P2 乙'], 1),
    (['甲', '甲'], 0),
    (['甲', '乙'], 1),
])
def test_distinct_speakers_use_roster_ids_or_legacy_labels(speakers, expected):
    value = blind([('other', f'{name}（2021-01-05 14:00:01）：笑死') for name in speakers], ['笑死'])
    np.testing.assert_array_equal(crosses.option_additions({}, value)[0], [0, 1, expected])


def test_unidentified_speakers_do_not_invent_a_multi_person_echo():
    value = blind([('other', '笑死'), ('other', '笑死'),
                   ('other', 'P1 甲（2021-01-05 14:00）：笑死')], ['笑死'])
    np.testing.assert_array_equal(crosses.option_additions({}, value)[0], [0, 1, 0])


def test_quotes_and_media_only_bubbles_are_excluded_from_the_denominator():
    value = blind([('self', '嗯')], ['', '  ', '[图片]', '[引用 甲：嗯]', '嗯', '新的'], ['[语音]', '[video]'])
    a, b = crosses.option_additions({}, value)
    np.testing.assert_allclose(a, [.5, 0, 0])
    np.testing.assert_array_equal(b, [0, 0, 0])


@pytest.mark.parametrize('context,response,expected', [
    ('ＡＢ  C+1', 'ab\n c+1', 1),
    ('赚', '不赚', 0),
    ('赚？', '赚', 0),
    ('c+1', 'c-1', 0),
    ('[笑]', '[笑]', 1),
])
def test_normalization_keeps_negation_punctuation_and_meaningful_symbols(context, response, expected):
    np.testing.assert_array_equal(crosses.option_additions({}, blind([('self', context)], [response]))[0],
                                  [expected, 0, 0])


def test_header_parsing_is_context_only_and_role_comes_from_xml():
    value = blind([('other', '我(2021-01-05 14:00): 哈哈')],
                   ['我(2021-01-05 14:00): 哈哈'], ['哈哈'])
    a, b = crosses.option_additions({}, value)
    np.testing.assert_array_equal(a, [0, 0, 0])
    np.testing.assert_array_equal(b, [0, 1, 0])


def test_empty_and_unrelated_context_provide_no_repeat_support():
    for value in (blind([], ['嗯']), blind([('self', '另一句话')], ['嗯'])):
        for vector in crosses.option_additions({}, value):
            np.testing.assert_array_equal(vector, [0, 0, 0])
