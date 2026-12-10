"""Reference paths remain observations, symmetric and independent of labels."""
from copy import deepcopy

import numpy as np
import pytest

from src.judge.features import continuation_crosses as crosses


def inputs(history, refs, state='shifted'):
    blind = dict(relationship='private', option_A=['继续说'], option_B=['继续说'],
                 context_original=[history])
    observation = dict(state=state, context_message_refs=refs)
    return dict(response_role={option: deepcopy(observation)
                for option in ('option_A', 'option_B')}), blind


def test_earlier_self_refs_across_other_turns_are_deduplicated_and_option_symmetric():
    features, blind = inputs('<conversation_history><message role="self">我说过</message>'
        '<message role="other">插话</message></conversation_history>',
        ['context:0:0', 'context:0:0', 'context:0:1'])
    features['response_role']['option_B']['state'] = 'aligned'
    original = deepcopy((features, blind))
    a, b = crosses.option_additions(features, blind)
    np.testing.assert_allclose(a, [0.5, 0.5])
    np.testing.assert_allclose(b, [0.5, 0])
    assert (features, blind) == original
    features['response_role']['option_A'], features['response_role']['option_B'] = (
        features['response_role']['option_B'], features['response_role']['option_A'])
    blind.update(human_option='A', winner='B')
    features['response_role']['option_A'].update(reason='错误', alternative_reading='正常')
    reverse = crosses.option_additions(features, blind)
    np.testing.assert_array_equal(reverse[0], b)
    np.testing.assert_array_equal(reverse[1], a)


@pytest.mark.parametrize('history,refs', [
    ('<messages_to_reply><message role="other">问句</message></messages_to_reply>', ['context:0:0']),
    ('<conversation_history><message role="other">问句</message>'
     '<message role="self">最后本人</message></conversation_history>', ['context:0:1']),
    ('<conversation_history><message role="self">本人</message>'
     '<message role="other">插话</message></conversation_history>', []),
    ('<conversation_history><message role="self">本人</message>'
     '<message role="other">插话</message></conversation_history>', ['context:9:9']),
])
def test_absent_support_does_not_invent_a_self_continuation(history, refs):
    for vector in crosses.option_additions(*inputs(history, refs)):
        np.testing.assert_array_equal(vector, [0, 0])


def test_outer_sender_path_does_not_claim_ownership_of_quoted_content():
    features, blind = inputs('<conversation_history><message role="self">'
        '[引用 别人：我明天去] 好的</message><message role="other">嗯</message>'
        '</conversation_history>', ['context:0:0'], state='unknown')
    for vector in crosses.option_additions(features, blind):
        np.testing.assert_array_equal(vector, [1, 0])
