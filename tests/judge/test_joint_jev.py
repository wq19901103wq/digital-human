"""Public, synthetic regression coverage for the joint JEV adapter."""
from types import SimpleNamespace
import json

import numpy as np
import pytest

from src.infrastructure.config import ConfigError
from src.judge.scoring import registry
from src.judge.scoring.jev import joint, joint_worker
from src.llm import LLMError, LLMRefusal


def sample():
    case = dict(case_id='private-case-key', chat_type='group', human_reply=['yes'],
                context=[dict(sender='Alice', timestamp=6, is_self=False, text='@Test come?'),
                         dict(sender='Test', timestamp=8, is_self=True, text='Alice go')])
    states = [joint.state(case,r) for r in (case['human_reply'],['no'])]
    return case, states, dict(speaker_id='P1', role='self', account='private-subject', name='Test')


def test_joint_mode_is_separate_from_previous_model():
    assert registry.adapter_for('jev_joint_mlx') is joint
    assert registry.adapter_for('jev_mlx') is not joint
    assert registry.adapter_for('unknown') is None
    with pytest.raises(ConfigError):
        joint.build({'offline_judge':{}},{})


def test_redacted_blind_preserves_order_and_local_identity():
    case,states,identity = sample()
    b,_ = joint.prepare(case,states,identity)
    assert b['option_A']==['yes'] and b['option_B']==['no']
    wire = json.dumps(joint.messages(b,'format'))
    assert all(k not in wire for k in ('private-case-key','private-subject','Alice','Test','human_reply'))
    assert b['background']['self_identity']['account']=='P1'
    states[1]['draft'] = ['验证码']
    with pytest.raises(LLMRefusal):
        joint.prepare(case,states,identity)


def test_truncated_features_use_one_long_retry(monkeypatch):
    calls = []
    def chat(messages, json_mode):
        calls.append(json_mode)
        if len(calls)==1:
            raise LLMError('max_tokens')
        return '{}'
    model = joint.JointJudge.__new__(joint.JointJudge)
    model.feature_client = model.long_client = SimpleNamespace(chat=chat)
    model.layout = None
    model.instructions = ''
    model._check_sources = lambda: None
    monkeypatch.setattr(joint,'messages',lambda *args: [])
    monkeypatch.setattr(joint.channel,'parse_response',lambda *args: {})
    monkeypatch.setattr(joint.channel,'option_vectors',lambda *args: np.ones((2,392)))
    assert np.shape(model.extract({},{}))==(2,392)
    assert calls==[True,True]
    def refuse(*args,**kwargs):
        raise LLMRefusal('stop')
    model.feature_client.chat = refuse
    with pytest.raises(LLMRefusal):
        model.extract({},{})


@pytest.mark.parametrize('swap,margin,correct',[(False,0,True),(True,1,False),(True,-1,True)])
def test_blind_orientation_and_unchanged_margin(swap,margin,correct,monkeypatch):
    case,states,identity = sample()
    judge = joint.JointJudge.__new__(joint.JointJudge)
    judge._check_sources = lambda: None
    judge.background = SimpleNamespace(query=lambda _:dict(self_identity=identity))
    judge.feature_client = SimpleNamespace(cache_identity=lambda: {})
    judge.extract = lambda *args: [[0.]*392]*2
    def resolve(rows,*args):
        k, = rows
        assert rows[k]['states']==(states[::-1] if swap else states)
        assert set(rows[k])=={'states','vectors'}
        return {k:dict(margin=margin)}
    judge.cache = SimpleNamespace(resolve=resolve)
    monkeypatch.setattr(joint.cache,'memo',lambda *args:swap)
    assert judge._judge(case,['no']) is correct
    assert judge.last_verdict['margin']==margin


def test_author_render_is_single_draft_only():
    text = joint_worker.render(dict(draft=['Hi']),dict(ins='?',crit=dict(human='a',ai='b')))
    assert text=='[kind] choice\n[state] {"draft":["Hi"]}\n[question] ?\nA. human: a\nB. ai: b\n[decision]:'
