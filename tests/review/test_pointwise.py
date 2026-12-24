import hashlib
import json
import math
import os
from unittest.mock import Mock

import pytest

from src.review import pointwise


def production(tmp_path, monkeypatch, threshold=0.1):
    folder = tmp_path / 'judges' / 'j-local'
    folder.mkdir(parents=True)
    files = ['adapter.safetensors', 'paired.json', 'question.json']
    for name in files:
        (folder / name).write_text('fixture')
    source = pointwise.Path(pointwise.adapter.__file__).parent
    cfg = dict(mode='jev_joint_mlx', score_protocol='joint_single_rank_v1',
               runtime=dict(model=str(folder), echo=-1., python='python', files={}),
               assets={name: pointwise.sha256_file(folder / name) for name in files},
               implementation={name: pointwise.sha256_file(source / name)
                               for name in ('adapter.py', 'joint_worker.py')})
    raw = json.dumps(cfg).encode()
    (folder / 'config.json').write_bytes(raw)
    policy = dict(config_sha256=hashlib.sha256(raw).hexdigest(), threshold=threshold)
    (tmp_path / 'send-review.json').write_text(json.dumps({'j-local': policy}))
    monkeypatch.setattr(pointwise.versions, 'PRIVATE', tmp_path)
    monkeypatch.setattr(pointwise.versions, 'JUDGE_ROOT', tmp_path / 'judges')
    monkeypatch.setattr(pointwise.versions, 'load_pointers',
                        lambda: dict(production_judge='j-local', iteration_judge='j-other'))
    return folder


def conversation():
    return dict(context=[dict(sender='A', is_self=False, text='Hello there')])


@pytest.mark.parametrize('logit,decision', [(-8., 'block'), (0., 'allow'), (1., 'allow')])
def test_final_draft_only(tmp_path, monkeypatch, logit, decision):
    production(tmp_path, monkeypatch, threshold=.5)
    guard = pointwise.select()
    assert guard is pointwise.select()
    guard.worker = Mock()
    guard.worker.request.return_value = [dict(standalone=[logit, logit], margin=0.)]
    result = guard.review(conversation(), ['Hello there'])
    assert result['decision'] == decision
    assert result['model'] == 'j-local' and result['score'] == pytest.approx(1 / (1 + math.exp(-logit)))
    assert bool(result['issues']) == (decision == 'block')
    payload = guard.worker.request.call_args.args[1]
    assert payload['states'][0] == payload['states'][1]
    assert payload['echo'] == [-1., -1.]


def test_unconfigured_disabled_and_incompatible(tmp_path, monkeypatch):
    folder = production(tmp_path, monkeypatch)
    guard = pointwise.select()
    assert guard is not None
    monkeypatch.setattr(pointwise.versions, 'load_pointers', lambda: dict(production_judge='j-new'))
    assert pointwise.select() is None
    monkeypatch.setattr(pointwise.versions, 'load_pointers', lambda: dict(production_judge='j-local'))
    (folder / 'config.json').write_text('{}')
    assert pointwise.select() is None
    (tmp_path / 'send-review.json').unlink()
    assert pointwise.select() is None


@pytest.mark.parametrize('threshold', [True, 0, 1, -1, 'x', float('nan')])
def test_bad_threshold_uses_original_review(tmp_path, monkeypatch, threshold):
    production(tmp_path, monkeypatch, threshold)
    assert pointwise.select() is None


@pytest.mark.parametrize('answer', [None, [0., 1.], [float('inf')] * 2, ['a', 'a']])
def test_no_implicit_allow_on_failure(tmp_path, monkeypatch, answer):
    production(tmp_path, monkeypatch)
    guard = pointwise.select()
    guard.worker = Mock()
    if answer is None:
        guard.worker.request.side_effect = TimeoutError
    else:
        guard.worker.request.return_value = [dict(standalone=answer)]
    assert guard.review(conversation(), ['draft']) is None
    guard.worker.close.assert_called_once()


@pytest.mark.skipif(os.getenv('DH_TEST_LOCAL_REVIEW') != '1', reason='requires local production model')
def test_local_production_review():
    guard = pointwise.select()
    assert guard is not None
    try:
        for draft in (['Hello there'], ['I see', 'What happened?']):
            result = guard.review(conversation(), draft)
            assert result and result['policy'] == 'pointwise'
            assert (result['decision'] == 'block') == (result['score'] < guard.threshold)
    finally:
        guard.worker.close()
