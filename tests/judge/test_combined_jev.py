import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from src.judge.scoring.jev import combined


@pytest.mark.parametrize('kind', ['group', 'private'])
def test_joint_request_is_blind_and_keeps_sections(kind, monkeypatch):
    blind = dict(relationship=kind, option_A=['稍等'], option_B=['行'], case_id='SECRET',
                 context_original=['<messages_to_reply><message role="other">明天去吗</message></messages_to_reply>'],
                 background=dict(self_identity=dict(speaker_id='P1', role='self', name='User', account='test-id'),
                                 facts=[]), human_option='B', human_reply=['SECRET'])
    wire = combined.request(blind)
    assert 'SECRET' not in str(wire) and 'test-id' not in wire['prompt']
    assert 'test-id' in wire['developer']
    expected = dict.fromkeys(('base', 'response_role', 'utterance_attribution'))
    parts = combined.channel.request_parts(blind, expected)
    assert wire['schema']['properties'] == {k: v['schema'] for k, v in parts.items()}
    assert wire['schema']['required'] == list(expected)
    assert not wire['schema']['additionalProperties']
    for key, part in parts.items():
        rule = part['prompt'].split('<case>\n' if key == 'base' else '输入：', 1)[0]
        assert f'[{key}]\n{rule}' in wire['prompt']
    payload = json.loads(wire['prompt'].split('[共享输入]\n')[1])
    assert payload['context'][0]['text'] == '明天去吗'
    calls = []
    client = SimpleNamespace(run=lambda prompt, schema: calls.append((prompt, schema)) or '{}')
    monkeypatch.setattr(combined.codex_transport, 'instructions', lambda _: nullcontext())
    with pytest.raises(ValueError):
        combined.extract(client, blind)
    assert calls == [(wire['prompt'], wire['schema'])]
