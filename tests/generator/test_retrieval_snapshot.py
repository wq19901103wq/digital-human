import json

import pytest

from leakage_support import historical
from src.data import online_history
from src.data.history import sources
from src.generator.history import HistoryError
from src.infrastructure.config import sha256_file
from src.infrastructure.storage import write_json


def test_full_snapshot_replaces_overlapping_chat_and_preserves_material_parent(tmp_path):
    old = historical(tmp_path / 'parent', self_account='owner')
    parent = sources.load(old.directory)
    new = tmp_path / 'new'
    historical(new, self_account='owner')
    purposes = json.loads((new / 'purposes.json').read_text())
    purposes['roles'] = {}
    purposes['protocol']['retrieval_only'] = True
    write_json(new / 'purposes.json', purposes)
    hashes = {n: sha256_file(new / n) for n in online_history.CORE}
    write_json(new / 'data_quality.json', dict(passed=True, source_hashes=hashes))
    for name in ('memory.pkl', 'search.sqlite', 'context-ids.json', 'contexts.npy'):
        (new / name).write_bytes(b'fixture')
    extra = ('data_quality.json', 'memory.pkl', 'search.sqlite', 'context-ids.json', 'contexts.npy')
    binding = dict(policy='verified_retrieval_snapshot_v1', parent='parent', account='owner',
                   parent_hashes={**parent.hashes, 'manifest.json': sha256_file(old.directory / 'manifest.json')},
                   files={**hashes, **{n: sha256_file(new / n) for n in extra}},
                   source_id=42, encoder=dict(model='m', tokenizer='t'))
    write_json(new / 'manifest.json', dict(id='new', online_only=True, online_snapshot=binding))
    cfg = dict(reply_pipeline=dict(memory=dict(account='owner', index_path='old',
               assets=dict(model='m', tokenizer='t', index='a'))),
               retriever=dict(context_logic=dict(worker='same')))
    replaced = online_history.snapshot_config(new, cfg)
    assert cfg['reply_pipeline']['memory']['index_path'] == 'old'
    assert replaced['reply_pipeline']['memory']['index_path'] == str(new / 'memory.pkl')
    assert replaced['retriever']['context_logic']['worker'] == 'same'
    assert replaced['retriever']['context_logic']['ids']['sha256'] == binding['files']['context-ids.json']
    effective = online_history.load(new, parent)
    assert effective.directory == new and effective._online_parent is parent
    assert len(effective.chats) == 1
    assert effective._online_snapshot['source_id'] == 42
    cfg['reply_pipeline']['memory']['account'] = 'another'
    with pytest.raises(HistoryError):
        online_history.snapshot_config(new, cfg)
    for invalid in ('not-an-id', True, -1):
        write_json(new / 'manifest.json', dict(id='new', online_only=True,
                                               online_snapshot=dict(binding, source_id=invalid)))
        with pytest.raises(HistoryError, match='采集'):
            online_history.load(new, parent)
    write_json(new / 'manifest.json', dict(id='new', online_only=True, online_snapshot=binding))
    effective = online_history.load(new, parent)
    (new / 'search.sqlite').write_bytes(b'changed')
    with pytest.raises(HistoryError):
        effective.check()
    with pytest.raises(HistoryError):
        online_history.load(new, parent)
