"""Direct-child history for online drafts; frozen experiment roles stay unchanged."""
from collections import defaultdict
import json
from pathlib import Path
import shutil

from src.data import history_build
from src.data.history import sources
from src.data.ingest import load_unified, message_identity
from src.data.sent_replies import excluded_examples, match_messages, text, timestamp
from src.infrastructure.config import sha256_file
from src.infrastructure.storage import write_json

POLICY = 'online_history_direct_child_v1'
CORE = ('messages.jsonl', 'purposes.json', 'fewshot_pool.jsonl', 'report.json')


def _manifest(directory):
    return json.loads((directory / 'manifest.json').read_text())


def _roles(parent):
    names = {entry['file'] for entry in parent.purpose['roles'].values()}
    sources.require(all(Path(name).name == name and name not in CORE for name in names),
                    '角色文件名非法')
    return sorted(names)


def _import(path, parent):
    messages = load_unified(path)
    sources.require(bool(messages), '新增历史不能为空')
    parent_sources = getattr(parent, '_online_source_chats', None)
    if parent_sources is None:
        from src.data.online import source_chat_mapping
        parent_sources = source_chat_mapping(parent)
    chats, identities, source_chats = defaultdict(list), set(), defaultdict(set)
    allowed = {'chat_id', 'source_chat_id', 'chat_type', 'chat_name', 'sender', 'is_self',
               'timestamp', 'text', 'time_basis', 'event'}
    for message in messages:
        sources.require(not set(message) - allowed, '新增历史包含未受支持字段')
        for field in ('chat_id', 'source_chat_id', 'chat_name', 'sender', 'text'):
            text(message.get(field))
        sources.require(type(message['is_self']) is bool, '新增历史本人标记必须是布尔值')
        timestamp(message['timestamp'])
        sources.require(message.get('time_basis') in ('recorded', 'first_observed'),
                        '新增历史缺少明确时间依据')
        event = message.get('event')
        sources.require(isinstance(event, dict) and event.get('schema') == 1
                        and type(event.get('reply_eligible')) is bool
                        and type(event.get('context_boundary')) is bool,
                        '新增历史缺少完整事件边界')
        text(event.get('id'))
        sources.require(not event['reply_eligible'] or event.get('kind') in ('text', 'quote'),
                        '媒体不能作为本人文字示例')
        chat, source = message['chat_id'], message['source_chat_id']
        sources.require(chat not in parent.chats and source not in parent_sources,
                        '线上扩展只允许父版本完全没有的原始聊天')
        rows = chats[chat]
        sources.require(not rows or (rows[-1].timestamp <= message['timestamp']
                        and rows[0].source_chat_id == source
                        and rows[0].chat_type == message['chat_type']), '新增聊天身份冲突或时间倒序')
        identity = (chat, event['id'])
        sources.require(identity not in identities, '新增历史事件 ID 重复')
        identities.add(identity)
        source_chats[source].add(chat)
        message['message_id'] = message_identity(message)
        rows.append(sources.Message(*(message.get(k) for k in sources.Message._fields)))
    sources.require(all(len(chats) == 1 for chats in source_chats.values()), '原始聊天 ID 映射不唯一')
    return messages, chats, source_chats


def _derive(messages, chats, mapping, evidence, protocol):
    bots = match_messages(chats, mapping, evidence)
    candidates = history_build.examples(messages, max_context=protocol.get('max_context', 8),
                                       segmentation=protocol.get('reply_segmentation'))
    excluded = excluded_examples(candidates, bots)
    rows = [{**row, 'source_provenance': 'explicit_human_marker'} for row in candidates
            if str(row['id']) not in excluded]
    return rows, dict(imported_messages=len(messages), candidate_examples=len(candidates),
                      matched_bot_messages=len(bots), excluded_bot_examples=len(candidates) - len(rows),
                      added_examples=len(rows))


def _append(path, parent_path, rows):
    shutil.copyfile(parent_path, path)
    with path.open('ab') as stream:
        if stream.tell():
            with path.open('rb') as original:
                original.seek(-1, 2)
                sources.require(original.read() == b'\n', '父 JSONL 必须以换行结束')
        for row in rows:
            stream.write((json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n').encode())


def build(parent_directory, export, ledger, directory):
    parent_directory, directory = Path(parent_directory), Path(directory)
    sources.require('online_history' not in _manifest(parent_directory), '禁止叠加线上扩展')
    parent = sources.load(parent_directory)
    messages, chats, mapping = _import(Path(export), parent)
    evidence = json.loads(Path(ledger).read_text())
    rows, counts = _derive(messages, chats, mapping, evidence, parent.protocol)
    roles = _roles(parent)
    parent_hashes = {**parent.hashes, 'manifest.json': sha256_file(parent_directory / 'manifest.json'),
                     **{name: sha256_file(parent_directory / name) for name in roles}}
    parent_stamps = {name: sources.stamp(parent_directory / name) for name in parent_hashes}
    directory.mkdir()
    shutil.copyfile(export, directory / 'online_messages.jsonl')
    shutil.copyfile(ledger, directory / 'sent_replies.json')
    for name in ('purposes.json', *roles):
        shutil.copyfile(parent_directory / name, directory / name)
    _append(directory / 'messages.jsonl', parent_directory / 'messages.jsonl', messages)
    _append(directory / 'fewshot_pool.jsonl', parent_directory / 'fewshot_pool.jsonl', rows)
    parent_report = json.loads((parent_directory / 'report.json').read_text())
    if 'total' in parent_report:
        parent_report['total'] += len(rows)
    write_json(directory / 'report.json', {**parent_report,
               'examples_sha256': sha256_file(directory / 'fewshot_pool.jsonl')})
    filenames = (*CORE, *roles, 'online_messages.jsonl', 'sent_replies.json')
    binding = dict(policy=POLICY, parent=parent_directory.name, parent_hashes=parent_hashes,
                   files={name: sha256_file(directory / name) for name in filenames}, counts=counts)
    write_json(directory / 'manifest.json', dict(id=directory.name, online_only=True, online_history=binding))
    parent.check()
    sources.require(parent_stamps == {name: sources.stamp(parent_directory / name) for name in parent_stamps},
                    '构建期间父版本发生变化')
    return binding


def _suffix(path, parent_path):
    with path.open('rb') as child, parent_path.open('rb') as parent:
        while chunk := parent.read(1024 * 1024):
            sources.require(child.read(len(chunk)) == chunk, '线上扩展修改了父版本前缀')
        return [json.loads(line) for line in child if line.strip()]


def load(directory, parent):
    directory = Path(directory)
    manifest = _manifest(directory)
    binding = manifest.get('online_history', {})
    sources.require(manifest.get('online_only') is True and binding.get('policy') == POLICY
                    and binding.get('parent') == parent.directory.name
                    and directory.resolve().parent == parent.directory.resolve().parent
                    and directory.resolve() != parent.directory.resolve(), '线上扩展父版本绑定不符')
    sources.require('online_history' not in _manifest(parent.directory), '禁止叠加线上扩展')
    roles = _roles(parent)
    expected_parent = {**parent.hashes, 'manifest.json': sha256_file(parent.directory / 'manifest.json'),
                       **{name: sha256_file(parent.directory / name) for name in roles}}
    sources.require(binding.get('parent_hashes') == expected_parent, '线上扩展父版本内容不符')
    filenames = {*CORE, *roles, 'online_messages.jsonl', 'sent_replies.json'}
    sources.require(set(binding.get('files', {})) == filenames, '线上扩展文件清单不完整')
    watched = [directory / name for name in (*sorted(filenames), 'manifest.json')]
    watched += [parent.directory / name for name in ('manifest.json', *roles)]
    stamps = [sources.stamp(path) for path in watched]
    effective = sources.load(directory)
    actual = {**effective.hashes, **{name: sha256_file(directory / name)
                                   for name in filenames - set(CORE)}}
    sources.require(actual == binding['files'], '线上扩展文件指纹不符')
    sources.require(all((directory / name).read_bytes() == (parent.directory / name).read_bytes()
                        for name in ('purposes.json', *roles)), '线上扩展修改了冻结角色或协议')
    messages, chats, mapping = _import(directory / 'online_messages.jsonl', parent)
    evidence = json.loads((directory / 'sent_replies.json').read_text())
    rows, counts = _derive(messages, chats, mapping, evidence, parent.protocol)
    sources.require(_suffix(directory / 'messages.jsonl', parent.files[0]) == messages
                    and _suffix(directory / 'fewshot_pool.jsonl', parent.files[2]) == rows
                    and counts == binding.get('counts'), '线上扩展派生材料与来源或发送记录不符')
    original_check = getattr(effective, '_online_original_check', effective.check)
    effective._online_original_check = original_check

    def check():
        original_check()
        parent.check()
        sources.require(stamps == [sources.stamp(path) for path in watched], '运行中线上扩展证据发生变化')

    effective.check = check
    effective.check()
    effective._online_parent = parent
    return effective


def material_sources(effective, source_sha256):
    if effective.hashes['messages.jsonl'] == source_sha256:
        return effective
    parent = getattr(effective, '_online_parent', None)
    sources.require(parent is not None and parent.hashes['messages.jsonl'] == source_sha256,
                    '材料原始来源不匹配')
    return parent
