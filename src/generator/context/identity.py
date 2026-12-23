"""Explicit account identity without changing historical example selection."""
import re
from html import escape
from xml.etree import ElementTree as ET

from src.infrastructure.config import ConfigError

POLICY = 'named-self-v1'
QUOTE_POLICY = 'group-visible-quote-v1'
_QUOTE = re.compile(r'\[引用\s+([^：:\n]+)[：:]([^\]\n]*)\]')
_RPA_QUOTE = re.compile(r'「引用[：:]\s*([^：:\n]+)[：:]([^」]*)」')


def _xml_text(value):
    # XML 1.0 normalizes literal line endings before exposing parsed text.
    return str(value or '').replace('\r\n', '\n').replace('\r', '\n')


def _xml_sender(value):
    # The renderer strips names, then emits a literal XML attribute. XML also
    # normalizes literal tabs and newlines in attributes to spaces.
    return _xml_text(str(value or '').strip()).replace('\n', ' ').replace('\t', ' ')


class NamedIdentity:
    def __init__(self, name):
        if not isinstance(name, str) or not name.strip() or any(c in name for c in '\r\n<>'):
            raise ConfigError('named-self-v1 requires a nonempty self_name')
        self.name = name.strip()

    @staticmethod
    def role(message):
        flag = message.get('is_self')
        return '本人' if flag is True else '其他人' if flag is False else '身份未标明'

    def text(self, text, context, *, quote_policy=None):
        from .reply_source import prefix as source_prefix

        def quote(match):
            name, content = match.groups()
            # A quote must match a visible source message. A matching display
            # name alone never resolves duplicate names or an unseen speaker.
            matches = [m for m in context
                     if str(m.get('sender', '')).strip() == name.strip()
                     and str(m.get('text', '')).strip() == content.strip()]
            roles = {self.role(m) for m in matches}
            source = source_prefix(matches[0]) if matches and all(source_prefix(m) for m in matches) else ''
            role = next(iter(roles)) if len(roles) == 1 else '身份未标明'
            return f'[引用 {source}[{role}] {name}：{content}]'
        def observed_quote(match):
            rendered = quote(match)
            name, content = match.groups()
            sources = [m for m in context
                       if str(m.get('text', '')).strip() == content.strip()]
            if any(str(m.get('sender', '')).strip() == name.strip() for m in sources):
                return rendered
            identities = {(str(m.get('sender', '')).strip(), self.role(m), source_prefix(m))
                          for m in sources}
            if len(identities) == 1:
                sender, role, source = next(iter(identities))
                if sender and role != '身份未标明':
                    rendered += (f'[引用核对：原文与上文{source}[{role}] {sender}的发言相同；'
                                 '不能据此确认昵称归属]')
            return rendered
        rendered = _QUOTE.sub(quote, str(text))
        return _RPA_QUOTE.sub(observed_quote, rendered) if quote_policy == QUOTE_POLICY else rendered

    def line(self, message, context, *, quote_policy=None):
        from .reply_source import prefix as source_prefix

        return (source_prefix(message) + f'[{self.role(message)}] {message.get("sender", "?")}: '
                f'{self.text(message.get("text", ""), context, quote_policy=quote_policy)}')

    def rule(self):
        return (f'<speaker_identity>你就是{escape(self.name)}，以本人身份回复。'
                '当前聊天的[本人]和参考对话的 identity="本人" 均表示你；'
                '[其他人]和 identity="其他人" 表示聊天对象。'
                '引用中的身份标记表示被引用者，不是引用这句话的人。'
                '[身份未标明]不可仅凭同名认定身份。参考对话的 response 是本人的历史回复。'
                '</speaker_identity>\n')

    def examples(self, block, rows, ids):
        """Annotate only examples already admitted by the original byte budget.

        The caller has validated these rows and rendered their original text.
        No extra example is admitted or removed by identity annotation.
        """
        if not ids:
            return block
        root = ET.fromstring(block)
        by_id = {str(row['id']): row for row in rows}
        if [node.get('id') for node in root.findall('example')] != [str(i) for i in ids]:
            raise ConfigError('Identity rendering requires the selected example IDs')
        for example in root.findall('example'):
            row = by_id[example.get('id')]
            context = row.get('context_messages') or [{'text': text} for text in row['context']]
            nodes = example.findall('context/message')
            if len(nodes) != len(context):
                raise ConfigError('Identity rendering requires the original context')
            for i, (node, message) in enumerate(zip(nodes, context)):
                if (node.get('sender', '') != _xml_sender(message.get('sender'))
                        or (node.text or '') != _xml_text(message.get('text'))):
                    raise ConfigError('Identity rendering cannot annotate substituted example text')
                node.set('identity', self.role(message))
                node.text = self.text(node.text or '', context[:i])
            replies = row.get('reply_messages') or [{'text': text} for text in row['reply']]
            responses = example.findall('response/message')
            if len(responses) != len(replies):
                raise ConfigError('Identity rendering requires the original response')
            for i, (node, message) in enumerate(zip(responses, replies)):
                if (message.get('is_self') is False
                        or node.get('sender', '') != _xml_sender(message.get('sender'))
                        or (node.text or '') != _xml_text(message.get('text'))):
                    raise ConfigError('Identity rendering requires a verified self response')
                node.set('identity', '本人')
                node.text = self.text(node.text or '', [*context, *replies[:i]])
        return ET.tostring(root, encoding='unicode', short_empty_elements=False)
