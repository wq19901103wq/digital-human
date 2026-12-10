"""Versioned rendering of older confirmed bot messages in group context."""
from src.data.sent_replies import BOT_SOURCE

POLICY = 'group-recent20-bot-history-v1'
HIDDEN = '[较早机器人代发措辞已隐去；不据此推断具体内容]'


def project(context, unread, chat_type, policy):
    if policy is None or chat_type != 'group':
        return context
    references = '\n'.join([str(unread or ''), *(str(m.get('text', '')) for m in context
                           if m.get('reply_source') != BOT_SOURCE)])
    cutoff = max(0, len(context) - 20)
    return [dict(message, text=HIDDEN)
            if i < cutoff and message.get('reply_source') == BOT_SOURCE
            and str(message.get('text', '')).strip()
            and str(message['text']).strip() not in references else message
            for i, message in enumerate(context)]
