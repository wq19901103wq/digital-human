"""Render confirmed automation provenance without changing account identity."""
from src.data.sent_replies import BOT_SOURCE

INSTRUCTION = ('<reply_source>标为[机器人代发]或reply_source=confirmed_bot的旧话是已确认的机器人代发，'
               '仍属于本人账号，只用于理解对话经过；不能用作本人的表达习惯、偏好或真实状态证据，'
               '也不要主动延续其中自创的梗或人设。别人明确引用或追问时，只接当前话头，'
               '不能顺势强化旧话中的编造。没有标记不等于已证明是手动发送。'
               '来源标记仅供内部理解，禁止在回复中输出。</reply_source>')


def prefix(message):
    return '[机器人代发] ' if message.get('reply_source') == BOT_SOURCE else ''


def instruction(context):
    return INSTRUCTION if any(prefix(message) for message in context) else ''
