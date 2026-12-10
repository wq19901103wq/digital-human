"""Render already validated online timestamps without inferring event recency."""
from datetime import datetime, timezone

POLICY = 'online-message-time-v2'
INSTRUCTION = (
    '<message_time>消息行中的时间统一为 UTC。记录时间是已有消息记录的时间；'
    '输入时间是消息记录或新文本接收的时间，均不等于所述事件的发生时间。'
    '在线当前对话仅保留输入末条之前24小时内的消息，这个窗口不代表事件发生于近期。'
    '首次观察时间只表示系统何时首次看到消息，发送时间未知；'
    '不能据观察时间接近就认定两句话刚刚连续发生。'
    '以 unread 指向的消息为本轮回复对象，不用运行当天替代消息所在的时间语境。'
    '旧消息只能证明当时说过，不能自动证明现在仍在做、仍有同一安排或刚说过；'
    '只有本轮原文重新确认，才可把旧经历、状态或计划当作近况承接。'
    '接梗、玩笑中的“刚说”“还在”等时间前提也需要依据。'
    '发送时间未知就保留未知，不补出近期关系；可直接回应本轮消息。'
    'style_examples 只供参考表达，其中的事件和相对时间不属于本轮。</message_time>'
)


def prefix(message):
    basis = message.get('time_basis')
    label = {'recorded': '记录时间', 'first_observed': '首次观察时间；发送时间未知'}.get(basis, '输入时间')
    stamp = datetime.fromtimestamp(message['timestamp'], timezone.utc).isoformat(timespec='seconds')
    return f'[{label} {stamp}] '
