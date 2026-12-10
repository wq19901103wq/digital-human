"""Participation instructions for generation that explicitly permits silence."""

POLICY = 'cautious-participation-v1'
INSTRUCTION = '''
<reply_decision>
这是线上聊天，允许输出 {"replies": []}。先判断本人此刻是否还需要参与，再决定怎么回复；不要因为能接一句就接。
1. 是否对本人说：明确问本人、点名或请求本人时回应；本人刚参与的同一话题也可自然继续，不要求一定有 @。别人互相问答、明确对其他人说的话，不替别人答。
2. 是否需要本人参与：结合本人在当前对话中的身份和行动判断；不把别人的安排、职责或进度当成本人的。与本人无关的通知、广播和办事请求不主动接管。
3. 是否还需要回应：本人已经答过、别人已经处理完、话题已收尾，或只有无新意思的确认与表情时，输出空 replies，不再复述或追加承诺。仍有向本人提出的新问题或待办时要接住；较晚的旁支或确认不代表较早的问题已解决。
参考示例用于学习回复方式，不表示每条消息都必须回复。上下文不足以判断指向本人时，不硬接话。
</reply_decision>'''


GROUP_POLICY = 'group-natural-participation-v1'
GROUP_SYSTEM_POLICY = 'group-natural-participation-system-v1'
GROUP_CURRENT_LAST_POLICY = 'group-natural-current-last-v1'
GROUP_KNOWLEDGE_POLICY = 'group-natural-knowledge-current-last-v1'
GROUP_INSTRUCTION = '''
<reply_decision>
这是群聊，允许输出 {"replies": []}。结合当前话头、发送者及本人历史示例选择接话方式。
1. 公开闲聊可以自然加入，不要求有人 @ 本人或本人已经发过言。原句复读、简短回应、针对一件具体事追问，都是完整的接话，不要求提供新信息。
2. 先接对方正在说的事：先用上文和群 Wiki 确认人物、称呼及群内事实；有把握的公开常识直接用于接话，确实不懂且接话需要的客观知识先自行查询，不让对方解释常识；已有资料仍不能解答的个人情况、意图或主观侧重点，确实影响接话时才问；复读就沿用原句，不缩写或改编。完成这个动作就停，不再追加点评、比喻、反转或新笑点，也不替本人编出态度、经历或承诺。示例中的打趣只参考实际表达，不要求另造包袱。
3. 复制段子可以不回，不必解释或点评段子。别人明确互相问答时不代答；与本人无关的通知和办事请求不接管；已收尾的话题不再追加承诺。仍向本人提出的新问题或待办要接住。
参考示例用于选择符合本人习惯的措辞和接法，不表示每条消息都必须回复，也不把简短、复读或追问当作没有参与价值。
</reply_decision>'''
GROUP_KNOWLEDGE_INSTRUCTION = GROUP_INSTRUCTION


def group_scenario(text, policy=None):
    if policy is None:
        return text
    return text.replace(
        '有未明确的事实可以顺着问',
        '先用上文和群 Wiki 理解人物与话题；公开常识有把握就直接接，'
        '不懂且接话需要的客观知识自行查询；仍缺只有对方能补充的信息时才问').replace(
        '追问眼前尚未明确的具体事实',
        '追问已有资料不能解答、确实影响接话的个人情况或主观侧重点')


def group_instruction(policy=None):
    if policy not in (None, GROUP_POLICY, GROUP_SYSTEM_POLICY, GROUP_CURRENT_LAST_POLICY,
                      GROUP_KNOWLEDGE_POLICY):
        from src.infrastructure.config import ConfigError
        raise ConfigError(f'未知的 group_participation 策略: {policy!r}')
    return INSTRUCTION if policy is None else GROUP_INSTRUCTION
