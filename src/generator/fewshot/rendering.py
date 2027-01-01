"""Render prepared examples without repeating their source certification."""
from functools import lru_cache
import re


MODE = 'prepared_example_memory_comparison_v1'
CAPACITY = 256
GROUP_EXAMPLE_INSTRUCTION = 'group_reply_wording_v1'
GROUP_EXAMPLE_PURPOSE = (
    '<purpose>真人本人历史回复；参考本人的实际措辞和接话方式。'
    '示例中简单回应、追问或复读就结束的，不扩写成点评或另一个笑点。</purpose>'
)
GROUP_ANSWER_MATCHED_INSTRUCTION = 'group_answer_matched_wording_v1'
GROUP_ANSWER_MATCHED_PURPOSE = (
    '<purpose>真人本人历史回复；先看当前实际问题，再参考示例中与问题相符的回答组织方式、具体程度和措辞。'
    '示例不是当前事实；不匹配的示例只参考措辞，不照搬情节，也不据此补出本人做过、看过或试过的经历。'
    '先给有依据的答案或办法，不因示例简短就省掉必要信息；保留有用追问和自然复读，不扩写成点评或另一个笑点。</purpose>'
)
GROUP_MATCHED_METHOD_INSTRUCTION = 'group_matched_method_v1'
GROUP_MATCHED_METHOD_PURPOSE = (
    '<purpose>真人本人历史回复；参考本人的实际措辞和接话方式。'
    '与当前问题和条件相符的一般办法或原理，可以用来帮助回答关键问题；不相符的示例只参考表达。'
    '使用前结合当前上下文判断适用性，不能仅凭历史案例断定当前成因。'
    '示例中简单回应、追问或复读就结束的，不扩写成点评或另一个笑点。</purpose>'
)
GROUP_MATCHED_CONTENT_INSTRUCTION = 'group_matched_content_v1'
GROUP_MATCHED_CONTENT_PURPOSE = (
    '<purpose>把每个示例的前文和本人回复连起来看，先看本人当时在回谁、回应什么。'
    '当前话头和条件相符时，优先借用本人回答里的观点、理由、办法、追问或接梗思路。'
    '原话放在当前对话里仍然贴切，可以直接用。只适用一部分就只借那一点。'
    '只碰巧提到相同词语时只参考措辞，不必硬套。接住话就停。</purpose>'
)
GROUP_MATCHED_METHOD_BOUNDARY = (
    '<boundary>不得复制示例中的具体笑点、数字、人物标签或虚构关系；'
    '不得把历史人物、经历、事件、状态或操作当成本轮事实，也不据此声称本人做过、看过或试过；'
    '示例也不能覆盖 consumed_self_replies 的禁用边界。</boundary>'
)
GROUP_EXAMPLE_PURPOSES = {
    GROUP_EXAMPLE_INSTRUCTION: GROUP_EXAMPLE_PURPOSE,
    GROUP_ANSWER_MATCHED_INSTRUCTION: GROUP_ANSWER_MATCHED_PURPOSE,
    GROUP_MATCHED_METHOD_INSTRUCTION: GROUP_MATCHED_METHOD_PURPOSE,
    GROUP_MATCHED_CONTENT_INSTRUCTION: GROUP_MATCHED_CONTENT_PURPOSE,
}
GROUP_EXAMPLE_TRUST = {
    GROUP_MATCHED_METHOD_INSTRUCTION: 'style_and_applicable_methods',
    GROUP_MATCHED_CONTENT_INSTRUCTION: 'style_and_applicable_content',
}
GROUP_EXAMPLE_CONTEXT = 'group_recent_turns_v1'
GROUP_EXAMPLE_LATEST_TURN = 'group_latest_turn_v1'


def apply_example_instruction(block, policy):
    block = re.sub(r'<purpose>[^<]*</purpose>', GROUP_EXAMPLE_PURPOSES[policy], block, count=1)
    if policy in GROUP_EXAMPLE_TRUST:
        block = block.replace('trust="style_only"', f'trust="{GROUP_EXAMPLE_TRUST[policy]}"', 1)
        block = re.sub(r'<boundary>[^<]*</boundary>', GROUP_MATCHED_METHOD_BOUNDARY, block, count=1)
    return block


def recent_turn_start(speakers):
    starts, previous = [], None
    for index, speaker in enumerate(speakers):
        if not speaker[0] or speaker != previous:
            starts.append(index)
        previous = speaker
    return starts[-3] if len(starts) > 3 else 0


def recent_example_turns(block):
    from xml.etree import ElementTree as ET
    if not block:
        return block
    root = ET.fromstring(block)
    for context in root.findall('example/context'):
        messages = list(context)
        start = recent_turn_start((m.get('sender'), m.get('identity')) for m in messages)
        if start:
            for message in messages[:start]:
                context.remove(message)
            context.set('view', 'recent_speaker_turns')
    return ET.tostring(root, encoding='unicode', short_empty_elements=False)


def mark_latest_example_turn(block):
    from xml.etree import ElementTree as ET
    if not block:
        return block
    root = ET.fromstring(block)
    for context in root.findall('example/context'):
        messages = list(context)
        if not messages:
            continue
        latest = messages[-1]
        speaker = (latest.get('sender'), latest.get('identity'))
        for message in reversed(messages):
            if message is not latest and (
                    not speaker[0] or (message.get('sender'), message.get('identity')) != speaker):
                break
            message.set('position', 'latest_speaker_turn')
    return ET.tostring(root, encoding='unicode', short_empty_elements=False)


class PreparedExamples:
    """Shared pool references and a bounded cache of selected example bodies.

    The pool owns source certification. IDs only locate candidates here; the
    complete supplied content must equal a prepared row before it can reuse
    that certification. Query-specific retrieval traces are not source facts.
    """

    def __init__(self, rows):
        by_id = {}
        for position, row in enumerate(rows):
            by_id.setdefault(str(row['id']), []).append(position)
        self._positions = by_id
        # Materialize only selected bodies, using prepared offsets for indexed
        # pools. Cache entries are private and never returned to callers.
        self._body = lru_cache(maxsize=CAPACITY)(lambda position: dict(rows[position]))

    def get(self, key):
        from ..history import HistoryError
        positions = self._positions.get(str(key), ())
        if len(positions) != 1:
            raise HistoryError(f'参考示例不存在或 ID 不唯一: {key}')
        return dict(self._body(positions[0]))

    def contains(self, row):
        content = {key: value for key, value in row.items() if key != 'retrieval_features'}
        return any(content == self._body(position)
                   for position in self._positions.get(str(row.get('id')), ()))

    @property
    def stats(self):
        info = self._body.cache_info()
        return dict(identities=len(self._positions), resident_bodies=info.currsize,
                    capacity=info.maxsize, hits=info.hits, misses=info.misses)


def render_selected(session, rows, max_chars=2500):
    pool = session.pool
    if pool.history_sources is not None:
        pool.check()
        if pool.render_path:
            from src.generator.history import HistoryError
            raise HistoryError('历史示例不能替换展示文本')
        prepared = pool._render_examples
        for row in rows:
            if not prepared.contains(row):
                pool.history_sources.validate(row, example=True)
    render_rows = pool._render_rows_by_id
    if render_rows:
        rows = [render_rows.get(str(row.get('id')), row) for row in rows]
    return session.render(rows, max_chars=max_chars)
