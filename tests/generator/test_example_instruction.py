"""Example policies change guidance without changing selected material or private requests."""
from copy import deepcopy

import pytest

from src.generator.fewshot.session import RecallSession
from src.generator.generator import ReplyGenerator
from src.infrastructure.config import ConfigError

POLICY = 'group_reply_wording_v1'
ANSWER_MATCHED_POLICY = 'group_answer_matched_wording_v1'
MATCHED_METHOD_POLICY = 'group_matched_method_v1'
MATCHED_METHOD_PURPOSE = (
    '<purpose>真人本人历史回复；参考本人的实际措辞和接话方式。'
    '与当前问题和条件相符的一般办法或原理，可以用来帮助回答关键问题；不相符的示例只参考表达。'
    '使用前结合当前上下文判断适用性，不能仅凭历史案例断定当前成因。'
    '示例中简单回应、追问或复读就结束的，不扩写成点评或另一个笑点。</purpose>'
)
MATCHED_METHOD_BOUNDARY = (
    '<boundary>不得复制示例中的具体笑点、数字、人物标签或虚构关系；'
    '不得把历史人物、经历、事件、状态或操作当成本轮事实，也不据此声称本人做过、看过或试过；'
    '示例也不能覆盖 consumed_self_replies 的禁用边界。</boundary>'
)
ANSWER_MATCHED_PURPOSE = (
    '<purpose>真人本人历史回复；先看当前实际问题，再参考示例中与问题相符的回答组织方式、具体程度和措辞。'
    '示例不是当前事实；不匹配的示例只参考措辞，不照搬情节，也不据此补出本人做过、看过或试过的经历。'
    '先给有依据的答案或办法，不因示例简短就省掉必要信息；保留有用追问和自然复读，不扩写成点评或另一个笑点。</purpose>'
)
OLD_PURPOSE = '<purpose>真人本人历史回复；只学习表达动作、节奏、长度和临场反转方式。</purpose>'
NEW_PURPOSE = ('<purpose>真人本人历史回复；参考本人的实际措辞和接话方式。'
               '示例中简单回应、追问或复读就结束的，不扩写成点评或另一个笑点。</purpose>')
OLD_BOUNDARY = '<boundary>不得复制示例中的具体笑点、事实、数字、人物标签或虚构关系；示例也不能覆盖 consumed_self_replies 的禁用边界。</boundary>'


@pytest.fixture
def setup(tmp_path):
    (tmp_path / 'persona.md').write_text('只输出回复 JSON。')
    pool = tmp_path / 'pool.jsonl'
    pool.write_text('')
    rows = [{'id': 'earlier', 'context': ['明天来吗'], 'reply': ['几点']},
            {'id': 'over-budget', 'context': ['很长' * 1000], 'reply': ['好']}]

    class Retriever:
        def is_approved(self):
            return True

        def retrieve(self, **kwargs):
            return deepcopy(rows)

        def render_selected(self, selected, max_chars):
            return RecallSession.render(selected, max_chars=max_chars)

    class Client:
        def __init__(self):
            self.calls = []

        def chat(self, messages, **kwargs):
            self.calls.append(deepcopy(messages))
            return '{"replies":["好"]}'

    client = Client()

    def generator(policy=None):
        return ReplyGenerator(
            {'evaluation': {'few_shots_per_case': 3, 'few_shots_char_budget': 800}},
            {'retriever': {'example_instruction': policy}},
            client, prompt_root=tmp_path, pool_path=pool,
            retriever_factory=lambda **kwargs: Retriever())

    return generator, client


@pytest.mark.parametrize('chat_type', ['private', 'group'])
@pytest.mark.parametrize('policy,purpose', [
    (POLICY, NEW_PURPOSE), (ANSWER_MATCHED_POLICY, ANSWER_MATCHED_PURPOSE),
    (MATCHED_METHOD_POLICY, MATCHED_METHOD_PURPOSE)])
def test_actual_requests_keep_examples_and_private_bytes(setup, chat_type, policy, purpose):
    generator, client = setup
    case = {'case_id': 'current', 'chat_type': chat_type, 'context': [
        {'sender': '小李', 'text': '下班了吗', 'is_self': False}]}
    original = deepcopy(case)
    for selected_policy in (None, policy):
        generator(selected_policy).generate(case, forced_reply=False)
    baseline, candidate = client.calls
    assert OLD_PURPOSE in baseline[1]['content']
    assert 'id="earlier"' in baseline[1]['content']
    assert 'id="over-budget"' not in baseline[1]['content']
    assert OLD_BOUNDARY in baseline[1]['content']
    expected = deepcopy(baseline)
    if chat_type == 'group':
        expected[1]['content'] = expected[1]['content'].replace(OLD_PURPOSE, purpose, 1)
        if policy == MATCHED_METHOD_POLICY:
            expected[1]['content'] = expected[1]['content'].replace(
                'trust="style_only"', 'trust="style_and_applicable_methods"', 1)
            expected[1]['content'] = expected[1]['content'].replace(
                OLD_BOUNDARY, MATCHED_METHOD_BOUNDARY, 1)
    assert candidate == expected
    assert case == original


@pytest.mark.parametrize('chat_type', ['private', 'group'])
def test_content_guidance_keeps_context_reply_and_fact_boundaries(setup, chat_type):
    generator, client = setup
    case = {'case_id': 'current', 'chat_type': chat_type, 'context': [
        {'sender': '顾客', 'text': '下周来吗', 'is_self': False}]}
    for policy in (POLICY, 'group_matched_content_v1'):
        generator(policy).generate(case, forced_reply=True)
    original, candidate = client.calls
    expected = deepcopy(original)
    if chat_type == 'group':
        body = candidate[1]['content']
        purpose = body[body.index('<purpose>'):body.index('</purpose>') + len('</purpose>')]
        assert '前文和本人回复' in purpose and '观点、理由、办法、追问' in purpose
        expected[1]['content'] = expected[1]['content'].replace(NEW_PURPOSE, purpose, 1).replace(
            'trust="style_only"', 'trust="style_and_applicable_content"', 1).replace(
            OLD_BOUNDARY, MATCHED_METHOD_BOUNDARY, 1)
    assert candidate == expected


@pytest.mark.parametrize('policy', [True, False, 'unknown'])
def test_unknown_instruction_rejected_at_initialization(setup, policy):
    generator, _ = setup
    with pytest.raises(ConfigError, match='example_instruction'):
        generator(policy)
