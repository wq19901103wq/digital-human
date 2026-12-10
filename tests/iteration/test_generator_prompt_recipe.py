"""Prompt-only candidates retain archived learned assets and their provenance."""
import json
from contextlib import nullcontext

import pytest

from src.infrastructure.config import sha256_file
from src.iteration import branches, training, versions


@pytest.mark.parametrize('entry', ['direct', 'branch'])
@pytest.mark.parametrize('recipe,marker', [
    ('conversation_rhythm_self_evidence', '<self_evidence>'),
    ('conversation_rhythm_known_consistency', '<known_consistency>'),
    ('conversation_rhythm_fact_boundary', '对外部当前状况或普遍规则的推测'),
    ('conversation_rhythm_group_intent', '对外部当前状况或普遍规则的推测'),
    ('conversation_rhythm_group_plain', '对外部当前状况或普遍规则的推测'),
    ('conversation_rhythm_group_recipient', '对外部当前状况或普遍规则的推测'),
    ('conversation_rhythm_group_grounded', '群聊中不补写本人的未知经历'),
    ('conversation_rhythm_private_grounded', '群聊中不补写本人的未知经历'),
    ('conversation_rhythm_private_turn_grounded', '群聊中不补写本人的未知经历'),
    ('conversation_rhythm_private_fact_grounded', '群聊中不补写本人的未知经历'),
    ('conversation_rhythm_private_consistent', '私聊也只使用有依据的个人事实'),
    ('conversation_rhythm_group_receive', '私聊也只使用有依据的个人事实'),
    ('conversation_rhythm_group_no_punchline', '私聊也只使用有依据的个人事实'),
    ('conversation_rhythm_group_final_pass', '私聊也只使用有依据的个人事实'),
    ('conversation_rhythm_group_preserve_turn', '私聊也只使用有依据的个人事实'),
    ('conversation_rhythm_group_stance_scope', '私聊中，接着本人已经展开的话说'),
    ('conversation_rhythm_group_feedback_scoped', '私聊中，接着本人已经展开的话说'),
    ('conversation_rhythm_group_inquiry', '私聊中，接着本人已经展开的话说'),
    ('conversation_rhythm_group_inquiry_intent', '私聊中，接着本人已经展开的话说'),
    ('conversation_rhythm_group_inquiry_reply', '私聊中，接着本人已经展开的话说'),
    pytest.param('conversation_rhythm_group_inquiry_answer_first', '私聊中，接着本人已经展开的话说',
                 id='inquiry_answer_first'),
    ('conversation_rhythm_group_pending_turn', '私聊中，接着本人已经展开的话说'),
    ('conversation_rhythm_group_bot_followup', '私聊中，接着本人已经展开的话说'),
    ('conversation_rhythm_current_content', '当前真正需要回应的内容'),
    ('conversation_rhythm_group_grounded_turn', '私聊中，接着本人已经展开的话说'),
    ('conversation_rhythm_group_shared_knowledge', '私聊中，接着本人已经展开的话说'),
    ('conversation_rhythm_group_feedback_action', '私聊中，接着本人已经展开的话说'),
    ('conversation_rhythm_group_debate', '私聊中，接着本人已经展开的话说'),
    ('conversation_rhythm_group_debate_before_turn', '私聊中，接着本人已经展开的话说'),
    ('conversation_rhythm_group_direct', '私聊也只使用有依据的个人事实'),
    ('conversation_rhythm_group_echo', '私聊也只使用有依据的个人事实'),
    ('conversation_rhythm_group_specific', '私聊也只使用有依据的个人事实'),
    ('conversation_rhythm_group_boundary', '私聊也只使用有依据的个人事实'),
    ('conversation_rhythm_group_interaction', '对外部当前状况或普遍规则的推测'),
    ('conversation_rhythm_group_stance', '对外部当前状况或普遍规则的推测'),
    ('conversation_rhythm_group_reply', '对外部当前状况或普遍规则的推测'),
    ('conversation_rhythm_group_turn', '不自动沿用上文中标为本人的点评'),
    ('conversation_rhythm_group_participation', '只完成当前需要的接话动作'),
    ('conversation_rhythm_private_intent', '对外部当前状况或普遍规则的推测'),
    ('conversation_rhythm_private_banter', '对外部当前状况或普遍规则的推测'),
    ('conversation_rhythm_private_style_source', '不自动沿用上文中标为本人的表达方式'),
    ('conversation_rhythm_emotion_scale', '<emotion_scale>'),
    ('conversation_rhythm_emotion_patience', '克制多余安慰时仍保留耐心'),
    ('conversation_rhythm_pending_question', '先回应所问，再决定是否补充看法'),
    pytest.param('conversation_rhythm_banter', '对方在开玩笑、夸张或调侃时', id='banter'),
    pytest.param('conversation_rhythm_unsettled', '对话中的疑问、猜测、愿望和条件', id='unsettled'),
    ('conversation_rhythm_action_state', '按上下文已经确认的进展接话'),
    pytest.param('conversation_rhythm_acknowledgment', '只需要表示收到、同意或简单附和时',
                 id='acknowledgment'),
    ('conversation_rhythm_participant_action', '从本人在当前互动中的位置接话'),
    ('conversation_rhythm_speaker_ownership', '<speaker_ownership>'),
    ('conversation_rhythm_action_roles', '<action_roles>'),
])
def test_prompt_recipe_retains_archived_ranker_and_config(tmp_path, monkeypatch, recipe, marker, entry):
    monkeypatch.setattr(versions, 'PRIVATE', tmp_path)
    monkeypatch.setattr(versions, 'GEN_ROOT', tmp_path / 'generators')
    monkeypatch.setattr(versions, 'POINTERS_PATH', tmp_path / 'pointers.json')
    base = tmp_path / 'generators/g-0001'
    base.mkdir(parents=True)
    assets = {
        'persona.md': b'original instructions',
        'scenarios/group_chat.md': b'original group',
        'scenarios/friend.md': b'original private',
        'ranker/model.json': b'archived model',
        'ranker/provenance.json': b'archived proof',
    }
    for name, content in assets.items():
        path = base / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    config = {'llm': {'model': 'synthetic'}, 'retriever': {'learned': 'pairwise_xgb_v1'},
              'context_identity': 'named-self-v1', 'self_name': 'Example'}
    evidence = tmp_path / 'archived-training.py'
    evidence.write_text('# archived training implementation\n')
    frozen_evidence = {str(evidence): sha256_file(evidence)}
    original = {'schema': 2, 'verified': True, 'information_end': 123,
                'asset_files': {name: sha256_file(base / name) for name in assets},
                'evidence_files': frozen_evidence}
    (base / 'config.json').write_text(json.dumps(config))
    (base / 'learning.json').write_text(json.dumps(original))
    before = {p: p.read_bytes() for p in base.rglob('*') if p.is_file()}
    checked = []

    def require_materials(data_ref, directories):
        assert data_ref == 'd-0001'
        for directory in directories:
            record = json.loads((directory / 'learning.json').read_text())
            assert set(record['asset_files']) == {
                str(p.relative_to(directory)) for p in directory.rglob('*')
                if p.is_file() and p.name not in ('learning.json', 'config.json', 'meta.json')}
            assert all(sha256_file(directory / name) == digest
                       for name, digest in record['asset_files'].items())
            checked.append(directory)

    # The existing material guard owns proof reconstruction; this test exercises
    # derivation without replacing a historical ranker with a fresh deployment.
    monkeypatch.setattr(training.validation, 'require_materials', require_materials)
    monkeypatch.setattr(training.validation, 'verified_materials', nullcontext)
    if entry == 'branch':
        versions.POINTERS_PATH.write_text(json.dumps({
            'data': 'd-0001', 'production_gen': 'g-0001', 'production_judge': 'j-0001'}))
        proposal = branches.submit('prompt-recipe', 'gen', 'Replace prompt, retain ranker',
                                   prompt_recipe=recipe)
        result = proposal['candidate_ref']
        assert proposal['development_ref'] == 'g-0001'
    else:
        result = training.generator_with_prompt_recipe('d-0001', 'g-0001', recipe)
    candidate = versions.generator_dir(result)
    updated = json.loads((candidate / 'learning.json').read_text())
    assert {p: p.read_bytes() for p in before} == before
    assert all((candidate / name).read_bytes() == assets[name]
               for name in assets if name.startswith('ranker/'))
    assert updated['information_end'] == 123
    assert updated['evidence_files'][str(evidence)] == frozen_evidence[str(evidence)]
    assert all(json.loads((candidate / 'config.json').read_text())[k] == v
               for k, v in config.items())
    assert marker in (candidate / 'persona.md').read_text()
    if recipe in ('conversation_rhythm_group_grounded_turn', 'conversation_rhythm_group_shared_knowledge',
                  'conversation_rhythm_group_inquiry', 'conversation_rhythm_group_inquiry_intent',
                  'conversation_rhythm_group_inquiry_reply', 'conversation_rhythm_group_inquiry_answer_first',
                  'conversation_rhythm_group_pending_turn'):
        previous = training.GENERATOR_RECIPES['conversation_rhythm_group_feedback_scoped']
        assert {name for name, digest in updated['asset_files'].items()
                if name in previous and digest != previous[name]} == {'scenarios/group_chat.md'}
        assert set(updated['asset_files']) == set(previous) | {name for name in assets if name.startswith('ranker/')}
    if recipe == 'conversation_rhythm_group_inquiry':
        assert '不把请教当作对方的主张来反问或质问' in (candidate / 'scenarios/group_chat.md').read_text()
    if recipe == 'conversation_rhythm_group_feedback_scoped':
        previous = training.GENERATOR_RECIPES['conversation_rhythm_group_stance_scope']
        assert all(updated['asset_files'][name] == digest for name, digest in previous.items())
        assert set(updated['asset_files']) - set(previous) - {
            name for name in assets if name.startswith('ranker/')} == {'scenarios/group_feedback.md'}
        assert '先接住这个反馈' in (candidate / 'scenarios/group_feedback.md').read_text()
    if recipe == 'conversation_rhythm_group_bot_followup':
        previous = training.GENERATOR_RECIPES['conversation_rhythm_group_feedback_scoped']
        assert all(updated['asset_files'][name] == digest for name, digest in previous.items())
        assert set(updated['asset_files']) - set(previous) - {
            name for name in assets if name.startswith('ranker/')} == {'scenarios/group_bot_followup.md'}
        assert '没问原因就不另补' in (candidate / 'scenarios/group_bot_followup.md').read_text()
    assert len(checked) == 3 and checked[0] == base
    assert checked[-1] == candidate
    if recipe in ('conversation_rhythm_private_intent', 'conversation_rhythm_private_banter'):
        assert '对话是否还需要本人回应' in (candidate / 'scenarios/friend.md').read_text()
        previous_recipe = ('conversation_rhythm_private_intent'
                           if recipe == 'conversation_rhythm_private_banter'
                           else 'conversation_rhythm_fact_boundary')
        previous = training.GENERATOR_RECIPES[previous_recipe]
        assert {name for name, digest in updated['asset_files'].items()
                if name in previous and digest != previous[name]} == {'scenarios/friend.md'}
        assert (candidate / 'persona.md').read_bytes() == (training.ROOT / 'prompts' /
            'conversation_rhythm_fact_boundary/persona.md').read_bytes()
    if recipe == 'conversation_rhythm_private_style_source':
        previous = training.GENERATOR_RECIPES['conversation_rhythm_private_banter']
        assert {name for name, digest in updated['asset_files'].items()
                if name in previous and digest != previous[name]} == {'persona.md'}
        assert (candidate / 'scenarios/friend.md').read_bytes() == (training.ROOT / 'prompts' /
            'conversation_rhythm_private_banter/scenarios/friend.md').read_bytes()

    if recipe in ('conversation_rhythm_group_intent', 'conversation_rhythm_group_interaction',
                  'conversation_rhythm_group_stance', 'conversation_rhythm_group_reply', 'conversation_rhythm_group_plain',
                  'conversation_rhythm_group_recipient'):
        previous = training.GENERATOR_RECIPES['conversation_rhythm_fact_boundary']
        assert {name for name, digest in updated['asset_files'].items()
                if name in previous and digest != previous[name]} == {'scenarios/group_chat.md'}
        assert (candidate / 'scenarios/group_chat.md').read_bytes() == (training.ROOT / 'prompts' /
            recipe / 'scenarios/group_chat.md').read_bytes()

    if recipe == 'conversation_rhythm_group_turn':
        previous = training.GENERATOR_RECIPES['conversation_rhythm_group_reply']
        assert {name for name, digest in updated['asset_files'].items()
                if name in previous and digest != previous[name]} == {'persona.md'}
        assert (candidate / 'scenarios/group_chat.md').read_bytes() == (training.ROOT / 'prompts' /
            'conversation_rhythm_group_reply/scenarios/group_chat.md').read_bytes()

    if recipe == 'conversation_rhythm_group_participation':
        previous = training.GENERATOR_RECIPES['conversation_rhythm_group_turn']
        assert {name for name, digest in updated['asset_files'].items()
                if name in previous and digest != previous[name]} == {'persona.md'}
        assert (candidate / 'scenarios/group_chat.md').read_bytes() == (training.ROOT / 'prompts' /
            'conversation_rhythm_group_turn/scenarios/group_chat.md').read_bytes()

    if recipe == 'conversation_rhythm_group_grounded':
        previous = training.GENERATOR_RECIPES['conversation_rhythm_group_recipient']
        assert {name for name, digest in updated['asset_files'].items()
                if name in previous and digest != previous[name]} == {'persona.md'}
        assert (candidate / 'scenarios/group_chat.md').read_bytes() == (training.ROOT / 'prompts' /
            'conversation_rhythm_group_recipient/scenarios/group_chat.md').read_bytes()


    if recipe in ('conversation_rhythm_private_grounded', 'conversation_rhythm_private_turn_grounded',
                  'conversation_rhythm_private_fact_grounded'):
        previous = training.GENERATOR_RECIPES['conversation_rhythm_group_grounded']
        assert {name for name, digest in updated['asset_files'].items()
                if name in previous and digest != previous[name]} == {'scenarios/friend.md'}
        for name in ('persona.md', 'scenarios/group_chat.md'):
            assert (candidate / name).read_bytes() == (training.ROOT / 'prompts' /
                'conversation_rhythm_group_grounded' / name).read_bytes()

    if recipe == 'conversation_rhythm_private_consistent':
        previous = training.GENERATOR_RECIPES['conversation_rhythm_private_fact_grounded']
        assert {name for name, digest in updated['asset_files'].items()
                if name in previous and digest != previous[name]} == {'persona.md'}
        for name in ('scenarios/friend.md', 'scenarios/group_chat.md'):
            assert (candidate / name).read_bytes() == (training.ROOT / 'prompts' /
                'conversation_rhythm_private_fact_grounded' / name).read_bytes()

    if recipe == 'conversation_rhythm_group_receive':
        previous = training.GENERATOR_RECIPES['conversation_rhythm_private_consistent']
        assert {name for name, digest in updated['asset_files'].items()
                if name in previous and digest != previous[name]} == {'scenarios/group_chat.md'}
        assert '不补风险提醒、替代方案或鼓励劝说' in (candidate / 'scenarios/group_chat.md').read_text()

    if recipe in ('conversation_rhythm_group_direct', 'conversation_rhythm_group_echo',
                  'conversation_rhythm_group_no_punchline'):
        previous = training.GENERATOR_RECIPES['conversation_rhythm_group_receive']
        assert {name for name, digest in updated['asset_files'].items()
                if name in previous and digest != previous[name]} == {'scenarios/group_chat.md'}

    if recipe in ('conversation_rhythm_group_final_pass', 'conversation_rhythm_group_preserve_turn'):
        previous_recipe = ('conversation_rhythm_group_no_punchline'
                           if recipe == 'conversation_rhythm_group_final_pass'
                           else 'conversation_rhythm_group_final_pass')
        previous = training.GENERATOR_RECIPES[previous_recipe]
        assert {name for name, digest in updated['asset_files'].items()
                if name in previous and digest != previous[name]} == {'scenarios/group_chat.md'}

    if recipe == 'conversation_rhythm_group_specific':
        previous = training.GENERATOR_RECIPES['conversation_rhythm_group_echo']
        assert {name for name, digest in updated['asset_files'].items()
                if name in previous and digest != previous[name]} == {'scenarios/group_chat.md'}

    if recipe == 'conversation_rhythm_group_feedback_action':
        baseline = training.ROOT / 'prompts/conversation_rhythm_group_stance_scope'
        for name in ('persona.md', 'scenarios/friend.md'):
            assert (candidate / name).read_bytes() == (baseline / name).read_bytes()
        assert (candidate / 'scenarios/group_chat.md').read_text() == (
            baseline / 'scenarios/group_chat.md').read_text().replace(
                '不必接着它的点评或说教往下写。',
                '接住对方此刻的问题或反馈，不替旧话中的点评和说教辩护。')

    if recipe in ('conversation_rhythm_group_debate', 'conversation_rhythm_group_debate_before_turn'):
        previous = training.GENERATOR_RECIPES['conversation_rhythm_group_stance_scope']
        assert {name for name, digest in updated['asset_files'].items()
                if name in previous and digest != previous[name]} == {'scenarios/group_chat.md'}
        assert '先接住这个反馈' in (candidate / 'scenarios/group_chat.md').read_text()

    if recipe == 'conversation_rhythm_group_boundary':
        previous = training.GENERATOR_RECIPES['conversation_rhythm_group_receive']
        assert {name for name, digest in updated['asset_files'].items()
                if name in previous and digest != previous[name]} == {'persona.md'}
