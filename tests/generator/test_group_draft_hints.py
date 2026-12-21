"""Keep the group candidate equivalent to the screened three-hint version."""
from copy import deepcopy

import pytest

from src.generator.context.feature_stack import ADDRESSEE, CONDITION, combined
from src.generator.context.personal_hints import correction, inject
from src.generator.context.persona import GROUP_DRAFT_HINTS, PersonaPromptBuilder
from src.generator.generator import ReplyGenerator
from src.infrastructure.config import ConfigError


def draft(tmp_path, policy=None):
    (tmp_path / "persona.md").write_text("synthetic persona")
    settings = {"evaluation": {"few_shots_per_case": 3, "few_shots_char_budget": 500}}
    config = {"retriever": {"enabled": False}, "group_participation": "group-natural-current-last-v1"}
    if policy is not None:
        config["group_draft_hints"] = policy
    return ReplyGenerator(settings, config, None, prompt_root=tmp_path)


@pytest.mark.parametrize("text", ["你太厉害了", "又涨停了", "几点出发？", "知道了", "收到"])
def test_matches_pilot_without_importing_other_turns(tmp_path, text):
    messages = [dict(sender="甲", text=t, is_self=False)
                for t in ["大盘", "昨天", "收到", "先走", "再见"]]
    messages += [dict(sender="乙", text="真牛", is_self=True), dict(sender="甲", text=text, is_self=False)]
    case = {"chat_type": "group", "context": messages}
    original = deepcopy(case)
    turns = [("其他人", t) for t in ("收到", "先走", "再见", text)]
    base = draft(tmp_path).build_prompt(case)
    expected = inject(combined(base), correction(turns)[1])
    assert draft(tmp_path, GROUP_DRAFT_HINTS).build_prompt(case) == expected
    assert case == original


@pytest.mark.parametrize("forced", [True, False])
def test_private_is_unchanged_and_group_preserves_silence_policy(tmp_path, forced):
    case = {"chat_type": "private", "context": [dict(sender="甲", is_self=False, text="几点？")]}
    base, candidate = draft(tmp_path), draft(tmp_path, GROUP_DRAFT_HINTS)
    assert candidate.build_prompt(case, forced) == base.build_prompt(case, forced)
    case["chat_type"] = "group"
    before, after = base.build_prompt(case, forced), candidate.build_prompt(case, forced)
    assert after[0] == before[0]
    added = "".join(f"\n<skill>{s}</skill>" for s in (CONDITION, ADDRESSEE, correction([("甲", "几点？")])[1]))
    assert after[1]["content"].count(added) == 1
    assert after[1]["content"].replace(added, "") == before[1]["content"]
    assert ("<force_reply>" in after[1]["content"]) is forced


def test_unknown_policy_and_source_projections(tmp_path):
    with pytest.raises(ConfigError, match="group_draft_hints"):
        draft(tmp_path, "unsupported")
    (tmp_path / "persona.md").write_text("synthetic persona")
    builder = PersonaPromptBuilder({}, tmp_path, group_draft_hints=GROUP_DRAFT_HINTS)
    source = type("Projection", (), dict(history="", identity_rule="", unread=""))()
    with pytest.raises(ConfigError, match="group_draft_hints"):
        builder.build_messages({"chat_type": "group"}, "", True, source_context=source)
