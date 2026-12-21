"""Keep the group candidate equivalent to the screened three-hint version."""
from copy import deepcopy

import pytest

from src.generator.context.persona import PersonaPromptBuilder
from src.generator.generator import ReplyGenerator
from src.infrastructure.config import ConfigError


def draft(tmp_path, policy=None):
    (tmp_path / "persona.md").write_text("synthetic persona")
    settings = {"evaluation": {"few_shots_per_case": 3, "few_shots_char_budget": 500}}
    config = {"retriever": {"enabled": False}, "group_participation": "group-natural-current-last-v1"}
    if policy is not None:
        config["group_draft_hints"] = policy
    return ReplyGenerator(settings, config, None, prompt_root=tmp_path)


POLICY = {"prefix": ["A", "B"], "repeat": "C", "fallback": "D",
          "rules": [{"last": 2, "pattern": "alpha", "hint": "E"},
                    {"last": 1, "pattern": "beta", "hint": "F"}]}


@pytest.mark.parametrize("text,chosen", [("gamma", "D"), ("alpha", "E"), ("beta", "F"), ("again", "C")])
def test_only_recent_other_messages_select_a_hint(tmp_path, text, chosen):
    messages = [dict(sender="A", text=t, is_self=False)
                for t in ["alpha", "alpha", "again", "one", "two"]]
    messages += [dict(sender="B", text="alpha", is_self=True), dict(sender="A", text=text, is_self=False)]
    case = {"chat_type": "group", "context": messages}
    original = deepcopy(case)
    expected = draft(tmp_path).build_prompt(case)
    extra = "".join(f"<skill>{v}</skill>\n" for v in ("A", "B", chosen))
    expected[1]["content"] = expected[1]["content"].replace("<force_reply>", extra + "<force_reply>")
    assert draft(tmp_path, POLICY).build_prompt(case) == expected
    assert case == original


@pytest.mark.parametrize("forced", [True, False])
def test_private_is_unchanged_and_group_preserves_silence_policy(tmp_path, forced):
    case = {"chat_type": "private", "context": [dict(sender="A", is_self=False, text="none")]}
    base, candidate = draft(tmp_path), draft(tmp_path, POLICY)
    assert candidate.build_prompt(case, forced) == base.build_prompt(case, forced)
    case["chat_type"] = "group"
    before, after = base.build_prompt(case, forced), candidate.build_prompt(case, forced)
    assert after[0] == before[0]
    added = "".join(f"\n<skill>{s}</skill>" for s in ("A", "B", "D"))
    assert after[1]["content"].count(added) == 1
    assert after[1]["content"].replace(added, "") == before[1]["content"]
    assert ("<force_reply>" in after[1]["content"]) is forced


@pytest.mark.parametrize("invalid", ["unsupported", {}, dict(POLICY, prefix=["<tag>"]),
                                     dict(POLICY, rules=[{"last": 1, "pattern": "[", "hint": "G"}])])
def test_unknown_policy(tmp_path, invalid):
    with pytest.raises(ConfigError, match="group_draft_hints"):
        draft(tmp_path, invalid)


def test_source_projections(tmp_path):
    (tmp_path / "persona.md").write_text("synthetic persona")
    builder = PersonaPromptBuilder({}, tmp_path, group_draft_hints=POLICY)
    source = type("Projection", (), dict(history="", identity_rule="", unread=""))()
    with pytest.raises(ConfigError, match="group_draft_hints"):
        builder.build_messages({"chat_type": "group"}, "", True, source_context=source)
