"""The prompt window still applies to an explicit /compress topic."""

from hermes_lcm.escalation import _build_l1_prompt


def _primary_focus(prompt):
    return next(line for line in prompt.splitlines() if line.startswith("Primary focus:"))


def test_explicit_focus_topic_is_unchanged():
    prompt = _build_l1_prompt("x", 500, depth=0, focus_topic="deploy the billing service")
    assert _primary_focus(prompt) == "Primary focus: deploy the billing service"

    explicit = "migration very-long-topic " + "x" * 274
    assert len(explicit) == 300
    prompt = _build_l1_prompt("x", 500, depth=0, focus_topic=explicit)
    assert _primary_focus(prompt) == "Primary focus: " + explicit[:159] + "…"
