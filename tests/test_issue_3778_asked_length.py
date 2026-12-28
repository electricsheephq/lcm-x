"""#3778: a day, week or month built the older way is asked for at most half of its source. Its output limits, every
larger period, rollups built from first-level summaries and all leaves and merges stay as they were."""

from __future__ import annotations

import re

import pytest

import hermes_lcm.escalation as escalation
import hermes_lcm.rollup_builder as rollup_builder
from hermes_lcm.config import LCMConfig

CONFIG = LCMConfig()
KINDS = {  # kind: (length asked for, hard cap), as the builder passes them
    "day": (CONFIG.rollup_daily_target_tokens, CONFIG.rollup_daily_max_tokens),
    "week": (CONFIG.rollup_aggregate_max_tokens, CONFIG.rollup_aggregate_max_tokens),
    "month": (CONFIG.rollup_aggregate_max_tokens, CONFIG.rollup_aggregate_max_tokens),
}
BUILDERS = {1: escalation._build_l1_prompt, 2: escalation._build_l2_prompt}


@pytest.fixture
def asked(monkeypatch):
    """Refuse every reply and return, for levels 1 and 2: the lengths asked for, the output limits, the prompts."""
    numbers, calls = [], []

    def noting(build):
        def noted(text, budget, *args, **options):
            numbers.append(budget)
            return build(text, budget, *args, **options)
        return noted

    monkeypatch.setattr(escalation, "_build_l1_prompt", noting(BUILDERS[1]))
    monkeypatch.setattr(escalation, "_build_l2_prompt", noting(BUILDERS[2]))
    monkeypatch.setattr(escalation, "_invoke_summary_llm_chain", lambda prompt, limit, **_: calls.append((prompt, limit)))

    def run(source_tokens, token_budget, *, prefix=rollup_builder._ROLLUP_ROUTE_KEY_PREFIX, **kwargs):
        numbers.clear()
        calls.clear()
        escalation.summarize_with_escalation(
            "TRANSCRIPT", source_tokens=source_tokens, token_budget=token_budget, route_key_prefix=prefix, **kwargs)
        return list(numbers), [limit for _, limit in calls], [prompt for prompt, _ in calls]

    return run


def build(kind, text, *, target=None, config=None):
    default, most = KINDS[kind]
    return rollup_builder._summarize_capped(
        text, kind=kind, target_tokens=target or default, max_tokens=most,
        config=config or LCMConfig(rollup_from_first_level=False), summarizer=escalation.summarize_with_escalation,
        circuit_breaker=None, spend_guard=None)


@pytest.mark.parametrize("kind", KINDS)
def test_a_quiet_period_is_asked_for_half_of_its_source_and_gets_a_summary(monkeypatch, kind):
    text = "The valve was checked, ordered and changed. " * 100
    size = rollup_builder.count_tokens(text)
    prompts = []

    def obedient(prompt, max_tokens, model="", timeout=None, reasoning_effort=""):
        # Writes as much as it is asked for, but never adds more than a fifth to what it read.
        prompts.append((prompt, max_tokens))
        wanted = int(re.search(r"(?:~|Maximum )(\d+) tokens", prompt)[1])
        words = min(wanted, size * 6 // 5)
        return "fact " * words + "\nExpand for details about: the valve"

    monkeypatch.setattr(escalation, "_invoke_summary_llm", obedient)
    monkeypatch.setattr(rollup_builder, "count_tokens", lambda value: size if value == text else len(value.split()))
    monkeypatch.setattr(escalation, "count_tokens", lambda value: size if value == text else len(value.split()))
    summary, tokens = build(kind, text)
    assert tokens < size and summary.startswith("fact")
    assert len(prompts) == 1  # the first reply is kept
    assert f"Target ~{size // 2} tokens." in prompts[0][0]
    assert prompts[0][1] == 2 * KINDS[kind][0]


@pytest.mark.parametrize("kind", KINDS)
def test_a_period_built_from_first_level_summaries_is_asked_for_its_target_as_before(monkeypatch, kind):
    # A reply that is not shorter counts there: half of the source would hardly save a reply, and it costs facts.
    text = "The valve was checked, ordered and changed. " * 100
    size = rollup_builder.count_tokens(text)
    prompts = []

    def wordy(prompt, max_tokens, model="", timeout=None, reasoning_effort=""):
        prompts.append((prompt, max_tokens))
        return "The valve was checked first. " + text + "\nExpand for details about: the valve"

    monkeypatch.setattr(escalation, "_invoke_summary_llm", wordy)
    summary, tokens = build(kind, text, config=LCMConfig(rollup_from_first_level=True))
    assert tokens > size and summary.startswith("The valve was checked first.")
    assert len(prompts) == 1
    assert f"Target ~{KINDS[kind][0]} tokens." in prompts[0][0]
    assert prompts[0][1] == 2 * KINDS[kind][0]


def test_both_levels_keep_the_target_where_a_longer_reply_counts(asked):
    assert asked(3_000, 5_000, accept_tokens=5_000)[:2] == ([5_000, 2_500], [10_000, 5_000])


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("source_tokens", [120, 620, 1_100, 1_923, 3_041])
def test_both_levels_ask_for_less_than_the_source_and_keep_their_output_limit(asked, kind, source_tokens):
    budget = KINDS[kind][0]
    numbers, limits, _ = asked(source_tokens, budget)
    assert numbers == [source_tokens // 2, source_tokens // 2 // 2]
    assert limits == [2 * budget, budget]


def test_level_two_keeps_its_configured_share_of_the_shorter_length(asked):
    assert asked(3_000, KINDS["day"][0], l2_budget_ratio=0.3)[:2] == ([1_500, 450], [10_000, 3_000])


@pytest.mark.parametrize("version", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("kind, border", [("day", 10_000), ("week", 40_000), ("month", 40_000)])
def test_the_length_changes_just_below_the_border_and_not_from_there_up(asked, version, kind, border):
    budget = KINDS[kind][0]
    options = {"prompt_version": version, **({"prompt_scope": "rollup"} if version in (4, 5) else {})}
    assert asked(border - 2, budget, **options)[0] == [budget - 1, (budget - 1) // 2]
    for source_tokens in (border, border + 2, 10 * border):
        numbers, _, prompts = asked(source_tokens, budget, **options)
        assert numbers == [budget, budget // 2]
        assert prompts == [BUILDERS[1]("TRANSCRIPT", budget, 0, **options),
                           BUILDERS[2]("TRANSCRIPT", budget // 2, prompt_version=version)]


@pytest.mark.parametrize("prefix", ["", "prep:", "repair:"])
@pytest.mark.parametrize("source_tokens", [120, 620, 3_000])
def test_leaves_and_merges_are_asked_for_their_target_as_before(asked, prefix, source_tokens):
    for depth in (0, 1):
        assert asked(source_tokens, 2_000, prefix=prefix, depth=depth)[:2] == ([2_000, 1_000], [4_000, 2_000])


def test_a_very_small_period_is_never_asked_for_less_than_a_reply_must_have(asked):
    # A reply body under 16 tokens is refused, so level 2 may not ask for less.
    assert asked(20, KINDS["day"][0])[0] == [32, 16]


@pytest.mark.parametrize("ratio", [0.3, 0.1])
@pytest.mark.parametrize("source_tokens", [20, 64, 100])
def test_a_second_reply_that_obeys_the_maximum_is_accepted(monkeypatch, ratio, source_tokens):
    asked_for = []

    def obedient(prompt, max_tokens, model="", timeout=None, reasoning_effort=""):
        messages, nonce = escalation._summary_contract_messages(prompt)
        level_two = re.search(r"Maximum (\d+) tokens", messages[0]["content"])
        if not level_two:
            return None  # the first reply is refused
        asked_for.append(int(level_two[1]))
        body = "a\nExpand for details about: it"
        while escalation.count_tokens(body) < asked_for[-1]:
            body = "a " + body
        assert escalation.count_tokens(body) == asked_for[-1]
        reply = f'<lcm-summary nonce="{nonce}">\n{body}\n</lcm-summary>'
        return escalation._check_summary_contract(reply, nonce, max_tokens)[0]

    monkeypatch.setattr(escalation, "_invoke_summary_llm", obedient)
    for budget in (KINDS["day"][0], KINDS["week"][0]):
        _, level = escalation.summarize_with_escalation(
            "TRANSCRIPT", source_tokens=source_tokens, token_budget=budget, l2_budget_ratio=ratio,
            route_key_prefix=rollup_builder._ROLLUP_ROUTE_KEY_PREFIX)
        assert level == 2
    assert asked_for == [16, 16]


def test_the_least_second_length_never_raises_a_users_own_shorter_one(asked):
    assert asked(3_000, 40, l2_budget_ratio=0.3)[:2] == ([40, 12], [80, 24])
    assert asked(3_000, 40, l2_budget_ratio=0.3, prefix="")[:2] == ([40, 12], [80, 24])


@pytest.mark.parametrize("target, source_tokens, expected", [(300, 3_000, 300), (15_000, 3_000, 1_500)])
def test_a_users_shorter_length_stays_and_a_longer_one_stops_at_half(asked, target, source_tokens, expected):
    assert asked(source_tokens, target)[0] == [expected, expected // 2]
