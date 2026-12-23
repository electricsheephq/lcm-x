"""Quoted tags and content-free diagnostics at the summary reply boundary."""

import logging
import sys
from types import ModuleType, SimpleNamespace

import pytest

import hermes_lcm.escalation as escalation
from tests.test_issue_612_bounded_contract_parse import (
    CLOSE,
    HINT,
    LINES,
    MAX_TOKENS,
    NONCE,
    OPEN,
    PLACEHOLDER,
    PLAIN_BODY,
    _install_call_llm,
)

NEAR_MISS_LINES = "Decision: preserve raw history and the migration approval gate."
NEAR_MISS_BODY = f"{NEAR_MISS_LINES}\n{HINT}"
WRONG_OPEN = OPEN.replace(NONCE, "f" * 32)
QUOTES = '"' * 32
SOURCE = "File listing: <path>/srv/app/main.py</path>"
QUOTED = "The listing used <path> before the service entry point."
RECOVERED = ("unclosed_envelope", "quoted_tags")


@pytest.mark.parametrize(("line", "tail", "tolerated", "fault"), [
    pytest.param(QUOTED, "", (), "no_hint", id="A-no-hint"),
    pytest.param(QUOTED, f"\n{HINT}", RECOVERED, "", id="B-quoted"),
    pytest.param(QUOTED, f"\n{HINT}\n{CLOSE}", (), "", id="C-closed"),
    pytest.param("The example used <summary> and </summary> as delimiters.", f"\n{HINT}",
                 (), "summary_tag", id="D-summary-tag"),
    pytest.param("The comparison says a < b, so 3 < 5.", f"\n{HINT}",
                 ("unclosed_envelope",), "", id="E-comparison"),
    pytest.param("The model wrote <|channel|>analysis and then continued.", f"\n{HINT}",
                 (), "reasoning_tag", id="F-reasoning"),
])
def test_user_cases(line, tail, tolerated, fault):
    body = (line + tail).removesuffix(f"\n{CLOSE}")
    faults = []
    actual = escalation._check_summary_contract(f"{OPEN}\n{line}{tail}", NONCE, MAX_TOKENS, SOURCE, faults)
    assert actual == (("", "envelope", ()) if fault else (body, "", tolerated))
    assert faults == ([fault] if fault else [])


@pytest.mark.parametrize(("quoted", "source", "fault"), [
    ("<path>", "a listing without tags", "unknown_tag"),
    ("<path>", "a listing with </path> only", ""),
    ("<PATH>", "<path/>", ""),
    ('<path role="file"/> and </path>', "<Path type='file'>", ""),
    ("<path> and <other>", SOURCE, "unknown_tag"),
    ("<path> and <other>", SOURCE + " <other>", ""),
    ("<path>, then <think> about it", SOURCE, "reasoning_tag"),
    ("<path>, then <|channel|> about it", SOURCE, "reasoning_tag"),
    ("<thought>", "<thought>", "reasoning_tag"),
    ("<reasoning>", "<reasoning>", "reasoning_tag"),
    ("<channel>", "<channel>", "reasoning_tag"),
    ('<SUMMARY kind="x">', '<summary kind="x">', "reasoning_tag"),
    ("<path>", "< path> and <|path|>", "unknown_tag"),
    ("<think>", "<think>", "reasoning_tag"),
    ("<deep_thinking>", "<deep_thinking>", "reasoning_tag"),
    ("<AnALYSIS>", "<analysis>", "reasoning_tag"),
    ('<scratchpad note="x">', '<scratchpad note="x">', "reasoning_tag"),
    ("<lcm-focus-topic>", "<lcm-focus-topic>", "reasoning_tag"),
    ('<lcm-summary nonce="other">', '<lcm-summary nonce="other">', "reasoning_tag"),
    ("<reflect-log>", "<reflect-log>", "reasoning_tag"),
    ("<unknown> then [think]", SOURCE, "reasoning_tag"),
])
def test_quote_requires_plain_tags_and_a_safe_source_name(quoted, source, fault):
    body = f"{LINES} The listing says {quoted}.\n{HINT}"
    faults = []
    actual = escalation._check_summary_contract(f"{OPEN}\n{body}", NONCE, MAX_TOKENS, source, faults)
    assert actual == (("", "envelope", ()) if fault else (body, "", RECOVERED))
    assert faults == ([fault] if fault else [])


@pytest.mark.parametrize("text", ["< path>", "std::vector< int>", "<br/>", "<path/>", "a < b and c > d", "<1>", "a <- b"])
@pytest.mark.parametrize("source", ["", SOURCE], ids=["no-source", "source"])
def test_forms_accepted_before_stay_accepted(text, source):
    body = f"{LINES} It wrote {text} there.\n{HINT}"
    faults = []
    actual = escalation._check_summary_contract(f"{OPEN}\n{body}", NONCE, MAX_TOKENS, source, faults)
    assert actual == (body, "", ("unclosed_envelope",)) and faults == []


@pytest.mark.parametrize(("reply", "fault"), [
    (f'{OPEN}\n{LINES}', "no_hint"),
    (f'{OPEN}\n{LINES[:len(LINES) // 2]}', "no_hint"),
    (f'{OPEN}\n{PLAIN_BODY}\nThanks for reading.', "no_hint"),
    (f'{OPEN}\n{OPEN}\n{PLAIN_BODY}', "second_opener"),
    (f"{WRONG_OPEN}\n{PLAIN_BODY}", "wrong_nonce"),
    (f'{OPEN}\nExpand for details about: x', "short_body"),
    (f'{OPEN}\n{PLAIN_BODY}\n{CLOSE}\nappended after the envelope\n{HINT}', "text_after_closer"),
    (f'{OPEN}\n{PLAIN_BODY}\n</summary>\nappended after the envelope\n{HINT}', "summary_tag"),
    (f'{OPEN}\n<think>\n{PLAIN_BODY}', "reasoning_tag"),
    (f'{OPEN}\nThinking process:\n{PLAIN_BODY}', "reasoning_header"),
    (f'{OPEN}\n<summary>\n<think>\n{PLAIN_BODY}', "summary_tag"),
    (f'{OPEN}\n<summary>\n{PLAIN_BODY}', "summary_tag"),
    (f'{OPEN}\nSummary follows:\n<think>\n{PLAIN_BODY}', "reasoning_tag"),
    (f'{OPEN}\n{LINES}\nThinking process:\n{HINT}', "reasoning_header"),
    (f'{OPEN}\n**Thinking Process:**\n{PLAIN_BODY}', "reasoning_header"),
    (f'{OPEN}\n{LINES}\n> Reasoning process:\n{HINT}', "reasoning_header"),
    (f'{OPEN}\n- <think>\n{PLAIN_BODY}', "reasoning_tag"),
    (f'{OPEN}\n1. _Chain of thought:_\n{PLAIN_BODY}', "reasoning_header"),
    (f'{OPEN}\nSummary: <think>\n{PLAIN_BODY}', "reasoning_tag"),
    (f'{OPEN}\n{LINES}\n<analysis>\nThe system prompt says.\n{HINT}', "reasoning_tag"),
    (f'{OPEN}\n{LINES}\n<scratchpad note="x">\n{HINT}', "reasoning_tag"),
    (f'{OPEN}\n{LINES}\n<|channel|>analysis\n{HINT}', "reasoning_tag"),
    (f'{OPEN}\n{LINES}\n[thinking]\n{HINT}', "reasoning_tag"),
    (f"{OPEN}\n{LINES}\n{WRONG_OPEN}\n{PLAIN_BODY}", "reasoning_tag"),
    (f'{OPEN}\nSummary: < think>\n{PLAIN_BODY}', "reasoning_tag"),
    (f'{OPEN}\n{LINES}\nNotes: < Thinking >\n{HINT}', "reasoning_tag"),
    (f'{OPEN}\n{LINES}\nThen <| think |> it went on\n{HINT}', "reasoning_tag"),
    (f'{OPEN}\n{LINES}\nDone. </ think> and more\n{HINT}', "reasoning_tag"),
    (f"{OPEN}\n{OPEN}\n<summary>\n{PLAIN_BODY}", "summary_tag"),
])
def test_previously_rejected_unclosed_replies_still_reject(reply, fault):
    faults = []
    assert escalation._check_summary_contract(reply, NONCE, MAX_TOKENS, "", faults) == ("", "envelope", ())
    assert faults == [fault]
    assert escalation._check_summary_contract(reply, NONCE, MAX_TOKENS, reply, faults) == ("", "envelope", ())
    assert faults == [fault, fault]


@pytest.mark.parametrize(("reply", "check", "fault"), [
    (PLAIN_BODY, "envelope", "no_opener"),
    (f"{WRONG_OPEN}\n{PLAIN_BODY}\n{CLOSE}", "envelope", "wrong_nonce"),
    (f'preamble\n{OPEN}\n{PLAIN_BODY}\n{CLOSE}', "envelope", "no_opener"),
    (f'{OPEN}\n{OPEN}\n{PLAIN_BODY}\n{CLOSE}', "nonce_count", "second_opener"),
    pytest.param(f"{OPEN}\n{OPEN}\n<summary>\n{PLAIN_BODY}\n{CLOSE}\n{HINT}",
                 "nonce_count", "second_opener", id="second-opener-with-after-closer-hint"),
    (f'{OPEN}\n{PLAIN_BODY}\n</lcm>', "envelope", "no_hint"),
    (f'{OPEN}\n{PLAIN_BODY}\n</summary>trailing', "envelope", "summary_tag"),
    (f'{OPEN}\nExpand for details about: x\n{CLOSE}', "short_body", "short_body"),
    (f'{OPEN}\n{LINES}\n{CLOSE}', "closing_hint", "no_hint"),
    (f'{OPEN}\n{HINT}\n{LINES}\n{CLOSE}', "closing_hint", "no_hint"),
    (f'{OPEN}\n{LINES}\n"{HINT}\n{CLOSE}', "closing_hint", "no_hint"),
    (f'{OPEN}\n{LINES}\n{PLACEHOLDER}\n{CLOSE}', "closing_hint", "no_hint"),
    (f'{OPEN}\n{PLACEHOLDER}\n{CLOSE}', "closing_hint", "no_hint"),
    (f'{OPEN}\n<summary>\nshort\n</summary>\n{CLOSE}', "short_body", "short_body"),
    (f'{OPEN}\n<summary>\n{LINES}\n</summary>\n{CLOSE}', "closing_hint", "no_hint"),
    (f'{OPEN}\n<summary>\n<summary>\n{PLAIN_BODY}\n</summary>\n</summary>\n{CLOSE}', "closing_hint", "no_hint"),
    (f'{OPEN}\n{LINES}\n**Expand for details about:**migration gate\n{CLOSE}', "closing_hint", "no_hint"),
    (f'{OPEN}\n{LINES}\n**{HINT}*\n{CLOSE}', "closing_hint", "no_hint"),
    (f'{OPEN}\n{LINES}\n""{HINT}"""\n{CLOSE}', "closing_hint", "no_hint"),
    (f"{OPEN}\n{LINES}\n{'_' * 50_000}\n{CLOSE}", "closing_hint", "no_hint"),
    (f"{OPEN}\n{NEAR_MISS_BODY}\ncontent after the hint\n{CLOSE}", "closing_hint", "no_hint"),
    (f"{OPEN}\n{NEAR_MISS_BODY}\n[SILENT] extra\n{CLOSE}", "closing_hint", "no_hint"),
    (f"{OPEN}\n{NEAR_MISS_BODY}\n[SILENT]\nNO_REPLY\nSILENT\n{CLOSE}", "closing_hint", "no_hint"),
    (f"{OPEN}\n{NEAR_MISS_BODY}\ncontent\n[SILENT]\n{CLOSE}", "closing_hint", "no_hint"),
    (f"{OPEN}\n{NEAR_MISS_BODY}\n[SILENT]\ncontent\n{CLOSE}", "closing_hint", "no_hint"),
    (f"{OPEN}\n{NEAR_MISS_BODY}\n[SILENT\n{CLOSE}", "closing_hint", "no_hint"),
    (f"{OPEN}\n{NEAR_MISS_BODY}\nNO_REPLY]\n{CLOSE}", "closing_hint", "no_hint"),
    (f"{OPEN}\n- Expand for details about: x\n{CLOSE}", "short_body", "short_body"),
    (f"{OPEN}\n## Expand for details about: x\n{CLOSE}", "short_body", "short_body"),
    (f"{OPEN}\n**Expand for details about**: x\n{CLOSE}", "short_body", "short_body"),
    (f"{OPEN}\nExpand for details about: x\n[SILENT]\nNO_REPLY\n{CLOSE}", "short_body", "short_body"),
    (f"{OPEN}\n{NEAR_MISS_LINES}\n" + '- Expand for details about:PRIVATE' + f"\n{CLOSE}", "closing_hint", "no_hint"),
    (f"{OPEN}\n{NEAR_MISS_LINES}\n" + '## Expand for details about:PRIVATE' + f"\n{CLOSE}", "closing_hint", "no_hint"),
    (f"{OPEN}\n{NEAR_MISS_LINES}\n" + '**Expand for details about**:PRIVATE' + f"\n{CLOSE}", "closing_hint", "no_hint"),
    (f"{OPEN}\n{NEAR_MISS_LINES}\n" + f'{HINT}\nPRIVATE after the hint' + f"\n{CLOSE}", "closing_hint", "no_hint"),
    (f"{OPEN}\n{NEAR_MISS_LINES}\n" + f'{HINT}\n\nPRIVATE first line\n\nPRIVATE last line' + f"\n{CLOSE}", "closing_hint", "no_hint"),
    (f"{OPEN}\n{NEAR_MISS_LINES}\n" + f'{HINT}\nPRIVATE one\nPRIVATE two\nPRIVATE three' + f"\n{CLOSE}", "closing_hint", "no_hint"),
    (f"{OPEN}\n{NEAR_MISS_LINES}\n" + f'{HINT}\nPRIVATE one\nPRIVATE two\nPRIVATE three\nPRIVATE four\nPRIVATE five' + f"\n{CLOSE}", "closing_hint", "no_hint"),
    (f"{OPEN}\n{NEAR_MISS_LINES}\n" + 'PRIVATE no hint' + f"\n{CLOSE}", "closing_hint", "no_hint"),
    (f"{OPEN}\n{NEAR_MISS_LINES}\n" + 'Expand for details about:PRIVATE' + f"\n{CLOSE}", "closing_hint", "no_hint"),
    (f"{OPEN}\n{NEAR_MISS_LINES}\n{CLOSE}", "closing_hint", "no_hint"),
    (NEAR_MISS_BODY, "envelope", "no_opener"),
    (f"{OPEN}\n{QUOTES}Expand for details about: x{QUOTES}\n{CLOSE}", "short_body", "short_body"),
])
def test_previously_rejected_replies_keep_their_checks(reply, check, fault):
    faults = []
    assert escalation._check_summary_contract(reply, NONCE, MAX_TOKENS, reply, faults) == ("", check, ())
    assert faults == [fault]


AFTER_CLOSER_BODY = "- The entry point is in <path>src/x.py</path>; keep its old location in the migration notes."


@pytest.mark.parametrize(("inside", "after", "newline", "body", "tags"), [
    pytest.param(AFTER_CLOSER_BODY, HINT, "\n", f"{AFTER_CLOSER_BODY}\n{HINT}", (), id="quoted-tag"),
    pytest.param(LINES, f"**{HINT}**", "\n", PLAIN_BODY, ("hint_decoration",), id="bold"),
    pytest.param(LINES, f"- {HINT}", "\n", PLAIN_BODY, ("hint_list",), id="list"),
    pytest.param(PLAIN_BODY, HINT, "\n", PLAIN_BODY, (), id="same-inner-hint"),
    pytest.param(PLAIN_BODY, "Expand for details about: other topic", "\n", PLAIN_BODY, (), id="different-inner-hint"),
    pytest.param(LINES, f"\n \n{HINT}", "\n", PLAIN_BODY, (), id="blank-lines"),
    pytest.param(AFTER_CLOSER_BODY, HINT, "\r\n", f"{AFTER_CLOSER_BODY}\n{HINT}", (), id="crlf"),
    pytest.param(f"<summary>\n{LINES}\n</summary>", HINT, "\n", PLAIN_BODY, ("summary_wrapper",), id="wrapper"),
    pytest.param(f"<summary>\n{PLAIN_BODY}\n</summary>", "Expand for details about: other topic", "\n",
                 PLAIN_BODY, ("summary_wrapper",), id="wrapper-with-inner-hint"),
])
def test_hint_after_closer_accepted(inside, after, newline, body, tags):
    reply = f"{OPEN}\n{inside}\n{CLOSE}\n{after}".replace("\n", newline)
    faults = []
    actual = escalation._check_summary_contract(reply, NONCE, MAX_TOKENS, "Ordinary source text.", faults)
    assert actual == (body, "", ("hint_after_closer", *tags))
    assert faults == []


@pytest.mark.parametrize(("reply", "fault"), [
    pytest.param(f"{OPEN}\n{LINES}\n{CLOSE}\nExtra text.\n{HINT}", "text_after_closer", id="text-before"),
    pytest.param(f"{OPEN}\n{LINES}\n{CLOSE}\n{HINT}\nExtra text.", "text_after_closer", id="text-after"),
    pytest.param(f"{OPEN}\n{LINES}\n{CLOSE}\n{HINT}\n{HINT}", "text_after_closer", id="two-hints"),
    pytest.param(f"{OPEN}\n{LINES}\n{CLOSE}\n{HINT} and {OPEN}", "text_after_closer", id="opener-in-hint"),
    pytest.param(f"{OPEN}\n{LINES}\nThe example showed `{CLOSE}`.\n{CLOSE}\n{HINT}",
                 "text_after_closer", id="quoted-closer"),
    pytest.param(f"{OPEN}\n{LINES}\n</summary>\n{HINT}", "summary_tag", id="summary-closer"),
    pytest.param(f"{OPEN}\n{LINES}\n{CLOSE}\n{PLACEHOLDER}", "text_after_closer", id="placeholder"),
    pytest.param(f"{WRONG_OPEN}\n{LINES}\n{CLOSE}\n{HINT}", "wrong_nonce", id="wrong-nonce"),
    pytest.param(f"{LINES}\n{CLOSE}\n{HINT}", "no_opener", id="no-opener"),
])
def test_hint_after_closer_rejects_near_misses(reply, fault):
    faults = []
    assert escalation._check_summary_contract(reply, NONCE, MAX_TOKENS, faults=faults) == ("", "envelope", ())
    assert faults == [fault]
    # The same contract accepts a single hint after the correct envelope.
    valid = f"{OPEN}\n{LINES}\n{CLOSE}\n{HINT}"
    assert escalation._check_summary_contract(valid, NONCE, MAX_TOKENS) == (PLAIN_BODY, "", ("hint_after_closer",))


def test_hint_after_closer_still_checks_minimum_body():
    reply = f"{OPEN}\n{CLOSE}\nExpand for details about: x"
    faults = []
    assert escalation._check_summary_contract(reply, NONCE, MAX_TOKENS, faults=faults) == ("", "short_body", ())
    assert faults == ["short_body"]


def test_escalation_accepts_hint_after_closer_on_first_call(monkeypatch, caplog):
    calls = []

    def make_reply(opening):
        calls.append(opening)
        return f"{opening}\n{LINES}\n{CLOSE}\n{HINT}"

    _install_call_llm(monkeypatch, make_reply)
    source = "Historical data remains available for exact recovery. " * 100
    with caplog.at_level(logging.INFO, logger="hermes_lcm"):
        result = escalation.summarize_with_escalation(source, escalation.count_tokens(source), token_budget=80)
    assert len(calls) == 1
    assert result == (PLAIN_BODY, 1)
    assert any("tolerated hint_after_closer" in record.getMessage() for record in caplog.records)


def test_host_quoted_reply_logs_tolerance(monkeypatch, caplog):
    body = f"{QUOTED}\n{HINT}"
    _install_call_llm(monkeypatch, lambda opening: f"{opening}\n{body}")
    prompt = escalation._build_l1_prompt(SOURCE, token_budget=80, depth=0)
    with caplog.at_level(logging.INFO, logger="hermes_lcm"):
        assert escalation._call_llm_for_summary(prompt, MAX_TOKENS, model="tier-x") == body
    assert [record.getMessage() for record in caplog.records] == [
        "LCM summary contract: tolerated unclosed_envelope+quoted_tags (model=tier-x)",
    ]


def _invoke_chain(prompt):
    return escalation._invoke_summary_llm_chain(prompt, MAX_TOKENS, model="tier-x")


@pytest.mark.parametrize("finish_reason", ["length", "stop", None])
def test_host_rejected_reply_logs_only_diagnostics(monkeypatch, caplog, finish_reason):
    host = ModuleType("agent.auxiliary_client")
    replies = []

    def call_llm(**kwargs):
        opener = next(line for line in kwargs["messages"][0]["content"].splitlines() if line.startswith("<lcm-summary"))
        reply = f"{opener}\n{LINES} REPLY_MARKER <unusual-sample-tag>\n{HINT}"
        replies.append(reply)
        return SimpleNamespace(choices=[SimpleNamespace(
            finish_reason=finish_reason, message=SimpleNamespace(content=reply),
        )])

    host.call_llm = call_llm
    monkeypatch.setitem(sys.modules, "agent.auxiliary_client", host)
    # A tag mentioned in policy is not a quote from the source.
    prompt = f"Policy mentions <unusual-sample-tag>{escalation._SUMMARY_CONTENT_SEPARATOR}{SOURCE}"
    with caplog.at_level(logging.INFO, logger="hermes_lcm"):
        assert _invoke_chain(prompt) is None
    assert len(replies) == 1
    messages = [record.getMessage() for record in caplog.records]
    reply_tokens = escalation.count_tokens(replies[0])
    finish = ", finish=length" if finish_reason == "length" else ""
    fault = "cut_at_limit" if finish_reason == "length" else "unknown_tag"  # #3752
    parser = ", parser=unknown_tag" if finish_reason == "length" else ""
    assert messages[0] == (
        "LCM summary discarded output that violated the integrity contract "
        f"(model=tier-x, check=envelope, fault={fault}{parser}, reply_tokens={reply_tokens}{finish}); escalating"
    )
    assert messages[1] == "LCM summary contract shape: check=envelope last_line=other"
    assert f"reason=no_content contract=envelope fault={fault}," in messages[2]
    assert all("REPLY_MARKER" not in msg and "unusual-sample-tag" not in msg for msg in messages)


@pytest.mark.parametrize(("reply", "fault", "kind"), [
    ("", "empty_reply", "empty"),
    ("<think>Only internal reasoning.</think>", "reasoning_only", "reasoning-only"),
])
def test_host_no_content_result_names_the_fault(monkeypatch, caplog, reply, fault, kind):
    _install_call_llm(monkeypatch, lambda opening: reply)
    prompt = escalation._build_l1_prompt(SOURCE, token_budget=80, depth=0)
    assert _invoke_chain(prompt) is None
    messages = [record.getMessage() for record in caplog.records]
    assert messages[0] == f"LCM summary discarded {kind} output (model=tier-x); escalating"
    assert f"reason=no_content fault={fault}," in messages[1]
    assert "contract=" not in messages[1]


def test_fault_is_reset_at_both_call_boundaries(monkeypatch):
    _install_call_llm(monkeypatch, lambda opening: f"{opening}\n{PLAIN_BODY}\n{CLOSE}")
    prompt = escalation._build_l1_prompt(SOURCE, token_budget=80, depth=0)
    monkeypatch.setattr(escalation._summary_call, "fault", "stale", raising=False)
    assert escalation._call_llm_for_summary(prompt, MAX_TOKENS) == PLAIN_BODY
    assert escalation._summary_call.fault == ""

    escalation._summary_call.fault = "stale"
    monkeypatch.setattr(escalation, "_invoke_summary_llm", lambda *args, **kwargs: PLAIN_BODY)
    assert escalation._invoke_summary_attempt(prompt, MAX_TOKENS).fault == ""
