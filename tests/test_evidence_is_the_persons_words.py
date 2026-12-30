"""lcm_compute, lcm_compile_evidence and lcm_retrieve take no evidence from LCM-X's own summary in front of a message."""

import json

import pytest

from hermes_lcm import tools
from hermes_lcm.adaptive_retrieval import MAX_EVIDENCE_CHARS, _candidate_from_item
from hermes_lcm.evidence_compiler import SELECTOR_SCHEMA_VERSION
from tests.test_old_chat_opens_fast import MARK, SUMMARY_REFUSED, head, marked, other_chat, pack  # noqa: F401
from tests.test_old_chat_opens_fast import say as say_at

CHALLENGE, LAUNCH = "The PlankChallenge happened on 2023-10-05.", "The Launch happened on 2023-10-01."
DAYS, ORDER = "How many days between the PlankChallenge and launch?", "What is the order of events?"
WORDS = "What about the garden?"
both = pytest.mark.parametrize("other_chat", [f"{CHALLENGE} {LAUNCH}"], indirect=True, ids=["two-events"])


def content(ask, row):
    return ask.engine._store.get(row)["content"]


def compute(ask, rows):
    operands = [{"store_id": row, "span_start": (at := content(ask, row).index(quote)), "span_end": at + len(quote), "quote": quote,
                 "label": label, "occurrence_time": {"event_time_source": "explicit", "event_date": day}}
                for row, quote, label, day in zip(rows, (CHALLENGE, LAUNCH), ("PlankChallenge", "Launch"), ("2023-10-05", "2023-10-01"))]
    return json.loads(tools.lcm_compute({"question": DAYS, "question_date": "2023-12-01", "evidence_complete": True,
                                         "operands": operands}, engine=ask.engine))


def compile_auto(ask, refs, question=ORDER):
    return json.loads(tools.lcm_compile_evidence({
        "mode": "auto", "question": question, "question_date": "2023-12-01", "baseline_refs": refs,
        "budgets": {"max_retrieval_calls": 0}}, engine=ask.engine))


def say(ask, *texts):
    return [ask.engine._store.append("chat", {"role": "user", "content": text, "timestamp": 1_700_000_900.0},
                                     conversation_id="conversation") for text in texts]


@both
def test_nothing_is_calculated_from_the_summary(other_chat):  # noqa: F811
    row, _, ask = other_chat
    result = compute(ask, [row, row])
    assert result["status"] == "fallback" and result["reason"] == f"operands[0]: {SUMMARY_REFUSED}"
    assert compute(ask, say(ask, CHALLENGE, LAUNCH))["trace"]["result"] == "4 days"


@both
def test_the_automatic_compiler_leaves_the_summary_out_and_says_so(other_chat):  # noqa: F811
    row, begin, ask = other_chat
    text = content(ask, row)
    refs = [{"exact_ref": f"lcm:{row}:0-{len(text)}", "quote": quote} for quote in (CHALLENGE, LAUNCH)]

    result = compile_auto(ask, refs)

    assert [part["reason_code"] for part in result["exclusions"]] == [SUMMARY_REFUSED] * 2
    assert result["computation"] is None and result["baseline"]["hydrated_exact_ref_count"] == 0
    whole = compile_auto(ask, [f"lcm:{row}:0-{len(text)}"])
    assert whole["baseline"] == {**whole["baseline"], "hydrated_exact_ref_count": 1} and "exclusions" not in whole
    assert whole["baseline"]["hydrated_exact_refs_sha256"] == (
        compile_auto(ask, [f"lcm:{row}:{begin}-{len(text)}"])["baseline"]["hydrated_exact_refs_sha256"])
    assert whole["computation"] is None

    own = [f"lcm:{store_id}:0-{len(content(ask, store_id))}" for store_id in say(ask, CHALLENGE, LAUNCH)]
    assert compile_auto(ask, own)["computation"] is not None


@pytest.mark.parametrize("other_chat", ["I took a vacation to Oslo on 2023-09-03."], indirect=True, ids=["a-vacation"])
def test_a_vacation_that_only_the_summary_tells_of_is_not_counted(other_chat):  # noqa: F811
    _, _, ask = other_chat
    say(ask, "I took a vacation to Bali on 2023-10-19.")
    result = compile_auto(ask, [], "How many vacations did I take this year?")
    assert result["coverage_certificate"]["material_clauses"] == result["coverage_certificate"]["distinct_keys"] == 1


def test_a_proposal_gets_the_reason_of_the_pack(other_chat):  # noqa: F811
    row, _, ask = other_chat
    ref, quote = f"lcm:{row}:0-{len(content(ask, row))}", "Ada keeps the quillwort key."
    raw = tools.lcm_compile_evidence({"question": "Who keeps the key?", "baseline_refs": [ref], "proposal": {
        "version": SELECTOR_SCHEMA_VERSION, "missing_facets": [],
        "selections": [{"claim_id": "key", "facet": "answer", "exact_ref": ref, "quote": quote}]}}, engine=ask.engine)
    result = json.loads(raw)
    assert result["evidence"] == [] and SUMMARY_REFUSED in json.dumps(result["rejections"])


@pytest.mark.parametrize("other_chat", ["Ada keeps the key.", "The hallway was measured twice. " * 150], indirect=True,
                         ids=["short", "longer-than-one-quote"])
@pytest.mark.parametrize("place", [{}, {"content_offset": 0}], ids=["no-place", "from-the-start"])
def test_a_retrieval_step_finds_the_words_behind_the_summary(other_chat, place):  # noqa: F811
    row, begin, ask = other_chat
    item = ask("lcm_expand", store_id=row, max_tokens=20_000, **place)
    assert item["content"].startswith(MARK) is not bool(place)
    found = _candidate_from_item(item, engine=ask.engine)
    assert (found.quote, found.span_start, found.span_end) == (WORDS, begin, begin + len(WORDS))


def test_a_long_message_is_still_cut_to_one_quote(other_chat):  # noqa: F811
    _, _, ask = other_chat
    row, = say(ask, "The boiler was ordered. " * 200)
    found = _candidate_from_item(ask("lcm_expand", store_id=row), engine=ask.engine)
    assert (found.span_start, found.span_end, len(found.quote)) == (0, MAX_EVIDENCE_CHARS, MAX_EVIDENCE_CHARS)


VACATIONS = "How many vacations did I take this year?"


def test_a_vacation_with_a_proven_copy_counts_once(other_chat):  # noqa: F811
    _, _, ask = other_chat
    engine, bali = ask.engine, "I took a vacation to Bali on 2023-10-19."
    first = say_at(engine, 20, bali)
    copy = marked(engine, 21, head(engine, [2]) + "\n\n" + bali, sent=20)
    assert ask("lcm_expand", store_id=copy)["store_id"] == copy  # stored twice, and the searches show it once
    assert [hit["store_id"] for hit in ask("lcm_grep", query="Bali", session_scope="all")["results"]] == [first]

    result = compile_auto(ask, [], VACATIONS)

    certificate = result["coverage_certificate"]
    assert (certificate["distinct_keys"], certificate["ungrounded_key_clauses"]) == (1, 0)
    assert result["computation"] is not None


@pytest.mark.parametrize("other_chat", ["The hallway was measured twice. " * 60], indirect=True, ids=["long-summary"])
def test_the_answer_behind_a_long_summary_is_found_beside_its_question(other_chat):  # noqa: F811
    _, _, ask = other_chat
    lead = say_at(ask.engine, 20, "How long is your commute?", "assistant")
    row = marked(ask.engine, 21, head(ask.engine, [1], "The hallway was measured twice. " * 60) + "\n\nMy commute is 35 minutes.")

    result = compile_auto(ask, [f"lcm:{lead}:0-25"], "How long is my commute?")

    assert result["state"] == "answer_sufficient" and "35 minutes" in result["context"]
    assert result["novel_exact_refs"][0].startswith(f"lcm:{row}:")


@pytest.mark.parametrize("exact", [True, False], ids=["exact-ref", "place-only"])
def test_a_message_copied_from_the_transcript_is_found_with_its_mark(other_chat, exact):  # noqa: F811
    row, begin, ask = other_chat
    item = ask("lcm_load_session", session_id="chat", include_exact_ref=exact)["messages"][-1]
    assert item["store_id"] == row and item["content"] == MARK + WORDS and ("exact_ref" in item) is exact

    baseline = compile_auto(ask, [item])["baseline"]

    assert baseline["hydrated_exact_ref_count"] == 1
    behind = compile_auto(ask, [f"lcm:{row}:{begin}-{begin + len(WORDS)}"])["baseline"]
    assert baseline["hydrated_exact_refs_sha256"] == behind["hydrated_exact_refs_sha256"]


def test_an_ordinary_message_that_begins_with_the_mark_keeps_it(other_chat):  # noqa: F811
    _, _, ask = other_chat
    text = MARK + "Paris"
    row, = say(ask, text)
    item = ask("lcm_expand", store_id=row, content_offset=0)
    found = _candidate_from_item(item, engine=ask.engine)
    assert (found.quote, found.span_start, found.span_end) == (text, 0, len(text))
    whole = compile_auto(ask, [f"lcm:{row}:0-{len(text)}"])["baseline"]["hydrated_exact_refs_sha256"]
    assert compile_auto(ask, [item])["baseline"]["hydrated_exact_refs_sha256"] == whole


@pytest.mark.parametrize("ours", [True, False], ids=["behind-a-summary", "the-person-alone"])
def test_the_stub_of_a_large_message_shows_no_evidence_from_the_summary(other_chat, ours):  # noqa: F811
    """The row is stored as a file, by the real way of storing; its stub shows the beginning of the text."""
    _, _, ask = other_chat
    engine, oslo = ask.engine, "I took a vacation to Oslo on 2023-09-03."
    first = engine._store.append("another", {"role": "user", "content": "the first question"}, conversation_id="another")
    front = head(engine, [first], oslo, session="another") if ours else oslo
    engine.ingest([{"role": "user", "content": front + "\n\n" + "The tomatoes grow. " * 7_000}])
    row, stub = engine._store.connection.execute("SELECT store_id, content FROM messages ORDER BY store_id DESC").fetchone()
    assert stub.startswith("[Externalized payload: kind=raw_payload") and oslo in stub

    evidence, refused = pack(ask, 0, len(stub), oslo, row)
    counted = compile_auto(ask, [], VACATIONS)["coverage_certificate"]["material_clauses"]
    at = stub.index(oslo)
    result = json.loads(tools.lcm_compute({"question": DAYS, "question_date": "2027-06-01", "evidence_complete": True, "operands": [
        {"store_id": row, "span_start": at, "span_end": at + len(oslo), "quote": oslo, "label": "Oslo"}] * 2}, engine=engine))

    assert (evidence == [], refused, counted) == ((True, [SUMMARY_REFUSED], 0) if ours else (False, [], 1))
    assert (SUMMARY_REFUSED in str(result.get("reason"))) is ours
    opened = ask("lcm_expand", store_id=row, include_exact_ref=True)
    assert "lcm_expand(externalized_ref=" in opened["content"]  # the way to the file stays
    assert ("exact_ref" in opened) is not ours


def test_a_row_that_no_tool_shows_is_missing_for_all_of_them(other_chat):  # noqa: F811
    _, _, ask = other_chat
    ours = head(ask.engine, [1], f"{CHALLENGE} {LAUNCH}")
    row = marked(ask.engine, 20, ours)  # only a summary
    assert pack(ask, 0, len(ours), CHALLENGE, row) == ([], ["missing_source_row"])
    assert compute(ask, [row, row])["reason"] == f"operands[0]: message store_id {row} does not exist"
