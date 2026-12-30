"""lcm_expand_query with output="evidence" fills its budget instead of returning nothing when the matches use it up."""

import json
import random

import pytest

from hermes_lcm import expansion_evidence, tokens
from tests.harness import engine_context

WORD = {"en": "lighthouse", "ru": "\u043c\u0430\u044f\u043a"}


@pytest.fixture(autouse=True)
def estimated(monkeypatch):
    """The same token counts on every machine, with or without tiktoken."""
    monkeypatch.setattr(tokens, "_get_encoder", lambda: None)


def evidence(engine, word, budget):
    page = json.loads(engine.handle_tool_call("lcm_expand_query", {
        "prompt": "What code?", "query": word, "output": "evidence", "context_max_tokens": budget}))
    assert page["context_tokens"] == expansion_evidence._serialized_context_token_count(page["evidence"]) <= budget
    return page


@pytest.mark.parametrize("language", WORD)
def test_an_earlier_search_answer_does_not_push_the_message_out(tmp_path, language):
    word = WORD[language]
    said = f"{word} " + "go " * 60 + "code 17"
    with engine_context(tmp_path, window=128000, conversation_id="conv", embeddings_enabled=False) as engine:
        chat = [dict(role="user", content=said), dict(role="assistant", content="Noted.")]
        engine.ingest(chat)
        before = evidence(engine, word, 320)
        call = {"id": "call_1", "type": "function", "function": {"name": "lcm_grep", "arguments": json.dumps({"query": word})}}
        chat += [dict(role="assistant", content="", tool_calls=[call]),
                 dict(role="tool", name="lcm_grep", tool_name="lcm_grep", tool_call_id="call_1",
                      content=engine.handle_tool_call("lcm_grep", {"query": word}))]
        engine.ingest(chat)
        after = evidence(engine, word, 320)
    first, still_first = (page["evidence"][0]["messages"][0] for page in (before, after))
    assert first["content"] == still_first["content"] == said and first["store_id"] == still_first["store_id"]
    assert [match["role"] for match in after["raw_matches"]] == ["user", "tool"]  # the search answer is named, not hidden
    assert after["context_truncated"] is True


@pytest.mark.parametrize("before", ["", "an early word " * 900], ids=["at-the-start", "in-the-middle"])
def test_one_long_message_is_cut_and_goes_on_where_it_stopped(tmp_path, before):
    said = before + "lighthouse " + " ".join(f'word {n} "quoted"\n' for n in range(4000))
    with engine_context(tmp_path, window=128000, conversation_id="conv", embeddings_enabled=False) as engine:
        engine.ingest([dict(role="user", content=said), dict(role="assistant", content="Noted.")])
        page = evidence(engine, "lighthouse", 2000)
        message, = page["evidence"][0]["messages"]
        assert page["context_tokens"] > 1950 and message["content_truncated"] is True
        assert message["content_returned_chars"] == len(message["content"]) and message["has_more"] is True
        start, stop = message["content_offset"], message["content_offset"] + len(message["content"])
        assert bool(start) is bool(before) and "lighthouse" in message["content"]
        go_on, = page["context_pagination"]
        assert go_on["expand_args"] == {"store_id": message["store_id"], "content_offset": stop}
        rest = json.loads(engine.handle_tool_call("lcm_expand", {**go_on["expand_args"], "max_tokens": 60000}))
    assert message["content"] + rest["content"] == said[start:]


def test_every_page_is_the_longest_that_fits():
    rng = random.Random(2376)
    count = expansion_evidence._serialized_context_token_count
    plain = ["plain words ", '"', "\n", "\\", "\x1b[31m"]
    cut = dropped = empty = 0
    for turn in range(400):
        pieces = [*plain, "\u0431\u0443\u043a\u0432\u044b ", "\U0001f680"] if turn % 2 else plain
        messages = []
        for number in range(rng.randrange(1, 5)):
            text = "".join(rng.choice(pieces) for _ in range(rng.choice([1, 20, 300])))
            messages.append({"store_id": number + 1, "content": text, "content_chars": len(text), "content_offset": 0,
                             "content_returned_chars": len(text), "content_truncated": False, "next_content_offset": 0,
                             "has_more": False})
        block = {"type": "raw_messages", "messages": messages, "pagination": {
            "has_more": False, "returned_sources": len(messages), "total_sources": len(messages), "next_store_id": None}}
        before = json.dumps(block)
        blocks = [{"type": "summary", "summary": "s" * rng.randrange(200)}] * rng.randrange(2)
        whole_page = count([*blocks, block])
        budget = rng.randrange(1, whole_page + 20) if turn % 5 else whole_page - 1
        page = expansion_evidence._raw_block_within(blocks, block, budget)
        assert json.dumps(block) == before
        if whole_page <= budget:
            assert page is block
            continue
        if page is block:  # not even one character of the first match fits
            empty += 1
            first = {**messages[0], "content": messages[0]["content"][:1]}
            assert count([*blocks, {**block, "messages": [first]}]) > budget - 8
            continue
        *whole, last = page["messages"]
        kept = len(last["content"])
        assert count([*blocks, page]) <= budget and kept
        assert whole == messages[:len(whole)] and page["messages"] != messages  # a page with everything never says "more"
        assert messages[len(whole)]["content"].startswith(last["content"])
        assert page["pagination"]["has_more"] is True and page["pagination"]["returned_sources"] == len(page["messages"])
        gone = len(page["messages"]) < len(messages)
        if gone:
            dropped += 1
            assert page["pagination"]["next_store_id"] == len(page["messages"]) + 1
        if last["content_truncated"]:
            cut += 1
            assert last["next_content_offset"] == last["content_returned_chars"] == kept
            full = messages[len(whole)]
            uncut = {**page, "messages": [*whole, full]} if gone else block
            longer = uncut if kept + 1 == len(full["content"]) else {**page, "messages": [*whole, {
                **last, "content": full["content"][:kept + 1], "content_returned_chars": kept + 1, "next_content_offset": kept + 1}]}
            assert count([*blocks, uncut]) > budget  # a message that fits is never cut
            # Only for plain text does the estimate grow with every character.
            assert turn % 2 or count([*blocks, longer]) > budget
    assert min(cut, dropped, empty) > 20


def test_a_message_that_fits_whole_is_not_left_out_because_a_part_of_it_counts_more():
    """The estimate charges a page with a fifth of foreign letters more, so half of a plain message can cost more than all of it."""
    count = expansion_evidence._serialized_context_token_count
    blocks = [{"type": "summary", "summary": "\u0431" * 330 + "s" * 530}]
    messages = [{"store_id": number, "content": text, "content_chars": len(text), "content_offset": 0,
                 "content_returned_chars": len(text), "content_truncated": False, "next_content_offset": 0, "has_more": False,
                 "content_source": "raw_search_hit", "role": role, "session_id": "S", "source": "", "timestamp": 1.0}
                for number, role, text in ((1, "user", "\u043c\u0430\u044f\u043a " + "go " * 130 + "code 17"),
                                           (2, "tool", "an answer " * 60))]
    block = {"type": "raw_messages", "messages": messages, "pagination": {
        "has_more": False, "returned_sources": 2, "total_sources": 2, "next_store_id": None}}
    half = {**messages[0], "content": messages[0]["content"][:200]}
    page = expansion_evidence._raw_block_within(blocks, block, 440)
    assert count([*blocks, {**block, "messages": [half]}]) > 440 >= count([*blocks, page])
    assert page["messages"] == messages[:1] and page["pagination"]["next_store_id"] == 2
