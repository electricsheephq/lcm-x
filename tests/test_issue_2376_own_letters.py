"""#2376: a tool answer carries the letters of the text, not a \\uXXXX code for each of them."""

import json
import random

import pytest

from hermes_lcm import mcp_reader
from hermes_lcm.config import LCMConfig
from hermes_lcm.message_content import own_letters
from tests.harness import engine_context

PRINTABLE = "\u0431\u0443\u043a\u0432\u044b \u8033\u6735 \ud55c\uae00 \u0639\u0631\u0628 \u0e44\u0e17\u0e22 na\u00efve \u2014 \U0001f680"
ODD = ["\\", '"', "/", "\n", "\x00", "\x1f", "\x7f", "\x85", "\u2028", "\u200d", "\u202e", "\ufeff", "\ud83d", "\ude80",
       "\\u0431", "\\\\u0431", "u0431", "\\ud83d\\ude80"]


def test_the_same_value_in_its_own_letters():
    pieces = [*PRINTABLE, *ODD, "plain ", "u", "0431"]
    rng = random.Random(2376)
    for _ in range(5000):
        text = "".join(rng.choice(pieces) for _ in range(rng.randrange(1, 12)))
        value = {text: [text, 1.50, None], "n": text}
        for form in ({}, {"separators": (",", ":")}, {"indent": 2}):
            encoded = json.dumps(value, **form)
            sent = own_letters(encoded)
            assert json.loads(sent) == json.loads(encoded)
            assert len(sent) <= len(encoded)
            assert own_letters(sent) == sent
            sent.encode("utf-8")  # half a surrogate pair never leaves as itself
    # Printable text comes out exactly as json.dumps(..., ensure_ascii=False) writes it.
    value = {"a": PRINTABLE, "b": "a literal \\u0431 stays", PRINTABLE: "\t\n"}
    assert own_letters(json.dumps(value)) == json.dumps(value, ensure_ascii=False)


@pytest.mark.parametrize("char", ["\x00", "\x1f", "\x85", "\u2028", "\u200d", "\u202e", "\ufeff", "\ud83d", "\ude80"])
def test_invisible_characters_and_half_pairs_keep_their_escape(char):
    encoded = json.dumps({"a": f"x{char}\u0431"})
    assert own_letters(encoded) == encoded.replace("\\u0431", "\u0431")


def test_plain_ascii_is_the_same_object():
    encoded = json.dumps({"a": "plain \\ \n text", "b": [1, 2.5]})
    assert own_letters(encoded) is encoded


@pytest.mark.parametrize("name,args", [
    ("lcm_grep", {"query": "KEY"}),
    ("lcm_recall", {"query": "KEY"}),
    ("lcm_load_session", {"session_id": "S"}),
    ("lcm_expand", {"store_id": 1}),
    ("lcm_expand_query", {"prompt": "KEY", "query": "KEY", "session_ids": ["S"], "output": "evidence"}),
    ("lcm_grep", {"query": "\u0431\u0443\u043a\u0432\u044b"}),
])
def test_the_agent_and_the_reader_get_letters(tmp_path, name, args):
    with engine_context(tmp_path, window=128000, conversation_id="conv", embeddings_enabled=False) as engine:
        engine.ingest([dict(role="user", content=f"KEY {PRINTABLE} \\u0431", timestamp=1.0),
                       dict(role="assistant", content="noted", timestamp=2.0)])
        raw = engine.handle_tool_call(name, args)
        config = LCMConfig(database_path=engine._config.database_path, embeddings_enabled=False)
        reader = mcp_reader.StoreReader(config.database_path, tmp_path, config=config)
        served, is_error = reader.call(name, args) if name in mcp_reader.READER_TOOLS else (raw, False)
    assert not is_error, served
    for answer in (raw, served):
        assert "\u0431\u0443\u043a\u0432\u044b" in answer and "\u8033\u6735" in answer and "\U0001f680" in answer
        assert "\\\\u0431" in answer  # the literal backslash of the stored text
        assert "\\u0443" not in answer


def test_a_page_of_cjk_snippets_stays_within_the_cap(tmp_path):
    with engine_context(tmp_path, window=128000, conversation_id="conv", embeddings_enabled=False) as engine:
        for index in range(30):
            engine._store.append(f"s{index}", {
                "role": "user", "content": f"KEY {index} " + "\u5907\u7528\u94a5\u5319\U0001f680" * 200, "timestamp": 1.0 + index})
        answer = engine.handle_tool_call("lcm_recall", {"query": "KEY", "limit": 25})
    assert json.loads(answer)["hits"] and len(answer) <= 64_000
