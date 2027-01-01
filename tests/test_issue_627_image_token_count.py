"""#627: structured image parts count at the host's flat per-image price.

A message whose content holds an inline image used to count by the characters
of the encoded image: one 0.5 MB screenshot counted about 130,000 tokens while
the host and the provider price it at a flat figure (host default 1,500). The
over-count forced compactions the host did not ask for, cut the fresh tail at
the image row and could start the forced overflow recovery.
"""

import base64
import importlib
import json
import random
import sys
import types

import pytest

from hermes_lcm import tokens as tokens_mod
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.fresh_tail import resolve_fresh_tail_boundary
from hermes_lcm.message_content import normalize_content_value, split_image_parts
from hermes_lcm.tokens import count_message_tokens, count_messages_tokens, count_tokens

PRICE = 1500
_WORDS = (
    "context window summary engine message archive session review budget tail "
    "provider screenshot result compaction token assistant request history recall"
).split()


def _image_data_url(chars: int = 500_000, seed: int = 627) -> str:
    # Random bytes, so no token counter can compress the payload.
    raw = random.Random(seed).randbytes(chars * 3 // 4)
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def _prose(words: int, seed: int = 1) -> str:
    rng = random.Random(seed)
    return " ".join(rng.choice(_WORDS) for _ in range(words))


def _stripped_json(parts) -> str:
    return json.dumps(parts, ensure_ascii=False, sort_keys=True)


def _image_url_part(url: str) -> dict:
    return {"type": "image_url", "image_url": {"url": url}}


def _placeholder(part_type: str) -> dict:
    return {"type": part_type, "image": "[stripped]"}


@pytest.fixture
def price(monkeypatch):
    monkeypatch.setattr(tokens_mod, "image_token_cost", lambda: PRICE, raising=False)
    return PRICE


def _no_price_call():
    raise AssertionError("image_token_cost must not be called for content without image parts")


# -- T1: measured shape ------------------------------------------------------


def test_t1_tool_row_with_text_and_inline_image_counts_below_60k(price):
    text = _prose(25_000)
    text_part = {"type": "text", "text": text}
    content = [text_part, _image_url_part(_image_data_url())]
    msg = {"role": "tool", "tool_call_id": "call-1", "content": content}

    text_tokens = count_tokens(_stripped_json([text_part, _placeholder("image_url")]))
    assert 20_000 < text_tokens < 55_000  # setup: about 50,000 tokens of text
    assert len(normalize_content_value(content)) > 500_000

    count = count_message_tokens(msg)
    assert count < 60_000
    assert count == 4 + text_tokens + price


# -- T2: one test per type -----------------------------------------------------


@pytest.mark.parametrize(
    "image_part",
    [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QUJD" * 50_000}},
        _image_url_part("data:image/png;base64," + "QUJD" * 50_000),
        {"type": "input_image", "image_url": "data:image/png;base64," + "QUJD" * 50_000},
    ],
    ids=["image", "image_url", "input_image"],
)
def test_t2_each_image_part_type_is_priced_flat(price, image_part):
    text_part = {"type": "text", "text": "what does this screenshot show?"}
    msg = {"role": "user", "content": [text_part, image_part]}

    expected_text = count_tokens(_stripped_json([text_part, _placeholder(image_part["type"])]))
    assert count_message_tokens(msg) == 4 + expected_text + price


def test_t2_multimodal_tool_result_counts_text_summary_plus_price(price):
    summary = "Screenshot of the settings page with the save button highlighted."
    content = {
        "_multimodal": True,
        "content": [
            {"type": "text", "text": "captured"},
            _image_url_part(_image_data_url(200_000)),
        ],
        "text_summary": summary,
    }
    msg = {"role": "tool", "tool_call_id": "call-2", "content": content}

    assert count_message_tokens(msg) == 4 + count_tokens(summary) + price


# -- T3: price per part ----------------------------------------------------------


def test_t3_three_image_parts_add_exactly_two_prices_over_one(price, monkeypatch):
    # Fallback counter with a private cache generation: equal-length ASCII text
    # counts exactly equal, so the difference is the image price alone.
    monkeypatch.setattr(tokens_mod, "_get_encoder", lambda: None)
    monkeypatch.setattr(tokens_mod, "_encoder_generation", -627)

    text_part = {"type": "text", "text": "compare these three screenshots"}
    image = _image_url_part("data:image/png;base64," + "QUJD" * 10_000)
    stripped_len = len(_stripped_json(_placeholder("image_url")))
    filler = {"type": "text", "text": ""}
    filler["text"] = "x" * (stripped_len - len(_stripped_json(filler)))
    assert len(_stripped_json(filler)) == stripped_len

    three = {"role": "user", "content": [text_part, image, image, image]}
    one = {"role": "user", "content": [text_part, image, filler, filler]}

    assert count_message_tokens(three) - count_message_tokens(one) == 2 * price


# -- T4: zero moves ----------------------------------------------------------------


@pytest.mark.parametrize(
    "content",
    [
        "plain string content " * 50,
        json.dumps([{"type": "text", "text": "hi"}, _image_url_part("data:image/png;base64," + "QUJD" * 5_000)]),
        [{"type": "text", "text": "no image here"}, {"type": "tool_result", "content": "ok"}],
        {"type": "text", "text": "a dict without _multimodal", "image_url": "data:image/png;base64,QUJD"},
        {"_multimodal": True, "content": [{"type": "text", "text": "only text"}], "text_summary": "s"},
        None,
    ],
    ids=["string", "json-string-with-image", "list-without-image", "dict", "multimodal-without-image", "none"],
)
def test_t4_content_without_structured_image_parts_counts_as_before(monkeypatch, content):
    monkeypatch.setattr(tokens_mod, "image_token_cost", _no_price_call, raising=False)
    msg = {"role": "user", "content": content}

    assert count_message_tokens(msg) == 4 + count_tokens(normalize_content_value(content) or "")


# -- T5: forced overflow recovery -------------------------------------------------


@pytest.fixture
def engine(tmp_path):
    config = LCMConfig(database_path=str(tmp_path / "lcm-627.db"), reserve_tokens_floor=40_000)
    eng = LCMEngine(config=config, hermes_home=str(tmp_path / "hermes"))
    eng.on_session_start("issue-627", conversation_id="issue-627-conversation", context_length=272_000)
    yield eng
    eng.shutdown()


def _text_rows(target_tokens: int) -> list:
    rows = []
    total = 0
    index = 0
    while total < target_tokens:
        row = {"role": "user" if index % 2 == 0 else "assistant", "content": _prose(1_500, seed=index)}
        rows.append(row)
        total += count_message_tokens(row)
        index += 1
    return rows


def _image_pair(call_id: str, seed: int) -> list:
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": call_id, "type": "function", "function": {"name": "screenshot", "arguments": "{}"}}],
        },
        {
            "role": "tool",
            "tool_call_id": call_id,
            "content": [{"type": "text", "text": "captured"}, _image_url_part(_image_data_url(seed=seed))],
        },
    ]


def test_t5_image_rows_do_not_force_overflow_recovery(engine, price):
    assert engine._effective_assembly_token_cap() == 232_000
    rows = _text_rows(133_000)
    assert 133_000 <= count_messages_tokens(rows) < 140_000
    messages = [{"role": "system", "content": "system"}, *rows, *_image_pair("img-1", 1), *_image_pair("img-2", 2)]

    assert engine._should_force_overflow_recovery(messages=messages) is False
    assert count_messages_tokens(messages) < 150_000


def test_t5_text_only_over_cap_still_forces_overflow_recovery(engine, price):
    assert engine._effective_assembly_token_cap() == 232_000
    messages = [{"role": "system", "content": "system"}, *_text_rows(233_000)]

    assert count_messages_tokens(messages) > 232_000
    assert engine._should_force_overflow_recovery(messages=messages) is True


# -- T6: fresh tail -------------------------------------------------------------------


def test_t6_image_row_does_not_end_the_protected_tail(price):
    messages = []
    for index in range(20):
        messages.append({"role": "user" if index % 2 == 0 else "assistant", "content": _prose(200, seed=index)})
    messages.extend(_image_pair("img-tail", 3))  # indices 20, 21: inside the last 5 rows
    messages.append({"role": "assistant", "content": _prose(200, seed=22)})
    messages.append({"role": "user", "content": _prose(200, seed=23)})
    assert len(messages) == 24

    boundary = resolve_fresh_tail_boundary(messages, fresh_tail_count=24, fresh_tail_max_tokens=24_000)

    assert boundary.start == 0
    assert boundary.count == 24
    assert boundary.token_limited is False
    assert boundary.tokens <= 24_000


# -- T7: price helper -------------------------------------------------------------------


PRICE_HOMES = ("agent.compaction.context_accounting", "agent.image_token_cost")  # from Hermes v1.1.2 on, and before


def _only_home(monkeypatch, home, fn=None):
    """A Hermes that keeps its price function ``fn`` in ``home`` and lacks the other module."""
    monkeypatch.setattr(tokens_mod, "_missing_price_homes", set())
    for name in PRICE_HOMES:
        stub = types.ModuleType(name) if name == home else None
        if stub:
            stub.current_image_token_cost = fn
        monkeypatch.setitem(sys.modules, name, stub)


def test_t7_price_helper_host_module_absent(monkeypatch):
    _only_home(monkeypatch, None)
    assert tokens_mod.image_token_cost() == 1500


@pytest.mark.parametrize("home", PRICE_HOMES)
def test_t7_price_helper_uses_host_value(monkeypatch, home):
    price = [1070]
    _only_home(monkeypatch, home, lambda: price[0])
    assert tokens_mod.image_token_cost() == 1070
    price[0] = 2140  # the host learns a price while it runs
    assert tokens_mod.image_token_cost() == 2140


def test_t7_the_newer_home_wins(monkeypatch):
    _only_home(monkeypatch, PRICE_HOMES[0], lambda: 1070)
    older = types.ModuleType(PRICE_HOMES[1])
    older.current_image_token_cost = lambda: pytest.fail("the older module only forwards")
    monkeypatch.setitem(sys.modules, PRICE_HOMES[1], older)
    assert tokens_mod.image_token_cost() == 1070


def test_t7_a_newer_module_without_the_function_leaves_the_older_one(monkeypatch):
    _only_home(monkeypatch, PRICE_HOMES[1], lambda: 1070)
    monkeypatch.setitem(sys.modules, PRICE_HOMES[0], types.ModuleType(PRICE_HOMES[0]))
    assert tokens_mod.image_token_cost() == 1070


@pytest.mark.parametrize("home", [None, PRICE_HOMES[1]], ids=["no-host", "older-host"])
def test_t7_a_missing_home_is_searched_for_once(monkeypatch, home):
    """A failed import walks the whole path, and every message with a picture asks for the price."""
    class Finder:
        asked = []

        def find_spec(self, name, path=None, target=None):
            if name in PRICE_HOMES:
                self.asked.append(name)
                raise ModuleNotFoundError(name)

    _only_home(monkeypatch, home, lambda: 1070)
    for name in PRICE_HOMES:
        if name != home:
            monkeypatch.delitem(sys.modules, name)
    for package in ("agent", "agent.compaction"):  # there in every Hermes that has the module
        monkeypatch.setitem(sys.modules, package, types.ModuleType(package))
        sys.modules[package].__path__ = []
    monkeypatch.setattr(sys, "meta_path", [Finder(), *sys.meta_path])
    want = 1070 if home else 1500
    assert [tokens_mod.image_token_cost() for _ in range(3)] == [want] * 3
    assert Finder.asked == [name for name in PRICE_HOMES if name != home]
    late = types.ModuleType(PRICE_HOMES[0])  # the host itself loads it later
    late.current_image_token_cost = lambda: 2140
    monkeypatch.setitem(sys.modules, PRICE_HOMES[0], late)
    assert tokens_mod.image_token_cost() == 2140


def _raise():
    raise RuntimeError("host price unavailable")


@pytest.mark.parametrize("fn", [lambda: 0, lambda: -5, _raise], ids=["zero", "negative", "raises"])
def test_t7_price_helper_falls_back_to_default(monkeypatch, fn):
    _only_home(monkeypatch, PRICE_HOMES[0], fn)
    assert tokens_mod.image_token_cost() == 1500


# -- T8: real host ----------------------------------------------------------------------


def test_t8_real_host_price_is_used():
    for home in PRICE_HOMES:
        try:
            host = importlib.import_module(home)
            break
        except Exception:
            continue
    else:
        pytest.skip("no host price function is importable")
    text_part = {"type": "text", "text": "a screenshot from the real host"}
    msg = {"role": "tool", "tool_call_id": "call-8", "content": [text_part, _image_url_part(_image_data_url(100_000))]}

    expected_text = count_tokens(_stripped_json([text_part, _placeholder("image_url")]))
    assert count_message_tokens(msg) == 4 + expected_text + host.current_image_token_cost()


# -- T9: non-string part types ------------------------------------------------------------


@pytest.mark.parametrize(
    "content",
    [
        [{"type": []}],
        [{"type": {}}],
        [{"type": None}],
        [{"type": 3}],
        [{"type": ["image"]}, {"type": "text", "text": "x"}],
        {"_multimodal": True, "content": [{"type": []}], "text_summary": "s"},
    ],
    ids=["list", "dict", "none", "int", "list-image", "multimodal-list"],
)
def test_non_string_part_types_never_raise_and_count_as_base(monkeypatch, content):
    monkeypatch.setattr(tokens_mod, "image_token_cost", _no_price_call, raising=False)

    stripped, image_count = split_image_parts(content)
    assert stripped is content
    assert image_count == 0
    msg = {"role": "tool", "tool_call_id": "call-9", "content": content}
    assert count_message_tokens(msg) == 4 + count_tokens(normalize_content_value(content) or "")


def test_non_string_part_type_next_to_an_image_part_prices_one_image(price):
    image = _image_url_part("data:image/png;base64," + "QUJD" * 5_000)
    content = [{"type": []}, image]
    msg = {"role": "tool", "tool_call_id": "call-9b", "content": content}

    stripped, image_count = split_image_parts(content)
    assert image_count == 1
    assert stripped == [{"type": []}, _placeholder("image_url")]
    assert count_message_tokens(msg) == 4 + count_tokens(_stripped_json(stripped)) + price
