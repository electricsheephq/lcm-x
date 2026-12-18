"""#3599: the turn discards decoded containers after reading saved tool results."""

import hashlib
import json

import pytest

from hermes_lcm import engine as engine_module
from hermes_lcm.engine import _serialize_leaf_input
from hermes_lcm.externalize import _build_externalized_placeholder, get_large_output_storage_dir
from hermes_lcm.message_content import normalize_content_value
from tests.test_issue_3516_previews_in_the_turn import _earlier, _group, make_engine  # noqa: F401 (fixture)


def _piece(engine, forms):
    storage = get_large_output_storage_dir(engine._config, engine._hermes_home, create=True)
    rows = [_earlier(6400)]
    for index, form in enumerate(forms):
        description = f"result number {index}"
        value = {
            "text": description,
            "list": [{"type": "text", "text": description}],
            "object": {"text": description},
            "invalid": f"not canonical JSON: {description}",
            "missing": description,
        }[form]
        content = normalize_content_value(value)
        ref = f"result-{index}.json"
        payload = {
            "kind": "tool_result", "role": "tool", "session_id": "S",
            "tool_call_id": f"c{index}", "tool_name": "read",
            "content": content, "content_chars": len(content),
            "content_bytes": len(content.encode("utf-8")),
        }
        if form in {"list", "object", "invalid"}:
            payload["structured"] = True
        if form != "missing":
            (storage / ref).write_text(json.dumps(payload), encoding="utf-8")
        rows.extend(_group(index, _build_externalized_placeholder({**payload, "ref": ref})))
    return rows


FORMS = {
    "text": ("text", "text", "text", "text"),
    "mixed": ("text", "list", "invalid", "list"),
    "list": ("list", "list", "list", "list"),
}

# SHA-256 of the UTF-8 output on 534200f35, in plain and stamped order.
BASE_TURN = {
    "text": (
        "528c0a8c4d865a944a10038b920781eedb3b8c194f56bbc919a3448bd775ed01",
        "e660ca17dd3e67f5e147529e0e61132f36fcac85ddbd8b94e81addca9132a23f",
    ),
    "mixed": (
        "a4c6f8d2c5987efdd3e9724e3d8b35ed5062ecef633701d8fd251a1a903b6146",
        "47ffcf1e44ad92d4f37a08f01875224822fb030d19908e224835c0d006885903",
    ),
    "list": (
        "1333449d6fb23f1d11ef9740ccc60fa7b711ae30c4c2a335642eb3e761d426f6",
        "5609b26038bacfbb9c93c612b943ba243e97e3c3d906a42bf908a0aa154e2094",
    ),
}
BASE_WORKER = "b4eb9477e22422f2b12f4d301a910d8fa97189050e30ee9743a2da109a7606af"


def _digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_turn_caches_only_text_previews(make_engine):  # noqa: F811
    engine = make_engine()
    rows = _piece(engine, ("list", "text", "object", "invalid"))
    saved = {}

    _serialize_leaf_input(
        rows, config=engine._config, hermes_home=engine._hermes_home, session_id="S",
        externalize_write=True, saved_tool_payloads=saved,
    )

    assert saved == {
        id(rows[6]): "\n[preview: result number 1]",
        id(rows[12]): "\n[preview: not canonical JSON: result number 3]",
    }


@pytest.mark.parametrize("shape", FORMS)
@pytest.mark.parametrize("stamped", [False, True], ids=["plain", "stamped"])
@pytest.mark.parametrize("larger", [False, True], ids=["default", "larger-first-try"])
def test_turn_serialization_matches_base(make_engine, shape, stamped, larger):  # noqa: F811
    engine = make_engine(summary_input_stamps=stamped)
    rows = _piece(engine, FORMS[shape])
    stamps = [(index, None, False) for index in range(1, len(rows) + 1)] if stamped else None
    budget = engine._config.leaf_chunk_tokens + 4000 if larger else None

    text, clipped = engine._serialize_messages_with_clip(rows, stamps=stamps, budget_tokens=budget)

    assert not clipped
    assert text.count("\n[preview: ") == {"text": 4, "mixed": 2, "list": 0}[shape]
    assert _digest(text) == BASE_TURN[shape][stamped]


def test_worker_restores_saved_lists_as_before(make_engine):  # noqa: F811
    engine = make_engine()
    rows = _piece(engine, ("list",) * 24)

    text, clipped = _serialize_leaf_input(
        rows, config=engine._config, hermes_home=engine._hermes_home, session_id="S",
        externalize_write=False,
    )

    assert not clipped
    for index in range(24):
        assert f"[TOOL RESULT c{index}]: result number {index}" in text
    assert _digest(text) == BASE_WORKER


def test_unavailable_count_excludes_saved_lists(make_engine, caplog):  # noqa: F811
    engine = make_engine()
    rows = _piece(engine, ("missing", "list", "missing", "list"))

    with caplog.at_level("DEBUG", logger=engine_module.__name__):
        engine._serialize_messages_with_clip(rows)

    assert [
        record.getMessage() for record in caplog.records
        if record.getMessage().startswith("Saved tool previews unavailable")
    ] == ["Saved tool previews unavailable for 2 rows"]
