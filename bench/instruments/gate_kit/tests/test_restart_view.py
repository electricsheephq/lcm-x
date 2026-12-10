"""Restart clearing with pinned inputs for each shipped kit."""

import hashlib
import json
from pathlib import Path

import pytest

from bench.instruments.gate_kit.live_rows import shape


@pytest.mark.parametrize(("filename", "digest"), [
    ("kit.json", "0469ec579dc527af64aa690a600ef489a48ca78d43fd3d09772a4311849020ba"),
    ("kit-v2.json", "7172af629a9a7bfe0109dcf45f3af23e0c220869019a6ff2bb0346639a3f27e2"),
    ("kit-v3.json", "0469ec579dc527af64aa690a600ef489a48ca78d43fd3d09772a4311849020ba"),
])
def test_pinned_kit_restart_views(filename, digest):
    kit = json.loads((Path(shape.__file__).parent / filename).read_text())
    history = shape.conversation(kit, "target", kit["target"]["turns"], kit["seed"])
    restart = shape.restart_view(kit, shape.host_list(kit, history))
    assert hashlib.sha256(json.dumps(restart, sort_keys=True).encode()).hexdigest() == digest


@pytest.mark.parametrize(("limits", "cleared"), [
    ({}, {0, 1, 2, 3, 4, 5}),
    ({"prune_min_chars": 200}, {0, 4, 5}),
    ({"prune_keep_recent_tools": 2}, {0, 1, 2, 3}),
    ({"prune_min_chars": 200, "prune_keep_recent_tools": 2}, {0}),
    ({"prune_min_chars": "200", "prune_keep_recent_tools": "2"}, {0}),
    ({"prune_min_chars": 200.9, "prune_keep_recent_tools": 2.9}, {0}),
    ({"prune_min_chars": 200, "prune_keep_recent_tools": 0}, {0, 4, 5}),
    ({"prune_keep_recent_tools": 10}, set()),
])
def test_restart_clearing_limits(limits, cleared):
    contents = ["a" * 201, "short", [{"type": "text", "text": "a" * 201}], "a" * 200, "b" * 201, "c" * 201]
    tools = [{"role": "tool", "content": content} for content in contents]
    user = {"role": "user", "content": "question"}
    rows = [user, *tools, user]
    kit = {"seed": 1, "restart_form": {"pruned_tool_share": 1, **limits}}

    replayed = shape.restart_view(kit, rows)
    assert replayed[0] == replayed[-1] == user
    assert [row["content"] for row in replayed[1:-1]] == [
        shape.PRUNED_PLACEHOLDER if index in cleared else content
        for index, content in enumerate(contents)
    ]
    assert [row["content"] for row in rows[1:-1]] == contents


@pytest.mark.parametrize(("keep_recent", "cleared"), [(2, {0, 3}), (10, set())])
def test_restart_clearing_keeps_recent_tools_before_prune_position(keep_recent, cleared):
    contents = [
        "a" * 201,
        "short",
        [{"type": "text", "text": "b" * 201}],
        "c" * 201,
        "d" * 201,
        "e" * 201,
        "f" * 201,
        "g" * 201,
    ]
    rows = [{"role": "tool", "content": content} for content in contents]
    kit = {
        "seed": 1,
        "restart_form": {
            "pruned_tool_share": 0.75,
            "prune_min_chars": 200,
            "prune_keep_recent_tools": keep_recent,
        },
    }

    assert [row["content"] for row in shape.restart_view(kit, rows)] == [
        shape.PRUNED_PLACEHOLDER if index in cleared else content
        for index, content in enumerate(contents)
    ]


def test_restart_clearing_before_last_turns_without_limits():
    rows = [
        {"role": "user", "content": "first question"},
        {"role": "tool", "content": "first result"},
        {"role": "user", "content": "second question"},
        {"role": "tool", "content": [{"type": "text", "text": "second result"}]},
        {"role": "user", "content": "third question"},
        {"role": "tool", "content": "third result"},
        {"role": "tool", "content": "fourth result"},
    ]
    kit = {"seed": 1, "restart_form": {"pruned_tool_before_last_turns": 1}}

    assert shape.restart_view(kit, rows) == [
        {"role": "user", "content": "first question"},
        {"role": "tool", "content": shape.PRUNED_PLACEHOLDER},
        {"role": "user", "content": "second question"},
        {"role": "tool", "content": shape.PRUNED_PLACEHOLDER},
        {"role": "user", "content": "third question"},
        {"role": "tool", "content": "third result"},
        {"role": "tool", "content": "fourth result"},
    ]
