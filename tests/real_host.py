"""What the Hermes tree under test offers, read from its source without importing it."""

import ast
from functools import lru_cache
import os
from pathlib import Path

import pytest


@lru_cache(maxsize=None)
def retired_rotation(src: str) -> bool:
    """True when this Hermes always compacts in place. Older ones could start a new session at each compaction
    (``compression.in_place: false``); their default settings name the key. NousResearch/hermes-agent d460d3f2249, first
    released in v1.1.2, took the key out of the defaults together with the code behind it. A tree that cannot be read
    counts as an older one: the cases then run, and fail if they must."""
    try:
        tree = ast.parse(Path(src, "hermes_cli/config_defaults.py").read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return False
    for node in tree.body:
        targets = [node.target] if isinstance(node, ast.AnnAssign) else getattr(node, "targets", [])
        if "DEFAULT_CONFIG" in [getattr(target, "id", "") for target in targets] and isinstance(node.value, ast.Dict):
            for key, value in zip(node.value.keys, node.value.values):
                if getattr(key, "value", None) == "compression" and isinstance(value, ast.Dict):
                    return "in_place" not in [getattr(name, "value", None) for name in value.keys]
    return False


needs_rotation = pytest.mark.skipif(
    retired_rotation(os.environ.get("LCM_REAL_HERMES_SRC", "")),
    reason="this Hermes always compacts in place: it ignores compression.in_place: false, so no chat moves to a new session")
