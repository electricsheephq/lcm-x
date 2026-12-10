import re
import token
import tokenize
from pathlib import Path

import pytest


_ESCAPE = re.compile(r"\\(?:u[0-9a-fA-F]{4}|U[0-9a-fA-F]{8}|x[0-9a-fA-F]{2}|N\{[^}]+\})")


def escaped_literals(path: Path) -> list[tuple[int, int]]:
    """Return one location per literal containing a Unicode or hex escape spelling."""
    formatted = []
    hits = set()
    with path.open("rb") as source:
        for item in tokenize.tokenize(source.readline):
            kind = token.tok_name[item.type]
            if kind in {"FSTRING_START", "TSTRING_START"}:
                formatted.append(item.start)
            elif kind in {"FSTRING_END", "TSTRING_END"}:
                formatted.pop()
            elif kind in {"FSTRING_MIDDLE", "TSTRING_MIDDLE"} and _ESCAPE.search(item.string):
                hits.add(formatted[-1])
            elif kind == "STRING" and _ESCAPE.search(item.string):
                hits.add(item.start)
    return sorted(hits)


@pytest.mark.parametrize("filename", ["engine.py", "summary_stamps.py"])
def test_summary_source_has_no_unicode_or_hex_escapes(filename):
    source = Path(__file__).resolve().parents[1] / filename
    hits = escaped_literals(source)
    assert not hits, f"{filename} contains escape sequences at (line, column): {hits}"
