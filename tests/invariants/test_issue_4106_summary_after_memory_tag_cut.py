"""#4106: a summary that holds Hermes' memory tag is recognised after Hermes cuts the tag out of the list.

Hermes strips the memory-context fence tags from every user row it loads, and with a pair of tags the words between
them too (sanitize_context in session_rules/turns.py). A summary stored before the shown form used a space in place
of the hyphen still holds the literal tag, so the row the host hands back is one form shorter than the stored part,
and verify_summary_prefix no longer found it: the row became the whole leaf chunk ("selected leaf chunk lacks raw
store lineage") on every pass. summary_part_renderings offers that cut form as one more form of the stored text,
for texts that hold the tag only. Every other change to a summary is refused as before.
"""

from __future__ import annotations

import re
import sys
from types import ModuleType

import pytest

from hermes_lcm import summary_prefix
from hermes_lcm.dag import SummaryNode
from hermes_lcm.summary_prefix import summary_part_renderings, verify_summary_prefix

pytestmark = pytest.mark.issue(4106)

TAG = "<memory-context>"
END_TAG = "</memory-context>"
SEPARATOR = "\n\n---\n\n"
# sanitize_context in Hermes' session_rules/turns.py
CUTS = [re.compile(pattern, re.IGNORECASE) for pattern in (
    r"<\s*memory-context\s*>[\s\S]*?</\s*memory-context\s*>",
    r"\[System note:\s*The following is recalled memory context,\s*NOT new user input\.\s*Treat as (?:informational "
    r"background data|authoritative reference data[^\]]*)\.\]\s*",
    r"</?\s*memory-context\s*>",
)]


def _sanitize(text):
    """What Hermes' sanitize_context leaves of a loaded row."""
    for pattern in CUTS:
        text = pattern.sub("", text)
    return text


@pytest.fixture(autouse=True)
def host(monkeypatch):
    """Hermes' own function where CI has no Hermes (the rule of test_issue_2989)."""
    package, turns = ModuleType("session_rules"), ModuleType("session_rules.turns")
    package.turns, turns.sanitize_context = turns, _sanitize
    monkeypatch.setitem(sys.modules, "session_rules", package)
    monkeypatch.setitem(sys.modules, "session_rules.turns", turns)
    return turns


def _node(summary, *, hint="turns", node_id=1, depth=0, line=None):
    node = SummaryNode(node_id=node_id, session_id="S", depth=depth, summary=summary, expand_hint=hint)
    node.legacy_coverage_line = line
    return node


def _known(text, *nodes):
    return verify_summary_prefix(text, {node.node_id: node for node in nodes}.get, {"S"}.__contains__)


def _tagged(**kwargs):
    return _node("The log held " + TAG + "a remembered fact" + END_TAG + " and the key lies under stone 4711.\n"
                 "Expand for details about: turns", **kwargs)


def test_summary_with_a_memory_block_verifies_after_hermes_cuts_it():
    node = _tagged()
    stored = summary_prefix._stored_summary_part_text(node)
    loaded = _sanitize(stored)
    assert TAG in stored and END_TAG in stored and "a remembered fact" in stored
    assert TAG not in loaded and END_TAG not in loaded and "a remembered fact" not in loaded
    assert "stone 4711" in loaded and loaded.startswith(stored.partition("\n")[0])
    assert _known(stored, node) == (len(stored), [1])
    assert _known(loaded, node) == (len(loaded), [1])


@pytest.mark.parametrize("quote", [TAG, END_TAG, "< Memory-Context >"])
def test_a_single_tag_cut_by_hermes_is_recognised(quote):
    node = _node("The user asked why " + quote + " is shown.\nExpand for details about: turns")
    stored = summary_prefix._stored_summary_part_text(node)
    loaded = _sanitize(stored)
    assert len(loaded) < len(stored) and loaded == stored.replace(quote, "")
    assert _known(loaded, node) == (len(loaded), [1])


def test_multi_part_head_verifies_when_hermes_cuts_one_part():
    nodes = [
        _tagged(node_id=541, depth=2),
        _node("Recent leaf.\nExpand for details about: turns", node_id=569, depth=0),
    ]
    content = SEPARATOR.join(summary_prefix._stored_summary_part_text(node) for node in nodes)
    loaded = _sanitize(content)
    assert loaded != content and "a remembered fact" not in loaded
    assert _known(content, *nodes) == (len(content), [541, 569])
    assert _known(loaded, *nodes) == (len(loaded), [541, 569])


def test_every_stored_form_that_holds_the_tag_is_known_when_cut():
    """Full and short, with and without the coverage line: each stored form Hermes cuts comes back recognised."""
    node = _tagged(line="Covers: earlier turns")
    stored_forms = [form for form in summary_part_renderings(node) if TAG in form and _sanitize(form) != form]
    assert len(stored_forms) == 4
    for stored in stored_forms:
        loaded = _sanitize(stored)
        assert _known(loaded, node) == (len(loaded), [1])


@pytest.mark.parametrize("summary", [
    "The key lies under stone 4711.\nExpand for details about: turns",
    "They mention memory-context as a word, not a tag.\nExpand for details about: turns",
    "The page showed <memory context> with a space.\nExpand for details about: turns",
])
def test_a_summary_without_the_tag_gains_no_form(summary):
    node = _node(summary)
    assert len(list(summary_part_renderings(node))) == 2


@pytest.mark.parametrize("edit", [
    lambda s: s.replace("The log held", "The log kept", 1),
    lambda s: s.replace("stone 4711", "stone 4712", 1),
    lambda s: s.replace("The log held  and", "The log held XYZ and", 1),
    lambda s: s.replace("[Expand for details: turns]", "[Expand for details: other]", 1),
])
def test_any_other_change_to_the_cut_summary_is_refused(edit):
    loaded = _sanitize(summary_prefix._stored_summary_part_text(_tagged()))
    changed = edit(loaded)
    assert changed != loaded
    assert _known(changed, _tagged()) == (None, [])


@pytest.mark.parametrize("edit", [
    lambda s: s.replace(TAG, "XYZ", 1),
    lambda s: s.replace("stone 4711", "stone 4712", 1),
])
def test_other_changes_to_the_stored_summary_are_refused(edit):
    stored = summary_prefix._stored_summary_part_text(_tagged())
    assert _known(edit(stored), _tagged()) == (None, [])


def test_trailing_text_is_not_covered_by_the_prefix():
    loaded = _sanitize(summary_prefix._stored_summary_part_text(_tagged()))
    end, ids = _known(loaded + " trailing user text", _tagged())
    assert ids == [1] and end == len(loaded)


def test_without_a_host_cut_the_stored_form_stands_alone(host):
    def broken(text):
        raise ImportError("no sanitize_context here")

    host.sanitize_context = broken
    node = _tagged()
    stored = summary_prefix._stored_summary_part_text(node)
    assert summary_prefix._host_memory_cut(stored) == stored
    assert len(list(summary_part_renderings(node))) == 4  # full and short, each as stored and as shown
