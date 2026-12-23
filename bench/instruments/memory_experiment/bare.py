"""Set-up S: the prompt of arm A with no mention of a tool that the product wrote. Every rule here only cuts: the
words of a summary, its dates and a message's text stay as arm A shows them, and so does whatever a person or the agent
wrote, also when it names a tool (``left`` counts those names, so that a reader of the record knows). In an answer
of the product's own tools, which the product wrote, the hints go and a tool's name becomes the word "tool"."""

import re
from functools import lru_cache

# What the product's templates say of its tools, in the order of cutting; the tests take the texts from the product.
CUTS = tuple((re.compile(pattern), text) for pattern, text in (
    (r"\n?\[Expand for details: *\]", ""),                      # the line under a summary with no hint of its own
    (r"(?i)Expand for details(?: about)?:[ \t]*", ""),          # that line, and a summary's own last line: topics stay
    (r" — details available via lcm_expand", ""),               # a summary cut by code
    (r": page through them with lcm_expand on this node, or search them with lcm_grep", ""),  # the cover note
    (r'read it with lcm_expand\(externalized_ref=\\*"[^"\\]*\\*"\); (?=ref=)', ""),  # a stored result's stub
    (r"; lcm_expand / lcm_grep reach the full text", ""),       # a message shortened to keep a session alive
    (r"; lcm_grep / lcm_load_session reach them", ""),          # messages out of view for the same reason
    (r"; read with lcm_load_session, [^\n]*?\.\](?=\s|$)", ".]"),
    (r" and searchable \(lcm_grep, lcm_load_session\)", ""),
    (r"Tools: lcm_[^\n]*? recovers? details\. ", ""),           # the notes for the system text
    (r'[:;] lcm_expand\(externalized_ref="R"\) returns it', ""),
))
# The fields of a tool's own answer that say how to call it again: an expand hint, a note.
FIELD = r'"\w*(?:expand_hint|_note)": (?:"(?:[^"\\]|\\.)*"|null)'
HINT_FIELD = re.compile(f", {FIELD}|{FIELD}(?:, )?")


@lru_cache(maxsize=1)
def names():
    """Every tool name the product has, as a word, with a server's prefix or without."""
    from hermes_lcm.tool_registry import TOOL_REGISTRY

    known = sorted((spec.name for spec in TOOL_REGISTRY), key=len, reverse=True)
    return re.compile(rf"(?<![A-Za-z0-9_])(?:mcp__\w+?__)?(?:{'|'.join(known)})(?![A-Za-z0-9_])")


def cut(text):
    """``text`` without the hints of the product's templates."""
    if "lcm_" in text or "xpand for details" in text.casefold():
        from hermes_lcm.guidance import get_recall_policy

        text = text.replace(get_recall_policy(), "")
        for pattern, instead in CUTS:
            text = pattern.sub(instead, text)
    return text


def tool_name(name):
    """A tool's name in a call or an answer of the history: the product's own is not told."""
    return "tool" if name and names().fullmatch(name) else name


def answer(text, tool):
    """The text of a tool's answer in the history: one of the product's tools wrote its hints and names itself."""
    return names().sub("tool", HINT_FIELD.sub("", cut(text))) if tool_name(tool) != tool else cut(text)


def left(text):
    """How many tool names and expand hints a text still holds: a person's or the agent's own words."""
    return len(names().findall(text)) + len(re.findall(r"(?i)expand for details", text))
