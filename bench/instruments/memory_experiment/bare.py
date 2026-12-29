"""Set-up S: the prompt of arm A with no mention of a tool that the product wrote. Every rule here only cuts: the
words of a summary, its dates and a message's text stay as arm A shows them, and so does whatever a person or the agent
wrote, also when it names a tool (``left`` counts those names, so that a reader of the record knows). In an answer
of the product's own tools, which the product wrote, the calls it proposes go and a tool's name becomes the word
"tool"."""

import json
import re
from functools import lru_cache

# What the product's templates say of its tools, in the order of cutting; the tests take the texts from the product.
# In a summary, which the product wrote whole:
SUMMARY_CUTS = tuple((re.compile(pattern), text) for pattern, text in (
    (r"\n?\[Expand for details: *\]", ""),                      # the line under a summary with no hint of its own
    (r"(?i)Expand for details(?: about)?:[ \t]*", ""),          # that line, and a summary's own last line: topics stay
    (r" — details available via lcm_expand", ""),               # a summary cut by code
    (r": page through them with lcm_expand on this node, or search them with lcm_grep", ""),  # the cover note
))
# In a message, only inside a text of the product's own that stands in it whole: a stored result's stub, and the
# marks and notices of a session kept alive (the message shortened; the messages out of view).
MESSAGE_CUTS = tuple((re.compile(pattern, re.DOTALL), text) for pattern, text in (
    (r'(\[Externalized (?:(?!\[Externalized ).)*?)read it with lcm_expand\(externalized_ref=\\*"([^"\\]*)\\*"\); (?=ref=\2\])',
     r"\1"),
    (r"(\[LCM survival fit: [^\n\]]*); lcm_expand / lcm_grep reach the full text", r"\1"),
    (r"(\[LCM survival fit: [^\n\]]*); lcm_grep / lcm_load_session reach them", r"\1"),
    (r"(\[LCM survival fit: [^\n\]]*); read with lcm_load_session, [^\n]*?\.\](?=\s|$)", r"\1.]"),
    (r"(messages left live context(?: during LCM context fitting)?; they stay stored verbatim) and searchable \("
     r"lcm_grep, lcm_load_session\)", r"\1"),
))
# In a stored system message: the product's notes for the system text.
SYSTEM_CUTS = tuple((re.compile(pattern), text) for pattern, text in (
    (r"Tools: lcm_[^\n]*? recovers? details\. ", ""),
    (r'[:;] lcm_expand\(externalized_ref="R"\) returns it', ""),
))
# The product's own fields that may say how to call a tool again (the tests take the names from the product). A name that
# only ends like one of them is no field of the product: a message may be JSON itself.
OWN = ("expand_hint", "externalized_expand_hint", "session_hint", "load_rest", "externalized_note", "scope_note",
       "search_terms_note", "shortened_sections_note", "proactive_recall_note", "sweep_note",
       "other_chats_note")
FIELD = re.compile(rf'"({"|".join(OWN)})"\s*:\s*')
# What a harness puts around a whole answer, up to the text that is the answer. No other text inside an answer is
# opened: it quotes a stored message, whose words stay.
ENVELOPE = re.compile(r'\s*(?:(?:\{\s*"content"\s*:\s*)?\[?\s*\{\s*"type"\s*:\s*"text"\s*,\s*"text"\s*:\s*|'
                      r'\{\s*"result"\s*:\s*)?(?=")')
DECODER = json.JSONDecoder()
# Where a word starts: after no letter, digit or underscore, or after an escape that ends in one ("\\nlcm_grep" in JSON).
START = r"(?:(?<![A-Za-z0-9_])|(?<=\\[bfnrt])|(?<=\\u[0-9a-fA-F]{4}))"


@lru_cache(maxsize=1)
def names():
    """Every tool name the product has, as a word, with a server's prefix or without."""
    from hermes_lcm.tool_registry import TOOL_REGISTRY

    known = sorted((spec.name for spec in TOOL_REGISTRY), key=len, reverse=True)
    return re.compile(rf"{START}(?:mcp__\w+?__)?(?:{'|'.join(known)})(?![A-Za-z0-9_])")


def _cut(text, rules):
    for pattern, instead in rules if "lcm_" in text or "xpand for details" in text.casefold() else ():
        text = pattern.sub(instead, text)
    return text


def summary(text):
    """A summary without the hints of the product's templates."""
    return _cut(text, SUMMARY_CUTS + MESSAGE_CUTS)


def message(text, role="user"):
    """A stored message without the hints inside the product's own stubs and notices; every other word stays."""
    if role == "system" and "lcm_" in text:
        from hermes_lcm.guidance import get_recall_policy

        text = _cut(text.replace(get_recall_policy(), ""), SYSTEM_CUTS)
    return _cut(text, MESSAGE_CUTS)


def tool_name(name):
    """A tool's name in a call or an answer of the history: the product's own is not told."""
    return "tool" if name and names().fullmatch(name) else name


def is_call(value):
    """A field's value proposes a call: a text with a tool's name and its bracket, or an entry that names a tool."""
    if isinstance(value, str):
        return any(value[found.end():].lstrip()[:1] == "(" for found in names().finditer(value))
    if isinstance(value, dict):
        return tool_name(value.get("tool")) != value.get("tool") or any(map(is_call, value.values()))
    return isinstance(value, list) and any(map(is_call, value))


def without_calls(text):
    """(a tool's answer without the product's fields that propose a call, how many fields went). A hint that holds a
    summary's topics stays, and so does all that the answer quotes."""
    if around := ENVELOPE.match(text):
        try:
            held, end = DECODER.raw_decode(text, around.end())
        except (ValueError, RecursionError):  # cut short: what is left in it is counted (``left``)
            held = None
        if isinstance(held, str):
            kept, cut = without_calls(held)
            quoted = json.dumps(kept, ensure_ascii=text.isascii()) if cut else text[around.end():end]
            return text[:around.end()] + quoted + text[end:], cut
    parts, at, cut = [], 0, 0
    for found in FIELD.finditer(text):
        if found.start() < at:  # inside a value already cut
            continue
        try:
            value, end = DECODER.raw_decode(text, found.end())
        except (ValueError, RecursionError):
            continue
        if not (is_call(value) or found[1].endswith("_note") and isinstance(value, str) and names().search(value)):
            continue
        before, after = text[at:found.start()], re.compile(r"\s*,\s*").match(text, end)
        shorter = re.sub(r"\s*,\s*$", "", before)
        parts.append(shorter)
        at, cut = after.end() if shorter == before and after else end, cut + 1
    return "".join(parts) + text[at:], cut


def answer(text, tool):
    """(the text of a tool's answer in the history, how many tool names in it became "tool", how many fields were cut).
    One of the product's own tools wrote its hints and names itself; any other answer is a message like the rest."""
    text = message(text, "tool")
    if tool_name(tool) == tool:
        return text, 0, 0
    text, cut = without_calls(text)
    return *names().subn("tool", text), cut


def left(text):
    """How many tool names, proposed calls and expand hints a text still holds: a person's or the agent's own words, or
    what an answer quotes."""
    return len(names().findall(text)) + len(re.findall(rf"(?i)expand for details|{START}tool\(", text))
