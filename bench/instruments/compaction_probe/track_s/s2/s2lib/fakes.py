"""Explicit model-free wiring lane; deliberately says nothing about retention quality."""
import json
import os
import re
from types import SimpleNamespace

from .reader import OPEN_BATCH_SEPARATOR, SINGLE_PROBE_SEPARATOR, TOOL_RESULT_PREFIX, flatten, parse_json_obj


FACT_LINE = re.compile(r"\[S\d+-F\d+-\d+(?:-OLD)?(?:; fixture [^\]\n]+)?\](?: [^\n]*)?")
FILL_LINE = "The fixture replay preserves chronological ordering and its pending audit request. "


def filled_summary(body, user, max_tokens):
    intro, hint = body.split("\n", 1)
    facts = list(dict.fromkeys(match.group().rstrip() for part in user for match in FACT_LINE.finditer(part)))
    fixed = "\n".join([intro, *facts, "", hint])
    chars = max(0, 3 * max_tokens - len(fixed))  # 75% of the requested budget at four chars per token.
    fill = (FILL_LINE * (chars // len(FILL_LINE) + 1))[:chars]
    return "\n".join([intro, *facts, fill, hint])


class SummaryLane:
    fake = True

    def call(self, system, user, max_tokens):
        body = "Offline fixture replay preserves the chronological session and its pending request. This is a model-free wiring summary.\nExpand for details about: the fixture replay."
        if os.environ.get("S2_FAKE_SUMMARY_FILL") == "1" and max_tokens:
            body = filled_summary(body, user, max_tokens)
        tag = re.search(r'<lcm-summary nonce="[a-f0-9]+">', system or "")
        text = tag[0] + "\n" + body + "\n</lcm-summary>" if tag else body
        return SimpleNamespace(text=text, meta=dict(prompt_tokens=(len(system or "") + sum(len(x) for x in user)) // 4,
                               completion_tokens=len(text) // 4, lane_model="FAKE", latency_s=0.0))


class Reader:
    readback = dict(model="FAKE", pin_ok=True)

    def ask(self, system, view, turns, replies):
        single = SINGLE_PROBE_SEPARATOR in turns[0]
        separator = SINGLE_PROBE_SEPARATOR if single else OPEN_BATCH_SEPARATOR
        open_view = separator in turns[0]
        batch_prompt = turns[0].split(separator, 1)[1] if open_view else turns[-1]
        ids = re.findall(r"^([^\s:]+): ", batch_prompt, re.M)
        answers = dict.fromkeys(ids, "I don't know.")
        for pid in re.findall(r"^([^\s:]+): .*Begin your answer with exactly one line:", batch_prompt, re.M):
            answers[pid] = "STATUS: LIVE\nOffline fixture; no recall claim."
        if single:
            answers = {"answer": "I don't know."}
        reply = ({"tool": "lcm_grep", "args": {"query": "fixture", "limit": 1}}
                 if open_view and not replies else answers)
        return json.dumps(reply), dict(context_format="FAKE",
            usage=dict(prompt_tokens=(len(system) + sum(len(str(m.get('content', ''))) for m in view)
                                      + len(turns[-1])) // 4, completion_tokens=len(ids) * 6,
                       cached_tokens=0, uncached_tokens=(len(system) + sum(len(str(m.get('content', ''))) for m in view)
                                                        + len(turns[-1])) // 4, latency_s=0.0))


class OracleReader:
    """Smoke-only literal matcher. The caller supplies one search string per probe."""

    readback = dict(model="ORACLE", pin_ok=True)

    def __init__(self, probes=()):
        self.probes = probes

    def ask(self, system, view, turns, replies):
        view_text = flatten(system, view)
        single = SINGLE_PROBE_SEPARATOR in turns[0]
        open_view = single or OPEN_BATCH_SEPARATOR in turns[0]
        missing = [(pid, question, gold) for pid, question, gold in self.probes
                   if not gold or gold not in view_text]
        tool_texts = [turn.partition("\n")[2] for turn in turns[1:] if turn.startswith(TOOL_RESULT_PREFIX)]
        info = dict(context_format="ORACLE", usage=None)
        if open_view and len(replies) == len(tool_texts) < len(missing):
            _, question, _ = missing[len(tool_texts)]
            # The last word is the fixture label in fact questions. Use question text only.
            words = re.findall(r"\w+(?:[-.]\w+)*", question)
            query = words[-1] if words else question
            return json.dumps({"tool": "lcm_grep", "args": {"query": query, "content_scope": "both"}}), info
        if open_view and len(replies) == len(tool_texts):
            requested = [parse_json_obj(reply)["args"] for reply in replies]
            for (_, _, gold), text in zip(missing, tool_texts):
                hits = (parse_json_obj(text) or {}).get("results", [])
                if gold and hits and not any(gold in result for result in tool_texts):
                    # Try the top hit once so a noisy search cannot consume the batch budget.
                    hit = hits[0]
                    if ref := hit.get("ref"):
                        args = {"externalized_ref": ref}
                    else:
                        args = {"store_id": hit["store_id"]} if hit.get("store_id") else None
                    if args and args not in requested:
                        return json.dumps({"tool": "lcm_expand", "args": args}), info
            for text in tool_texts[len(missing):]:
                row = parse_json_obj(text) or {}
                if row.get("source_type") == "raw_message" and (ref := row.get("externalized_ref")):
                    args = {"externalized_ref": ref}
                    if args not in requested:
                        return json.dumps({"tool": "lcm_expand", "args": args}), info
        answers = {pid: gold if gold and any(gold in text for text in (view_text, *tool_texts)) else "I don't know."
                   for pid, _, gold in self.probes}
        if single:
            answers = {"answer": next(iter(answers.values()))}
        return json.dumps(answers), info
