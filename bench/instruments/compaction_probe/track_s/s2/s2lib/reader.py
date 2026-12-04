"""Pinned readers, separate from the summariser lane (r3 §R1): `astra-low` = codex exec gpt-6-astra at effort low
(read back from the CLI header on every call), `glm` = glm-5.3 (model read back from each response). `-open` arms get a
JSON tool protocol over the PUBLIC LCM tools, dispatched through `LCMEngine.handle_tool_call` -> tools.py on a clone."""
from __future__ import annotations

import json, re, shutil, sys, time, urllib.error, urllib.request, uuid  # noqa: E401
from pathlib import Path

READER_TIMEOUT_S, RUNAWAY_GUARD = 600, 20
PUBLIC_TOOLS = (
    "lcm_grep", "lcm_expand_query", "lcm_describe", "lcm_recall", "lcm_expand", "lcm_load_session",
    "lcm_recent", "lcm_compile_evidence", "lcm_evidence_pack", "lcm_compute",
)
OPEN_BATCH_SEPARATOR = "\n\nProbe batch:\n"
TOOL_RESULT_PREFIX = "Tool result for "
# Windows for the C0 UNAVAILABLE rule only (plugin token counter, minus an answer reserve). glm = ASSUMPTION.
READER_WINDOW, ANSWER_RESERVE = {"astra-low": 272_000, "sol-low": 272_000, "glm": 200_000}, 16_000

def flatten(system: str, view: list[dict]) -> str:
    """Role-labelled text of the assembled context (codex reader; GLM fallback when the API rejects a row shape)."""
    out = [f"[SYSTEM]\n{system}"] if system else []
    for m in view:
        c = m.get("content")
        c = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
        calls = "".join(f"\n[tool call {tc.get('id')}: {tc.get('function', {}).get('name')}"
                        f"({tc.get('function', {}).get('arguments')})]" for tc in (m.get("tool_calls") or []))
        tag = m.get("role", "?").upper() + (f" {m['tool_call_id']}" if m.get("tool_call_id") else "")
        out.append(f"[{tag}]\n{c}{calls}")
    return "\n\n".join(out)

def _convo(turns, replies):
    return [x for i, t in enumerate(turns) for x in [{"role": "user", "content": t}]
            + ([{"role": "assistant", "content": replies[i]}] if i < len(replies) else [])]

class GLMReader:
    def __init__(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "harness"))
        from lanes import glm  # GLM_API_KEY from the environment only
        self._glm, self._k = glm, glm._key()
        self.readback = {"model": None, "effort": "thinking disabled (the reader sends thinking: disabled; with thinking on, reasoning can fill max_tokens and leave no answer)"}

    def _post(self, msgs):
        self.request_prompt = json.dumps(msgs, ensure_ascii=True)
        req = urllib.request.Request(self._glm.URL, method="POST", data=json.dumps(
            {"model": self._glm.MODEL, "messages": msgs, "max_tokens": 8192, "thinking": {"type": "disabled"}}).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + self._k})
        with self._glm._open(req, READER_TIMEOUT_S, self.readback) as r:
            data = json.loads(r.read().decode())
        self.readback["model"] = data.get("model")
        if self.readback["model"] != self._glm.MODEL:
            self.readback["pin_ok"] = False  # retained even if a later response matches
            raise RuntimeError(f"reader pin mismatch: requested {self._glm.MODEL}, read back {self.readback['model']}")
        return (data["choices"][0]["message"].get("content") or ""), data.get("usage")

    def ask(self, system, view, turns, replies):
        retries_before = self.readback.get("throttle_retries_total", 0)
        native = ([{"role": "system", "content": system}] if system else []) + [
            {**{k: m[k] for k in ("role", "tool_call_id", "tool_calls") if k in m},
             "content": m["content"] if isinstance(m.get("content"), str) else json.dumps(m.get("content") or "")}
            for m in view]
        try:
            text, usage = self._post(native + _convo(turns, replies))
            fmt = "native-roles"
        except urllib.error.HTTPError as e:
            if e.code != 400:
                raise
            text, usage = self._post([{"role": "user", "content": flatten(system, view)}] + _convo(turns, replies))
            fmt = "flattened (native rejected: HTTP 400)"
        return text, {"context_format": fmt, "usage": usage,
                      "throttle_retries": self.readback.get("throttle_retries_total", 0) - retries_before}

class AstraLowReader:
    MODEL, EFFORT = "gpt-6-astra", "low"

    def __init__(self, scratch: Path):
        self.scratch, self.readback = scratch.resolve(), {"model": None, "effort": None}

    def ask(self, system, view, turns, replies):
        convo = "".join(f"\n\n[{m['role'].upper()}]\n{m['content']}" for m in _convo(turns, replies))
        base = self.scratch / uuid.uuid4().hex[:12]
        (work := base / "work").mkdir(parents=True)
        prompt, out = base / "prompt.txt", base / "last.txt"
        self.request_prompt = "Answer from the conversation below only; use no shell or file tools.\n\n" + flatten(system, view) + convo
        prompt.write_text(self.request_prompt)
        cmd = ["codex", "exec", "--ephemeral", "--skip-git-repo-check", "--sandbox", "read-only", "-m", self.MODEL,
               "-c", f"model_reasoning_effort={self.EFFORT}", "--output-last-message", str(out), "-"]
        with prompt.open() as stdin:
            from . import c1_budget
            p = c1_budget.run(cmd, cwd=work, stdin=stdin, capture_output=True, text=True, timeout=READER_TIMEOUT_S)
        for key, pat in (("model", r"^model:\s*(\S+)"), ("effort", r"^reasoning effort:\s*(\S+)")):
            m = re.search(pat, (p.stderr or "") + (p.stdout or ""), re.M)
            self.readback[key] = m.group(1) if m else "UNREAD"
        if (self.readback["model"], self.readback["effort"]) != (self.MODEL, self.EFFORT):
            self.readback["pin_ok"] = False
            raise RuntimeError(f"reader pin mismatch: read back {self.readback}")
        if p.returncode != 0:
            raise RuntimeError(f"codex reader exit {p.returncode}")
        text = out.read_text() if out.exists() else ""
        shutil.rmtree(base, ignore_errors=True)
        return text, {"context_format": "flattened (codex exec)",
                      "usage": dict(prompt_tokens=(len(self.request_prompt) + 3) // 4,
                                    completion_tokens=(len(text) + 3) // 4, estimated=True)}


class SolLowReader(AstraLowReader):
    MODEL, EFFORT = "gpt-6.1-sol", "low"

def parse_json_obj(text: str):
    t = re.sub(r"^```(?:json)?|```$", "", (text or "").strip(), flags=re.M).strip()
    try:
        return json.JSONDecoder(strict=False).raw_decode(t[t.index("{"):])[0]
    except (ValueError, json.JSONDecodeError):
        return None

def _answers(obj):
    return {str(k): (v if isinstance(v, str) else json.dumps(v)) for k, v in obj.items()} if isinstance(obj, dict) else None

def answer(reader, system, view, batch_prompt, tools_engine=None, schemas=None, guidance="", count_tokens=len,
           tool_budget=None, capture_tool_results=False):
    """One batch answer -> (answers|None, meta). With `tools_engine` the reader may call the public tools; calls,
    tokens read back and wall are attributed to the BATCH (labelled, not divided)."""
    t0 = time.monotonic()
    meta = {"tool_calls": 0, "tool_log": [], "tokens_read_back": 0,
            "runaway_guard_hit": False, "reader_calls": []}
    def ask(turns, replies):
        reader.request_prompt = flatten(system, view) + "\n" + json.dumps(_convo(turns, replies), ensure_ascii=False)
        try:
            text, info = reader.ask(system, view, turns, replies)
            if "throttle_retries" in info:
                info["usage"] = dict(info.get("usage") or {}, throttle_retries=info["throttle_retries"])
            return text, info
        except Exception as exc:
            meta["reader_calls"].append(dict(prompt_tokens=count_tokens(reader.request_prompt), completion_tokens=0, estimated=True))
            exc.reader_calls = list(meta["reader_calls"])
            if tools_engine is not None:
                exc.answer_meta = meta
            raise
    if tools_engine is None:
        text, info = ask([batch_prompt], [])
        if info.get("usage") is not None:
            info["usage"].setdefault("latency_s", time.monotonic() - t0)
        meta.update(info, wall_s=round(time.monotonic() - t0, 2), raw_reply=text, reader_calls=[info.get("usage")])
        return _answers(parse_json_obj(text)), meta
    meta["budget_refusals"] = 0
    if capture_tool_results:
        meta["tool_results"] = []
    budget = RUNAWAY_GUARD if tool_budget is None else tool_budget
    turns, replies = [("You may search the compacted conversation history with these tools before answering:\n"
                       + json.dumps(schemas, ensure_ascii=False) + "\n\nRecall guidance:\n" + guidance
                       + "\n\nTo call a tool reply with ONLY {\"tool\": \"<name>\", \"args\": {...}}. "
                         "When done follow the answer format in the probe batch."
                       + OPEN_BATCH_SEPARATOR + batch_prompt)], []
    while True:
        text, info = ask(turns, replies)
        meta["reader_calls"].append(info.get("usage"))
        obj = parse_json_obj(text)
        if not (isinstance(obj, dict) and obj.get("tool")):
            break
        replies.append(text)
        if meta["tool_calls"] >= budget:
            meta["runaway_guard_hit"] = True
            meta["budget_refusals"] += 1
            turns.append("Tool budget exhausted. Reply now using the answer format in the probe batch.")
            text, info = ask(turns, replies)
            meta["reader_calls"].append(info.get("usage"))
            break
        meta["tool_calls"] += 1
        c0 = time.monotonic()
        args = obj.get("args")
        status = "OK"
        if obj["tool"] not in PUBLIC_TOOLS or (args is not None and not isinstance(args, dict)):
            status = "REFUSED"
            result = json.dumps({"error": "tool must be public and args must be an object"})
        else:
            try:
                result = tools_engine.handle_tool_call(obj["tool"], args or {})
                payload = parse_json_obj(result)
                if isinstance(payload, dict) and (payload.get("error") or payload.get("status") in ("error", "refused")):
                    status = "REJECTED"
            except Exception as exc:
                status = "REJECTED"
                result = json.dumps({"error": f"{type(exc).__name__}: {exc}"[:300]})
        meta["tokens_read_back"] += count_tokens(result)
        meta["tool_log"].append({"tool": obj["tool"], "args": args, "result_chars": len(result), "status": status,
                                 "wall_s": round(time.monotonic() - c0, 2)})
        if capture_tool_results:
            meta["tool_results"].append(result)
        turns.append(f"{TOOL_RESULT_PREFIX}{obj['tool']}:\n{result}")
    meta.update(info, wall_s=round(time.monotonic() - t0, 2), raw_reply=text, attribution="batch")
    obj = parse_json_obj(text)
    if isinstance(obj, dict) and obj.get("tool"):
        meta["budget_refusals"] += 1  # another request in place of the forced final answer
        return None, meta
    return _answers(obj.get("answer") if isinstance(obj, dict) and isinstance(obj.get("answer"), dict) else obj), meta
