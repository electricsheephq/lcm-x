"""Load the pinned worktree as `hermes_lcm` and own the host seam `agent.auxiliary_client.call_llm`.

Same seam as the Track P harness (`../../harness/lcmx.py`) plus two host behaviours the S2 arms need: the plugin's
`timeout` kwarg is enforced by the lane (as the host's client does) and its `reasoning_config` effort reaches the codex
lanes. Lanes are the harness adapters (`../../harness/lanes/`). The `agent.context_engine` base class is the worktree's
own `benchmarking.standalone` fallback; no Hermes code is imported.
"""
from __future__ import annotations

import hashlib, importlib, importlib.util, os, re, shutil, subprocess, sys, threading, time, types, uuid  # noqa: E401
from pathlib import Path

WORKTREE = Path(os.environ.get("S2_PRODUCT_WORKTREE", ".")).resolve()
PINNED = os.environ.get("S2_PRODUCT_SHA", "7ed790c84b493395bdc1c929c1ee4d7ea0eaaceb")  # S8: v0.24.8 GA
HARNESS = Path(__file__).resolve().parents[2] / "harness"
LOCK = threading.Lock()
CALLS: list[dict] = []      # every seam call since the last take()
SUMMARIES: list[dict] = []  # every summarize_with_escalation return since the last take()
_LANE = {"lane": None}
_FAULT = None
LIMIT_RE = re.compile(r"429|usage limit|rate limit|too many requests", re.I)  # D5-A live brake marker

def set_fault(mode=None):
    """Reset the optional per-run fault; absent mode leaves legacy receipts untouched."""
    global _FAULT
    _FAULT = None if mode is None else {"mode": mode, "calling_event": 3, "calling_events": 0,
                                       "event_index": None, "start_turn": None, "faulted_turns": [],
                                       "faulted_calls": 0, "effective_sleep_s": []}
    set_event(0, None)

def set_event(index, turn):
    """1-based compress invocation, including forced/cleanup-only events."""
    if _FAULT is not None:
        _FAULT.update(current_event=index, current_turn=turn, event_calls=0)

def fault_receipt():
    return {k: _FAULT[k] for k in ("mode", "calling_event", "event_index", "start_turn",
                                  "faulted_turns", "faulted_calls", "effective_sleep_s")}

def load_engine(arm=None, *, allow_bench_edits=False):
    """Register the worktree as `hermes_lcm` (package __init__ not executed, as the harness and tests do)."""
    global WORKTREE, PINNED
    if arm and arm.get("worktree"):
        WORKTREE, PINNED = Path(arm["worktree"]).resolve(), arm["sha"]
    if "hermes_lcm" in sys.modules and Path(sys.modules["hermes_lcm"].__path__[0]) != WORKTREE:
        raise SystemExit("one product pin per process; start a fresh process for each arm")
    head = subprocess.run(["git", "-C", str(WORKTREE), "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()
    if head != PINNED:
        raise SystemExit(f"worktree HEAD {head} != pinned {PINNED}")
    scope = (["--untracked-files=normal", "--", ".", ":(exclude)bench/**", ":(exclude)tests/**"]
             if allow_bench_edits else ["--untracked-files=no"])
    dirty = subprocess.run(["git", "--no-optional-locks", "-C", str(WORKTREE), "status", "--porcelain", *scope],
                           capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        kind = "changes" if allow_bench_edits else "tracked changes"
        raise SystemExit(f"product worktree has {kind}; refusing to import")
    if "hermes_lcm" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "hermes_lcm", str(WORKTREE / "__init__.py"), submodule_search_locations=[str(WORKTREE)])
        mod = importlib.util.module_from_spec(spec)
        mod.__path__ = [str(WORKTREE)]
        sys.modules["hermes_lcm"] = mod
    importlib.import_module("hermes_lcm.benchmarking.standalone").ensure_agent_context_engine_importable()
    aux = types.ModuleType("agent.auxiliary_client")
    aux.call_llm = call_llm
    sys.modules["agent.auxiliary_client"] = sys.modules["agent"].auxiliary_client = aux
    m = types.SimpleNamespace(**{n: importlib.import_module(f"hermes_lcm.{n}")
                                 for n in ("config", "engine", "tokens", "escalation", "guidance")})
    _wrap_level_recorder(m.engine)
    return m

def take():
    with LOCK:
        out = (CALLS[:], SUMMARIES[:])
        del CALLS[:], SUMMARIES[:]
        return out

def _wrap_level_recorder(engine_mod):
    """Observe (never alter) the level the summariser returns; 9edfa46 stores no level column in the DAG."""
    orig = engine_mod.summarize_with_escalation
    if getattr(orig, "_s2_wrapped", False):
        return

    def recorded(*a, **kw):
        t0, rec = time.monotonic(), {"depth": kw.get("depth"), "source_tokens": kw.get("source_tokens"),
                                     "token_budget": kw.get("token_budget"), "timeout_s": kw.get("timeout")}
        try:
            text, level = orig(*a, **kw)
            rec.update(level=level, summary_chars=len(text or ""), verbatim=level == 3 and text == kw.get("text"),
                       sha=hashlib.sha256((text or "").encode()).hexdigest())  # S8: stored level 3 = verbatim?
            return text, level
        except Exception as exc:
            rec.update(level=None, error=type(exc).__name__)
            raise
        finally:
            rec["wall_s"] = round(time.monotonic() - t0, 3)
            with LOCK:
                SUMMARIES.append(rec)
    recorded._s2_wrapped = True
    engine_mod.summarize_with_escalation = recorded

CODEX_MODELS = {"codex-sol": "gpt-6.1-sol", "codex-astra": "gpt-6-astra"}
SUMMARY_LANES = "glm, fake, codex-sol, codex-astra, codex:<model>[:<effort>], or claude:<model>"


def lane_route(name: str, *, default_effort=None) -> dict:
    if name in CODEX_MODELS:
        effort = default_effort or ("low" if os.environ.get("C1_BUDGET_ROOT") else "medium")
        return dict(kind="codex", model=CODEX_MODELS[name], effort=effort)
    if name in ("glm", "fake"):
        return dict(kind=name, model={"glm": "glm-5.3", "fake": "FAKE"}[name], effort=None)
    parts = name.split(":")
    if len(parts) >= 2 and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", parts[1]):
        kind, model, *rest = parts
        effort = ":".join(rest) if rest else "low"
        if kind == "codex" and effort in ("low", "medium", "high"):
            return dict(kind=kind, model=model, effort=effort)
        if kind == "claude" and not rest:
            return dict(kind=kind, model=model, effort=None)
    raise ValueError(f"unknown summary lane {name!r}; use {SUMMARY_LANES}")


def set_lane(name: str, scratch: Path, *, default_effort=None):
    route = lane_route(name, default_effort=default_effort)
    sys.path.insert(0, str(HARNESS))
    lanes = importlib.import_module("lanes")
    kind = route["kind"]
    if kind == "fake":
        from .fakes import SummaryLane
        lane = SummaryLane()
    elif kind in ("glm", "claude"):
        lane = lanes.get_lane(kind)
        if kind == "claude":
            # The harness reads its model from the module at call time.
            lane.s2_model = route["model"]
    else:
        lane = CodexEffortLane(name, route["model"], scratch,
                              default_effort=default_effort if name in CODEX_MODELS else route["effort"])
        if name.count(":") == 2:  # codex:<model>:<effort> names its effort, which wins over each request's effort
            lane.forced_effort = route["effort"]
    _LANE["lane"] = lane
    return lane

def call_llm(**kwargs):
    """Host stand-in: route to the lane, enforce the plugin's timeout, pass effort, record every call."""
    lane = _LANE["lane"]
    if lane is None:
        raise RuntimeError("no summariser lane bound (dry run makes no model calls)")
    msgs = kwargs.get("messages") or []
    system = next((m["content"] for m in msgs if m.get("role") == "system"), None)
    user = [m["content"] for m in msgs if m.get("role") != "system"]
    effort, timeout = (kwargs.get("reasoning_config") or {}).get("effort"), kwargs.get("timeout")
    rec = {"task": kwargs.get("task"), "max_tokens": kwargs.get("max_tokens"), "temperature": kwargs.get("temperature"),
           "timeout_s": timeout, "effort": effort, "model_kw": kwargs.get("model"), "t_start": time.time(),
           "prompt_chars": sum(len(m.get("content") or "") for m in msgs)}
    t0 = time.monotonic()
    try:
        if _FAULT is not None and kwargs.get("task") == "compression":
            _FAULT["event_calls"] += 1
            if _FAULT["event_calls"] == 1:
                _FAULT["calling_events"] += 1
                if _FAULT["calling_events"] == 3:
                    _FAULT.update(start_turn=_FAULT["current_turn"], event_index=_FAULT["current_event"])
            start, turn = _FAULT.get("start_turn"), _FAULT["current_turn"]
            fire = (_FAULT["mode"] == "T" and _FAULT["calling_events"] == 3 and _FAULT["event_calls"] == 1)
            fire = fire or (_FAULT["mode"] == "P" and start is not None and start <= turn <= start + 1)
            if fire:
                sleep_s = float(os.environ.get("S2_FAULT_SLEEP_S", timeout))
                rec["fault"] = _FAULT["mode"]
                _FAULT["faulted_calls"] += 1
                if turn not in _FAULT["faulted_turns"]:
                    _FAULT["faulted_turns"].append(turn)
                _FAULT["effective_sleep_s"].append(sleep_s)
                time.sleep(sleep_s)
                raise TimeoutError("summary call timed out at the host compression deadline (fault seam)")
        if isinstance(lane, CodexEffortLane):
            reply = lane.call_with(system, user, timeout, effort)
        elif getattr(lane, "fake", False):
            reply = lane.call(system, user, kwargs.get("max_tokens"))
        else:  # The CLI/HTTP adapters read the per-call timeout from their module.
            adapter = sys.modules[f"lanes.{lane.name}"]
            with LOCK:
                saved_timeout, saved_model = adapter.CALL_TIMEOUT_S, adapter.MODEL
                adapter.CALL_TIMEOUT_S = float(timeout or saved_timeout)
                adapter.MODEL = getattr(lane, "s2_model", saved_model)
                try:
                    reply = lane.call(system, user, kwargs.get("max_tokens"))
                finally:
                    adapter.CALL_TIMEOUT_S, adapter.MODEL = saved_timeout, saved_model
        rec.update(reply.meta, reply_chars=len(reply.text or ""))
        return types.SimpleNamespace(choices=[types.SimpleNamespace(
            message=types.SimpleNamespace(content=reply.text), finish_reason="stop")])
    except Exception as exc:  # recorded, then re-raised so the plugin takes its own L2/L3 path
        rec.update(exception=type(exc).__name__, error=str(exc)[:300])
        raise
    finally:
        rec["latency_s"] = round(time.monotonic() - t0, 2)
        with LOCK:
            CALLS.append(rec)

class CodexEffortLane:
    """The harness `codex exec` command shape with the plugin's effort (else the lane default medium) and timeout;
    scratch under the run dir instead of `<D>/eval/scratch`. Calls are sequential (one engine per process)."""

    def __init__(self, name, model, scratch: Path, *, default_effort=None):
        self.name, self.model, self.scratch = name, model, scratch.resolve()
        self.default_effort = default_effort

    def call_with(self, system, user_parts, timeout, effort):
        lanes = sys.modules["lanes"]
        base = self.scratch / uuid.uuid4().hex[:12]
        (work := base / "work").mkdir(parents=True)
        prompt, out = base / "prompt.txt", base / "last-message.txt"
        prompt.write_text(lanes.flat_prompt(system, user_parts))
        eff = (getattr(self, "forced_effort", None) or effort or self.default_effort
               or ("low" if os.environ.get("C1_BUDGET_ROOT") else "medium"))
        limit = float(timeout or lanes.CALL_TIMEOUT_S)
        cmd = ["codex", "exec", "--ephemeral", "--skip-git-repo-check", "--sandbox", "read-only", "-m", self.model,
               "-c", f"model_reasoning_effort={eff}", "-c", 'service_tier="default"', "--output-last-message", str(out), "-"]
        t0 = time.monotonic()
        try:
            with prompt.open() as stdin:
                from . import c1_budget
                p = c1_budget.run(cmd, cwd=work, stdin=stdin, capture_output=True, text=True, timeout=limit)
        except subprocess.TimeoutExpired:
            raise lanes.LaneError(f"timeout after {limit}s", limit)
        dt = round(time.monotonic() - t0, 2)
        if p.returncode != 0:
            if LIMIT_RE.search(p.stderr or "") or LIMIT_RE.search(p.stdout or ""):  # one fixed line; never the output
                print("codex lane: HTTP 429 usage limit marker", file=sys.stderr, flush=True)
                raise lanes.LaneError(f"codex exit {p.returncode} LIMIT", dt)
            raise lanes.LaneError(f"codex exit {p.returncode}", dt)
        text = out.read_text() if out.exists() else ""
        shutil.rmtree(base, ignore_errors=True)
        return lanes.Reply(text, {"lane_model": self.model, "lane_effort": eff, "latency_s": dt,
                                  "prompt_tokens": (len(prompt.read_text()) + 3) // 4 if prompt.exists() else
                                  (len(lanes.flat_prompt(system, user_parts)) + 3) // 4,
                                  "completion_tokens": (len(text) + 3) // 4, "estimated": True,
                                  "max_tokens_enforced": False})
