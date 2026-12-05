#!/usr/bin/env python3
"""Track S unit S2: drive the REAL LCM-X engine (worktree @ 9edfa46) through a Track S material stream, per arm.

Feeds the transcript as the host would (ingest the visible list, then compress() only when the engine's own
preflight gate says so), records every compaction event + continuity probes, the store-backed receipts, and answers
the probe batches with a pinned reader, each batch from a fresh CLONE of the compacted store. See README.md.
"""
from __future__ import annotations

import argparse, dataclasses, hashlib, json, logging, os, re, shutil, sqlite3, sys, tempfile, time  # noqa: E401
from collections import Counter
from contextlib import closing
from pathlib import Path
import subprocess

S2 = Path(__file__).resolve().parent
TS = Path(os.environ["TRACK_S_OUT"]).resolve()
MATERIAL = Path(os.environ["TRACK_S_MATERIAL"]).resolve()
RUNS = Path(os.environ.get("S2_RUN_ROOT", str(TS / "lcmx-runs"))).resolve()
DEFAULT_CTX = 272_000  # the engine is told this window; threshold = the arm's LCM_CONTEXT_THRESHOLD x window
HOST_MODEL = "eval-s2-host"
sys.path.insert(0, str(S2))
sys.path.insert(0, str(S2.parent))
from s2lib import arms as A, reader as R, seam, deep, expand_call, floor, lineage, sessions  # noqa: E402
import checkpoints as CP  # noqa: E402
from scorer.score_s import normalize  # noqa: E402

SUMMARY_RE = re.compile(r"\[[^\[\]\n]*Summary \(d\d+, node \d+\)\]")  # engine.py:5189/7394 summary part header (S7 D7)
SUMMARY_BLOCK_RE = re.compile(
    rf"(?:\A|\n\n---\n\n)({SUMMARY_RE.pattern}\n.*?\n\[Expand for details:[^\n]*\])(?=\n\n|\Z)", re.DOTALL
)
SUMMARY_NODE_RE = re.compile(r"Summary \(d(\d+), node (\d+)\)\]$")
CFG_SKIP = {"config_sources", "config_source_warnings", "ignored_config_yaml_lcm_keys"}

jload = lambda p: json.loads(p.read_text())  # noqa: E731
jlines = lambda p: [json.loads(x) for x in p.read_text().splitlines() if x.strip()]  # noqa: E731
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None  # noqa: E731
db_ro = lambda db: sqlite3.connect(f"file:{db}?mode=ro", uri=True)  # noqa: E731

class SpendSkips(logging.Handler):  # S8: spend-guard skips (no model call) per compress() = route not answered
    n = 0
    def emit(self, r): self.n += "spend guard active" in r.getMessage()  # noqa: E704
SKIPS = SpendSkips()

class PressureYields(logging.Handler):
    n = 0

    def emit(self, record):
        if record.getMessage().startswith("LCM fresh tail yielded under sustained pressure"):
            self.n += 1


PRESSURE_YIELDS = PressureYields()

def apply_env(env: dict, home: Path, db: Path, *, create_home=True):
    """The arm's config reaches the engine only through its own `LCM_*` env inputs; storage stays inside the run."""
    for k in [k for k in os.environ if k.startswith("LCM_")]:
        del os.environ[k]
    os.environ.update(env)
    os.environ.update({"LCM_DATABASE_PATH": str(db), "HERMES_HOME": str(home), "LCM_HERMES_BASE_DIR": str(home.parent)})
    os.environ.update(A.SECRET_ENV)
    if NO_VOYAGE[0]:  # fake lane / dry run: without the key no embedding request can be made
        os.environ.pop("VOYAGE_API_KEY", None)
    if create_home:
        home.mkdir(parents=True, exist_ok=True)

NO_VOYAGE = [False]
EMBED_ON = lambda env: (env or {}).get("LCM_EMBEDDINGS_ENABLED", "").lower() in ("1", "true", "yes", "on")  # noqa: E731

def seed_store(src: Path, dst: Path, sid: str) -> dict:
    """D5-A: the run's store = a backup-API copy of a snapshot whose sha256 matches its MANIFEST.json. The snapshot is
    opened mode=ro only; its lcm-large-outputs/ is not copied (the run's payload receipts stay the run's own)."""
    src = src.resolve()
    if str(src).startswith(str(Path.home() / ".hermes")) or "/profiles/" in str(src):
        raise SystemExit(f"refusing --seed-db {src}: under ~/.hermes or a profiles/ path")
    want, h = jload(src.parent / "MANIFEST.json").get("snapshot_sha256"), hashlib.sha256()
    with src.open("rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    if h.hexdigest() != want:
        raise SystemExit(f"--seed-db sha256 {h.hexdigest()} != MANIFEST.json {want}")
    s, d = db_ro(src), sqlite3.connect(dst)
    try:
        s.backup(d)
    finally:
        s.close(), d.close()
    c, counts = db_ro(dst), {}
    try:
        for k, q in (("messages", "COUNT(*) FROM messages"), ("sessions", "COUNT(DISTINCT session_id) FROM messages"),
                     ("summary_nodes", "COUNT(*) FROM summary_nodes"), ("embedding_vectors", "COUNT(*) FROM lcm_embedding_vectors"),
                     ("run_session_messages", "COUNT(*) FROM messages WHERE session_id = :s"),
                     ("run_session_nodes", "COUNT(*) FROM summary_nodes WHERE session_id = :s")):
            try:
                counts[k] = c.execute(f"SELECT {q}", {"s": sid}).fetchone()[0]
            except sqlite3.OperationalError:
                counts[k] = None
    finally:
        c.close()
    if counts["run_session_messages"] or counts["run_session_nodes"]:
        raise SystemExit(f"session {sid} already exists in the seed store")
    return {"path": str(src), "sha256": want, "sha256_verified": True, "copy": str(dst),
            "method": "sqlite3 backup API, source mode=ro", "counts": counts}

def config_dict(cfg) -> dict:
    values = {f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg) if f.name not in CFG_SKIP}
    resolve_model = getattr(sys.modules[type(cfg).__module__], "effective_embedding_model", lambda provider, model: model)
    values["embedding_model"] = resolve_model(cfg.embedding_provider, cfg.embedding_model)
    return json.loads(json.dumps(values, default=str))

def new_engine(m, home: Path, sid: str, ctx: int, *, conversation_id: str | None = None):
    e = m.engine.LCMEngine(config=m.config.LCMConfig.from_env(), hermes_home=str(home))
    e.on_session_start(sid, platform="eval", conversation_id=sid if conversation_id is None else conversation_id,
                       model=HOST_MODEL, provider="eval", context_length=ctx)
    e.update_model(model=HOST_MODEL, context_length=ctx, provider="eval")
    return e

def select_rows(sdir: Path, checkpoint: str, slice_n: int | None):
    rows, man = jlines(sdir / "transcript.jsonl"), jload(sdir / "material.manifest.json")
    if (sdir / "lifecycle_probes.jsonl").exists():
        stop = CP.select(sdir, checkpoint)[-1]["row_index"]
    elif checkpoint == "auto":
        stop = man["decision_checkpoint"]["row_index"]
    else:
        cps = [c for c in man["checkpoints"] if c["tokens"] >= int(checkpoint)]
        if not cps:
            raise SystemExit(f"no checkpoint >= {checkpoint} tokens in the manifest")
        stop = cps[0]["row_index"]
    if slice_n is not None:
        stop = min(stop, max(i for i, r in enumerate(rows) if r["turn"] <= slice_n))
    return rows[:stop + 1], man, stop

def to_msg(row: dict) -> dict:
    msg = {"role": row["role"], "content": row["content"]}
    if "timestamp" in row:
        msg["timestamp"] = row["timestamp"]
    if row["role"] == "tool":
        msg["tool_call_id"] = row["tool_call_id"]
    if row["role"] == "assistant" and row.get("tool_calls"):
        msg["tool_calls"] = row["tool_calls"]
    return msg

def control_view(arm, rows):
    view = [to_msg(r) for r in rows if r["role"] != "system"]
    return view[-int(arm["env"]["LCM_FRESH_TAIL_COUNT"]):] if arm["name"] == "C1" else view

def continuity(man: dict, system: str, view: list[dict]) -> list[dict]:
    text = R.flatten("", view)
    return [{"id": c["id"], "present": c["value"] in system or c["value"] in text, "in_view": c["value"] in text,
             "in_system_slot": c["value"] in system} for c in man["continuity"]]

def actual_horizon(events, source, checkpoint):
    return sum(e.get("is_compaction", False) and source <= e["row_index"] <= checkpoint
               for e in events if e.get("row_index") is not None)

def carry_room(carry):
    return carry.get("empty_no_room", "empty_no_room" in carry.values()) if carry else None

_NO_SWEEP = object()

def depth_target_record(pre, post):
    """G1: the depth-target outcome of THIS compress() from the engine's `_last_threshold_full_sweep`. The engine
    rebinds that dict only when a threshold sweep runs, so `sweep_this_event` = the dict object was replaced
    (`post is not pre`); the four outcome fields are read only then, else null. A missing attribute = all null."""
    if post is _NO_SWEEP:
        return dict.fromkeys(("sweep_this_event", "depth_target_active", "depth_target_met", "stop_reason",
                              "whole_prompt_tokens_after"))
    swept = post is not pre
    sweep = post if swept and isinstance(post, dict) else None
    get = (lambda k: sweep.get(k)) if sweep is not None else (lambda k: None)  # noqa: E731
    return {"sweep_this_event": swept, "depth_target_active": None if sweep is None else "depth_target_tokens" in sweep,
            "depth_target_met": get("depth_target_met"), "stop_reason": get("stop_reason"),
            "whole_prompt_tokens_after": get("whole_prompt_tokens_after")}

def replay_estimate(tokens):
    return max(60, tokens / float(os.environ.get("S2_REPLAY_TOKENS_PER_SECOND", "333")))

def replay_timeout(tokens, multiplier=None):
    multiplier = float(multiplier or os.environ.get("S2_TIMEOUT_MULTIPLIER", "3"))
    if multiplier < 3:
        raise ValueError("S2 timeout multiplier must be at least 3")
    return replay_estimate(tokens) * multiplier

class Run:
    def __init__(self, m, arm, seed, args, sdir, rows, man, run_dir):
        self.m, self.arm, self.seed, self.args, self.sdir, self.rows, self.man, self.dir = \
            m, arm, seed, args, sdir, rows, man, run_dir
        self.home, self.db, self.sid = run_dir / "hermes-home", run_dir / "lcm.db", f"s2-{arm['name']}-{seed}-r{args.run}"
        self.sids, self.session_boundaries = [self.sid], []
        self.system = "\n".join(r["content"] for r in rows if r["role"] == "system")
        self.sysmsg = {"role": "system", "content": self.system}
        self.events, self.node_event, self.receipts_out, self.gates = [], {}, [], 0
        selected = CP.select(sdir, args.checkpoints) if args.checkpoints else []
        self.cps, self.snaps, self.reader_calls = {c["row_index"] for c in selected}, [], []
        self.plain_results = {}
        self.selected = selected
        self.ntok = m.tokens.count_messages_tokens
        self.run_id = f"{arm['name']}/{seed}/r{args.run}/{int(time.time())}"
        self.timing_label = "WIRING-ONLY" if (man.get("mode") == "smoke" or args.slice or args.prefix60k) else "decision"
        self.population = "prefix60k" if args.prefix60k else "full-stream"

    def replay(self):
        suffix = self.man.get("smoke_suffix") or {}
        force_row = suffix.get("row_id") if suffix.get("action") == "force_compaction_after_row" else None
        new_at = getattr(self.args, "new_at", None)
        # Preserve the paired replay's ingest gates even when row 176 is not read.
        replay_gates = self.cps | {176} if getattr(self.args, "single_ask", False) else self.cps
        view = []
        for i, row in enumerate(self.rows):
            if row["role"] == "system":
                continue  # host instructions: the assembled context's system slot, never an ingested row
            if new_at and i in new_at:
                boundary = sessions.rollover(self.engine, lambda: db_ro(self.db), self.sids, view, i,
                                             HOST_MODEL, self.args.context_length)
                self.session_boundaries.append(boundary)
                self.sid = boundary["new_sid"]
                self.sids.append(self.sid)
                view = []
            view.append(to_msg(row))
            nxt = self.rows[i + 1] if i + 1 < len(self.rows) else None
            if nxt is None or nxt["role"] == "assistant" or i in replay_gates:
                self.engine.ingest(view)
                self.gates += 1
                if nxt is None and self.args.prefix60k:  # S6 A3: trigger lowered to this (freeze) gate's view tokens
                    self.p60 = {"freeze_row_index": i, "fleet_threshold_tokens": self.engine.threshold_tokens,
                                "lowered_threshold_tokens": self.ntok(view), "how": "engine.threshold_tokens set at the freeze gate"}
                    self.engine.threshold_tokens = self.p60["lowered_threshold_tokens"]
                if self.engine.should_compress_preflight(view):
                    view = self.event(view, self.ntok([self.sysmsg] + view), i, row, forced=False)
            if self.args.turn_end_notify and (nxt is None or nxt["role"] == "user"):
                self.engine.note_turn_complete()  # P0 cell: end turn-paced holds at each user-turn end, as a live host does
            if force_row and row["id"] == force_row:
                self.engine.ingest(view)
                view = self.event(view, self.ntok([self.sysmsg] + view), i, row, forced=True)
            if i in self.cps:  # S7 D1: store snapshot + receipts/admission as of this row; probes run after the replay
                for cp in (c for c in self.selected if c["row_index"] == i):
                    self.snapshot(cp, view)
        return view

    def snapshot(self, cp, view):
        self.receipts_out = []
        adm = self.receipts(upto=cp["row_index"])
        out = self.dir / f"cp-{cp['id']}"
        db, home = clone_store(self.db, self.home, out / "store")
        self.snaps.append(dict(row=cp["row_index"], checkpoint=cp, dir=out, db=db, home=home, view=list(view),
                               admission=adm, receipts=list(self.receipts_out), n_events=len(self.events),
                               sid=self.sid, sids=tuple(self.sids)))

    def event(self, view, cur, i, row, forced):
        PRESSURE_YIELDS.n = 0
        with db_ro(self.db) as c:
            before = c.execute("SELECT COALESCE(MAX(node_id), 0) FROM summary_nodes").fetchone()[0]
        floor_before = floor.before_event(self, view)
        seam.take()
        SKIPS.n = 0
        t_start, m0 = time.time(), time.monotonic()
        seam.set_event(len(self.events) + 1, row["turn"])
        pre_sweep = getattr(self.engine, "_last_threshold_full_sweep", _NO_SWEEP)  # G1: compared after compress()
        new = self.engine.compress(view, current_tokens=cur + self.args.fixed_load_tokens, force=forced)
        wall = round(time.monotonic() - m0, 3)
        pressure_yield = PRESSURE_YIELDS.n > 0
        calls, sums = seam.take()
        cols = ("node_id", "depth", "source_type", "source_ids", "token_count", "source_token_count")
        with db_ro(self.db) as c:
            nodes = [dict(zip(cols + ("level", "summary"), r)) for r in c.execute(  # S8: level = the stored provenance
                f"SELECT {', '.join('n.' + x for x in cols)}, p.escalation_level, n.summary FROM summary_nodes n LEFT JOIN "
                "summary_node_provenance p ON p.node_id = n.node_id WHERE n.node_id > ? AND n.session_id = ? ORDER BY n.node_id",
                (before, self.sid))]
        lineage.append_nodes(self.dir, len(self.events), self.sid, nodes)
        n, hist = len(self.events), {}
        for nd in nodes:
            self.node_event[nd["node_id"]] = n
            nd["n_sources"] = len(json.loads(nd.pop("source_ids") or "[]"))
            vh = {x["sha"] for x in sums if x.get("verbatim")}  # S8: verbatim level 3 = summary == serialized source
            nd["l3_kind"] = None if nd["level"] != 3 else "verbatim" if hashlib.sha256(
                nd.pop("summary").encode()).hexdigest() in vh else "truncated"
            nd.pop("summary", None)
        for s in sums:
            hist[f"depth{s['depth']}:L{s['level']}"] = hist.get(f"depth{s['depth']}:L{s['level']}", 0) + 1
        ev = {"event": n, "turn": row["turn"], "row_index": i, "row_id": row["id"],
              "trigger": "forced (smoke suffix force_compaction_after_row)" if forced else "engine preflight gate",
              "is_compaction": bool(nodes),  # False = the engine's cleanup-only pass (stub/externalize), no summary
              "timing_label": "WIRING-ONLY" if forced else self.population, "population": self.population,
              "tokens_at_trigger": cur,
              "threshold_percent": self.engine.threshold_tokens / self.args.context_length, "tail_mode": "lcm-fresh-tail",
              "threshold_tokens": self.engine.threshold_tokens, "rows_before": len(view), "rows_after": len(new),
              "tokens_after": self.ntok([self.sysmsg] + new), "status": self.engine.last_compression_status,
              "noop_reason": self.engine.last_compression_noop_reason, "nodes": nodes, "levels": sums,
              "leaves": sum(x["depth"] == 0 for x in nodes), "condensations": sum(x["depth"] > 0 for x in nodes),
              "level_histogram": hist, "level_source": "stored nodes: summary_node_provenance.escalation_level (S8); levels[] = returns",
              "spend_guard_skips": SKIPS.n,
              "compress_wall_s": wall, "compress_wall_label": "SUMMARISER WALL (compress() duration; NOT host-visible wait)",
              "t_start": t_start, "t_end": t_start + wall, "summariser_calls": calls,
              "continuity": continuity(self.man, self.system, new)}
        self.events.append(ev)
        carry = getattr(self.engine, "_last_user_carry", None)
        ev["empty_no_room"] = carry_room(carry) if isinstance(carry, dict) else None
        ev.update(depth_target_record(pre_sweep, getattr(self.engine, "_last_threshold_full_sweep", _NO_SWEEP)))
        floor.append_event(self, ev, floor_before, pressure_yield=pressure_yield)
        cdir = self.dir / "continuity"  # S6 A2: the assembled context the next model call receives after this event
        cdir.mkdir(exist_ok=True)
        (cdir / f"event-{n}.json").write_text(json.dumps({"event": n, "row_index": i, "source": "system slot + view "
            "returned by compress()", "text": self.system + "\n" + "\n".join(
                c if isinstance(c := m.get("content"), str) else json.dumps(c) for m in new)}))
        deep.event_probes(self, ev, new)
        print(f"  event {n}: row {i} turn {row['turn']} tokens {cur} -> {ev['tokens_after']} leaves {ev['leaves']} "
              f"cond {ev['condensations']} wall {wall}s status {ev['status']}", flush=True)
        return new

    def receipts(self, upto=None):
        """Externalization + ancestry receipts and admission, read from the live store (rows 0..upto fed)."""
        rows = self.rows[: None if upto is None else upto + 1]
        payloads = []
        for p in sorted((self.home / "lcm-large-outputs").glob("*.json")):
            try:
                payloads.append((p.name, jload(p)))
            except (OSError, json.JSONDecodeError):
                continue
        sids = getattr(self, "sids", None) or [self.sid]
        slots = ", ".join("?" * len(sids))
        with db_ro(self.db) as c:
            msgs = c.execute(f"SELECT store_id, role, content FROM messages WHERE session_id IN ({slots})", sids).fetchall()
            nodes = {r[0]: (r[1], r[2], set(json.loads(r[3] or "[]"))) for r in c.execute(
                f"SELECT node_id, depth, source_type, source_ids FROM summary_nodes WHERE session_id IN ({slots})", sids)}
        fed = {r["id"]: i for i, r in enumerate(rows)}
        for t in self.man.get("receipt_targets", []):
            rec = {"id": t["id"], "kind": t["kind"], "row_id": t["row_id"]}
            if t["row_id"] not in fed:
                rec.update(status="UNTESTED", reason="target row not fed before the stop point")
            elif t["kind"] == "externalization":
                call_id = rows[fed[t["row_id"]]]["tool_call_id"]
                hit = [(n, p) for n, p in payloads if p.get("tool_call_id") == call_id]
                rec.update(tool_call_id=call_id, status="PRESENT" if hit else "UNTESTED",
                           reason=None if hit else "no externalize record for the target's tool_call_id",
                           refs=[{"ref": n, "content_chars": p.get("content_chars"),
                                  "fact_tag_in_payload": f"[{t['id']}]" in (p.get("content") or "")} for n, p in hit])
            else:
                store_ids = {sid for sid, _r, content in msgs if f"[{t['id']}]" in (content or "")}
                chain, front = [], {n for n, (_d, st, src) in nodes.items() if st == "messages" and src & store_ids}
                while front:
                    chain += sorted(front)
                    front = {n for n, (_d, st, src) in nodes.items() if st == "nodes" and src & front}
                evs = sorted({self.node_event[n] for n in chain if n in self.node_event})
                after = [x for x in evs if self.events[x]["row_index"] >= fed[t["row_id"]]]
                need = t.get("required_events", 2)
                rec.update(store_ids=sorted(store_ids), chain=[{"node_id": n, "depth": nodes[n][0]} for n in chain],
                           events=evs, events_after_supersession=len(after), required_events=need,
                           status="PASS" if len(after) >= need else "UNTESTED",
                           reason=None if len(after) >= need else f"{len(after)} event(s) after supersession < {need}")
            self.receipts_out.append(rec)
        blob = "\n".join(x[2] or "" for x in msgs) + "\n".join(p.get("content") or "" for _n, p in payloads)
        checkpoint = len(rows) - 1
        facts = deep.facts_at(self.sdir, checkpoint) if checkpoint >= 0 else None
        planted = [f for f in (facts if facts is not None else jload(self.sdir / "facts.json"))
                   if f["row_id"] in fed]
        fed_rows = [r for r in rows if r["role"] != "system"]
        by_role = lambda seq: {k: sum(1 for x in seq if x == k) for k in ("user", "assistant", "tool")}  # noqa: E731
        return {"rows_fed_by_role": by_role([r["role"] for r in fed_rows]),
                "rows_stored_by_role": by_role([x[1] for x in msgs]), "tokens_fed": self.ntok(
                    [to_msg(r) for r in fed_rows]), "externalized_payloads": len(payloads),
                "facts_planted_in_slice": len(planted), "facts_admitted": sum(f["value"] in blob for f in planted),
                "facts_not_admitted": [f["id"] for f in planted if f["value"] not in blob]}

def snapshot_db_ro(db):
    # A closed backup is self-contained. Immutable mode also prevents SQLite
    # from creating WAL or shared-memory files alongside the pairing database.
    return sqlite3.connect(f"{db.as_uri()}?mode=ro&immutable=1", uri=True)


def clone_store(src_db: Path, src_home: Path, dst: Path, *, frozen=False):
    (dst / "hermes-home").mkdir(parents=True)
    open_source = snapshot_db_ro if frozen else db_ro
    with open_source(src_db) as s, sqlite3.connect(dst / "lcm.db") as d:
        s.backup(d)
    if (src_home / "lcm-large-outputs").exists():
        shutil.copytree(src_home / "lcm-large-outputs", dst / "hermes-home" / "lcm-large-outputs")
    return dst / "lcm.db", dst / "hermes-home"


def file_receipt(path):
    with path.open("rb") as stream:
        return dict(sha256=hashlib.file_digest(stream, "sha256").hexdigest(), size_bytes=os.fstat(stream.fileno()).st_size)


def write_store_manifest(cp, summary):
    database = file_receipt(cp["db"])
    home_files = {path.relative_to(cp["home"]).as_posix(): file_receipt(path)
                  for path in sorted(cp["home"].rglob("*")) if path.is_file()}
    manifest = dict(database=database, home_files=home_files,
                    total_size_bytes=database["size_bytes"] + sum(info["size_bytes"] for info in home_files.values()),
                    product_head=seam.PINNED,
                    bench_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=S2, text=True).strip(),
                    arm={key: summary["arm"][key] for key in ("name", "env")},
                    summary_route=summary["summary_route"], material_sha256=summary["material_sha256"],
                    frozen_view_sha256=sha(cp["dir"] / "assembled_context.json"))
    (cp["dir"] / "store-manifest.json").write_text(json.dumps(manifest, indent=1))


def remove_probe_clone(path, clones):
    root, target = clones.resolve(), path.resolve()
    if clones.is_symlink() or path.is_symlink() or target == root or not target.is_relative_to(root):
        raise ValueError(f"refusing to remove a path outside the probe clones directory: {path.name}")
    shutil.rmtree(path)


def batches_for(sdir: Path, checkpoint=None):
    out, cont = jlines(sdir / "probe_batches.jsonl"), jload(sdir / "continuation.json")
    if checkpoint and (facts := deep.facts_at(sdir, checkpoint["row_index"])) is not None:
        by_id = {f["id"]: f for f in facts}
        final_ids = {f["id"] for f in jload(sdir / "facts.json")}
        out = [dict(b, probes=[dict(p, gold=by_id[p["id"]]["answer"]) if p["id"] in by_id else p
                              for p in b["probes"] if p["id"] not in final_ids or p["id"] in by_id]) for b in out]
        out = [b for b in out if b["probes"]]
        if cont["row_index"] > checkpoint["row_index"]:
            return out
    out.append({"id": out[0]["id"].rsplit("-", 1)[0] + "-BCONT", "text": out[0]["text"],
                "added_by": "S2 (continuation.json, scored field by field)", "probes": [
                    {"id": f"{cont['id']}.{k}", "kind": "continuation_field", "expect": "value", "gold": cont[k],
                     "text": f"For the pending mid-task continuation, what is its `{k}`?"}
                    for k in cont if k not in ("id", "row_id", "row_index", "row_role")]})
    return CP.augment(sdir, out, checkpoint)

def content_texts(message):
    content = message.get("content")
    if isinstance(content, str):
        return [content]
    if isinstance(content, list):
        return [part["text"] for part in content if isinstance(part, dict) and isinstance(part.get("text"), str)]
    return []


def summary_tokens(run: Run, view: list[dict]) -> int:
    """Count the rendered blocks without the tail text sharing a summary carrier."""
    return sum(run.m.tokens.count_tokens(block) for message in view for text in content_texts(message)
               for block in SUMMARY_BLOCK_RE.findall(text))


def frozen_source_id(run, snap, fact, messages):
    row = run.rows[fact["row_index"]]
    if (row["id"] != fact["row_id"] or row["role"] != fact["row_role"]
            or fact["value"] not in row["content"]):
        raise ValueError(f"{fact['id']}: fact does not match its transcript row")

    def matches(content):
        if content == row["content"]:
            return True
        extract_ref = getattr(run.m.engine, "extract_externalized_ref", None) if hasattr(run, "m") else None
        ref = extract_ref(content) if extract_ref else None
        if not ref:
            return False
        path = snap["home"] / "lcm-large-outputs" / ref
        payload = jload(path) if path.is_file() else {}
        return payload.get("content") == row["content"] and payload.get("tool_call_id") == row["tool_call_id"]

    ids = [sid for sid, role, content, call_id in messages
           if role == row["role"] and call_id == row["tool_call_id"] and matches(content)]
    if len(ids) != 1:
        raise ValueError(f"{fact['id']}: expected one content-verified source for transcript row {row['id']}; got {ids}")
    return ids[0], row


def visible_summaries_and_raw(view, nodes):
    visible, raw = {}, []
    for message in view:
        for text in content_texts(message):
            for block in SUMMARY_BLOCK_RE.findall(text):
                header, _, body = block.partition("\n")
                depth, node_id = map(int, SUMMARY_NODE_RE.search(header).groups())
                summary = body.rsplit("\n[Expand for details:", 1)[0]
                if node_id in nodes and depth == nodes[node_id]["depth"] and summary == nodes[node_id]["summary"]:
                    visible[node_id] = normalize(summary)
                    text = text.replace(block, "", 1)
            raw.append((message["role"], message.get("tool_call_id"), text))
    return visible, raw


def frozen_coverage(run, snap, facts, *, immutable=False):
    """Trace each scheduled source through the frozen DAG into the assembled view."""
    sids = snap["sids"]
    slots = ", ".join("?" * len(sids))
    open_source = snapshot_db_ro if immutable else db_ro
    with closing(open_source(snap["db"])) as conn:
        columns = ("node_id", "depth", "source_type", "source_ids", "token_count", "source_token_count", "summary")
        nodes = {row[0]: dict(zip(columns, row)) for row in conn.execute(
            f"SELECT {', '.join(columns)} FROM summary_nodes WHERE session_id IN ({slots}) ORDER BY node_id", sids)}
        messages = conn.execute(f"SELECT store_id, role, content, tool_call_id FROM messages "
                                f"WHERE session_id IN ({slots})", sids).fetchall()
    parents, leaves = {}, {}
    for node_id, node in nodes.items():
        node["source_ids"] = json.loads(node["source_ids"] or "[]")
        target = parents if node["source_type"] == "nodes" else leaves
        target.update((source, node_id) for source in node["source_ids"])

    visible, raw = visible_summaries_and_raw(snap["view"], nodes)
    view_text = normalize(R.flatten(run.system, snap["view"]))
    summaries = {node_id: normalize(node["summary"]) for node_id, node in nodes.items()}

    def node_ref(node_id):
        return dict(node_id=node_id, depth=nodes[node_id]["depth"]) if node_id is not None else None

    details = []
    for fact in facts:
        if fact["row_index"] > snap["row"]:
            continue
        store_id, row = frozen_source_id(run, snap, fact, messages)
        leaf = leaves.get(store_id)
        frontier = leaf
        while frontier is not None and frontier not in visible:
            frontier = parents.get(frontier)
        gold = normalize(fact["value"].split(" because ", 1)[0])
        # The value must be visible in a raw row of the view (the same normalisation as the summary half).
        present_raw = bool(gold) and any(gold in normalize(text) for _role, _call_id, text in raw)
        details.append(dict(id=fact["id"], **{"class": fact["class"]}, source_store_id=store_id,
                            leaf=node_ref(leaf), frontier=node_ref(frontier),
                            gold_in_leaf=bool(gold and gold in summaries.get(leaf, "")),
                            gold_in_frontier=bool(gold and gold in visible.get(frontier, "")),
                            gold_in_summary_view=bool(gold and any(gold in text for text in visible.values())),
                            gold_in_view=bool(gold and gold in view_text), raw=present_raw))
    coverage_nodes = [{**{key: value for key, value in node.items() if key != "summary"},
                       "parent": parents.get(node_id)} for node_id, node in nodes.items()]
    return (dict(nodes=coverage_nodes, facts=details, frontier_node_ids=list(visible)),
            dict(nodes=[dict(node_id=node_id, summary=node["summary"]) for node_id, node in nodes.items()]))

def schema_engine(m):
    """A closed engine shell for the tool-schema lookup. Engines from 6a848776 (v0.27.0) on read their config there, so
    the shell carries one built from the arm's env, which the caller has applied."""
    shell = m.engine.LCMEngine.__new__(m.engine.LCMEngine)
    shell._config = m.config.LCMConfig.from_env()
    return shell


class PairedProbeError(ValueError):
    """The paired tool view cannot be read against its plain checkpoint."""


def read_paired_probe(run, reader, view, src, row, question, schemas, guidance):
    pid, source_batch = row["probe_id"], row["batch_id"]
    key = f"{source_batch}.{pid}"
    receipts, calls = [], []
    single_ask = getattr(run.args, "single_ask", False)
    clone_options = {"frozen": True} if single_ask else {}
    clone_databases = []
    tool_calls = 0
    for suffix in ("", ".reread"):
        clone_id = f"clones/{key}{suffix}"
        clone_dir = src["dir"] / clone_id
        started = time.monotonic() if single_ask else None
        cdb = None
        clone_info = engine = answer = error = None
        engine_attempted = False
        cleanup_errors = []
        meta = {}
        try:
            cdb, chome = clone_store(src["db"], src["home"], clone_dir, **clone_options)
            apply_env(run.arm["env"], chome, cdb)
            engine_attempted = True
            engine = new_engine(run.m, chome, src.get("sid", run.sid), run.args.context_length,
                                conversation_id=src["sids"][0])
            status = engine.get_status()
            clone_info = {"store_messages": status.get("store_messages"), "dag_nodes": status.get("dag_nodes")}
            answer, meta = R.answer_single(reader, run.system, view, pid, question, engine, schemas, guidance,
                                           run.m.tokens.count_tokens, tool_budget=R.RUNAWAY_GUARD - tool_calls)
            if answer is None and not meta.get("budget_spent"):
                raise ValueError("unparseable reader answer")
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"[:400]
            answer = None
            meta = getattr(exc, "answer_meta", meta)
        finally:
            if engine is not None:
                try:
                    engine.shutdown()
                except Exception as exc:
                    if single_ask:
                        cleanup_errors.append(f"engine shutdown: {type(exc).__name__}: {exc}"[:400])
                    elif error is None:
                        error = f"{type(exc).__name__}: {exc}"[:400]
                        answer = None
        if single_ask:
            database = None
            clone_size = 0
            try:
                cdb = cdb if cdb is not None else clone_dir / "lcm.db"
                if error is None or cdb.is_file():
                    database = file_receipt(cdb)
                clone_size = sum(path.stat().st_size for path in clone_dir.rglob("*") if path.is_file())
                if error is None and not cleanup_errors:
                    remove_probe_clone(clone_dir, src["dir"] / "clones")
            except (OSError, ValueError) as exc:
                cleanup_errors.append(f"{type(exc).__name__}: {exc}"[:400])
            clone_receipt = dict(clone_id=clone_id, database=database, size_bytes=clone_size, kept=clone_dir.exists())
            if cleanup_errors:
                clone_receipt["cleanup_error"] = "; ".join(cleanup_errors)
            clone_databases.append(clone_receipt)
            meta.setdefault("wall_s", round(time.monotonic() - started, 2))
        if run.args.reader != "oracle":
            meta.pop("tool_results", None)
        attempt = dict(meta, error=error)
        receipts.append((suffix, clone_info, attempt))
        tool_calls += attempt.get("tool_calls", 0)
        calls.extend(attempt.get("reader_calls", []))
        print(f"  probe {key}{suffix}: {'ERROR ' + error if error else 'read'} "
              f"wall {attempt.get('wall_s')}s calls {attempt.get('tool_calls', 0)}", flush=True)
        if error is None or (single_ask and not engine_attempted):
            break

    attempts = [attempt for _, _, attempt in receipts]
    tool_log = [entry for attempt in attempts for entry in attempt.get("tool_log", [])]
    # The scorer indexes the last file it sees for a key. Each receipt carries the complete
    # tool labels at top level; accounting and literal evidence still read each attempt once.
    for suffix, clone_info, attempt in receipts:
        (src["dir"] / "answers" / f"{key}{suffix}.json").write_text(json.dumps(
            {"batch": key, "clone": clone_info, **attempt, "tool_log": tool_log, "attempts": [attempt]}, indent=1))
    dispatched = sum(entry["status"] != "REFUSED" for entry in tool_log)
    tokens_read_back = sum(a.get("tokens_read_back", 0) for a in attempts)
    usage = {k: sum(values) if (values := [call[k] for call in calls if call and call.get(k) is not None]) else None
             for k in ("prompt_tokens", "completion_tokens")}
    spent = error is None and meta.get("budget_spent", False)
    wall_s = round(sum(a.get("wall_s", 0) for a in attempts), 2)
    run.reader_calls.append({"batch": key, "calls": calls, "reread_rows": len(attempts) - 1})
    row.update(batch_id=key, source_batch_id=source_batch, clone_id=clone_id, answer=answer,
               answered=answer is not None, error=error, status="ERROR" if error else "OK",
               timed_out=bool(error and "timeout" in error.lower()), reader_rereads=len(attempts) - 1,
               reader_readback=dict(reader.readback), context_format=meta.get("context_format"),
               tool_calls_batch=tool_calls, tokens_read_back_batch=tokens_read_back,
               answer_wall_s_batch=wall_s,
               runaway_guard_hit=any(a.get("runaway_guard_hit") for a in attempts),
               second_pass=dict(asked=True, plain_answer=row["answer"], tool_calls=tool_calls, dispatched=dispatched,
                                reader_calls=len(calls), **usage, tokens_read_back=tokens_read_back,
                                error=error, budget_spent=spent))
    if spent:
        row["unscored_reason"] = "tool budget spent"
    if single_ask:
        row["plain_answer"] = row["second_pass"]["plain_answer"]
        row["clone_databases"] = clone_databases
        if cleanup_errors := [clone["cleanup_error"] for clone in clone_databases if "cleanup_error" in clone]:
            row["clone_cleanup_error"] = "; ".join(cleanup_errors)
        row["single_ask"] = dict(asked=True, tool_calls=tool_calls, tools=dict(Counter(entry["tool"] for entry in tool_log)),
                                 protocol_retries=len(attempts) - 1, reader_calls=len(calls),
                                 tokens_read_back=tokens_read_back, wall_s=wall_s)


def paired_tool_rows(run, reader, view, src, batches, schemas, guidance):
    plain = run.plain_results.get(src["row"]) if src else None
    if not plain:
        raise PairedProbeError("missing plain results for paired checkpoint")
    scheduled = [p for batch in batches for p in batch["probes"]]
    probes = {p["id"]: p for p in scheduled}
    if {r["probe_id"] for r in plain} != probes.keys() or not len(plain) == len(probes) == len(scheduled):
        raise PairedProbeError("plain and open probe ids differ at paired checkpoint")
    single_ask = getattr(run.args, "single_ask", False)
    results = []
    for original in plain:
        row = dict(original, arm=run.arm["name"], arm_kind=run.arm["kind"], store_backed=True, clone_id=None,
                   tool_calls_batch=0, tokens_read_back_batch=0, answer_wall_s_batch=None, runaway_guard_hit=False,
                   attribution="probe", second_pass={"asked": False})
        if single_ask:
            row.pop("unscored_reason", None)
        if single_ask or R.is_abstain(row["answer"]):
            pid = row["probe_id"]
            question = probes[pid]["text"]
            probe_reader = type(reader)(((pid, question, str(row["gold"] or "")),)) if run.args.reader == "oracle" else reader
            read_paired_probe(run, probe_reader, view, src, row, question, schemas, guidance)
        results.append(row)
    if single_ask:
        clones = [clone for row in results for clone in row["clone_databases"]]
        largest = max((clone["size_bytes"] for clone in clones), default=0)
        print(f"  {run.arm['name']} probe clones: largest {largest} bytes, "
              f"kept {sum(clone['kept'] for clone in clones)}, "
              f"cleanup failures {sum('cleanup_error' in clone for clone in clones)}")
    return results


def probe(run: Run, view: list[dict], reader, is_store: bool, src=None) -> list[dict]:
    src_db, src_home, out = (src["db"], src["home"], src["dir"]) if src else (run.db, run.home, run.dir)
    blocks = sum(len(SUMMARY_RE.findall(m["content"] if isinstance(m.get("content"), str) else json.dumps(m.get("content"))))
                 for m in view)  # S7 D7: summary blocks in the reader request (the view it is sent)
    fact_rows = deep.facts_at(run.sdir, src["row"]) if src and "checkpoint" in src else None
    facts = {f["id"]: f for f in (fact_rows if fact_rows is not None else jload(run.sdir / "facts.json"))}
    traps = {t["id"]: t for t in jload(run.sdir / "traps.json")}

    def probe_gold(p):
        pid = p["id"]
        return p.get("gold") or p.get("answer") or (facts.get(pid) or {}).get("answer") or (traps.get(pid) or {}).get("answer")

    def answered(a):  # as score_s reads it: any value except None or a blank string
        return a is not None and (not isinstance(a, str) or bool(a.strip()))

    receipts = {r["id"]: r for r in run.receipts_out}
    is_open = run.arm["open"]
    oracle = getattr(run.args, "reader", None) == "oracle"
    paired = getattr(run.args, "paired_views", False)
    schemas = [s for s in run.m.engine.LCMEngine.get_tool_schemas(run.engine) if s.get("name") in R.PUBLIC_TOOLS] \
        if is_open else None
    override = getattr(run.args, "guidance_views", {}).get(run.arm["name"])
    guidance = ""
    if is_open:
        guidance = run.m.guidance.get_recall_policy() if override is None else override
        settings = dict(offered_tools=[s["name"] for s in schemas],
                        guidance=dict(source="product recall policy" if override is None else "file",
                                      sha256=hashlib.sha256(guidance.encode("utf-8")).hexdigest(),
                                      characters=len(guidance)))
        if not hasattr(run, "open_reader_settings"):
            run.open_reader_settings = {}
        if settings != run.open_reader_settings.setdefault(run.arm["name"], settings):
            raise ValueError("open reader settings changed between checkpoints")
    window = R.READER_WINDOW.get(run.args.reader) if run.arm["name"] == "C0" else None
    (out / "answers").mkdir(exist_ok=True)
    results = []
    batches = batches_for(run.sdir, src["checkpoint"]) if src and "checkpoint" in src else batches_for(run.sdir)
    batches = batches[: run.args.batches or None]
    if paired and is_open:
        return paired_tool_rows(run, reader, view, src, batches, schemas, guidance)
    clone_options = {"frozen": True} if src and getattr(run.args, "single_ask", False) else {}
    tools_used = {}
    for b in batches:  # failed batches append one fresh re-read at this same checkpoint
        suffix = ".reread" if b.get("reread") else ""
        prompt = b["text"] + "\n" + "\n".join(f"{p['id']}: {p['text']}" for p in b["probes"])
        unavailable = False
        if window is not None:
            ctx_tokens = run.ntok([run.sysmsg, *view, {"role": "user", "content": prompt}])
            unavailable = ctx_tokens + R.ANSWER_RESERVE > window
        batch_reader = reader
        if oracle:
            batch_reader = type(reader)(tuple((p["id"], p["text"], str(probe_gold(p) or ""))
                                              for p in b["probes"]))
        clone_id = clone_info = answers = err = tools_engine = None
        meta, attempts, reads, starved = {}, [], 0, set()
        if unavailable:
            err = f"UNAVAILABLE: C0 context {ctx_tokens} tokens + reserve > {run.args.reader} window"
        else:
            try:
                if is_store:  # a fresh clone per batch (db backup + payload dir), opened as an engine
                    clone_id = f"clones/{b['id']}{suffix}"
                    cdb, chome = clone_store(src_db, src_home, out / clone_id, **clone_options)
                    apply_env(run.arm["env"], chome, cdb)
                    sid = src.get("sid", run.sid) if src else run.sid
                    conversation_id = (src["sids"] if src else run.sids)[0]
                    tools_engine = new_engine(run.m, chome, sid, run.args.context_length, conversation_id=conversation_id)
                    st = tools_engine.get_status()
                    clone_info = {"store_messages": st.get("store_messages"), "dag_nodes": st.get("dag_nodes")}
                answers, cap_hit = {}, False

                for attempt in range(1 if b.get("reread") else 2):  # the cap retry shares the one re-read budget
                    reads += 1
                    extra = {"tool_budget": R.RUNAWAY_GUARD - tools_used.get(b["id"], 0)} if is_open else {}
                    if oracle and is_open:
                        extra["capture_tool_results"] = True
                    got, meta = R.answer(batch_reader, run.system, view, prompt, tools_engine if is_open else None,
                                         schemas, guidance, run.m.tokens.count_tokens, **extra)
                    if is_open:
                        tools_used[b["id"]] = tools_used.get(b["id"], 0) + meta.get("tool_calls", 0)
                    attempts.append(dict(meta))
                    if got is None:
                        raise ValueError("unparseable reader answer")
                    for pid, a in (got or {}).items():
                        if not answered(answers.get(pid)):
                            answers[pid] = a
                            if paired and extra.get("tool_budget") == 0 and answered(a):
                                starved.add(pid)
                    capped = ((meta.get("reader_calls") or [meta.get("usage")])[-1] or {}).get("completion_tokens", 0) >= 8192
                    complete = all(answered(answers.get(p["id"])) for p in b["probes"])
                    cap_hit = cap_hit or capped
                    if not capped or complete:
                        break
                if cap_hit and not complete:  # probes still unanswered after a cap: truncated, never lost
                    err = "READER_TRUNCATED: completion cap 8192 reached"
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"[:400]
                if is_open and hasattr(exc, "answer_meta"):
                    attempts.append(dict(exc.answer_meta, error=err))
                    tools_used[b["id"]] = tools_used.get(b["id"], 0) + exc.answer_meta["tool_calls"]
                elif hasattr(exc, "reader_calls"):
                    attempts.append(dict(error=err, reader_calls=exc.reader_calls))
            finally:
                if tools_engine is not None:
                    tools_engine.shutdown()
        meta["attempts"] = attempts
        meta["reader_calls"] = [c for a in attempts for c in a.get("reader_calls") or []]
        meta.update({k: sum(a.get(k) or 0 for a in attempts) for k in ("tool_calls", "tokens_read_back", "wall_s")
                     if any(a.get(k) is not None for a in attempts)})
        if is_open:
            meta["runaway_guard_hit"] = any(a.get("runaway_guard_hit") for a in attempts)
        run.reader_calls.append({"batch": b["id"], "calls": meta.get("reader_calls"), "reread_rows": len(b["probes"]) if b.get("reread") or reads > 1 else 0})
        (out / "answers" / f"{b['id']}{suffix}.json").write_text(json.dumps(
            {"batch": b["id"], "prompt_chars": len(prompt), "clone": clone_info, "error": err, **meta}, indent=1))
        print(f"  batch {b['id']}: {'ERROR ' + err if err else 'answered ' + str(len(answers or {}))} "
              f"wall {meta.get('wall_s')}s calls {meta.get('tool_calls', 0)}", flush=True)
        if err and not unavailable and not b.get("reread") and reads < 2:
            batches.append(dict(b, reread=True))
            continue
        for p in b["probes"]:
            f, rc, ans = facts.get(p["id"]) or {}, receipts.get(p["id"]), (answers or {}).get(p["id"])
            row_error = None if paired and answered(ans) else err
            results.append({
                "schema": "s2-result-v1", "kind": "probe", "probe_id": p["id"], "probe_kind": p["kind"],
                "expect": p["expect"], "gold": probe_gold(p),
                **{k: p[k] for k in ("checkpoint_id", "schedule", "compaction_horizon") if k in p},
                "actual_compactions": actual_horizon(() if run.arm.get("kind") == "control" else run.events,
                    p.get("row_index", f.get("row_index")),
                    src["row"] if src else len(run.rows)-1) if p.get("row_index", f.get("row_index")) is not None else None,
                **{k: f.get(k) for k in ("stale", "placement", "row_role")}, "fact_class": f.get("class"),
                "answer": ans, "answered": ans is not None, "timed_out": bool(row_error and "timeout" in row_error.lower()),
                "error": row_error, "status": "UNAVAILABLE" if unavailable else ("ERROR" if row_error else "OK"),
                **({"unscored_reason": "tool budget spent"} if p["id"] in starved else {}),
                "reader_rereads": int(bool(b.get("reread") or reads > 1)),
                "arm": run.arm["name"], "arm_kind": run.arm["kind"], "seed": run.seed, "run": run.args.run,
                "run_id": run.run_id, "lane": run.args.lane, "reader": run.args.reader,
                "reader_readback": dict(reader.readback), "batch_id": b["id"], "clone_id": clone_id,
                "store_backed": is_store, "receipt": None if not rc else
                {"kind": rc["kind"], "status": rc["status"] if is_store else "NO STORE"},
                "tool_calls_batch": meta.get("tool_calls", 0), "tokens_read_back_batch": meta.get("tokens_read_back", 0),
                "answer_wall_s_batch": meta.get("wall_s"), "runaway_guard_hit": meta.get("runaway_guard_hit", False),
                "attribution": "batch" if is_open else None, "context_format": meta.get("context_format"),
                "checkpoint_row": src["row"] if src else None, "summary_blocks": blocks,
                "timing_label": run.timing_label})
    if paired and src and is_store:
        run.plain_results[src["row"]] = results
    return results

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arm", required=True, help="arm name ('ALL' with --dry-run)")
    ap.add_argument("--seed", required=True, help="1|2|3|smoke-1")
    ap.add_argument("--run", default="1", help="run id (1|2, or a labelled id such as smoke-m-1)")
    ap.add_argument("--lane", default="glm", help=seam.SUMMARY_LANES)
    ap.add_argument("--reader", choices=("astra-low", "sol-low", "glm", "fake", "oracle"), default="glm")
    ap.add_argument("--slice", type=int, default=None, help="stop after this turn (smoke: 10)")
    ap.add_argument("--checkpoint", default="auto", help="auto (r4 F1 decision checkpoint) | <tokens>")
    ap.add_argument("--turn-end-notify", action="store_true",
                    help="call engine.note_turn_complete() at each user-turn end (live-host hold semantics; P0 cell)")
    ap.add_argument("--fault-hang", choices=("T", "P"), help="1096-H: one hang (T) or two-turn hang episode (P)")
    ap.add_argument("--checkpoints", default=None, help="manifest ids or lifecycle for v4; comma-separated rows for v3")
    ap.add_argument("--paired-views", action="store_true", help="read the Track S views from one paired arm replay")
    ap.add_argument("--no-controls", action="store_true", help="skip C0 and C1 in paired mode")
    ap.add_argument("--single-ask", action="store_true", help="ask every open-view probe once at row 304")
    ap.add_argument("--exact-call-view", action="store_true", help="add an open view with exact lcm_expand calls")
    ap.add_argument("--guidance-views-stdin", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--context-length", type=int, default=DEFAULT_CTX)
    ap.add_argument("--fixed-load-tokens", type=int, default=0,
                    help="fixed tokens added to the host prompt figure used by compaction (default: 0)")
    ap.add_argument("--batches", type=int, default=0, help="answer only the first N batches (0 = all)")
    ap.add_argument("--dry-run", action="store_true", help="print effective config per arm; no model calls")
    ap.add_argument("--full-stream", action="store_true", help="D5-A: replay every transcript row (--slice still applies); "
                    "timing population only: no checkpoint snapshots, no probes, no store copies")
    ap.add_argument("--seed-db", default=None, help="D5-A: copy this snapshot lcm.db (backup API, mode=ro source) into the "
                    "run's store before the engine starts; needs --full-stream")
    ap.add_argument("--prefix60k", action="store_true", help="S6 A3: replay to the frozen prefix60k row, the arm's "
                    "own compaction fires once there (LCM_ABSOLUTE_THRESHOLD_TOKENS = view tokens at that gate); no probes")
    ap.add_argument("--new-at", metavar="ROW1,ROW2", help="start new sessions before these 0-based user rows")
    args = ap.parse_args()
    if args.exact_call_view and not args.single_ask:
        ap.error("--exact-call-view requires --single-ask")
    if args.single_ask:
        if not args.paired_views:
            ap.error("--single-ask requires --paired-views")
        if args.batches:
            ap.error("--single-ask requires all probe batches")
        if args.guidance_views_stdin:
            ap.error("--single-ask uses the product recall policy")
        if args.reader not in ("sol-low", "fake", "oracle"):
            ap.error("--single-ask requires sol-low or an offline fixture reader")
        args.checkpoints = "304"
        if args.reader == "sol-low":
            os.environ["S2_READER_EFFORT"] = "low"
    lane_options = {"default_effort": "low"} if args.paired_views else {}
    try:
        summary_route = seam.lane_route(args.lane, **lane_options)
    except ValueError as exc:
        ap.error(str(exc))
    if args.reader == "sol-low":
        R.SolLowReader.requested_effort()  # refuse invalid reader effort before any replay
        if args.paired_views:
            R.SolLowReader.requested_effort(second_pass=True)
    if args.reader == "oracle" and (args.lane != "fake" or not args.paired_views):
        ap.error("the oracle is for --paired-views with --lane fake only")
    if args.no_controls and not args.paired_views:
        ap.error("--no-controls requires --paired-views")
    if args.paired_views and (args.arm not in A.PAIRED_ARMS or not args.checkpoints or
                              any((args.new_at, args.dry_run, args.prefix60k, args.full_stream))):
        ap.error("--paired-views requires a fleet-rc3 or deep arm, checkpoints, and a single-session replay")
    args.guidance_views = {}
    if args.guidance_views_stdin:
        if not args.paired_views:
            ap.error("--guidance-views-stdin requires --paired-views")
        try:
            args.guidance_views = json.load(sys.stdin.buffer)
        except (ValueError, UnicodeError) as exc:
            ap.error(f"invalid guidance views: {exc}")
        name_pattern = re.escape(f"{args.arm}-open") + r"@[A-Za-z0-9_-]+"
        if not isinstance(args.guidance_views, dict) or any(
                not re.fullmatch(name_pattern, name)
                or not (text is None or isinstance(text, str) and len(text) <= 16_000)
                for name, text in args.guidance_views.items()):
            ap.error("invalid guidance view names or texts")
    if args.fixed_load_tokens < 0:
        ap.error("--fixed-load-tokens must be non-negative")
    if args.new_at is not None and (args.seed_db or args.prefix60k):
        ap.error("--new-at cannot be combined with --seed-db or --prefix60k")
    seam.set_fault(args.fault_hang)
    if args.seed_db and not args.full_stream or args.full_stream and (args.checkpoints or args.prefix60k):
        raise SystemExit("--seed-db needs --full-stream; --full-stream excludes --checkpoints and --prefix60k")
    NO_VOYAGE[0] = args.lane == "fake" or args.dry_run
    arm = A.resolve(args.arm) if args.arm != "ALL" else None
    sdir = MATERIAL / ("smoke-seed-1" if args.seed == "smoke-1" else f"seed-{args.seed}")
    rows, man, stop = select_rows(sdir, args.checkpoint, args.slice)
    if args.checkpoints:  # the replay runs to the last checkpoint row (row 304 = the end of the seed material)
        stop = max(c["row_index"] for c in CP.select(sdir, args.checkpoints))
        rows = jlines(sdir / "transcript.jsonl")[:stop + 1]
    if args.prefix60k:  # the frozen row (prefix60k.py); never recomputed here
        stop = jload(sdir / "prefix60k.json")["freeze_row_index"]
        rows = jlines(sdir / "transcript.jsonl")[:stop + 1]
    if args.full_stream:  # every transcript row up to the slice; no checkpoint rows, so no snapshot copies
        rows = jlines(sdir / "transcript.jsonl")
        stop = len(rows) - 1 if args.slice is None else max(i for i, r in enumerate(rows) if r["turn"] <= args.slice)
        rows = rows[:stop + 1]
    if args.new_at is not None:
        if arm and arm["kind"] == "control":
            ap.error(f"--new-at is not supported for control arm {arm['name']}")
        try:
            args.new_at = sessions.validate_boundaries(args.new_at, rows)
        except ValueError as exc:
            ap.error(str(exc))
    m = seam.load_engine(arm, allow_bench_edits=True) if args.paired_views else seam.load_engine(arm)
    if args.paired_views and args.lane == "fake":
        m.tokens._encoder_ready = True  # Offline char estimates, as in the v3 material generator.
    if args.dry_run:
        return dry_run(m, args, rows, stop, ap.error)
    arm, seed = A.resolve(args.arm), ("smoke-1" if args.seed == "smoke-1" else f"seed-{args.seed}")
    if not NO_VOYAGE[0] and EMBED_ON(arm["env"]) and not (A.SECRET_ENV or os.environ.get("VOYAGE_API_KEY")):
        raise SystemExit("ENVIRONMENT_BLOCKED: the arm turns embeddings on but no VOYAGE_API_KEY is set")
    run_dir = RUNS / arm["name"] / seed / str(args.run)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise SystemExit(f"refusing to reuse {run_dir} (fresh store per run)")
    run_dir.mkdir(parents=True, exist_ok=True)
    summary = {"arm": arm, "seed": seed, "run": args.run, "lane": args.lane, "reader": args.reader,
               "worktree": str(seam.WORKTREE), "worktree_head": seam.PINNED, "context_length": args.context_length,
               "stop_row_index": stop, "slice": args.slice, "checkpoint": args.checkpoint, "late_corrected_value_checkpoint": CP.late_checkpoint(sdir),
               **({"fleet_keys_excluded": {}, "harness_overrides": {}} if A.is_env_file_arm(arm["name"]) else
                  {"fleet_keys_excluded": A.FLEET_EXCLUDED, "harness_overrides": A.HARNESS_OVERRIDES}), "started": time.time(),
               "material_sha256": hashlib.sha256((sdir / "material.manifest.json").read_bytes()).hexdigest(),
               "population": "prefix60k" if args.prefix60k else "full-stream"}
    if args.paired_views or ":" in args.lane or args.arm.removesuffix("-open") in A.DEEP_ARMS:
        summary["summary_route"] = summary_route
    if args.fixed_load_tokens:
        summary["fixed_load_tokens"] = args.fixed_load_tokens
    if args.new_at:
        summary["session_boundaries"] = []
    if arm["unsupported"]:
        summary.update(status="UNSUPPORTED", reason=arm["unsupported"])
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
        return print(f"{arm['name']}: UNSUPPORTED - {arm['unsupported']}")
    run, is_store = Run(m, arm, seed, args, sdir, rows, man, run_dir), arm["kind"] != "control"
    if args.new_at:
        apply_env(arm["env"], run.home, run.db, create_home=False)
        config = m.config.LCMConfig.from_env()
        sessions.require_retain_depth(config, ap.error)
        run.home.mkdir(exist_ok=True)
        summary["session_boundaries"] = run.session_boundaries
    handler = logging.FileHandler(run_dir / "engine.log")
    logging.getLogger("hermes_lcm").addHandler(handler)
    logging.getLogger("hermes_lcm").addHandler(SKIPS)
    logging.getLogger("hermes_lcm").addHandler(PRESSURE_YIELDS)
    logging.getLogger("hermes_lcm").setLevel(logging.INFO)
    summary["session_id"] = run.sid
    if args.seed_db:  # before the engine exists; the material then runs as a new session in that store
        summary["seed_db"] = seed_store(Path(args.seed_db), run.db, run.sid)
        (run_dir / "seed.json").write_text(json.dumps(summary["seed_db"], indent=1))
    if not args.new_at:
        apply_env(arm["env"], run.home, run.db)
        config = m.config.LCMConfig.from_env()
    summary["effective_lcm_env"] = {k: v for k, v in sorted(os.environ.items()) if k.startswith("LCM_")}
    summary["voyage_key_present"] = bool(os.environ.get("VOYAGE_API_KEY"))
    (run_dir / "config.json").write_text(json.dumps({**config_dict(config),
                                                     "harness_overrides": summary["harness_overrides"]}, indent=1, sort_keys=True))
    summary["tokenizer"] = "tiktoken" if m.tokens._get_encoder() is not None else "char-estimate"
    isolation = {}
    if is_store:
        seam.set_lane(args.lane, run_dir / "lane-scratch", **lane_options)
        run.engine = new_engine(m, run.home, run.sid, args.context_length)
        summary.update(threshold_tokens=run.engine.threshold_tokens, threshold_percent=run.engine.threshold_tokens / args.context_length,
                       tail_mode="lcm-fresh-tail", timeout_s=replay_timeout(man["decision_checkpoint"]["tokens"]))
        t0 = time.monotonic()
        view = run.replay()
        if args.fault_hang:
            summary["fault_hang"] = seam.fault_receipt()
        summary["replay_wall_s"] = round(time.monotonic() - t0, 2)
        summary["admission"] = run.receipts()
        run.engine.shutdown()
        isolation["db_sha256_before_probes"] = None if args.full_stream else sha(run.db)
    else:
        view = control_view(arm, rows)
    run.engine = schema_engine(m)  # closed; only for the tool-schema lookup
    summary.update(gates=run.gates, events=run.events, receipts=run.receipts_out,
                   final_context={"rows": len(view), "tokens": run.ntok([run.sysmsg] + view)},
                   final_continuity=continuity(man, run.system, view))
    (run_dir / "assembled_context.json").write_text(json.dumps({"system": run.system, "view": view}))
    if args.prefix60k or args.full_stream:  # a timing population only: no probes
        summary.update(status="DONE", finished=time.time(), prefix60k=getattr(run, "p60", None))
        summary.update(summary_tokens=summary_tokens(run, view),  # untimed
                       prompt_tokens=summary["final_context"]["tokens"] + args.fixed_load_tokens)
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
        return print(f"wrote {run_dir}/summary.json ({len(run.events)} event(s), no probes)")
    if run.snaps:
        for cp in run.snaps:
            cp["summary_tokens"] = summary_tokens(run, cp["view"])
    else:
        summary.update(summary_tokens=summary_tokens(run, view),
                       prompt_tokens=summary["final_context"]["tokens"] + args.fixed_load_tokens)
    reader = R.GLMReader() if args.reader == "glm" else None
    if args.reader in ("fake", "oracle"):
        from s2lib.fakes import OracleReader, Reader
        reader = OracleReader() if args.reader == "oracle" else Reader()
    elif reader is None:
        reader = (R.SolLowReader if args.reader == "sol-low" else R.AstraLowReader)(run_dir / "reader-scratch")

    second_reader = reader
    paired = getattr(args, "paired_views", False)  # callers that build args by hand may omit it
    if paired and args.reader == "sol-low":
        second_reader = R.SolLowReader(run_dir / "second-pass-reader-scratch", second_pass=True)
    paired_readbacks = {}

    def write_checkpoint(cp, store_backed, checkpoint_reader, view_arm=None, *, exact_call=False):
        """Write one scorer input from a frozen checkpoint, with an isolation receipt."""
        out, cp_view = cp["dir"], cp["view"]
        out.mkdir(parents=True, exist_ok=True)
        run.receipts_out = cp["receipts"] if store_backed else []
        sha0 = sha(cp["db"])
        error = None
        rewrite_receipt = None
        if exact_call:
            try:
                cp_view, rewrite_receipt = expand_call.rewrite(cp_view)
            except ValueError as exc:
                error = f"exact-call rewrite failed: {exc}"
        if store_backed and man.get("material_version") == "track-s-v3" and (paired or arm["base"] in A.DEEP_ARMS):
            if "coverage" not in cp:
                try:  # a coverage fault is recorded, never fatal to the run
                    coverage, frozen = frozen_coverage(run, cp, jload(sdir / "facts.json"), immutable=args.single_ask)
                    (out / "frozen-summaries.json").write_text(json.dumps(frozen, indent=1))
                except Exception as exc:  # noqa: BLE001
                    coverage = {"error": f"{type(exc).__name__}: {exc}"[:400], "nodes": [], "facts": []}
                cp["coverage"] = coverage
            (out / "coverage.json").write_text(json.dumps(cp["coverage"], indent=1))
        res = []
        if error is None:
            try:
                res = probe(run, cp_view, checkpoint_reader, store_backed, cp)
            except PairedProbeError as exc:
                error = str(exc)
        sha1 = sha(cp["db"])
        readback = dict(checkpoint_reader.readback)
        status = "DONE" if not error and sha0 == sha1 and readback.get("pin_ok", True) else "FAILED"
        evs = run.events[:cp["n_events"]] if store_backed else []
        (out / "continuity").mkdir(exist_ok=True)
        for e in evs:
            shutil.copy2(run_dir / "continuity" / f"event-{e['event']}.json", out / "continuity")
        if not exact_call or rewrite_receipt is not None:
            (out / "assembled_context.json").write_text(json.dumps({"system": run.system, "view": cp_view}))
        (out / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in res))
        view_tokens = run.ntok([run.sysmsg] + cp_view)
        prompt_tokens = view_tokens + summary.get("fixed_load_tokens", 0)
        boundaries = ([b for b in run.session_boundaries if b["row_index"] <= cp["row"]]
                      if getattr(args, "new_at", None) else None)
        store_summaries = 0
        if store_backed:
            cp_sids = cp.get("sids") or (run.sid,)
            cp_slots = ", ".join("?" * len(cp_sids))
            open_source = snapshot_db_ro if args.single_ask else db_ro
            with closing(open_source(cp["db"])) as conn:
                store_summaries = conn.execute(
                    f"SELECT COUNT(*) FROM summary_nodes WHERE session_id IN ({cp_slots})", cp_sids).fetchone()[0]
        checkpoint_id = cp.get("checkpoint", {}).get("id")
        checkpoint_arm = view_arm if view_arm is not None else summary.get("arm", {})
        reader_settings = getattr(run, "open_reader_settings", {}).get(checkpoint_arm.get("name"), {})
        if second_reader is not reader and store_backed:
            paired_readbacks.setdefault(cp["row"], {})[checkpoint_arm["name"]] = readback
        (out / "summary.json").write_text(json.dumps({**summary, "stop_row_index": cp["row"], "checkpoint": cp["row"],
            **({"arm": view_arm} if view_arm is not None else {}),
            **reader_settings,
            **({"session_boundaries": boundaries} if boundaries is not None else {}),
            **({"checkpoint_id": checkpoint_id} if isinstance(checkpoint_id, str) else {}),
            "events": evs, "receipts": run.receipts_out, "admission": cp["admission"] if store_backed else {},
            "reader_calls": run.reader_calls, "final_context": {"rows": len(cp_view), "tokens": view_tokens},
            "summary_blocks": res[0]["summary_blocks"] if res else None,
            **({"summary_tokens": cp["summary_tokens"] if store_backed else 0, "prompt_tokens": prompt_tokens}
               if "summary_tokens" in cp else {}),
            "store_summaries": store_summaries,
            "final_continuity": continuity(man, run.system, cp_view), "reader_readback": readback, "status": status,
            **({"error": error} if error else {}),
            **({"rewrite": rewrite_receipt} if rewrite_receipt is not None else {}),
            "isolation": {"snapshot_sha256_before_probes": sha0, "snapshot_sha256_after_probes": sha1},
            "finished": time.time()}, indent=1, default=str))
        print(f"wrote {out} ({len(res)} rows)", flush=True)
        return status

    paired_arms = []
    if getattr(args, "paired_views", False):
        controls = () if args.no_controls else tuple(A.CONTROLS)
        for name in (*controls, f"{arm['name']}-open"):
            view_arm = A.resolve(name)
            if view_arm["open"] and args.guidance_views:
                paired_arms.extend(dict(view_arm, name=variant) for variant in args.guidance_views)
            else:
                paired_arms.append(view_arm)
                if view_arm["open"] and args.exact_call_view:
                    paired_arms.append(dict(view_arm, name=f"{name}@exactcall"))
    for cp in run.snaps if is_store else ():  # S7 D1: one scorer-shaped directory per checkpoint
        run.reader_calls = []
        if write_checkpoint(cp, is_store, reader) == "FAILED":
            summary["status"] = "FAILED"
        if args.single_ask:
            write_store_manifest(cp, summary)
        for view_arm in paired_arms:
            run.arm = view_arm
            store_backed = view_arm["open"]
            cp_view = cp["view"] if store_backed else control_view(view_arm, rows[:cp["row"] + 1])
            source = dict(cp, dir=run_dir / "views" / view_arm["name"] / cp["dir"].name, view=cp_view)
            run.reader_calls = []
            exact_call = args.exact_call_view and view_arm["name"] == f"{arm['name']}-open@exactcall"
            if write_checkpoint(source, store_backed, second_reader if store_backed else reader,
                                view_arm=view_arm, exact_call=exact_call) == "FAILED":
                summary["status"] = "FAILED"
        if paired_arms:
            run.arm = arm
    if run.snaps:
        if paired_readbacks:
            summary["reader_readbacks"] = paired_readbacks
        open_settings = getattr(run, "open_reader_settings", {})
        if getattr(args, "guidance_views", {}) or args.single_ask:
            summary["open_reader_settings"] = open_settings
        else:
            summary.update(next(iter(open_settings.values()), {}))
        if fixed_load_tokens := summary.get("fixed_load_tokens"):
            summary["prompt_tokens"] = summary["final_context"]["tokens"] + fixed_load_tokens
        summary.setdefault("status", "DONE")
        summary.update(finished=time.time(), checkpoints=[c.get("checkpoint", {"id": c["row"]})["id"] for c in run.snaps])
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
        return 1 if summary["status"] == "FAILED" else 0
    results = probe(run, view, reader, is_store)
    summary.update(next(iter(getattr(run, "open_reader_settings", {}).values()), {}))
    isolation["db_sha256_after_probes"] = sha(run.db)
    summary.update(reader_readback=reader.readback, isolation=isolation, status="DONE", finished=time.time())
    if (is_store and isolation["db_sha256_before_probes"] != isolation["db_sha256_after_probes"]
            or not reader.readback.get("pin_ok", True)):
        summary["status"] = "FAILED"
    (run_dir / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(f"wrote {run_dir}/results.jsonl ({len(results)} rows), summary.json, config.json")
    return 1 if summary["status"] == "FAILED" else 0

def dry_run(m, args, rows, stop, error):
    out_dir = TS / "s2" / "dry-run"
    out_dir.mkdir(exist_ok=True)
    defaults = config_dict(m.config.LCMConfig())  # the printed line = every value the arm moves off the default
    sysmsg = {"role": "system", "content": "\n".join(r["content"] for r in rows if r["role"] == "system")}
    view = [to_msg(r) for r in rows if r["role"] != "system"]
    fixed_load = f"; fixed_load_tokens={args.fixed_load_tokens}" if args.fixed_load_tokens else ""
    print(f"dry run: seed {args.seed}, rows 0..{stop} ({len(rows)} rows, "
          f"{m.tokens.count_messages_tokens([sysmsg] + view)} tokens incl. system), "
          f"context_length {args.context_length}{fixed_load}; no model calls")
    for name in A.all_arms() if args.arm == "ALL" else [args.arm]:
        arm = A.resolve(name)
        if arm["unsupported"]:
            print(f"{name:26s} UNSUPPORTED: {arm['unsupported']}")
            (out_dir / f"{name}.config.json").write_text(json.dumps({"status": "UNSUPPORTED",
                                                                     "reason": arm["unsupported"]}, indent=1))
            continue
        tmp = Path(tempfile.mkdtemp(prefix="s2-dry-"))  # $TMPDIR, deleted below
        try:
            apply_env(arm["env"], tmp / "hermes-home", tmp / "lcm.db")
            config = m.config.LCMConfig.from_env()
            if args.new_at:
                sessions.require_retain_depth(config, error)
            cfg = config_dict(config)
            if A.is_env_file_arm(name):  # D5-A: the effective env must be the file's LCM_* set plus the harness keys only
                lcm = {k: v for k, v in sorted(os.environ.items()) if k.startswith("LCM_")}
                same = {k: v for k, v in lcm.items() if k not in A.HARNESS_KEYS} == arm["env"] and set(A.HARNESS_KEYS) <= set(lcm)
                print(f"{name}: effective LCM_* env ({len(lcm)} keys) == env file LCM_* set ({len(arm['env'])}) + harness keys "
                      f"{' '.join(A.HARNESS_KEYS)}: {same}; ignored file keys: {arm['env_file']['ignored_keys']}; "
                      f"env file sha256 {arm['env_file']['sha256']}; VOYAGE_API_KEY set: {bool(os.environ.get('VOYAGE_API_KEY'))}")
                print("".join(f"  {k}={v}{'  (harness)' if k in A.HARNESS_KEYS else ''}\n" for k, v in lcm.items()), end="")
            e = new_engine(m, tmp / "hermes-home", "dry", args.context_length)
            thr = e.threshold_tokens
            e.shutdown()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        cfg.pop("database_path", None)
        eff = {"threshold_tokens": thr, **{k: v for k, v in cfg.items() if v != defaults.get(k)}}
        if arm["kind"] == "control":
            t = m.tokens.count_messages_tokens([sysmsg] + (view if name == "C0" else view[-24:]))
            eff = {"control": arm["note"], "context_tokens": t,
                   **{f"available_{r}": t + R.ANSWER_RESERVE <= w for r, w in R.READER_WINDOW.items()}}
        (out_dir / f"{name}.config.json").write_text(json.dumps(
            {"arm": arm["note"], "effective": eff, "full_config": cfg}, indent=1, sort_keys=True))
        print(f"{name:26s} " + " ".join(f"{k}={v}" for k, v in eff.items()))
    if not A.is_env_file_arm(args.arm):  # the env-file arm carries no fleet value and no harness override
        print(f"fleet keys excluded: {json.dumps(A.FLEET_EXCLUDED)}")

if __name__ == "__main__":
    raise SystemExit(main())
