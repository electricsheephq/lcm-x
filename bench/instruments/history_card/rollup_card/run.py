"""Run the generated card. Only the operator invokes the live stages."""
import argparse
import fcntl
import hashlib
import json
import math
import os
import pwd
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from collections import Counter, defaultdict
from contextlib import ExitStack, closing, contextmanager
from datetime import date, datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from bench.instruments.compaction_probe.track_s.s2.s2lib import c1_budget, reader, seam

from . import history, score

ROOT = Path(__file__).resolve().parents[4]
SCOPE = "generated-project"
ROUTE = "codex:gpt-6.1-sol:low"
STAGES = ("generate", "summarise", "check", "build", "read")
ARMS = ("off", "on")
CAP = 2000
LIVE_STAGES = ("summarise", "build", "read")
SUMMARY_TIMEOUT_MS = 600_000
CONTEXT_FLAGS = tuple(flag for name in ("include_environment_context", "include_permissions_instructions",
                      "include_apps_instructions", "skills.include_instructions", "features.apps")
                      for flag in ("-c", f"{name}=false"))
AUTH_FAILURE = re.compile(r"\b(?:401|403|unauthorized|authentication failed|invalid (?:api key|token)|"
                          r"(?:not|must be) logged in|not authenticated|authentication required|failed to authenticate|"
                          r"(?:sign|log)[ -]?in (?:required|failed|again)|please (?:sign|log)[ -]?in|"
                          r"missing (?:credentials|authentication)|failed to refresh (?:access )?token|"
                          r"token (?:has )?expired)\b", re.I)


class StageStop(BaseException):
    """Instrument failures must escape the product's Exception fallbacks."""


class RetryableCall(Exception):
    """The process timed out or exited unsuccessfully; retry the identical request."""


def load(path):
    return json.loads(path.read_text())


def save(path, data):
    staging = path.with_suffix(".pending")
    with staging.open("w") as stream:
        json.dump(data, stream, sort_keys=True, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    staging.replace(path)


def git(*args):
    return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=ROOT, text=True).strip()


def card_hash():
    folder = Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted([*folder.glob("*.py"), folder / "README.md", *folder.glob("tests/*.py")]):
        digest.update(path.relative_to(folder).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def counter_identity():
    from hermes_lcm import tokens

    tokens._get_encoder()
    status = tokens.token_counter_status()
    if status["state"] not in ("ready", "unavailable"):
        raise StageStop("token counter has not settled; no mixed counters within a stage")
    return status


def identity(root):
    sha = git("rev-parse", "HEAD")
    if git("status", "--porcelain", "--untracked-files=normal"):
        raise StageStop("dirty worktree; a clean checkout is required")
    receipt = root / "run.json"
    expected = dict(commit=sha, route=ROUTE, card_sha256=card_hash(), python=sys.version,
                    token_counter=counter_identity())
    if receipt.exists() and load(receipt) != expected:
        raise StageStop("run identity changed (commit, card, Python or token counter)")
    if not receipt.exists():
        save(receipt, expected)
    return sha


def require_pilot(root):
    path = root / "pilot-score.json"
    if not path.exists():
        raise StageStop("pilot gate must pass before measured stages")
    pilot = load(path)
    if pilot["verdict"] != "PASS" or pilot.get("identity") != load(root / "run.json"):
        raise StageStop("passing pilot at the same run identity required")


def require_codex_home():
    value = os.environ.get("CODEX_HOME")
    homes = {Path.home().resolve(), Path(pwd.getpwuid(os.getuid()).pw_dir).resolve()}
    defaults = homes | {(home / ".codex").resolve() for home in homes}
    if not value or Path(value).resolve() in defaults or not Path(value).is_dir():
        raise StageStop("set CODEX_HOME to an existing isolated Codex home")
    try:
        with (Path(value) / "config.toml").open("rb") as stream:
            config = tomllib.load(stream)
    except FileNotFoundError:
        return
    except (OSError, ValueError):
        raise StageStop("cannot read Codex home config.toml") from None
    settings = config.keys() - {"cli_auth_credentials_store", "shell_environment_policy"}
    if settings:
        raise StageStop("the Codex home has settings of its own: " + ", ".join(sorted(settings)))


def prompt_input(work):
    require_codex_home()
    try:
        probe = subprocess.run(["codex", "debug", "prompt-input", *CONTEXT_FLAGS,
                                "-c", 'model="gpt-6.1-sol"', "-c", 'model_reasoning_effort="low"'], cwd=work,
                               capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        raise StageStop("Codex prompt-input probe failed") from None
    if probe.returncode or not probe.stdout.strip():
        raise StageStop("Codex prompt-input probe failed")
    text = probe.stdout
    now = date.today()
    month = rf"(?:{now:%B}|{now:%b})\.?"
    forbidden = (r"current_date|time[_ -]?zone|AGENTS\.md instructions|mcp__codex_apps__|"
                 rf"{now:%Y-%m}|{now:%Y/%m}|{month}\s+(?:\d{{1,2}},?\s+)?{now.year}|"
                 rf"{now.year}\s+{month}")
    if re.search(forbidden, text, re.I):
        raise StageStop("Codex prompt-input contains forbidden context")
    try:
        items = json.loads(text)
    except ValueError:
        raise StageStop("Codex prompt-input is not JSON") from None
    if not isinstance(items, list) or not items or not all(isinstance(item, dict) for item in items):
        raise StageStop("unexpected Codex prompt-input structure")
    # The debug JSON includes fresh transport IDs and create_time stamps. Hash the
    # model-visible input, including roles and tools, without those volatile fields.
    for item in items:
        item.pop("id", None)
        metadata = item.get("internal_chat_message_metadata_passthrough")
        if isinstance(metadata, dict):
            metadata.pop("create_time", None)
    text = json.dumps(items, sort_keys=True, ensure_ascii=False)
    return dict(length=len(text), sha256=hashlib.sha256(text.encode()).hexdigest())


def verify_context(root, work):
    fingerprint = prompt_input(work)
    path = root / "prompt-input.json"
    if path.exists() and load(path) != fingerprint:
        raise StageStop("Codex prompt-input differs from previous live stage")
    if not path.exists():
        save(path, fingerprint)
    return fingerprint


class Ledger:
    """Reserve durably before dispatch; finish with the actual seam.CALLS row."""
    def __init__(self, path):
        self.path = path
        self.rows = load(path) if path.exists() else []

    def call(self, operation, *, context):
        for trial in range(1, 4):
            if len(self.rows) >= CAP:
                raise StageStop("2,000 model attempts reached")
            row = dict(context, status="in_flight", trial=trial)
            self.rows.append(row)
            save(self.path, self.rows)
            before = len(seam.CALLS)
            began = time.monotonic()
            try:
                result = operation()
            except (RetryableCall, TimeoutError, subprocess.TimeoutExpired) as exc:
                row.update(status="failed", exception=type(exc).__name__)
                if trial == 3:
                    raise StageStop("instrument lane fault: three failed attempts") from exc
            except Exception as exc:
                row.update(status="fault", exception=type(exc).__name__)
                raise StageStop(f"instrument lane fault: {type(exc).__name__}") from exc
            except StageStop:
                row.update(status="fault", exception="StageStop")
                raise
            except BaseException:
                row.update(status="interrupted")
                raise
            else:
                row.update(status="finished")
                return result
            finally:
                row["latency_s"] = time.monotonic() - began
                calls = seam.CALLS[before:]
                if calls:
                    row["call"] = {key: value for key, value in calls[-1].items() if key != "error"}
                save(self.path, self.rows)

    def total(self):
        return len(self.rows)


def verify_pin(result, stdin=None):
    metadata = (result.stderr or "") + "\n" + (result.stdout or "")
    model = re.search(r"^model:\s*(\S+)", metadata, re.M)
    effort = re.search(r"^reasoning effort:\s*(\S+)", metadata, re.M)
    if (model and model[1] != "gpt-6.1-sol") or (effort and effort[1] != "low") or (result.returncode == 0 and not (model and effort)):
        raise StageStop("Codex model/effort readback mismatch")
    if result.returncode:
        try:
            prompt = Path(stdin.name).read_text()
        except (AttributeError, OSError, TypeError, ValueError):
            pass
        else:
            metadata = metadata.replace(prompt, "")
        if c1_budget.LIMIT.search(metadata) or AUTH_FAILURE.search(metadata):
            raise StageStop("Codex usage limit or sign-in failure")
        raise RetryableCall(f"Codex exit {result.returncode}")
    return result


def guarded_codex(original, cmd, **kwargs):
    if cmd[:2] != ["codex", "exec"]:
        raise StageStop("unexpected live command")
    require_codex_home()
    command = [*cmd[:2], "--ignore-user-config", *CONTEXT_FLAGS, *cmd[2:]]
    try:
        return verify_pin(original(command, **kwargs), kwargs.get("stdin"))
    except subprocess.TimeoutExpired as exc:
        # A partial readback can already show a terminal error.
        def decoded(value):
            return value.decode(errors="replace") if isinstance(value, bytes) else value or ""
        try:
            verify_pin(SimpleNamespace(returncode=1, stderr=decoded(exc.stderr), stdout=decoded(exc.stdout)),
                       kwargs.get("stdin"))
        except RetryableCall:
            raise RetryableCall("Codex timeout") from exc


@contextmanager
def command_guard():
    original = c1_budget.run
    with patch.object(c1_budget, "run", partial(guarded_codex, original)):
        yield


@contextmanager
def live_model(work, ledger, context, *, prepared=None):
    if prepared is None:
        seam.set_lane(ROUTE, work / "model")
    else:
        # The same host seam, with prepared replies only.
        seam._LANE["lane"] = prepared
    def guarded(**kw):
        return ledger.call(lambda: seam.call_llm(**kw), context=context)
    with patch.object(sys.modules["agent.auxiliary_client"], "call_llm", guarded), \
            command_guard():
        yield


def product(sha):
    seam.load_engine(dict(worktree=str(ROOT), sha=sha))


@contextmanager
def parts(path, *, on=False):
    from hermes_lcm.config import LCMConfig
    from hermes_lcm.dag import SummaryDAG
    from hermes_lcm.rollup_store import RollupStore
    from hermes_lcm.store import MessageStore

    config = LCMConfig(database_path=str(path), embeddings_enabled=False, rollup_from_first_level=on,
                       summary_timeout_ms=SUMMARY_TIMEOUT_MS)
    with ExitStack() as stack:
        messages = stack.enter_context(closing(MessageStore(path, ingest_protection_config=config)))
        dag = stack.enter_context(closing(SummaryDAG(path)))
        rollups = stack.enter_context(closing(RollupStore(path)))
        yield messages, dag, rollups, config


def append_messages(store, manifest, *, set_clock=True):
    from hermes_lcm import store as store_module, tokens

    ids = []
    for msg in manifest["messages"]:
        stamp = datetime.fromisoformat(msg["time"]).timestamp()
        row = dict(role=msg["role"], content=msg["content"], timestamp=stamp)
        clock = Mock(wraps=store_module.time)
        clock.time.return_value = stamp
        with patch.object(store_module, "time", clock) if set_clock else ExitStack():
            ids.append(store.append(SCOPE, row, tokens.count_messages_tokens([row]), conversation_id=SCOPE))
    return ids


def summarise(manifest, work, ledger, context, *, prepared=None):
    from hermes_lcm import engine, tokens
    from hermes_lcm.compaction import select_oldest_leaf_chunk
    from hermes_lcm.dag import SummaryNode
    from hermes_lcm.escalation import SummaryCircuitBreaker, SummarySpendGuard

    path = work / "history.db"
    with parts(path) as (store, dag, _, config), live_model(work, ledger, context, prepared=prepared):
        ids = append_messages(store, manifest)
        stored = store.get_session_messages(SCOPE)
        leaves, merges = [], []
        for group in manifest["leaves"]:
            chunk = [store.to_openai_msg(stored[i]) for i in group]
            breaker, spend = SummaryCircuitBreaker(), SummarySpendGuard()
            result = engine.summarize_leaf_chunk_with_rescue(
                chunk, config=config, focus_topic=None, circuit_breaker=breaker, spend_guard=spend,
                serialize=partial(engine._serialize_leaf_input, config=config, hermes_home=str(work), session_id=SCOPE),
                leaf_target_tokens=partial(engine._leaf_target_tokens_for, config),
                next_rescue_chunk=partial(engine._next_leaf_rescue_chunk_for, config, select_oldest_leaf_chunk),
                primary_route=partial(engine._primary_summary_route_for, config, breaker),
                retry_worthy=engine._is_retry_worthy_leaf_summary_error,
            )
            if result.chunk != chunk:
                raise StageStop("leaf rescue changed the generator's fixed group")
            stamps = [datetime.fromisoformat(manifest["messages"][i]["time"]).timestamp() for i in group]
            node = SummaryNode(session_id=SCOPE, depth=0, summary=result.summary, token_count=tokens.count_tokens(result.summary),
                               source_token_count=result.source_tokens, source_ids=[ids[i] for i in group],
                               source_type="messages", created_at=max(stamps), earliest_at=min(stamps), latest_at=max(stamps))
            dag.add_node(node, escalation_level=result.level, model=result.model)
            leaves.append(node)
        for group in manifest["merges"]:
            children = [leaves[i] for i in group]
            args = engine._condensation_summary_args(children, config, None)
            provenance = {}
            text, level = engine.summarize_with_escalation(**args, timeout=config.summary_timeout_ms / 1000, provenance=provenance,
                circuit_breaker=SummaryCircuitBreaker(), spend_guard=SummarySpendGuard())
            source_ids = [child.node_id for child in children]
            earliest, latest = dag.get_source_time_window(source_ids)
            node = SummaryNode(session_id=SCOPE, depth=1, summary=text, token_count=tokens.count_tokens(text),
                               source_token_count=args["source_tokens"], source_ids=source_ids, source_type="nodes",
                               created_at=latest, earliest_at=earliest, latest_at=latest)
            dag.add_node(node, escalation_level=level, model=provenance.get("model", ""))
            merges.append(node.node_id)
    return dict(store=path.name, leaves=[n.node_id for n in leaves], merges=merges)


def check_days(store, manifest):
    stored = store.get_session_messages(SCOPE)
    actual = [datetime.fromtimestamp(row["timestamp"], timezone.utc).date().isoformat() for row in stored]
    if actual != [msg["time"][:10] for msg in manifest["messages"]]:
        raise StageStop("stored message days differ from the manifest")


def check(manifest, path, summary):
    from hermes_lcm import engine, tokens
    from hermes_lcm.rollup_builder import _daily_sources, _scope_frontier

    with parts(path) as (store, dag, _, config):
        check_days(store, manifest)
        leaves = [dag.get_node(n) for n in summary["leaves"]]
        if any(node is None for node in leaves):
            raise StageStop("first-level summary missing")
        merged = [dag.get_node(n) for n in summary["merges"]]
        covered = set()
        span_merges = 0
        for node, group in zip(merged, manifest["merges"], strict=True):
            expected = [leaves[i].node_id for i in group]
            if node is None or node.source_type != "nodes" or node.source_ids != expected:
                raise StageStop("merged summary lineage differs from plan")
            covered.update(expected)
            if (node.earliest_at, node.latest_at) != (leaves[group[0]].earliest_at, leaves[group[-1]].latest_at):
                raise StageStop("merged coverage span differs from plan")
            first = datetime.fromtimestamp(node.earliest_at, timezone.utc).date()
            last = datetime.fromtimestamp(node.latest_at, timezone.utc).date()
            if (last - first).days >= 2 and all(node.node_id in {r["node_id"] for r in _daily_sources(dag, SCOPE, first + timedelta(days=n))}
                                                 for n in range((last - first).days + 1)):
                span_merges += 1
        frontier = {r["node_id"] for r in _scope_frontier(dag, SCOPE)}
        if frontier != ({n.node_id for n in leaves} - covered) | set(summary["merges"]):
            raise StageStop("old frontier does not match the merged lineage")
        messages = store.get_session_messages(SCOPE)
        for node, group in zip(leaves, manifest["leaves"], strict=True):
            if (node.earliest_at, node.latest_at) != (messages[group[0]]["timestamp"], messages[group[-1]]["timestamp"]):
                raise StageStop("first-level coverage span differs from plan")
            if node.source_type != "messages" or node.depth != 0 or node.source_ids != [messages[i]["store_id"] for i in group]:
                raise StageStop("first-level source links differ from plan")
        def survived(nodes):
            pattern, canonical = score.value_matcher(f["value"] for f in manifest["facts"])
            return len({canonical[m[0].casefold()] for node in nodes for m in pattern.finditer(score.normalize(node.summary))})

        def statistics(nodes, sources):
            levels = Counter(dag.get_node_provenance(node.node_id)["escalation_level"] for node in nodes)
            sizes = [tokens.count_tokens(source) for source in sources]
            return dict(count=len(nodes), levels=dict(levels), copies=sum(node.summary == source for node, source in zip(nodes, sources, strict=True)),
                        source_tokens=sum(sizes), summary_tokens=sum(tokens.count_tokens(node.summary) for node in nodes),
                        source_range=[min(sizes), max(sizes)])

        leaf_sources = [engine._serialize_leaf_input([store.to_openai_msg(messages[i]) for i in group], config=config,
                         hermes_home=str(path.parent), session_id=SCOPE)[0] for group in manifest["leaves"]]
        merge_sources = [engine._condensation_summary_args([leaves[i] for i in group], config, None)["text"]
                         for group in manifest["merges"]]
        outside = [dict(row, kind="first_level", node=node.node_id, period=start)
                   for node in leaves
                   for start in [datetime.fromtimestamp(node.earliest_at, timezone.utc).date().isoformat()]
                   for row in score.outside_dates(node.summary, start)]
        return dict(outside_dates=outside, messages=len(messages), covered_leaves=len(covered), merged_leaves=sum(map(len, manifest["merges"])),
                    frontier_merges=span_merges, leaf_facts=survived(leaves), merged_facts=survived(merged),
                    first_level=statistics(leaves, leaf_sources), merged=statistics(merged, merge_sources))


@contextmanager
def closed_clock(manifest):
    from hermes_lcm import recent, rollup_builder, rollup_store

    last = date.fromisoformat(manifest["expected"]["month"][-1])
    closed = (last.replace(day=28) + timedelta(days=4)).replace(day=1) + timedelta(days=7)
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.combine(closed, datetime.min.time(), timezone.utc).astimezone(tz)
    with ExitStack() as stack:
        for module in (recent, rollup_builder, rollup_store):
            stack.enter_context(patch.object(module, "datetime", Clock))
        yield


def build(manifest, original, work, ledger, context, *, prepared=None):
    from hermes_lcm import rollup_builder as builder

    output = {}
    weeks = manifest["expected"]["week"]
    first, last = map(date.fromisoformat, (weeks[0], weeks[-1]))
    last += timedelta(days=6)
    all_days = [(first + timedelta(days=n)).isoformat() for n in range((last - first).days + 1)]
    targets = [(kind, start) for kind in ("day", "week", "month")
               for start in (all_days if kind == "day" else manifest["expected"][kind])]
    for arm in arm_order(manifest):
        path = work / f"{arm}.db"
        shutil.copyfile(original, path)
        ctx = dict(context, arm=arm)
        began = ledger.total()
        attempts = defaultdict(list)
        with parts(path, on=arm == "on") as (_, dag, rollups, config), closed_clock(manifest), \
                live_model(work, ledger, ctx, prepared=prepared(arm) if prepared else None):
            while rollups.has_pending_invalidations():
                if not rollups.drain_invalidations():
                    raise StageStop("invalidation drain made no progress")
            for _ in range(2):
                for kind, start in targets:
                    row = rollups.get_rollup(kind, start, SCOPE)
                    if (row and row["status"] == "ready") or (attempts[kind, start] and not row):
                        continue
                    before = ledger.total()
                    getattr(builder, f"build_{kind}")(rollups, dag, config, SCOPE, start)
                    row = rollups.get_rollup(kind, start, SCOPE)
                    attempts[kind, start].append(dict(calls=ledger.total() - before, status=row["status"] if row else "absent",
                                                       reason=(row["error"] or row["status"]) if row else "no source"))
            rows = []
            for kind, start in targets:
                row = rollups.get_rollup(kind, start, SCOPE)
                rows.append(dict(kind=kind, start=start, ready=bool(row and row["status"] == "ready"),
                                 text=row["summary"] if row else "", reason=(row["error"] or row["status"]) if row else "no source",
                                 tokens=row["token_count"] if row else 0, attempts=attempts[kind, start],
                                 expected=start in manifest["expected"][kind]))
        output[arm] = dict(store=path.name, rollups=[r for r in rows if r["expected"]],
                           empty_days=[r for r in rows if not r["expected"]],
                           attempts=sum(r["status"] == "finished" for r in ledger.rows[began:]))
    return output


def arm_order(manifest):
    return ARMS if manifest["seed"] % 2 == 0 else ARMS[::-1]


def batches(manifest):
    windows = defaultdict(list)
    for q in manifest["questions"]:
        windows[q["window"]].append(q)
    return [(window, qs[n:n + 15]) for window, qs in windows.items() for n in range(0, len(qs), 15)]


def read(manifest, built, work, ledger, context, *, prepared=None):
    from hermes_lcm.tools import lcm_recent

    output = {}
    for arm in arm_order(manifest):
        answers, readings = {}, []
        model = prepared(arm) if prepared else reader.SolLowReader(work / "reader")
        if not prepared:
            model.EFFORT = "low"
        with parts(built[arm], on=arm == "on") as (_, dag, _, config), closed_clock(manifest), command_guard():
            engine = SimpleNamespace(_dag=dag, _config=config, current_session_id=SCOPE, current_conversation_id=SCOPE)
            for window, qs in batches(manifest):
                content = lcm_recent(dict(period=window), engine=engine)
                payload = json.loads(content)
                if "error" in payload:
                    raise StageStop("lcm_recent returned a tool error")
                prompt = "Return only a JSON object mapping question id to a value or 'none'. Use only the history provided.\n"
                prompt += "\n".join(f"{q['id']}: {q['text']}" for q in qs)
                wanted = {q["id"] for q in qs}
                for _ in range(2):
                    def ask():
                        try:
                            reply, meta = reader.answer(model, "Read the dated project history.",
                                                        [dict(role="user", content=content)], prompt)
                            seam.CALLS.append(dict(task="reader", **(meta["reader_calls"][0] or {})))
                            return reply
                        except Exception as exc:
                            usage = (getattr(exc, "reader_calls", None) or [{}])[-1] or {}
                            seam.CALLS.append(dict(task="reader", exception=type(exc).__name__, **usage))
                            raise
                    reply = ledger.call(ask, context=dict(context, arm=arm, window=window))
                    if reply is not None and set(reply) == wanted:
                        break
                else:
                    reply = dict.fromkeys(wanted)
                answers.update(reply)
                readings.append(dict(window=window, questions=sorted(wanted), sections=payload["sections"],
                                     truncated=payload.get("truncated"), response=payload))
        output[arm] = dict(answers=answers, readings=readings)
    return output


def receipt(folder, stage, sha):
    path = folder / f"{stage}.json"
    if not path.exists():
        raise StageStop(f"stage {stage} is unfinished")
    data = load(path)
    if data["commit"] != sha or data["status"] != "finished":
        raise StageStop(f"stage {stage} is unfinished or has a different commit")
    return data


def stage_run(folder, stage, sha, seed, ledger, *, prepared=None, fingerprint=None):
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{stage}.json"
    if target.exists() and load(target)["status"] == "finished":
        receipt(folder, stage, sha)
        return
    prior = {name: receipt(folder, name, sha) for name in STAGES[:STAGES.index(stage)]}
    data = dict(commit=sha, stage=stage, seed=seed, status="unfinished")
    if fingerprint is not None:
        data["prompt_input"] = fingerprint
    save(target, data)
    work = Path(tempfile.mkdtemp(prefix=f"{stage}-", dir=folder))
    context = dict(stage=stage, seed=seed, attempt=work.name)
    manifest = prior["generate"]["result"] if prior else None
    began = ledger.total()
    try:
        if stage == "generate":
            result = history.generate(seed)
        elif stage == "summarise":
            result = summarise(manifest, work, ledger, context, prepared=prepared)
        elif stage == "check":
            summary = prior["summarise"]
            original = folder / summary["work"] / summary["result"]["store"]
            copy = work / "history.db"
            shutil.copyfile(original, copy)
            result = check(manifest, copy, summary["result"])
        elif stage == "build":
            summary = prior["summarise"]
            original = folder / summary["work"] / summary["result"]["store"]
            result = build(manifest, original, work, ledger, context, prepared=prepared)
        else:
            built = prior["build"]
            paths = {}
            for arm in ARMS:
                paths[arm] = work / built["result"][arm]["store"]
                shutil.copyfile(folder / built["work"] / paths[arm].name, paths[arm])
            result = read(manifest, paths, work, ledger, context, prepared=prepared)
    except BaseException as exc:
        save(target, dict(data, work=work.name, attempts=ledger.total() - began, fault=type(exc).__name__))
        raise
    save(target, dict(data, status="finished", work=work.name, attempts=ledger.total() - began, result=result))


def token_totals(rows):
    calls = [r.get("call", {}) for r in rows]
    return {key: sum(c.get(key) or 0 for c in calls) for key in ("prompt_tokens", "completion_tokens")}


def failed_attempts(rows):
    return {stage: sum(r.get("stage") == stage and r["status"] != "finished" for r in rows) for stage in LIVE_STAGES}


def call_times(rows):
    result = {}
    for stage in LIVE_STAGES:
        times = sorted(r["latency_s"] for r in rows if r.get("stage") == stage and "latency_s" in r)
        result[stage] = dict(max=times[-1], p95=times[math.ceil(0.95 * len(times)) - 1]) if times else None
    return result


def score_run(root, sha, pilot, ledger):
    records = []
    # Validate all receipts before measuring any arm.
    for seed in ([0] if pilot else range(1, 11)):
        folder = root / str(seed)
        records.append({stage: receipt(folder, stage, sha) for stage in STAGES})
    pairs = []
    dating = []
    for receipts in records:
        rec = {stage: data["result"] for stage, data in receipts.items()}
        arms = []
        for arm in ARMS:
            built = rec["build"][arm]
            calls = [row for row in ledger.rows if row.get("seed") == rec["generate"]["seed"] and row.get("arm") == arm]
            audit = [] if pilot else None
            measured = score.measure(rec["generate"], dict(built, answers=rec["read"][arm]["answers"]), audit=audit)
            if pilot:
                dating.extend(dict(row, arm=arm) for row in audit)
            finished_calls = {stage: [r for r in calls if r["stage"] == stage and r.get("attempt") == receipts[stage]["work"]]
                              for stage in ("build", "read")}
            measured["faulted_attempts"] = {stage: sum(r["stage"] == stage for r in calls) - sum(r["status"] == "finished" for r in rows)
                                            for stage, rows in finished_calls.items()}
            measured["failed_attempts"] = failed_attempts(calls)
            measured["model_tokens"] = {stage: token_totals([r for r in calls if r["stage"] == stage]) for stage in finished_calls}
            arms.append(measured)
        pairs.append(tuple(arms))
    if pilot:
        rec = {stage: data["result"] for stage, data in records[0].items()}
        dating.extend(rec["check"]["outside_dates"])
        for arm in ARMS:
            for rollup in rec["build"][arm]["rollups"] + rec["build"][arm]["empty_days"]:
                dating.extend(dict(row, arm=arm, kind=rollup["kind"], period=rollup["start"])
                              for row in score.outside_dates(rollup["text"], rollup["start"]))
        result = score.pilot(rec["check"], *pairs[0], {arm: rec["read"][arm]["readings"] for arm in ARMS})
        result["attempts"] = {stage: sum(r.get("seed") == 0 and r.get("stage") == stage for r in ledger.rows) for stage in STAGES}
        result["arms"] = dict(zip(ARMS, pairs[0]))
        pilot_calls = [row for row in ledger.rows if row.get("seed") == 0]
        result["failed_attempts"] = failed_attempts(pilot_calls)
        result["call_times_s"] = call_times(pilot_calls)
        result["outside_dates"] = {arm: sum(row.get("outside", False) and row.get("arm") == arm for row in dating)
                                   for arm in ARMS}
        result["outside_dates"]["first_level"] = len(rec["check"]["outside_dates"])
        with (root / "pilot-dating.jsonl").open("w") as stream:
            for row in dating:
                stream.write(json.dumps(row, sort_keys=True) + "\n")
        return result
    return dict(score.bars(pairs), histories=pairs, total_attempts=ledger.total(),
                failed_attempts=failed_attempts(ledger.rows))


def pilot_output(result):
    # The full receipt is on disk; the terminal shows the old arm and common pilot checks.
    public = {key: result[key] for key in ("verdict", "gates", "false_off", "attempts", "call_times_s", "failed_attempts")}
    public["check"] = {k: v for k, v in result["check"].items() if k != "outside_dates"}
    public["reader"] = {"off": result["reader"]["off"]}
    public["arms"] = {"off": result["arms"]["off"]}
    public["outside_dates"] = {key: result["outside_dates"][key] for key in ("off", "first_level")}
    return public


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(*STAGES, "score"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    root = args.out.resolve()
    if root.is_relative_to(ROOT):
        parser.error("place --out outside the worktree")
    root.mkdir(parents=True, exist_ok=True)
    # One operator per run. A killed process releases the lock automatically.
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Fix the token counter before any stage creates or accesses stored data.
        os.environ["HERMES_HOME"] = tempfile.mkdtemp(prefix="hermes-", dir=root)
        product(git("rev-parse", "HEAD"))
        sha = identity(root)
        ledger = Ledger(root / "attempts.json")
        if not args.pilot:
            require_pilot(root)
        if args.stage == "score":
            result = score_run(root, sha, args.pilot, ledger)
            result["identity"] = load(root / "run.json")
            save(root / ("pilot-score.json" if args.pilot else "score.json"), result)
            print(json.dumps(pilot_output(result) if args.pilot else {k: v for k, v in result.items() if k != "histories"}, sort_keys=True))
            return
        fingerprint = None
        if args.stage in LIVE_STAGES:
            fingerprint = verify_context(root, Path(tempfile.mkdtemp(prefix=f"{args.stage}-prompt-", dir=root)))
        seeds = [0] if args.pilot else range(1, 11)
        for seed in seeds:
            if ledger.total() >= CAP and args.stage in ("summarise", "build", "read"):
                raise StageStop("2,000 model attempts reached")
            stage_run(root / str(seed), args.stage, sha, seed, ledger, fingerprint=fingerprint)
            print(f"{args.stage}: finished seed {seed}, {ledger.total()} total model attempts", flush=True)


if __name__ == "__main__":
    try:
        main()
    except StageStop as exc:
        sys.exit(str(exc))
