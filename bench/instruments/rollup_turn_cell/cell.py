"""One real-clock cycle against the product tree selected by the parent."""

import argparse
import hashlib
import importlib.util
import json
import logging
import os
import re
import sys
import threading
import time
from contextlib import ExitStack, closing, contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

SESSION = "rollup-turn-cell"
WINDOW = 32768
NONCE = re.compile(r'<lcm-summary nonce="([0-9a-f]+)">')
BUILD_FIELDS = ("kind", "period", "built", "level", "passes", "requests",
                "input_tokens_est", "output_tokens_est", "elapsed_ms")


class HostContext:
    def __init__(self):
        self._manager = SimpleNamespace(_context_engine=None)
        self.hooks = {}

    def register_context_engine(self, engine):
        self._manager._context_engine = engine
        return object()

    def register_hook(self, name, handler):
        self.hooks[name] = handler

    def register_skill(self, *args, **kwargs):
        pass


def load_plugin(tree, home):
    from bench.instruments.gate_kit.live_rows import host, rt

    rt.deny_network()
    auxiliary = host.install().auxiliary_client

    package = ModuleType("hermes_cli")
    package.__path__ = []
    config = ModuleType("hermes_cli.config")
    config.get_hermes_home = lambda: home
    config.load_config = dict
    package.config = config
    sys.modules[package.__name__] = package
    sys.modules[config.__name__] = config

    spec = importlib.util.spec_from_file_location(
        "hermes_lcm", tree / "__init__.py", submodule_search_locations=[str(tree)],
    )
    plugin = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = plugin
    spec.loader.exec_module(plugin)
    return plugin, auxiliary


def sleep_for_call(seconds, timeout, *, sleep=time.sleep):
    cut = timeout is not None and timeout < seconds
    sleep(max(0.0, timeout) if cut else seconds)
    if cut:
        raise TimeoutError("Request timed out.")


def reply(messages):
    nonce = next((match[1] for message in messages
                  if (match := NONCE.search(message.get("content", "")))), None)
    body = ("The session reviewed earlier notes and continued the discussion.\n"
            "Expand for details about: earlier turns of this conversation")
    content = f'<lcm-summary nonce="{nonce}">\n{body}\n</lcm-summary>' if nonce else body
    return SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=content), finish_reason="stop",
    )])


def discovery_finished(builder, dag, scope):
    today = datetime.now(timezone.utc).date()
    key = str(Path(dag.db_path).resolve()), str(scope)
    with builder._LOOKBACK_LOCK:
        entry = builder._LOOKBACK_COVERAGE.get(key)
    return entry is not None and entry[0] <= today - timedelta(days=90) and entry[1] >= today - timedelta(days=1)


class Probe(logging.Handler):
    def __init__(self, cycle, latency):
        super().__init__(logging.INFO)
        self.cycle = cycle
        self.latency = latency
        self.local = threading.local()
        self.builds = []
        self.holds = []
        self.passes = []
        self.foreground_calls = 0

    def call_llm(self, *, messages, timeout=None, **_):
        build = getattr(self.local, "build", None)
        if build is None:
            self.foreground_calls += 1
            return reply(messages)
        call = {"thread": threading.get_ident(), "start": time.monotonic(), "timeout_s": timeout}
        try:
            sleep_for_call(self.latency, timeout)
            response = reply(messages)
            call["timed_out"] = False
            return response
        except TimeoutError:
            call["timed_out"] = True
            raise
        finally:
            call["end"] = time.monotonic()
            build["calls"].append(call)

    def wrap_build(self, original, kind):
        def build(store, dag, config, scope, day, **kwargs):
            row = {
                "cycle": self.cycle, "build": len(self.builds) + 1, "kind": kind, "period": str(day),
                "origin": self.local.origin, "calls": [], "record": None,
                "thread": threading.get_ident(), "start": time.monotonic(),
            }
            self.builds.append(row)
            self.local.build = row
            try:
                return original(store, dag, config, scope, day, **kwargs)
            finally:
                row["end"] = time.monotonic()
                self.local.pass_row["builder_ms"] += (row["end"] - row["start"]) * 1000
                self.local.recent = row
                self.local.build = None
        return build

    def emit(self, record):
        if not record.msg.startswith("LCM rollup build:"):
            return
        fields = dict(zip(BUILD_FIELDS, record.args, strict=True))
        self.local.recent["record"] = {**fields, "period": str(fields["period"])}

    @contextmanager
    def hold(self, lock, context):
        start = None
        try:
            with context as result:
                start = time.monotonic()
                yield result
        finally:
            if start is not None:
                end = time.monotonic()
                build = getattr(self.local, "build", None)
                self.holds.append({
                    "cycle": self.cycle, "lock": lock, "thread": threading.get_ident(),
                    "build": build["build"] if build else None,
                    "start": start, "end": end, "hold_ms": (end - start) * 1000,
                })

    @contextmanager
    def installed(self, engine_module, builder, store_class, auxiliary, limited):
        maintenance = engine_module.run_rollup_maintenance
        transaction = store_class._write_transaction
        controls = builder._summary_controls
        lookback = hasattr(builder, "_discover_closed_periods")

        def observe_pass(dag, config, scope, **kwargs):
            row = {
                "cycle": self.cycle,
                "origin": "compaction" if kwargs.get("after_compaction") else "turn",
                "builder_ms": 0.0,
                "frontier_reads": 0,
                "discovery_finished": discovery_finished(builder, dag, scope) if lookback else None,
                "builds_started": 0,
            }
            self.local.pass_row = row
            self.local.origin = row["origin"]
            real_lock = dag._db_lock
            contexts = []
            hold = self.hold

            class DAGLock:
                def __enter__(self):
                    context = hold("dag", real_lock)
                    result = context.__enter__()
                    contexts.append(context)
                    return result

                def __exit__(self, *exc):
                    return contexts.pop().__exit__(*exc)

            dag._db_lock = DAGLock()
            start = time.monotonic()
            try:
                row["builds_started"] = maintenance(dag, config, scope, **kwargs)
                return row["builds_started"]
            finally:
                row["wall_ms"] = (time.monotonic() - start) * 1000
                row["own_ms"] = row["wall_ms"] - row["builder_ms"]
                self.passes.append(row)
                dag._db_lock = real_lock
                self.local.origin = None
                self.local.pass_row = None

        def observe_write(store):
            context = transaction(store)
            return self.hold("write", context) if getattr(self.local, "origin", None) else context

        def limit_timeout(config):
            return {**controls(config), "timeout": self.latency / 2}

        def observe_frontier(original):
            def read(*args, **kwargs):
                row = getattr(self.local, "pass_row", None)
                if row is not None:
                    row["frontier_reads"] += 1
                return original(*args, **kwargs)
            return read

        with ExitStack() as stack:
            stack.enter_context(patch.object(engine_module, "run_rollup_maintenance", observe_pass))
            stack.enter_context(patch.object(store_class, "_write_transaction", observe_write))
            stack.enter_context(patch.object(auxiliary, "call_llm", self.call_llm))
            for kind in ("day", "week", "month"):
                name = f"build_{kind}"
                stack.enter_context(patch.object(builder, name, self.wrap_build(getattr(builder, name), kind)))
            for name in ("_scope_frontier", "_days_with_content"):
                if hasattr(builder, name):
                    stack.enter_context(patch.object(builder, name, observe_frontier(getattr(builder, name))))
            if limited:
                stack.enter_context(patch.object(builder, "_summary_controls", limit_timeout))
                if hasattr(builder, "_call_seconds"):  # a newer builder takes each call's limit from here
                    stack.enter_context(patch.object(builder, "_call_seconds", lambda kind, config: self.latency / 2))
            stack.callback(builder.logger.setLevel, builder.logger.level)
            builder.logger.setLevel(logging.INFO)
            builder.logger.addHandler(self)
            stack.callback(builder.logger.removeHandler, self)
            yield

    def observations(self, turns, compactions):
        for row in (*turns, *compactions):
            row["build_in_flight"] = any(
                (build["record"] is not None or build["calls"]) and build["start"] <= row["start"] < build["end"]
                for build in self.builds
            )
            del row["start"]
        longest = {}
        for hold in self.holds:
            pair = hold["build"], hold["lock"]
            longest[pair] = max(longest.get(pair, 0), hold["hold_ms"])
        for row in self.builds:
            row["longest_hold_ms"] = {lock: longest.get((row["build"], lock), 0) for lock in ("write", "dag")}
        return dict(turns=turns, compactions=compactions, holds=self.holds, builds=self.builds, passes=self.passes)


def stale_periods(days):
    return [day.isoformat() for day in sorted(days, reverse=True)[:30]]


def seed(engine, node_class, store_class, count):
    from hermes_lcm import store as message_store, tokens

    today = datetime.now(timezone.utc).replace(hour=12, minute=0, second=0, microsecond=0)
    days = [today - timedelta(days=offset) for offset in range(3, 63)]
    populated = set()
    for index in range(count):
        day = days[index * 60 // count]
        populated.add(day.date())
        stamp = day.timestamp()
        text = f"Synthetic historical summary {index}. " + "The group reviewed planning notes and discussed next steps. " * 4
        token_count = tokens.count_tokens(text)
        with patch.object(message_store, "time", SimpleNamespace(time=lambda: stamp)):
            source = engine._store.append(SESSION, {"role": "user", "content": text, "timestamp": stamp})
        engine._dag.add_node(node_class(
            session_id=SESSION, depth=0, summary=text, source_ids=[source], source_type="messages",
            token_count=token_count, source_token_count=token_count,
            created_at=stamp, earliest_at=stamp, latest_at=stamp,
        ))
    with closing(store_class(engine._dag.db_path)) as store:
        # Model history written before the rollup triggers existed.
        with store._write_transaction():
            store.connection.execute("DELETE FROM lcm_rollup_invalidations WHERE scope = ?", (SESSION,))
        store.seed_missing([("day", period, SESSION) for period in stale_periods(populated)])
    return populated


def check_fixture(engine, days, launch):
    from hermes_lcm.rollup_builder import _FRONTIER_WORK_LIMIT, day_sources

    conn = engine._dag.connection
    pending = conn.execute(
        "SELECT count(*) FROM lcm_rollup_invalidations WHERE scope = ?", (SESSION,),
    ).fetchone()[0]
    rows = conn.execute("SELECT period_kind, period_start, status FROM lcm_rollups WHERE scope = ?", (SESSION,)).fetchall()
    stale = {period for kind, period, status in rows if kind == "day" and status == "stale"}
    counts = dict(pending_events=pending, stale_days=len(stale), other_rows=len(rows) - len(stale))
    launch["fixture"] = counts
    expected = stale_periods(days)
    if pending or stale != set(expected) or counts["other_rows"]:
        raise RuntimeError(f"unexpected fixture counts {counts}, expected {len(expected)} stale days on the seeded dates")
    missing = 0
    for day in days:
        start = datetime.combine(day, datetime.min.time(), timezone.utc)
        end = start + timedelta(days=1)
        sources = day_sources(conn, (SESSION,), start.timestamp(), end.timestamp(), cap=_FRONTIER_WORK_LIMIT)
        missing += not sources.nodes
    if missing:
        raise RuntimeError(f"{missing} of {len(days)} fixture days have no content")


def prepare_idle(engine, builder, store_class, days):
    def summarize(_text, **_kwargs):
        return "The session reviewed earlier notes and continued the discussion.", 1

    now = datetime.now(timezone.utc)
    with closing(store_class(engine._dag.db_path)) as store:
        # The passes build the way the store decides; an older plugin has no such choice.
        config = store.resolve_first_level(engine._config) if hasattr(store, "resolve_first_level") else engine._config
        for kind in ("day", "week", "month"):
            build = getattr(builder, f"build_{kind}")
            periods = {builder._period_window(kind, day)[0] for day in days}
            for period in sorted(periods):
                if builder._period_end(kind, period) > now:
                    continue
                row = build(store, engine._dag, config, SESSION, period, summarizer=summarize)
                if not row or row["status"] != "ready":
                    raise RuntimeError(f"idle preparation could not build a ready {kind} rollup for {period}")


def drive(engine, hook, probe, args):
    history, turns, compactions = [], [], []
    next_turn = time.monotonic()
    for turn in range(1, args.turns + 1):
        delay = next_turn - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        history.extend({"role": role, "content": f"Turn {turn} {role}. " + phrase * 18}
                       for role, phrase in (("user", "Please review the planning notes. "),
                                            ("assistant", "I reviewed the notes and recorded the decisions. ")))
        start = time.monotonic()
        next_turn = start + args.spacing
        hook(session_id=SESSION, conversation_id=SESSION, platform="telegram",
             context_compressor=engine, conversation_history=history)
        turns.append(dict(cycle=probe.cycle, turn=turn, start=start, hook_ms=(time.monotonic() - start) * 1000))
        if not args.idle and turn % 10 == 0:
            calls_before = probe.foreground_calls
            nodes_before = summary_count(engine)
            start = time.monotonic()
            result = engine.compress(history, force=True)
            elapsed = (time.monotonic() - start) * 1000
            model_calls = probe.foreground_calls - calls_before
            nodes_published = summary_count(engine) - nodes_before
            if model_calls < 1 or nodes_published < 1:
                raise RuntimeError(f"compaction {turn // 10} did not summarize and publish a node")
            if isinstance(result, list):
                history = result
            compactions.append(dict(cycle=probe.cycle, index=turn // 10, start=start, compress_ms=elapsed,
                                    model_calls=model_calls, nodes_published=nodes_published))
    return turns, compactions


def summary_count(engine):
    return engine._dag.connection.execute(
        "SELECT count(*) FROM summary_nodes WHERE session_id=?", (SESSION,),
    ).fetchone()[0]


def run(args, launch):
    plugin, auxiliary = load_plugin(args.tree, Path(os.environ["HERMES_HOME"]))
    from hermes_lcm import engine as engine_module
    from hermes_lcm import rollup_builder, tokens
    from hermes_lcm.dag import SummaryNode
    from hermes_lcm.rollup_store import RollupStore

    lookback = hasattr(rollup_builder, "_discover_closed_periods")
    if lookback and not all(hasattr(rollup_builder, name) for name in ("_LOOKBACK_COVERAGE", "_LOOKBACK_LOCK")):
        raise RuntimeError("look-back discovery exists but its coverage registry or lock is inaccessible")
    context = HostContext()
    with patch.object(tokens, "_get_encoder", lambda: None):
        plugin.register(context)
        engine = context._manager._context_engine
        if engine is None or "post_llm_call" not in context.hooks:
            raise RuntimeError("plugin registration did not expose a turn hook and engine")
        probe = Probe(args.cycle, args.sleep)
        try:
            engine.on_session_start(SESSION, platform="telegram", conversation_id=SESSION, context_length=WINDOW)
            if not engine.drain_rollup_maintenance(10):
                raise RuntimeError("initial session bind did not drain")
            days = seed(engine, SummaryNode, RollupStore, args.nodes)
            check_fixture(engine, days, launch)
            launch["expected_day_rows"] = len(days)
            if args.idle:
                prepare_idle(engine, rollup_builder, RollupStore, days)
            with probe.installed(engine_module, rollup_builder, RollupStore, auxiliary, args.limited):
                try:
                    turns, compactions = drive(engine, context.hooks["post_llm_call"], probe, args)
                finally:
                    if not engine.drain_rollup_maintenance(60 + args.turns * args.sleep * 2):
                        raise RuntimeError("cycle did not drain rollup maintenance")
            day_rows = {row[0] for row in engine._dag.connection.execute(
                "SELECT period_start FROM lcm_rollups WHERE scope = ? AND period_kind = 'day'", (SESSION,),
            )}
            launch["final_day_rows"] = len(day_rows)
            launch["final_fixture_day_rows"] = sum(day.isoformat() in day_rows for day in days)
        finally:
            engine.shutdown()
    launch["lookback"] = lookback
    return probe.observations(turns, compactions)


def harness_sha256(tree):
    root = (tree / "bench").resolve()
    instrument = root / "instruments" / "rollup_turn_cell"
    files = set()
    for module in tuple(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if filename:
            path = Path(filename).resolve()
            if path.is_relative_to(root) and not path.is_relative_to(instrument):
                files.add(path.relative_to(root).as_posix())
    if not files:
        return None
    digest = hashlib.sha256()
    for name in sorted(files):
        content = (root / name).read_bytes()
        digest.update(name.encode() + b"\0")
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def main():
    launch = dict(load_1m=os.getloadavg()[0], started_ns=time.monotonic_ns())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("cycle", type=int)
    parser.add_argument("--turns", type=int, required=True)
    parser.add_argument("--spacing", type=float, required=True)
    parser.add_argument("--sleep", type=float, required=True)
    parser.add_argument("--nodes", type=int, required=True)
    special = parser.add_mutually_exclusive_group()
    special.add_argument("--limited", action="store_true")
    special.add_argument("--idle", action="store_true")
    args = parser.parse_args()
    launch_path = args.scratch / "launch.json"
    launch_path.write_text(json.dumps(launch))
    try:
        rows = run(args, launch)
        (args.scratch / "rows.json").write_text(json.dumps(rows))
    finally:
        launch["harness_sha256"] = harness_sha256(args.tree)
        launch_path.write_text(json.dumps(launch))


if __name__ == "__main__":
    main()
