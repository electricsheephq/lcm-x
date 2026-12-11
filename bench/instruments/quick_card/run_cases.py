"""Run #3466 occurrence probes on one pinned product tree per process."""

import argparse
import json
import os
import re
import sqlite3
import subprocess
from collections import Counter
from contextlib import closing, nullcontext
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

from bench.instruments.quick_card import cases_3466, overlay, p2, run, truth


class Reading(overlay.Overlay):
    def classify(self, event, engine, messages):
        result, source = super().classify(event, engine, messages)
        if self.location["phase"] == "cold":
            snap = self.snapshot(engine._store._conn, engine)
            self.rows = [
                {"verdict": row.verdict, "evidence": row.evidence, "reason": row.reason,
                 "store_id": snap.bindings.get(row.target, {}).get("store_id")}
                for row in result.rows
            ]
        return result, source


def payload_digest(data):
    """Hash a payload file without its wall-clock ``created_at``, so separate runs of one case can compare equal."""
    try:
        payload = json.loads(data)
    except ValueError:
        payload = None
    if isinstance(payload, dict):
        data = json.dumps({k: v for k, v in payload.items() if k != "created_at"}, sort_keys=True).encode()
    return sha256(data).hexdigest()


def after_store(db, payload_dir):
    payload_dir = payload_dir.resolve()
    unresolved = False

    def replace_ref(match):
        nonlocal unresolved
        prefix, name = match.groups()
        try:
            path = (payload_dir / name).resolve()
            if path.is_relative_to(payload_dir):
                return f"{prefix}sha256:{payload_digest(path.read_bytes())}"
        except (OSError, RuntimeError):
            pass
        unresolved = True
        return f"{prefix}UNRESOLVED:{name}"

    def normalize(content):
        return re.sub(r"\[(?:Externalized|GC'd externalized) (?:tool output|payload):[^\]\n]*\]",
                      lambda stub: re.sub(r'(\bexternalized_ref="|\bref=)([^\s;"\]]+)',
                                          replace_ref, stub[0]), content) if isinstance(content, str) else content

    with closing(sqlite3.connect(run.rt.ro_uri(db), uri=True)) as conn:
        rows = conn.execute("SELECT store_id, role, content, tool_call_id, observed_at FROM messages ORDER BY store_id")
        messages = [(sid, role, normalize(content), call, stamp) for sid, role, content, call, stamp in rows]
        uids = None
        if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='host_uid_bindings'").fetchone():
            # Compare binding fields, excluding created_at (the wall-clock insertion time).
            uids = conn.execute("SELECT store_id, uid, lineage_key, kind, binding_version, proof_kind, first_check, "
                                "disagree_seen FROM host_uid_bindings ORDER BY 1, 2, 3, 4, 5, 6, 7, 8").fetchall()
            lineages = {}
            for i, (store_id, uid, lineage, *rest) in enumerate(uids):
                prefix, sep, session = lineage.partition(":")
                label = lineages.setdefault(prefix, f"L{len(lineages)}")
                uids[i] = (store_id, uid, label + sep + session, *rest)
        return messages, uids, unresolved


def same_store_rows(*stores):
    return all(rows == stores[0][0] and not unresolved for rows, _, unresolved in stores)


def drive(case, mode, root, modules, kit, observer):
    config_module, engine_module = modules
    home, db = root / "home", root / "lcm.db"
    home.mkdir(parents=True)
    if mode != "no-ids":
        run.rt.host_state_db(home, [kit["target"]["session_id"]])
    config = run.rt.config_for(config_module, db)
    first, cold = cases_3466.deliveries(case, mode)
    shadow = p2.Observation(False)
    shadow.overlay = observer
    checkpoints, receipts = shadow.checkpoints, []
    with observer.installed() if observer else nullcontext():
        for phase, messages in (("first", first[:case.committed]), ("cold", cold)):
            engine = run.rt.engine(engine_module, config, kit, home)
            inserted = truth.commit_probe(engine)
            try:
                delivered = deepcopy(messages)
                with run.observe_ingest(shadow, engine, delivered, 1 + (phase == "cold"), phase):
                    engine.ingest(delivered)
                stored = {r["store_id"]: r for r in engine._store.get_session_messages(engine.current_session_id)}
                receipts.append((inserted, stored))
                if phase == "cold":
                    mapped = engine._get_store_id_map_for_messages(delivered, exclude_store_ids=set(inserted.values()))
                    incoming_keys, stored_keys, unreadable = truth.content_identities(engine, messages, stored)
            finally:
                engine._store.close()  # No session-end or pending-tail flush.
    (original, before), (inserted, after) = receipts
    assert set(original.values()) == before.keys()
    assert set(inserted.values()) == after.keys() - before.keys()
    expected = truth.expected(case, first, cold, original, before)
    bound = {i: mapped[id(row)] for i, row in enumerate(delivered)
             if i not in inserted and mapped.get(id(row)) in before}
    engine_keys = set(stored_keys.values())
    engine_copies = {i for i, key in enumerate(incoming_keys) if key in engine_keys}
    result = {"engine": truth.score(expected, inserted, bound, engine_copies, cold), "unreadable_payloads": unreadable}
    if case.name.endswith("-stamped"):
        new_user = next(i for i, row in enumerate(cold) if case.script[i] is None and row["role"] == "user")
        prior_stamp = next(row["observed_at"] for row in before.values() if row["role"] == "user")
        new_stamp = after.get(inserted.get(new_user), {}).get("observed_at")
        result["host_time"] = {"phase1_observed_at": prior_stamp, "expected": cold[new_user]["timestamp"],
                               "new_observed_at": new_stamp, "preserved": new_stamp == cold[new_user]["timestamp"]}
    if observer and hasattr(observer, "rows"):
        rows = observer.rows
        assert len(rows) == len(expected)
        writes = {i: f"new-{i}" for i, row in enumerate(rows) if row["verdict"] == "new"}
        binds = {i: row["store_id"] for i, row in enumerate(rows) if row["store_id"] is not None}
        candidate_keys = {stored_keys[sid] for sid in before if sid in stored_keys} | {incoming_keys[i] for i in writes}
        candidate_copies = {i for i, key in enumerate(incoming_keys) if key in candidate_keys}
        result["p2"] = truth.score(expected, writes, binds, candidate_copies, cold) | {"verdicts": dict(Counter(r["verdict"] for r in rows)),
            "readings": rows, "rank5": [i for i, row in enumerate(rows) if row["evidence"] == "rank5"
                                      and cold[i]["role"] == "user" and cold[i].get("timestamp") is None
                                      and (before.get(row["store_id"]) or {}).get("observed_at") is not None]}
    if observer:
        result["observer_errors"] = observer.errors
    return result, checkpoints, after_store(db, Path(config.large_output_externalization_path))


def table(rows):
    lines = ["| Case | Size (bytes) | ID mode | Engine B1 (unkeyed/keyed/content) / B2 | P2 new/skip/replay | "
             "P2 B1/B2 | B3 | Unreadable payloads | Rank 5 | New user host time preserved |",
             "| --- | ---: | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in rows:
        engine, candidate = row["engine"], row.get("p2", {})
        verdicts = "/".join(str(candidate["verdicts"].get(v, 0)) for v in p2.VERDICTS) if candidate else "—"
        unkeyed, keyed, content = (engine[f"B1_{kind}"] for kind in ("occurrence_unkeyed", "occurrence_keyed", "content_level"))
        split = f'{engine["B1"]} ({unkeyed}/{keyed}/{content}) / {engine["B2"]}'
        b3 = "True" if row["B3"] else "False (" + ", ".join(row["B3_failures"]) + ")"
        lines.append(f'| {row["case"]} | {row["size"] or "—"} | {row["id_mode"]} | {split} | '
                     f'{verdicts} | {candidate.get("B1", "—")}/{candidate.get("B2", "—")} | '
                     f'{b3} | {row["unreadable_payloads"]} | {candidate.get("rank5") or "—"} | '
                     f'{row.get("host_time", {}).get("preserved", "—")} |')
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cases", nargs="+", default=["all"])
    parser.add_argument("--id-mode", choices=cases_3466.ID_MODES)
    parser.add_argument("--allow-engine-loss", action="store_true", help="G0 withdrawn-alias control only")
    args = parser.parse_args(argv)
    catalog = {case.name: case for case in cases_3466.cases()}
    names = list(catalog) if args.cases == ["all"] else ",".join(args.cases).split(",")
    if set(names) - catalog.keys() or len(set(names)) != len(names):
        parser.error("--cases must name distinct probes or all")
    out, tree = run.rt.plain_dir(args.out), args.tree.resolve()
    if out.resolve().is_relative_to(tree):
        parser.error("--out must be outside the product tree")
    out.mkdir(parents=True)
    home = out / "home"
    os.environ["TMPDIR"] = str(out)
    os.environ["HOME"] = os.environ["HERMES_HOME"] = str(home)
    run.isolate(home, {})
    commit = subprocess.check_output(["git", "-C", str(tree), "rev-parse", "HEAD"], text=True).strip()
    kit = run.rt.load_kit()
    kit["target"].update(session_id="payload-session", conversation_id="payload-conversation",
                         platform="telegram", context_length=200_000)
    modules = run.rt.load(tree, kit)[:2]
    rows = []
    for name in names:
        case = catalog[name]
        for mode in [args.id_mode] if args.id_mode else cases_3466.ID_MODES:
            uid = cases_3466.ID_MODES[mode]
            os.environ["LCM_HOST_MESSAGE_UID"] = uid
            root = out / name / mode
            result, active, on = drive(case, mode, root / "on", modules, kit, Reading(uid_mode=uid, system_rows=True))
            base, baseline, off = drive(case, mode, root / "off", modules, kit, None)
            fault, failing, faulted = drive(case, mode, root / "failing", modules, kit,
                                          Reading(True, uid_mode=uid, system_rows=True))
            checks = {
                "checkpoints": active == baseline == failing,
                "after-store rows": same_store_rows(on, off, faulted),
                "host UID bindings": on[1] == off[1] == faulted[1],
                "engine scores": result["engine"] == base["engine"] == fault["engine"],
                "observed errors": not result["observer_errors"],
                "missing injected errors": bool(fault["observer_errors"]),
            }
            result["B3_failures"] = [part for part, passed in checks.items() if not passed]
            result["B3"] = not result["B3_failures"]
            rows.append({"case": name, "size": case.size, "id_mode": mode, **result})
            (out / "card.json").write_text(json.dumps({"commit": commit, "rows": rows}, indent=2) + "\n")
            (out / "card.md").write_text(table(rows))
            if result["engine"]["B1_content_level"] and not args.allow_engine_loss:
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
