#!/usr/bin/env python3
"""Compare standalone Track S release-row paths, JSON keys, and JSON values."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from s2.s2lib.arms import PAIRED_VIEWS


# externalize.py puts the wall-clock time at the front and time_ns at the end.
PAYLOAD_NAME = re.compile(r"[0-9]{8}_[0-9]{6}_(.+_[0-9a-f]{12})_[0-9a-f]+\.json")
SUMMARY_TIMES = (
    "started", "finished", "replay_wall_s", "events.[].t_start", "events.[].t_end",
    "events.[].compress_wall_s", "events.[].levels.[].wall_s", "events.[].summariser_calls.[].t_start",
    "events.[].summariser_calls.[].timeout_s", "events.[].summariser_calls.[].latency_s",
    "reader_calls.[].calls.[].latency_s",
)
ANSWER_TIMES = ("wall_s", "attempts.[].wall_s", "attempts.[].usage.latency_s",
                "attempts.[].reader_calls.[].latency_s", "reader_calls.[].latency_s")
STORE_HASHES = ("isolation.db_sha256_before_probes", "isolation.db_sha256_after_probes",
                "isolation.snapshot_sha256_before_probes", "isolation.snapshot_sha256_after_probes")
NORMALISED_FIELDS = {
    "results.jsonl run id": ["[].run_id (trailing timestamp)", "[].answer_wall_s_batch"],
    "summary.json times and durations": SUMMARY_TIMES,
    "summary.json store hashes": STORE_HASHES,
    "answers/*.json durations": ANSWER_TIMES,
    "lcm-large-outputs/*.json timestamps": ["created_at"],
    "min-fill.jsonl store hash": ["[].messages_sha256_raw (timestamp-bearing raw rows; compares messages_sha256)"],
    "JSON/JSONL strings": ["absolute paths under the compared run root", "timestamps in known payload file names"],
    "relative file paths": ["timestamps in lcm-large-outputs file names"],
}


def key_paths(value, prefix=()):
    if isinstance(value, dict):
        for key, child in value.items():
            path = (*prefix, key)
            yield path
            yield from key_paths(child, path)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from key_paths(child, (*prefix, index))


def normalize(value, path, number_paths, hash_paths, normalize_text, result_rows):
    if isinstance(value, dict):
        return {key: normalize(child, (*path, key), number_paths, hash_paths, normalize_text, result_rows)
                for key, child in value.items()}
    if isinstance(value, list):
        return [normalize(child, (*path, None), number_paths, hash_paths, normalize_text, result_rows)
                for child in value]
    if type(value) in (int, float) and path in number_paths:
        return 0
    if isinstance(value, str):
        if path in hash_paths and re.fullmatch(r"[a-f0-9]{64}", value):
            return "STORE_SHA256"
        if result_rows and path == (None, "run_id"):
            value = re.sub(r"/[0-9]+$", "/TIMESTAMP", value)
        return normalize_text(value)
    return value


def field_paths(fields):
    return {tuple(None if part == "[]" else part for part in field.split(".")) for field in fields}


def inventory(root):
    if not root.is_dir():
        raise ValueError(f"missing release-row directory: {root}")
    paths, documents, payload_names = set(), {}, {}
    counts = dict(files=0, json=0, jsonl=0, payloads=0)
    files = sorted(p for p in root.rglob("*") if p.is_file())
    for file in files:
        if file.parent.name == "lcm-large-outputs" and (match := PAYLOAD_NAME.fullmatch(file.name)):
            payload_names[file.name] = f"TIMESTAMP_{match[1]}_TIMESTAMP.json"
    payload_refs = re.compile(r"(?<![\w.-])(?:" + "|".join(map(re.escape, payload_names))
                              + r")(?![\w.-])") if payload_names else None
    absolute_root = re.compile(re.escape(str(root.resolve())) + r"(?=/|$|[\s\x22'])")

    def normalize_text(value):
        value = absolute_root.sub("RUN_ROOT", value)
        return payload_refs.sub(lambda match: payload_names[match[0]], value) if payload_refs else value

    for file in files:
        path = file.relative_to(root)
        number_paths, hash_paths = (), ()
        if path.parent.name == "lcm-large-outputs":
            counts["payloads"] += 1
            path = path.with_name(payload_names.get(path.name, path.name))
            number_paths = ("created_at",)
        elif path.name == "summary.json":
            number_paths, hash_paths = SUMMARY_TIMES, STORE_HASHES
        elif path.parent.name == "answers":
            number_paths = ANSWER_TIMES
        elif path.name == "results.jsonl":
            number_paths = ("[].answer_wall_s_batch",)
        elif path.name == "min-fill.jsonl":
            hash_paths = ("[].messages_sha256_raw",)
        name = path.as_posix()
        paths.add(name)
        counts["files"] += 1
        if file.suffix == ".json":
            counts["json"] += 1
            value = json.loads(file.read_text())
        elif file.suffix == ".jsonl":
            counts["jsonl"] += 1
            value = [json.loads(line) for line in file.read_text().splitlines() if line.strip()]
        else:
            continue
        value = normalize(value, (), field_paths(number_paths), field_paths(hash_paths), normalize_text,
                          path.name == "results.jsonl")
        documents.setdefault(name, []).append(value)
    if not paths:
        raise ValueError(f"empty release-row directory: {root}")
    return paths, documents, counts


def value_diffs(old, new, path=()):
    if isinstance(old, dict) and isinstance(new, dict):
        for key in sorted(old.keys() & new.keys()):
            yield from value_diffs(old[key], new[key], (*path, key))
    elif isinstance(old, list) and isinstance(new, list):
        for index, (before, after) in enumerate(zip(old, new)):
            yield from value_diffs(before, after, (*path, index))
        if len(old) != len(new):
            yield (*path, min(len(old), len(new)))
    elif type(old) is not type(new) or old != new:
        yield path


def reader_setting_diffs(base, candidate):
    if "open_reader_settings" in base or "open_reader_settings" in candidate:
        default = PAIRED_VIEWS[-1]
        old = base.get("open_reader_settings", {default: base})
        new = candidate.get("open_reader_settings", {default: candidate})
        return {f"{name}:{field}": difference
                for name in sorted(old.keys() | new.keys())
                for field, difference in reader_setting_diffs(old.get(name, {}), new.get(name, {})).items()}
    differences = {}
    for label, before, after in (
        ("offered_tools", base.get("offered_tools"), candidate.get("offered_tools")),
        ("guidance.sha256", (base.get("guidance") or {}).get("sha256"),
         (candidate.get("guidance") or {}).get("sha256")),
    ):
        if before is None or after is None or before != after:
            differences[label] = dict(base=before, candidate=after)
    return differences


def open_run(document):
    arm = document.get("arm")
    return (any(key in document for key in ("offered_tools", "guidance", "open_reader_settings"))
            or isinstance(arm, dict) and arm.get("open", False)
            or isinstance(arm, str) and arm.endswith("-open"))


def needs_reader_settings(summary):
    # Both timing-only modes emit a prefix60k key, even when its value is null.
    return open_run(summary) and summary.get("status") != "UNSUPPORTED" and "prefix60k" not in summary


def run_reader_settings(documents):
    summary = documents.get("summary.json", [{}])[0]
    views = documents.get("views.json", [{}])[0]
    settings = {key: doc[key] for doc in (summary, views) for key in ("offered_tools", "guidance", "open_reader_settings")
                if doc.get(key) is not None}
    return settings, bool(settings or "views.json" in documents or needs_reader_settings(summary))


def compare_release_rows(base, candidate):
    before, base_docs, base_counts = inventory(base)
    after, candidate_docs, candidate_counts = inventory(candidate)
    base_meta, base_open = run_reader_settings(base_docs)
    candidate_meta, candidate_open = run_reader_settings(candidate_docs)
    settings = reader_setting_diffs(base_meta, candidate_meta) if base_open or candidate_open else {}
    key_changes, value_changes = {}, {}
    for name in sorted(base_docs.keys() & candidate_docs.keys()):
        old, new = base_docs[name], candidate_docs[name]
        if len(old) == len(new) == 1:
            old, new = old[0], new[0]
            if name.endswith("/summary.json") and (needs_reader_settings(old) or needs_reader_settings(new)):
                for field, difference in reader_setting_diffs(old, new).items():
                    if difference != settings.get(field):
                        settings[f"{name}:{field}"] = difference
        else:
            # More than one payload can have the same timestamp-free name.
            def sort_key(doc):
                return json.dumps(doc, sort_keys=True)

            old, new = sorted(old, key=sort_key), sorted(new, key=sort_key)
        old_keys, new_keys = set(key_paths(old)), set(key_paths(new))
        if old_keys != new_keys:
            key_changes[name] = {"removed": sorted(old_keys - new_keys, key=repr),
                                 "added": sorted(new_keys - old_keys, key=repr)}
        if differences := list(value_diffs(old, new)):
            value_changes[name] = differences
    removed, added = sorted(before - after), sorted(after - before)
    equal_payload_count = base_counts["payloads"] == candidate_counts["payloads"]
    return dict(passed=not (removed or added or key_changes or value_changes or settings) and equal_payload_count,
                base=base_counts, candidate=candidate_counts, normalized_paths=len(before),
                equal_payload_count=equal_payload_count, removed_files=removed, added_files=added,
                normalised_fields=NORMALISED_FIELDS, json_key_diffs=key_changes, json_value_diffs=value_changes,
                **({"reader_setting_diffs": settings} if settings else {}))


# Use the same offline tokenizer for both source trees, without changing either
# runner or the product. Make the reader fail on one batch, including its reread.
FAKE_RUNNER = """
import runpy
import sys
from pathlib import Path

runner, fail, *args = sys.argv[1:]
sys.path.insert(0, str(Path(runner).parent))
from s2lib import fakes, seam

load_engine = seam.load_engine
def offline_engine(*args, **kwargs):
    engine = load_engine(*args, **kwargs)
    engine.tokens._encoder_ready = True
    return engine
seam.load_engine = offline_engine

if fail == "reader-error":
    original = fakes.Reader.ask
    def ask(self, system, view, turns, replies):
        if "\\nS1-F11-1: " in turns[0]:
            raise RuntimeError("planted plain reader error")
        return original(self, system, view, turns, replies)
    fakes.Reader.ask = ask

sys.argv = [runner, *args]
runpy.run_path(runner, run_name="__main__")
"""


def replay_comparison(base, candidate, material, out):
    pin = subprocess.check_output(["git", "-C", str(base), "rev-parse", "HEAD"], text=True).strip()
    candidate_base = subprocess.check_output(["git", "-C", str(candidate), "rev-parse", "HEAD"], text=True).strip()
    candidate_changes = subprocess.check_output(
        ["git", "--no-optional-locks", "-C", str(candidate), "status", "--porcelain", "--untracked-files=normal"],
        text=True,
    )
    receipts = {}
    for case in ("success", "reader-error"):
        roots = []
        for label, checkout in (("base", base), ("candidate", candidate)):
            run_out = out / case / label
            run_out.mkdir(parents=True)
            env = dict(os.environ, TRACK_S_OUT=str(run_out), S2_RUN_ROOT=str(run_out / "lcmx-runs"),
                       TRACK_S_MATERIAL=str(material), S2_PRODUCT_WORKTREE=str(base), S2_PRODUCT_SHA=pin)
            arm = "LCMX-fleet-rc3"
            runner = checkout / "bench/instruments/compaction_probe/track_s/s2/run_s_lcmx.py"
            cmd = [sys.executable, "-B", "-c", FAKE_RUNNER, str(runner), case, "--arm", arm,
                   "--seed", "1", "--run", "plain", "--lane", "fake", "--reader", "fake",
                   "--turn-end-notify", "--checkpoints", "176,304"]
            with (run_out / "runner.log").open("x") as log:
                subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            root = run_out / "lcmx-runs" / arm / "seed-1" / "plain"
            if case == "reader-error":
                for cp in (176, 304):
                    answer = json.loads((root / f"cp-{cp}" / "answers" / "S1-B0.reread.json").read_text())
                    if answer["error"] != "RuntimeError: planted plain reader error":
                        raise ValueError(f"{root}: planted reader error did not run at checkpoint {cp}")
            roots.append(root)
        receipts[case] = compare_release_rows(*roots)
    return dict(passed=all(case["passed"] for case in receipts.values()), base_sha=pin,
                candidate_base_sha=candidate_base, candidate_dirty=bool(candidate_changes),
                normalised_fields=NORMALISED_FIELDS,
                cases=receipts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replay-material", type=Path, help="replay both source trees on synthetic seed-1 material")
    args = parser.parse_args(argv)
    if args.replay_material:
        receipt = args.out.resolve()
        result = replay_comparison(args.base.resolve(), args.candidate.resolve(), args.replay_material.resolve(),
                                   receipt.with_name(receipt.name + ".replays"))
    else:
        result = compare_release_rows(args.base, args.candidate)
    with args.out.open("x") as output:
        output.write(json.dumps(result, indent=2) + "\n")
    for case, receipt in result.get("cases", {"comparison": result}).items():
        if settings := receipt.get("reader_setting_diffs"):
            print(f"{case}: incomparable reader settings ({', '.join(settings)}). Use a matching baseline.")
        for name, keys in receipt["json_value_diffs"].items():
            for path in keys:
                print(f"{case}: {name} value differs at {path or '<root>'}")
        for name, keys in receipt["json_key_diffs"].items():
            print(f"{case}: {name} keys differ: {keys}")
    print(f"{'PASS' if result['passed'] else 'FAIL'} release-row value comparison: {args.out}")
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
