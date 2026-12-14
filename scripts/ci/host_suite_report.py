"""Summarize host-suite shard results per Hermes host and across hosts; mark incomplete hosts."""
import argparse
import os
from pathlib import Path
import xml.etree.ElementTree as ET

# When pytest writes two elements for one test (a failed call, then a teardown error), keep the worst.
RANK = {"passed": 0, "skipped": 1, "error": 2, "failed": 3}
NAMES = {"exit": "exit status", "xml": "JUnit file", "ids": "id list", "collection": "fingerprint"}
SUMMARY_LIMIT = 900_000  # GitHub refuses a step summary over 1 MiB; the artifact keeps the whole report


def keep_worst(result, key, outcome):
    if RANK[outcome] >= RANK[result.get(key, "passed")]:
        result[key] = outcome


def outcomes(report):
    """Map each test id in one JUnit file to passed, failed, error or skipped."""
    result = {}
    for case in ET.parse(report).getroot().iter("testcase"):
        tags = {child.tag for child in case}
        outcome = ("failed" if "failure" in tags else "error" if "error" in tags
                   else "skipped" if "skipped" in tags else "passed")
        if not case.get("classname") and outcome == "skipped":
            continue  # a module skipped at collection has no test id; a sharded run never records it
        keep_worst(result, f"{case.get('classname', '')}::{case.get('name', '')}", outcome)
    return result


def read_host(results, host, shards):
    """Return (outcome per id, declared total or None, problems that make the host incomplete).

    Complete needs positive evidence: every part (`shard-N`, or `all` for one unsharded run when
    shards=0) has pytest exit status 0 or 1, a readable JUnit file, an id list and a collection
    fingerprint; the fingerprints agree; the id lists are disjoint and add up to the declared total;
    and the distinct ids recorded equal that total."""
    def find(name):
        return next(results.rglob(name), None) if results.is_dir() else None

    ids, problems, prints, listed = {}, [], set(), []
    for part in [f"shard-{shard}" for shard in range(1, shards + 1)] or ["all"]:
        label = part.replace("-", " ") if shards else "one-process run"
        files = {kind: find(f"suite-{host}-{part}.{kind}") for kind in ("exit", "xml", "ids", "collection")}
        missing = [NAMES[kind] for kind, path in files.items() if path is None]
        if missing:
            problems.append(f"{label}: no {', '.join(missing)}")
        status = files["exit"].read_text().strip() if files["exit"] else None
        if status is not None and status not in {"0", "1"}:
            problems.append(f"{label}: pytest exit status {status or 'empty'}")
        if files["collection"]:
            prints.add(files["collection"].read_text().strip())
        if files["ids"]:
            listed += [line for line in files["ids"].read_text().splitlines() if line.strip()]
        if files["xml"]:
            try:
                for key, outcome in outcomes(files["xml"]).items():
                    keep_worst(ids, key, outcome)
            except (OSError, ET.ParseError) as exc:
                problems.append(f"{label}: unreadable JUnit ({exc})")
    total = None
    if len(prints) == 1:
        # The collector writes this file directly, so an interrupted run can leave it empty or cut short.
        try:
            total = int(next(iter(prints)).split()[0])
        except (IndexError, ValueError):
            problems.append("unreadable fingerprint")
    if len(prints) > 1:
        problems.append("parts collected different test lists")
    if len(set(listed)) != len(listed):
        problems.append("id lists overlap")
    if total is not None and len(listed) != total:
        problems.append(f"id lists hold {len(listed)} of {total} collected ids")
    if total is not None and len(ids) != total:
        problems.append(f"{len(ids)} of {total} ids recorded")
    return ids, total, problems


def build(results, hosts, shards):
    """Return (markdown report, whether every host is complete and clean)."""
    data = {host: read_host(results, host, shards) for host in hosts}
    lines = ["## Host suite report", "",
             "Host | Passed | Failed | Errors | Skipped | Recorded / collected | Result",
             "--- | ---: | ---: | ---: | ---: | ---: | ---"]
    clean = True
    for host, (ids, collected, problems) in data.items():
        counts = {name: 0 for name in RANK}
        for outcome in ids.values():
            counts[outcome] += 1
        bad = counts["failed"] or counts["error"]
        clean = clean and not bad and not problems
        verdict = ("INCOMPLETE: " + "; ".join(problems) if problems else "failures" if bad else "clean")
        lines.append(f"{host} | {counts['passed']} | {counts['failed']} | {counts['error']} | {counts['skipped']}"
                     f" | {len(ids)} / {collected if collected is not None else 'unknown'} | {verdict}")
    if len(hosts) > 1:
        against_pass, against_other = [], []
        for key in sorted(set().union(*(ids for ids, _, _ in data.values()))):
            seen = {data[host][0].get(key) for host in hosts}
            if seen & {"failed", "error"}:
                if "passed" in seen:
                    against_pass.append(key)
                if seen & {"skipped", None}:
                    against_other.append(key)
        partial = [host for host in hosts if data[host][2]]
        if partial:
            lines += ["", f"Partial: {', '.join(partial)} did not record every test."]
        for title, keys in (("Tests that fail or error on one host and pass on another", against_pass),
                            ("Tests that fail or error on one host and are skipped or not recorded on another",
                             against_other)):
            lines += ["", f"### {title}", "", f"{len(keys)} tests.", "",
                      "Test | " + " | ".join(hosts), "--- | " + " | ".join("---" for _ in hosts)]
            for key in keys:
                cell = key.replace("|", "\\|")  # parametrized ids can hold "|", which would split the cell
                lines.append(f"`{cell}` | " + " | ".join(data[host][0].get(key, "not recorded") for host in hosts))
    return "\n".join(lines) + "\n", clean


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="folder holding the downloaded shard artifacts")
    parser.add_argument("--hosts", required=True, help="comma-separated host keys the run selected")
    parser.add_argument("--shards", type=int, default=4, help="shards per host; 0 for one unsharded run")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    hosts = [host.strip() for host in args.hosts.split(",") if host.strip()]
    if not hosts:
        print("No hosts given; nothing to report.")
        return 2
    text, clean = build(args.results, hosts, args.shards)
    args.out.write_text(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
            summary.write(text if len(text) < SUMMARY_LIMIT else
                          text.split("\n### ", 1)[0] + "\nDifferences are too long for the summary; read the report artifact.\n")
    print(text)
    # The report never turns a run green: an incomplete or failing host fails this job too.
    return 0 if clean else 1


if __name__ == "__main__":
    raise SystemExit(main())
