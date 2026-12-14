"""Summarize host-suite shard results per Hermes host and across hosts; mark incomplete hosts."""
import argparse
import os
from pathlib import Path
import xml.etree.ElementTree as ET

# When pytest writes two elements for one test (a failed call, then a teardown error), keep the worst.
RANK = {"passed": 0, "skipped": 1, "error": 2, "failed": 3}
SUMMARY_LIMIT = 900_000  # GitHub refuses a step summary over 1 MiB; the artifact keeps the whole report


def outcomes(report):
    """Map each test id in one JUnit file to passed, failed, error or skipped."""
    result = {}
    for case in ET.parse(report).getroot().iter("testcase"):
        tags = {child.tag for child in case}
        outcome = ("failed" if "failure" in tags else "error" if "error" in tags
                   else "skipped" if "skipped" in tags else "passed")
        key = f"{case.get('classname', '')}::{case.get('name', '')}"
        if RANK[outcome] >= RANK[result.get(key, "passed")]:
            result[key] = outcome
    return result


def read_host(results, host, shards):
    """Return (outcome per id, collected count or None, problems that make the host incomplete).

    shards=0 reads one unsharded run (`suite-<host>-all.xml`), which collects no separate id list."""
    def find(name):
        return next(results.rglob(name), None) if results.is_dir() else None

    ids, problems, prints = {}, [], set()
    for part in [f"shard-{shard}" for shard in range(1, shards + 1)] or ["all"]:
        label = part.replace("-", " ") if shards else "one-process run"
        listed, report, fingerprint = (find(f"suite-{host}-{part}{suffix}") for suffix in (".ids", ".xml", ".collection"))
        if fingerprint:
            prints.add(fingerprint.read_text().strip())
        if report is None:
            problems.append(f"{label}: no JUnit file")
            continue
        try:
            recorded = outcomes(report)
        except (OSError, ET.ParseError) as exc:
            problems.append(f"{label}: unreadable JUnit ({exc})")
            continue
        expected = len([line for line in listed.read_text().splitlines() if line.strip()]) if listed else None
        if expected is None and shards:
            problems.append(f"{label}: no id list")
        elif expected is not None and len(recorded) < expected:
            problems.append(f"{label}: {len(recorded)} of {expected} ids recorded")
        ids.update(recorded)
    if len(prints) > 1:
        problems.append("shards collected different test lists")
    collected = int(next(iter(prints)).split()[0]) if len(prints) == 1 else None
    return ids, collected, problems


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
        differ = []
        for key in sorted(set().union(*(ids for ids, _, _ in data.values()))):
            seen = {data[host][0].get(key) for host in hosts}
            if "passed" in seen and seen & {"failed", "error"}:
                differ.append(key)
        partial = [host for host in hosts if data[host][2]]
        lines += ["", "### Tests that fail or error on one host and pass on another", ""]
        if partial:
            lines += [f"Partial: {', '.join(partial)} did not record every test.", ""]
        lines += [f"{len(differ)} tests.", "", "Test | " + " | ".join(hosts), "--- | " + " | ".join("---" for _ in hosts)]
        for key in differ:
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
