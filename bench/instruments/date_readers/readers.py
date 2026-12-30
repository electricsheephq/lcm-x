"""Owner-run two-stage experiment. All product execution is through the Linux test runner."""

from concurrent.futures import ThreadPoolExecutor
import base64
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import threading
import zlib

HERE = Path(__file__).resolve().parent
TREE = HERE.parents[2]
ROOT = TREE / "candidate-runs/CX-DATES/real"
LEDGER = ROOT / "attempts.txt"
LOCK = threading.Lock()
IDS = {f"{i}-{arm}" for i in range(24) for arm in ("main", "on")}
TEST = TREE / "tests/test_real_date_requests.py"
ENV = {k: v for k, v in os.environ.items() if k != "CODEX_HOME" and
       not k.startswith(("LCM_", "HERMES_", "ANTHROPIC_", "CLAUDE"))}


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def replies(stage, complete=True):
    path = ROOT / f"replies-{stage}.jsonl"
    data = rows(path) if path.exists() else []
    result = {r["id"]: r["reply"] for r in data}
    if (len(data) != len(result) or not result.keys() <= IDS or (complete and result.keys() != IDS)
            or not all(isinstance(s, str) and s.strip() for s in result.values())):
        raise ValueError(f"missing, repeated or invalid replies in stage {stage}")
    return result


def frozen(path, content):
    if path.exists():
        if path.read_text() != content:
            raise ValueError(f"frozen file changed: {path.name}")
    else:
        with path.open("x") as out:
            out.write(content)


def checksum(paths):
    return "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(TREE)}\n" for p in paths)


def verify(stage):
    for n in range(1, stage + 1):
        for line in (ROOT / f"stage-{n}.sha256").read_text().splitlines():
            digest, name = line.split()
            if hashlib.sha256((TREE / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"frozen input changed: {name}")


def decode(receipt):
    result = json.loads(receipt.read_text())
    if result["rc"]:
        raise RuntimeError(f"Linux replay failed: {receipt.stem}")
    data = [json.loads(zlib.decompress(base64.b64decode(blob)))
            for blob in re.findall(r"LEAFDATA (\S+) LEAFEND", result["out"])]
    if {r["id"] for r in data} != IDS or len(data) != len(IDS):
        raise ValueError("incomplete export")
    return data


def reader(row):
    questions = "\n".join(f"{n}. {q}" for n, q in enumerate(row["questions"], 1))
    return (f"Use no tools. Read only this fictional summary. Answer in {row['zone']} local calendar days. "
            "Covers gives the range of messages. A citation day dates the message. "
            "Return just a JSON array of 26 strings in order. Use ? for anything you cannot establish. "
            "Use YYYY-MM-DD for the first six dates and digits for counts.\n\n"
            + row["summary"] + "\n\n" + questions)


def freeze(stage, data):
    path = ROOT / f"inputs-{stage}.jsonl"
    records = []
    for r in data:
        if stage == 1:
            prompt = "\n\n".join(m["content"] for m in r["request"]["messages"])
            records.append(dict(id=r["id"], prompt=prompt, request=r["request"], answers=r["answers"],
                                questions=r["questions"], zone=r["zone"]))
        else:
            records.append(dict(id=r["id"], prompt=reader(r), costs=r["costs"], summary=r["summary"]))
    frozen(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    paths = [path, ROOT / "replies-1.jsonl"] if stage == 2 else [
        path, TEST, HERE / "BARS.md", HERE / "readers.py", HERE / "score.py", *sorted(TREE.glob("*.py"))]
    frozen(ROOT / f"stage-{stage}.sha256", checksum(paths))


def build():
    verify(1)
    replies(1)
    base = TREE.parents[2]
    print(TREE, subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=TREE, text=True).strip())
    cmd = ["python3", "-I", "r.py", "inv/CX-DATES/tree", "tests/test_real_date_requests.py::test_export_real_requests",
           "-s", "--tb=short"]
    done = subprocess.run(cmd, cwd=base, env=dict(os.environ, RTIMEOUT="300"), text=True, capture_output=True)
    print(done.stderr)
    job = re.search(r"job (\S+) in (\S+)", done.stderr)
    if not job or done.returncode:
        raise RuntimeError("inspect the Linux replay receipt before proceeding")
    data = decode(base / job[2] / (job[1] + ".done"))
    verify(1)
    original = {r["id"]: r for r in rows(ROOT / "inputs-1.jsonl")}
    for r in data:
        if any(original[r["id"]][k] != r[k] for k in ("request", "questions", "answers", "zone")):
            raise ValueError("writer input drift")
    freeze(2, data)


def ask(task):
    stage, key, prompt = task
    with LOCK:
        number = len(LEDGER.read_text().splitlines())
        if number >= 240:
            raise RuntimeError("attempt cap reached")
        with LEDGER.open("a") as out:
            print(stage, key, file=out, flush=True)
            os.fsync(out.fileno())
    cwd = TREE / ".pytest_cache/date-real" / str(number)
    cwd.mkdir(parents=True)
    output = cwd / "reply.txt"
    cmd = ["codex", "exec", "-m", "gpt-6.1-sol", "-c", 'model_reasoning_effort="low"', "-s", "read-only",
           "--skip-git-repo-check", "--ephemeral", "--no-read-memories", "--no-subagents", "--web-search", "disabled",
           "-c", "project_doc_max_bytes=0", "--cd", str(cwd), "-o", str(output), "-"]
    try:
        proc = subprocess.run(cmd, input=prompt, text=True, capture_output=True, timeout=300, env=ENV, cwd=cwd)
    except subprocess.TimeoutExpired:
        return False
    if proc.returncode or not output.exists() or not (reply := output.read_text().strip()):
        return False
    with LOCK:
        with (ROOT / f"replies-{stage}.jsonl").open("a") as out:
            print(json.dumps(dict(id=key, reply=reply)), file=out, flush=True)
            os.fsync(out.fileno())
    return True


def run(stage):
    verify(stage)
    answered = replies(stage, complete=False)
    tasks = [(stage, r["id"], r["prompt"]) for r in rows(ROOT / f"inputs-{stage}.jsonl")]
    random.Random(481).shuffle(tasks)
    todo = [t for t in tasks if t[1] not in answered]
    with ThreadPoolExecutor(4) as pool:
        while todo:
            used = len(LEDGER.read_text().splitlines())
            size = min(4 if used else 1, 240 - used)
            if size <= 0:
                raise SystemExit("240 attempts spent")
            if not all(list(pool.map(ask, todo[:size]))):
                raise SystemExit("Missing CLI output. Check the attempt count before resuming.")
            todo = todo[size:]
    print("stage", stage, "complete", len(replies(stage)), "total attempts", len(LEDGER.read_text().splitlines()))


if __name__ == "__main__":
    with LEDGER.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        {"1": lambda: run(1), "build": build, "2": lambda: run(2)}[sys.argv[1]]()
