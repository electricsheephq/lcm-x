#!/usr/bin/env python3
"""Convert a sha256-pinned LoCoMo file to dated Track S transcripts."""
from __future__ import annotations

import argparse
import calendar
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

if __package__:
    from .gen_material import token_counter
else:
    from gen_material import token_counter


SESSION = re.compile(r"session_([1-9][0-9]*)")
SESSION_DATETIME = "%I:%M %p on %d %B, %Y"
GOLD_FORMATS = (
    (10, ("%Y-%m-%d", "%Y/%m/%d", "%d %B %Y", "%d %B, %Y",
          "%B %d %Y", "%B %d, %Y", "%d %b %Y", "%d %b, %Y", "%b %d %Y", "%b %d, %Y")),
    (7, ("%Y-%m", "%B %Y", "%b %Y", "%B, %Y", "%b, %Y")),
    (4, ("%Y",)),
)


def gold_date(raw: object) -> str | None:
    text = " ".join(str(raw).split()).removesuffix(".").rstrip()
    text = re.sub(r"(?<![\w/-])([0-9]{1,2})(?:st|nd|rd|th)(?=[ ,])", r"\1", text, flags=re.IGNORECASE)
    for width, formats in GOLD_FORMATS:
        for fmt in formats:
            try:
                parsed = datetime.strptime(text, fmt)
            except ValueError:
                continue
            return parsed.date().isoformat()[:width]
    return None


def conversation_material(item: dict, offset: int) -> tuple[list, list, dict, int]:
    conv = item["conversation"]
    rows = [dict(id="R0", turn=0, role="system", content="This is a conversation transcript.", tool_call_id=None)]
    sessions, evidence_index = {}, {}
    previous = None
    keys = sorted((key for key in conv if SESSION.fullmatch(key)),
                  key=lambda key: int(key.removeprefix("session_")))
    for key in keys:
        written = datetime.strptime(conv[key + "_date_time"], SESSION_DATETIME)
        start = calendar.timegm(written.timetuple())
        end = calendar.timegm(written.replace(hour=23, minute=59, second=59).timetuple())
        first_row = len(rows)
        for k, turn in enumerate(conv[key]):
            stamp = min(start + k * offset, end)
            if previous is not None and stamp < previous:
                raise ValueError(f"timestamps decrease in sample {item['sample_id']} at {key} row {k}")
            previous = stamp
            index, dia_id = len(rows), turn["dia_id"]
            if dia_id in evidence_index:
                raise ValueError(f"duplicate dialogue ID in sample {item['sample_id']} at {key} row {k}")
            evidence_index[dia_id] = index
            role = "user" if turn["speaker"] == conv["speaker_a"] else "assistant"
            # The speaker's name leads the stored text (fmp's default speaker-prefix store text,
            # bench/fmp/delivery.py), so recall over the store can tell the participants apart.
            content = f"{turn['speaker']}: {turn['text']}"
            if turn.get("blip_caption"):
                content += "\n[Image: " + turn["blip_caption"] + "]"
            rows.append(dict(id=f"R{index}", turn=index, role=role, content=content, speaker=turn["speaker"],
                             tool_call_id=None, timestamp=stamp, locomo_session=key, dia_id=dia_id))
        if len(rows) > first_row:
            sessions[key] = dict(first_row=first_row, last_row=len(rows) - 1)
    if not sessions:
        raise ValueError(f"no turns in sample {item['sample_id']}")

    questions, unresolved = [], 0
    for i, qa in enumerate(item["qa"]):
        if qa["category"] != 2:
            continue
        raw = qa.get("answer")
        normalized = gold_date(raw)
        evidence = qa.get("evidence", [])
        evidence_rows = [evidence_index[ref] for ref in evidence if ref in evidence_index]
        unresolved += len(evidence) - len(evidence_rows)
        questions.append(dict(qid=f"{item['sample_id']}:{i}", question=qa["question"], gold_raw=raw,
                              gold_date=normalized, gold_parseable=normalized is not None, evidence_rows=evidence_rows))
    return rows, questions, sessions, unresolved


def json_lines(rows: list) -> bytes:
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows).encode("utf-8")


def convert(source: Path, expected_sha256: str, out: Path, offset: int) -> dict:
    if offset < 0:
        raise ValueError("row offset must be non-negative")
    payload = source.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != expected_sha256.lower():
        raise ValueError("input sha256 does not match")

    count_tokens = token_counter()
    materials = {}
    counts = dict(conversations=0, category_2=0, parseable=0, unresolved_evidence=0)
    for item in json.loads(payload):
        sample_id = str(item["sample_id"])
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", sample_id):
            raise ValueError("invalid sample ID")
        directory = out / f"seed-{sample_id}"
        if directory.exists() or directory.is_symlink() or directory in materials:
            raise ValueError(f"existing output or duplicate sample ID {sample_id}")
        rows, questions, sessions, unresolved = conversation_material(item, offset)
        files = {"transcript.jsonl": json_lines(rows), "facts.json": b"[]\n", "questions.jsonl": json_lines(questions)}
        manifest = dict(material_version="track-s-locomo-v1", source_sha256=digest, continuity=[],
                        decision_checkpoint=dict(row_index=len(rows) - 1,
                                                 tokens=sum(count_tokens(row["content"]) for row in rows)),
                        sessions=sessions, shas={name: hashlib.sha256(data).hexdigest() for name, data in files.items()})
        files["material.manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
        materials[directory] = files
        counts["conversations"] += 1
        counts["category_2"] += len(questions)
        counts["parseable"] += sum(question["gold_parseable"] for question in questions)
        counts["unresolved_evidence"] += unresolved

    for directory, files in materials.items():
        directory.mkdir(parents=True)
        for name, data in files.items():
            (directory / name).write_bytes(data)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--input-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--row-offset-seconds", required=True, type=int)
    args = parser.parse_args()
    try:
        counts = convert(args.input, args.input_sha256, args.out, args.row_offset_seconds)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
