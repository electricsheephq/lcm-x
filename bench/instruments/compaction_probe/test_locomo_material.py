"""Offline converter tests with synthetic LoCoMo-shaped material."""

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys

import pytest

from bench.instruments.compaction_probe.gen_material import token_counter
from bench.instruments.compaction_probe.locomo_material import conversation_material, convert


CLI = Path(__file__).with_name("locomo_material.py")


@pytest.fixture
def sample():
    return dict(sample_id="conv-fixture", conversation=dict(
        speaker_a="A", speaker_b="B",
        session_2_date_time="12:01 am on 2 January, 2024",
        session_2=[dict(speaker="B", text="Next day", dia_id="D2:1")],
        session_1_date_time="11:58 pm on 1 January, 2024",
        session_1=[
            dict(speaker="A", text="First note", dia_id="D1:1"),
            dict(speaker="B", text="A picture", dia_id="D1:2", blip_caption="an apple"),
            dict(speaker="A", text="Last note", dia_id="D1:3"),
        ],
    ), qa=[
        dict(category=1, question="Excluded?", answer="2024"),
        dict(category=2, question="When?", answer="1st January 2024", evidence=["D2:1", "D1:1"]),
        dict(category=2, question="Which month?", answer="Jan 2024", evidence=["D1:2"]),
        dict(category=2, question="Which year?", answer=2024),
        dict(category=2, question="When else?", answer="early 2024", evidence=["D9:1"]),
        dict(category=2, question="Which date?", answer="2024-02-30"),
        dict(category=2, question="Which dates?", answer="2024-01-01 and 2024-01-02"),
        dict(category=5, question="Excluded too?", adversarial_answer="2024"),
    ])


def write_input(path, sample):
    data = json.dumps([sample]).encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def cli(path, digest, out, *args, tz="UTC"):
    return subprocess.run(
        [sys.executable, str(CLI), "--input", str(path), "--input-sha256", digest, "--out", str(out), *args],
        env=dict(os.environ, TZ=tz), capture_output=True, text=True, timeout=30,
    )


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_cli_bytes_are_repeatable_and_timezone_independent(tmp_path, sample):
    path = tmp_path / "input.json"
    digest = write_input(path, sample)
    outputs = []
    for i, tz in enumerate(("UTC", "UTC", "Asia/Bangkok")):
        out = tmp_path / f"out-{i}"
        result = cli(path, digest, out, "--row-offset-seconds", "90", tz=tz)
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout) == dict(conversations=1, category_2=6, parseable=3, unresolved_evidence=1)
        (directory,) = out.iterdir()
        assert directory.name == "seed-conv-fixture"
        outputs.append({file.name: file.read_bytes() for file in directory.iterdir()})
    assert outputs[0] == outputs[1] == outputs[2]


def test_rows_questions_and_manifest(tmp_path, sample):
    path = tmp_path / "input.json"
    digest = write_input(path, sample)
    convert(path, digest, tmp_path / "out", 90)
    directory = tmp_path / "out/seed-conv-fixture"
    assert {p.name for p in directory.iterdir()} == {
        "facts.json", "transcript.jsonl", "questions.jsonl", "material.manifest.json",
    }
    rows = lines(directory / "transcript.jsonl")
    assert rows[0] == dict(id="R0", turn=0, role="system", content="This is a conversation transcript.", tool_call_id=None)
    assert [row["id"] for row in rows] == ["R0", "R1", "R2", "R3", "R4"]
    assert [row["turn"] for row in rows] == list(range(5))
    assert [row["role"] for row in rows[1:]] == ["user", "assistant", "user", "assistant"]
    assert [row["dia_id"] for row in rows[1:]] == ["D1:1", "D1:2", "D1:3", "D2:1"]
    assert all(row["tool_call_id"] is None for row in rows)
    assert rows[2]["content"] == "B: A picture\n[Image: an apple]"
    assert [row["speaker"] for row in rows[1:]] == ["A", "B", "A", "B"]
    timestamps = [row["timestamp"] for row in rows[1:]]
    # 2024-01-01 00:00:00 UTC = 1704067200; 23:58 is 86280 seconds later.
    assert timestamps == [1704153480, 1704153570, 1704153599, 1704153660]
    written_dates = {"session_1": "2024-01-01", "session_2": "2024-01-02"}
    assert all(datetime.fromtimestamp(row["timestamp"], timezone.utc).date().isoformat()
               == written_dates[row["locomo_session"]] for row in rows[1:])

    assert json.loads((directory / "facts.json").read_bytes()) == []
    manifest = json.loads((directory / "material.manifest.json").read_bytes())
    assert manifest == dict(
        material_version="track-s-locomo-v1", source_sha256=digest, continuity=[],
        decision_checkpoint=dict(row_index=4, tokens=sum(token_counter()(row["content"]) for row in rows)),
        sessions={"session_1": dict(first_row=1, last_row=3), "session_2": dict(first_row=4, last_row=4)},
        shas={name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
              for name in ("facts.json", "transcript.jsonl", "questions.jsonl")},
    )
    questions = lines(directory / "questions.jsonl")
    assert questions == [
        dict(qid=f"conv-fixture:{i}", question=sample["qa"][i]["question"], gold_raw=sample["qa"][i]["answer"],
             gold_date=date, gold_parseable=date is not None, evidence_rows=evidence)
        for i, (date, evidence) in enumerate((
            ("2024-01-01", [4, 1]), ("2024-01", [2]), ("2024", []), (None, []), (None, []), (None, []),
        ), 1)
    ]


@pytest.mark.parametrize("error", ["digest", "offset", "chronology"])
def test_cli_rejects_invalid_input_without_writing(tmp_path, sample, error):
    if error == "chronology":
        sample["conversation"]["session_2_date_time"] = "11:59 pm on 1 January, 2024"
    path, out = tmp_path / "input.json", tmp_path / "out"
    digest = write_input(path, sample)
    args = [] if error == "offset" else ["--row-offset-seconds", "90"]
    result = cli(path, "0" * 64 if error == "digest" else digest, out, *args)
    assert result.returncode == 2, result.stderr
    assert {"digest": "sha256 does not match", "offset": "--row-offset-seconds", "chronology": "timestamps decrease"}[
        error] in result.stderr
    assert not out.exists()


@pytest.mark.parametrize(("raw", "expected"), [
    ("May, 2023", "2023-05"),
    ("23 March, 2022.", "2022-03-23"),
    ("August 2023.", "2023-08"),
])
def test_parseable_gold_dates(sample, raw, expected):
    sample["qa"] = [dict(category=2, question="When?", answer=raw)]
    _, (question,), _, _ = conversation_material(sample, 1)
    assert (question["gold_parseable"], question["gold_date"]) == (True, expected)


def test_relative_and_hedged_golds_stay_unparseable(sample):
    sample["qa"] = [
        dict(category=2, question="When?", answer=raw)
        for raw in ("the week before 9 June 2023", "the week before 9 June 2023.", "around Jun, 2023.", "  Jun, 2023.  ")
    ]
    _, questions, _, _ = conversation_material(sample, 1)
    for question in questions[:-1]:
        assert (question["gold_parseable"], question["gold_date"]) == (False, None)
    control = questions[-1]
    assert (control["gold_parseable"], control["gold_date"]) == (True, "2023-06")


def test_speaker_names_reach_the_stored_text(sample):
    # Swapping the two participants' names must change what the reader and the store see.
    rows, _, _, _ = conversation_material(sample, 1)
    again, _, _, _ = conversation_material(json.loads(json.dumps(sample)), 1)
    assert rows == again
    swap = {"A": "B", "B": "A"}
    conv = sample["conversation"]
    conv["speaker_a"], conv["speaker_b"] = swap[conv["speaker_a"]], swap[conv["speaker_b"]]
    for key in ("session_1", "session_2"):
        for turn in conv[key]:
            turn["speaker"] = swap[turn["speaker"]]
    swapped, _, _, _ = conversation_material(sample, 1)
    assert [row["role"] for row in swapped] == [row["role"] for row in rows]
    assert [row["content"] for row in swapped[1:]] != [row["content"] for row in rows[1:]]
    assert swapped[1]["content"] == "B: First note"
