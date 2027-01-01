# Real summaries for the date-default comparison

This describes the earlier all-on experiment. The smaller candidates reuse its writer replies.
Do not repeat the writer stage to choose between them.

Use the paired inputs in the CX-DATES worktree. Read [the frozen rules](BARS.md) first.
Only the owner runs the model. From the root of that worktree, keep the same source through replay.

```sh
D=bench/instruments/date_readers
R=candidate-runs/CX-DATES/real
shasum -a 256 -c "$R/stage-1.sha256" &&
python3 -B "$D/readers.py" 1 &&
python3 -B "$D/readers.py" build &&
shasum -a 256 -c "$R/stage-2.sha256" &&
python3 -B "$D/readers.py" 2 &&
python3 -B "$D/score.py" > "$R/scores.json"
```

The first batch makes 48 summaries, the second makes 48 reads. The runner uses the same
Codex CLI as the earlier comparison. It saves each answer in `replies-1.jsonl` or
`replies-2.jsonl`. A shared `attempts.txt` counts started jobs including failures. On a
transport failure, rerun the same stage. Leave the ledger and all replies in place.
The runner counts CLI invocations. It has no visibility into a provider's internal retries.

The build command sends the synthetic writer replies to the Linux test runner. It checks the
original writer requests and uses LCM-X to render what the reader will see. Its checksum includes
the first replies. If replay fails, keep the job number and both input and output files. Do not edit
answers, replace rejected outputs, change a cutoff or continue to the reader stage with missing data.
The scorer's pass flag covers this comparison only. The smaller variants are scored separately against the frozen all-on results.

The worktree holds the generated files separately from Git. The original, pre-reply Linux capture
comes from `tests/test_real_date_requests.py::test_export_real_requests -s` on the date candidate.
For a fresh pre-reply capture, use the same Linux runner from the workspace, then pass the returned
job receipt path to the command below from the repository root. Do this only for an empty run.
A later capture from changed source is a separate experiment.

```sh
python3 -B -c 'import sys
sys.path.insert(0,"bench/instruments/date_readers")
from readers import ROOT, Path, decode, freeze, verify
ROOT.mkdir(parents=True, exist_ok=True)
freeze(1,decode(Path(sys.argv[1])))
verify(1)' "$RECEIPT"
```

The frozen writer file has SHA-256 `3b4e8c1ac0cea770c6f699e6e3803f5c6b8a433ec9b99604d8d3e6039c5209c4`.
The corresponding stage-one manifest has SHA-256 `20bb2323730d764bf8927454d38766755114b8c66c50f04031d1cf3e8b41504d`.
