# Exact-search rerun rehearsal

LCM-X v0.36.0 removed `recall_exact_rerun_enabled` and the paired run and
calibration commands. This checkout can still read completed reports, draw
queries, and build fixtures. To exercise the original two arms, use v0.35.0
and its instructions.

## Historical measurement on v0.35.0

Measure what `recall_exact_rerun_enabled` changes on one LCM-X store using the
reading rule in [RULE.md](RULE.md), fixed before any real store was read. The runner calls the host's `lcm_recall` dispatch
with shipped time limits and changes only the rerun switch between arms. The
offline query embedder uses a stored vector from the matching provider,
model and dimension. A generated run exercises the instrument. A decision about
the default requires a large real-store copy and belongs to the release manager.

## Run on a standalone store copy

From the repository root, set `STORE` to a closed, standalone SQLite snapshot,
`SCRATCH` to an isolated scratch directory and `RULE` to
`bench/instruments/exact_rerun_rehearsal/RULE.md` (the script checks its hash). Make an empty directory at
`$SCRATCH/home`. Choose a fresh name for `$SCRATCH/run`. The two queries below must show
`ready` and an active profile with usable vectors.

```bash
sqlite3 -readonly "$STORE" "SELECT value FROM metadata WHERE key='fts_stem_state';"
sqlite3 -readonly "$STORE" "SELECT provider,model_name,dim,task,revision FROM lcm_embedding_profile WHERE active=1 AND archived_at IS NULL;"
HOME="$SCRATCH/home" HERMES_HOME="$SCRATCH/home" python -B -m bench.instruments.exact_rerun_rehearsal.run draw --store "$STORE" --out "$SCRATCH/run"
HOME="$SCRATCH/home" HERMES_HOME="$SCRATCH/home" python -B -m bench.instruments.exact_rerun_rehearsal.run run --store "$STORE" --out "$SCRATCH/run" --rule "$RULE"
python -B -m bench.instruments.exact_rerun_rehearsal.run read --out "$SCRATCH/run" --rule "$RULE"
```

The runner rejects possible live profile directories, active SQLite writer locks
and journal sidecars. It checks the source fingerprint and makes its own SQLite
backup. Product writers and migrations can touch that private backup.
`private-queries.json` contains queries, target IDs and the hash key, and
`private-store.sqlite3` contains stored content. Keep the run directory private.
The public JSON allows only declared fields, typed numbers, booleans and nulls, fixed strings, and 64-digit hexadecimal keyed query hashes.
The reader checks those files and accepts the table only when it matches the rendered bytes exactly.

R groups equivalent word searches and counts past occurrences. D draws up to
50 identifiers and 25 quoted phrases per band with seed 20261217. Targets
match case-insensitively, require every quoted phrase and exclude LCM-X tool
results. The report counts unnamed tool results whose call could not identify
them, and those rows are also excluded. Reach counts an off-arm
cut in any round. The serial comparison uses queries cut off in at least two
rounds, and Help bootstraps whole paired queries across their three observations.
The other-query median uses the remaining serial queries. The four-call pass
uses the same order, arms and rounds in batches of up to four.

Allow for `13 × (|R| + |D|)` recalls including warm-up, plus serial retries and worker drains.
At the shipped eight-second limit, budget up to
`8 × (7 × (|R| + |D|) + 6 × ceil((|R| + |D|) / 4))` seconds for the recall
loops, plus startup and scans. A cap-heavy generated run can take tens of
minutes. Reserve roughly two times the source size in scratch for the private
backup and its migration journal, plus the index, query targets and records.

Prefixed models and
unmatched privacy revisions require their original settings. Any Python socket
attempt aborts the run. The measurement does not establish whether an agent
asks useful exact queries, whether the retrieved hits improve answers, or how
other stores behave.

## Generate and calibrate

```bash
HOME="$SCRATCH/home" HERMES_HOME="$SCRATCH/home" python -B -m bench.instruments.exact_rerun_rehearsal.run build --store "$SCRATCH/generated.sqlite3"
HOME="$SCRATCH/home" HERMES_HOME="$SCRATCH/home" python -B -m bench.instruments.exact_rerun_rehearsal.run build --store "$SCRATCH/calibrated.sqlite3" --rows 128 --repeats 256 --calibrate --test-limit 0.35
```

The fixture uses the product message, summary and vector writers. Calibration
grows the dense rows under a 300 MB page cap until a cut is followed by a
successful rerun. Use `--test-limit SECONDS` on build and run for generated tests.
Lowered-limit reports mark the title and verdict with `TEST`. Redraw and rerun
older artifacts that lack the tool-result count or run mode.
