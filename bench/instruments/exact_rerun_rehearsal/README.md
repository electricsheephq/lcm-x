# Exact-search rerun rehearsal

Measure what `recall_exact_rerun_enabled` changes on one LCM-X store using the
predeclared reading rule. The runner calls the host's `lcm_recall` dispatch
with shipped time limits and changes only the rerun switch between arms. The
offline query embedder uses a stored vector from the matching provider,
model and dimension. A generated run exercises the instrument. A decision about
the default requires a large real-store copy and belongs to the release manager.

## Run on a standalone store copy

From the repository root, set `STORE` to a closed, standalone SQLite snapshot,
`SCRATCH` to an isolated scratch directory and `RULE` to the fixed
`RULE-exact-rerun-rehearsal-20261217.md`. Make an empty directory at
`$SCRATCH/home`. Choose a fresh name for `$SCRATCH/run`.

```bash
HOME="$SCRATCH/home" HERMES_HOME="$SCRATCH/home" python -B -m bench.instruments.exact_rerun_rehearsal.run draw --store "$STORE" --out "$SCRATCH/run"
HOME="$SCRATCH/home" HERMES_HOME="$SCRATCH/home" python -B -m bench.instruments.exact_rerun_rehearsal.run run --store "$STORE" --out "$SCRATCH/run" --rule "$RULE"
python -B -m bench.instruments.exact_rerun_rehearsal.run read --out "$SCRATCH/run" --rule "$RULE"
```

The runner rejects possible live profile directories, active SQLite writer locks
and journal sidecars. It checks the source fingerprint and makes its own SQLite
backup. Product writers and migrations can touch that private backup.
`private-queries.json` contains queries and target IDs, and
`private-store.sqlite3` contains stored content. Keep the run directory private.
The public index, call files and rendered table pass a leak check before
publication. The reader opens the public files and recomputes the audited table.

R follows historical tool-call occurrence order, including repeated calls. D
draws 50 identifiers and 25 quoted phrases per frequency band with seed
20261217. Target matching is case-sensitive and literal on stored message
content, with query double quotes treated as syntax. Reach counts an off-arm
cut in any round. The serial comparison uses queries cut off in at least two
rounds, and Help bootstraps whole paired queries across their three observations.
The other-query median uses the remaining serial queries. The four-call pass
uses the same order, arms and rounds in batches of up to four.

Allow for `12 × (|R| + |D|)` recalls and the time to scan and copy the database.
At the shipped eight-second limit, budget up to
`8 × (6 × (|R| + |D|) + 6 × ceil((|R| + |D|) / 4))` seconds for the recall
loops, plus startup and scans. A cap-heavy generated run can take tens of
minutes. Reserve roughly two times the source size in scratch for the private
backup and its migration journal, plus the index, query targets and records.
Target IDs and candidate counts also use memory, which grows with the store.

A real copy can be unreadable if it lacks enough queries in a frequency band,
usable matching vectors, or enough first-search cuts. Prefixed models and
unmatched privacy revisions require their original settings. Any Python socket
attempt aborts the run. The measurement does not establish whether an agent
asks useful exact queries, whether the retrieved hits improve answers, or how
other stores behave.

## Generate and calibrate

```bash
HOME="$SCRATCH/home" HERMES_HOME="$SCRATCH/home" python -B -m bench.instruments.exact_rerun_rehearsal.run build --store "$SCRATCH/generated.sqlite3"
HOME="$SCRATCH/home" HERMES_HOME="$SCRATCH/home" python -B -m bench.instruments.exact_rerun_rehearsal.run build --store "$SCRATCH/calibrated.sqlite3" --rows 8192 --calibrate
```

The fixture uses the product message, summary and vector writers. Calibration
grows the dense rows under an 8 GB SQLite page cap until the real clock cuts
both identifier probes. The full draw and run still have to reach the rule's
30-query bar.
