# Track S run kit

Bench-only instruments for the v0.27.0 Track S gate: the S2 engine-direct replay driver,
the offline scorer, paired analysis, and the reported S1/S4 external-arm drivers.
Related work: [#898](https://github.com/electricsheephq/lcm-x/issues/898),
[#660](https://github.com/electricsheephq/lcm-x/issues/660), and
[#659](https://github.com/electricsheephq/lcm-x/issues/659).
No product behavior changes. Keep this work draft until the v0.26.0 GA.

## Day-boundary cell

The [offline day-boundary cell](boundary/README.md) compares UTC dates with
explicit local-day bounds through the real tools on raw and compacted stores.

## C1 deep continuity

Generate each seed with `gen_material.py --seed N --out-dir DIR --deep`, then
run `verify_material.py DIR`. The generator emits `track-s-deep-v2` with two
threads and stale-history answer keys in `deep_metadata.json`. Legacy v3/v4
generation is unchanged; frozen `track-s-deep-v1` inputs still score.
Requested rows 176/304 shift to 177/305 to include paired tool results; the
remaining checkpoints are 600/900/1023, all zero-based and inclusive.
`s2/run_c1.py --help` describes the explicit scratch, product, material, host
and evidence roots. It pins v0.28.1 and uses `gpt-6.1-sol` low through
`codex exec` for summary and reader calls. The shared C1 budget serializes calls,
reads weekly counters every 50 calls, pauses ten minutes at 85% or on 429,
and stops after three consecutive blocks. Completed matching runs are skipped.
Post-compaction probes require exact request/constraint/host quotes and an
allowed audit action. Re-score retained snapshots with
`decision/score_deep.py --run-root RUNS --material MATERIAL --logs LOGS --out OUT
--expected-product-sha PRODUCT_SHA --expected-host-sha HOST_SHA`.
The expected pin for each selected arm is required; missing or mismatched pins
make the evidence incomplete. `score_decision.py` accepts the same pin flags.
Wait means engine compress wall grouped by turn, not live-host latency. Token
usage from Codex is explicitly estimated. Missing cells remain incomplete.

## Inputs and outputs

Use Python 3.11+ (S4 uses Python 3.12+), bash 3.2+, and a clean product checkout.
The driver requires `S2_PRODUCT_WORKTREE`; set `S2_PRODUCT_SHA` to that checkout's exact
commit (the retained historical default is v0.24.8 GA). The seam refuses a different
commit or tracked modifications. `TRACK_S_OUT` is required for driver output;
`TRACK_S_MATERIAL` points to generated material. Both should be outside the repo.
`GLM_API_KEY` comes only from the caller's environment. No key files are read by GLM.
Runs, stores, material, logs, credentials, and receipts are never source artifacts.

## Paired views

`run_views.py` scores C0, C1, LCMX-fleet-rc3, and its open view from the same
checkpoints. In paired mode the seam requires the exact pinned HEAD and checks
Git status for tracked and untracked changes outside `bench/` and `tests/`.
Each paired open view starts from the plain answers and re-asks only exact
abstentions, ignoring case, punctuation, and whitespace. The reader receives
one question per prompt. Compare paired open results with runs using this protocol.
The open view offers ten tools named by the product's tool descriptions and
recall guidance. They are `lcm_grep`, `lcm_expand_query`, `lcm_describe`,
`lcm_recall`, `lcm_expand`, `lcm_load_session`, `lcm_recent`,
`lcm_compile_evidence`, `lcm_evidence_pack`, and `lcm_compute`. The expanded
tool list sets a new baseline. Compare open-view scores only with runs that
offer the same tools. This also applies to standalone `-open` arms.

The fake-route oracle searches using the last word of the question and checks for
literal matches using the answer key. It uses `lcm_expand` to open clipped search
hits and follow externalized payload references. The smoke checks replay, tool
wiring, and scoring. C1 and plain score 0 of 60 by construction because the
planted facts precede the tail and fake summaries contain none.

With the product and material environment set as above, run a synthetic smoke
into a fresh output directory:

```bash
KIT=bench/instruments/compaction_probe/track_s
python3 -B "$KIT/run_views.py" --seed 1 --out "$VIEWS_OUT" --lane fake --reader oracle
```

Repeat `--guidance-file PATH` or `--guidance-file LABEL=PATH` to test several
UTF-8 texts of up to 16,000 characters each. Labels default to the filename
stem and must be unique, using only letters, digits, dashes and underscores.
`--default-guidance` adds the product's recall policy under the reserved label
`policy`. With no files, the product policy is used under the original open
view name, with or without the flag.

Each file adds an `<arm>-open@<label>` view in `views.json`,
`views.md` and the scorecard filenames. The label also applies when using a
single file, which changes the name used by the earlier single-file driver.
One replay freezes each checkpoint. Each re-asked probe gets a fresh clone
and its own tool budget, shared with its retry. C0, C1 and plain run once
per checkpoint. The report records each variant's tools, guidance source,
SHA-256 and character count, rejected and refused call totals per checkpoint,
and score flips against plain. The second-pass table shows how many probes
were re-asked, searched, and recovered, along with trap abstention and reader
usage. An open view
and its named baseline must have matching tool lists and guidance hashes.
For paired output, plain baseline eligibility uses the reader, summary lane
and material.

```bash
python3 -B "$KIT/run_views.py" --seed 1 --out "$VIEWS_GUIDANCE_OUT" --lane fake --reader oracle \
  --guidance-file "$GUIDANCE_DIR/short.txt" --guidance-file detailed="$GUIDANCE_DIR/long.txt" \
  --default-guidance
```

### Deep-compaction arms on v3 material

Choose an arm with `--arm` and give each arm a fresh `--out` directory. The
default is `LCMX-fleet-rc3`. Run C0 and C1 with one arm per seed, then pass
`--no-controls` for the other arms. All arms use v3 rows 176 and 304.

| Arm | Preferred max depth | Fan-in | Prefix target (tokens) |
| --- | ---: | ---: | ---: |
| `LCMX-deep-d0` | 0 | 4 | 50,000 |
| `LCMX-deep-d1` | 1 | 4 | 11,000 |
| `LCMX-deep-d2` (pressure arm) | 2 (not a cap) | 4 | 2,500 |

These arms inherit fleet-rc3 and use a 900-second foreground soft budget. The
shared leaf chunk is 12,000 tokens and both leaf targets are 1,000 tokens,
for a configured ratio of 12:1. The depth setting caps the incremental path,
but the threshold sweep's fallback merges any depth that holds two or more
nodes while the frontier stays above the prefix target (system map S2-D05).
d0 and d1 keep the frontier below that point, so their merges are groups of
four and they stop at their depth. `LCMX-deep-d2` is the pressure arm: under
its 2,500-token target the sweep merges leftover groups of two or three and can
pass depth 2, so read it by the depth it reached. A d3 arm with fan-in 2 was
dropped after the first bench smoke.

The product asks each merge for `max(1000, 40% of its input)` tokens. A
summariser that writes to that budget compresses about 2.5 to 1 per merge,
where production stores show about 4 to 1, so these arms keep more per merge:
read what survives in them as an upper bound. Each merge row reports its
children, the budget, and output over budget (`budget_fill`); each depth
reports `children_counts` and `budget_fill_median`.
The depth contrast is at row 304 only: in the deep arms the product's first
event before row 176 only stubs large outputs, so row 176 is uncompacted (no
summary node). Each checkpoint reports the facts by the depth of the node that
covers them (`facts_by_frontier_depth`; a covered fact counts under its node's
depth, `raw` when no node covers it and its value is still in a raw row, `none`
when neither). If coverage extraction fails, the replay records the error in
`coverage.json` and leaves `frozen-summaries.json` unwritten. The driver marks
the checkpoint `SUMMARY_ROUTE_INVALID` and exits non-zero. A loss-map error
is recorded as `loss_error` in `views.json` and the scored views remain available.
Use the same non-secret summary settings across arms by passing a JSON object
in `S2_DEEP_EXTRA_ENV`.
The engine receives only `LCM_*` entries from this object, and the run summary
records the selected values.

Use `--lane codex:<model>[:<effort>]` or `--lane claude:<model>` with
`--reader sol-low`. Codex effort defaults to low and accepts low, medium, or
high. An effort written in the route (`codex:<model>:<effort>`) is used for every
summary call; without one, a compression request's own effort takes precedence
over the low default. Set `S2_READER_EFFORT` for the plain reader and
`S2_SECOND_PASS_READER_EFFORT` for re-asks. Both accept low or medium, and re-asks
inherit the plain effort by default.

```bash
S2_FAKE_SUMMARY_FILL=1 python3 -B "$KIT/run_views.py" --seed 1 --out "$VIEWS_DEEP_OUT" \
  --arm LCMX-deep-d2 --no-controls --lane fake --reader oracle
```

Each checkpoint also reports, per store-backed view, `fact_outcomes` (one row
per planted fact: its covering depth, the depth of the deepest summary that
covers it; whether it was answered; the miss kind) and
`loss_by_covering_depth` (the loss columns grouped by that depth).

`--rerender-from OUT` scores a previous run's stored outputs (its `--out`
directory, stores included) under this driver without replaying. It refuses
unless the stored arm settings, summary route, material and reader equal this
run's, and records the previous `views.json` hash and product head as
`rerendered_from`. It also checks the lane string and both reader efforts
against the stored read-backs, and takes no guidance options: it re-scores the
stored product-policy tool view only.

With an explicit arm, the report includes fact loss by class, strict
recoveries relative to the plain view, and compression by checkpoint and depth.
Ratios use each leaf's source tokens or the sum of each merge's child tokens
divided by its stored summary size. The report shows the ratio median, range,
count, and median node size, alongside per-merge token counts.
Pass `--reference-compression PATH` to add "reference store" medians to the
Markdown table. The JSON file has a `leaf` object and a `merge` object keyed by
positive depth strings. Each stats object accepts finite numeric `ratio_median`
and `node_tokens_median` fields. The flag also enables compression reporting
for the default fleet-rc3 arm.

An answered fact goes in the answered column even when a tool recovered
it from outside the assembled context. The absent column counts unanswered
facts whose current value is in no visible summary and whose source is
outside the raw view. Keep the per-view `coverage.json` files and the arm's
`frozen-summaries.json` at each checkpoint alongside the scorecards. These
preserve the coverage inputs for inspection after the store is gone.

At seed 1's checkpoints, C0 is about 281,000 and 622,000 tokens by the character
estimate. Both exceed the pinned reader's 272,000-token window minus its
16,000-token answer reserve. The first checkpoint is close to the limit, and
whether it fits depends on the tokenizer loaded by the real lane. The report
marks C0 `UNAVAILABLE` where the fit check fails and omits its score columns
when neither checkpoint fits.

A `PARTIAL` cell uses facts from answered batches, with the excluded fact count
and failed batches shown alongside it. Its unfiltered scorer diagnostics are
available as `scores/cp-<row>-<view>.raw.json`. An `OK` cell publishes the normal
scorecard. Each scored cell gives the kit's strict count first, then the
right-value count, which also credits the current value without its reason or
with backticks when the stale value is absent. “Right value given” reads the
reader's raw answer and can be lower than the strict count when an otherwise
strictly correct answer also names the stale value. It bypasses the kit's
duplicate-row and timeout rules.
Those cases do not arise in paired mode. The plain/open comparison uses facts
scored in both views.

## Single ask (cell 1)

Run `run_views.py` with `--no-controls --single-ask` to replay from the start
and read only at row 304. The plain reader runs first at low effort. The
open reader uses `S2_SECOND_PASS_READER_EFFORT` (low by default, medium
for this cell's measurement) and offers recall tools from the first turn
for every probe. An abstention is final. A protocol error or unparseable
reply gets one counted retry.

The report counts `prompt_right`, `searched_right`, `searched_wrong`,
`searched_abstain`, `abstain_no_search`, `no_search_general`, and
`no_search_wrong` across scored facts. It shows over-search and traps
separately and puts each miss beside its gold and plain answer.

Add `--exact-call-view` to read `<arm>-open@exactcall` after the base open
view. Both use the product recall policy and the preserved row-304 store
identified by `store-manifest.json`. The exact-call view rewrites only the
assembled view's expand lines. Both views use temporary per-probe clones
and record their isolation from the snapshot.

## Cell 3: summary prompt version 1 against 3

Cell 3 compares plain-reader answers from the row-304 compacted view when
`LCMX-deep-d2` uses merge prompt version 1 or 3. The primary count is **right
and keyed**. An answer must give the current value without stale or other
facts' tokens, and its frontier summary must contain the fact's name and current
token in one segment. The report also shows total right, wrong (stale, other,
or no ID), abstained, and whether the answer text names the fact. The comparator
checks the version used in each replay's `config.json`. Use the same product
head, reader, summary route, and Track S v3 material for both arms. With
the product and material environment set as above, run one replay per arm
for each seed (1–3). Set `SUMMARY_LANE` to the chosen summary lane.

```bash
for seed in 1 2 3; do
  S2_DEEP_EXTRA_ENV='{"LCM_SUMMARY_PROMPT_VERSION":"1"}' \
    S2_READER_EFFORT=low S2_SECOND_PASS_READER_EFFORT=medium \
    python3 -B "$KIT/run_views.py" --seed "$seed" --out "$V1_OUT/seed-$seed" \
      --arm LCMX-deep-d2 --no-controls --single-ask --lane "$SUMMARY_LANE" --reader sol-low
  S2_DEEP_EXTRA_ENV='{"LCM_SUMMARY_PROMPT_VERSION":"3"}' \
    S2_READER_EFFORT=low S2_SECOND_PASS_READER_EFFORT=medium \
    python3 -B "$KIT/run_views.py" --seed "$seed" --out "$V3_OUT/seed-$seed" \
      --arm LCMX-deep-d2 --no-controls --single-ask --lane "$SUMMARY_LANE" --reader sol-low
done
python3 -B "$KIT/cell3_compare.py" --v1 "$V1_OUT" --v3 "$V3_OUT" \
  --material "$TRACK_S_MATERIAL" --out "$COMPARE_OUT"
```

The comparator accepts direct replay output directories with one `--seeds N`
and writes `cell3.json` and `cell3.md` offline. Its exit codes are 0 for PASS,
3 for INCONCLUSIVE, 4 for FAIL, and 2 for a usage or input error.

- **One summary model per run.** The stand-in result does not transfer to Opus; the Opus run is a separate card once PR 3345 merges.
- **Synthetic material** and one reader model, asked once; there are no repeat runs.
- **Leaves and rollups are not tested:** version 3 changes merges only.
- **Not prompt-cache cost or latency,** and not the open-view (tool) reading, which is reported, not barred.
- **Not that a default change is safe on real stores.** The scope is the Track S fact classes.

## 1096-H hang cell (opt-in)

`s2/run_s_lcmx.py --fault-hang T|P` injects a host-deadline `TimeoutError` before
the summary lane. The anchor is the 3rd compaction event that makes a summary call
(cleanup-only passes do not count). T faults only its first summary call. P faults
every summary call in that event's user turn and the next user turn. Faulted calls carry
`fault`; `summary.json.fault_hang` records mode, calling event (3), raw event index,
start turn (both null if never reached), distinct faulted
turns, call count, and `effective_sleep_s` (one requested wall sleep per fault).
With the flag absent, no fault keys are added. All lanes support the seam,
including `--lane fake --reader fake` for offline wiring checks.

The default fault sleeps for the plugin's actual per-call timeout. Only tests
may set `S2_FAULT_SLEEP_S=0.01`; that shortened wall cannot prove a real hang
classification. The classification smoke must use the full timeout against
the pinned product, without changing product code or its clock.

`decision/run_pmw_cell.sh` accepts `FAULT` empty, T or P (anything else exits 2).
It exits 2 if `S2_FAULT_SLEEP_S` is set, even empty.
Run each variant on both pinned product arms with fresh output roots, identical
material and seeds, and `--turn-end-notify` (the runner supplies it). This differs
from historical rc8: turn-end notifications also release existing turn-paced holds.
`pmw_read.py` reports `long_waits` (post-crossing events >=100 s),
`max_long_waits_in_one_turn`, `max_turn_wait_s`, `faulted_calls`, and `fault_mode`
per run and pooled. Counts sum; maxima take the maximum; differing modes pool
as `mixed`. These fields do not change D7's six bars or exit codes.

```bash
python3 -B "$KIT/decision/hang_cell_verdict.py" \
  --base "$BASE_OUT/pmw-read.json" --candidate "$CANDIDATE_OUT/pmw-read.json" \
  --base-sha "$BASE_SHA" --candidate-sha "$CANDIDATE_SHA" \
  --variant T --json "$VERDICT_OUT"
```

Repeat with `--variant P` and its paired receipts. Exit 0 is PASS, 1 FAIL,
2 INVALID. T requires one fault per run in each arm and passes with candidate
dropped rows zero and long waits <= base. P permits different positive per-run
fault counts between arms and passes when every run has candidate long waits <=
base + 1 and at most one long wait per turn. The verdict includes a per-run comparison.
Missing/incomplete receipts, absent faults, wrong modes or different run-id sets
are INVALID. Each input needs a sibling `cell.json` matching its declared product
SHA and variant; the cells must agree on seeds, kit SHA and arm.
Both arms' D7 bars, fits, drops, frequency, waited
share, mean/max turn wait and cp-304 retention are always reported.

## Generate material

From the repository root, generate the existing `track-s-v3` material; no material is
bundled with the kit. Use identical generator settings and material digests for paired runs.

```bash
KIT=bench/instruments/compaction_probe/track_s
export TRACK_S_OUT="$RUN_OUTPUT_ROOT"
export TRACK_S_MATERIAL="$MATERIAL_ROOT"
export S2_PRODUCT_WORKTREE="$PRODUCT_CHECKOUT"
export S2_PRODUCT_SHA="$PRODUCT_COMMIT"
for seed in 1 2 3; do
  python3 bench/instruments/compaction_probe/gen_material.py \
    --seed "$seed" --placements --classes12 \
    --out-dir "$TRACK_S_MATERIAL/seed-$seed"
done
```

For wiring-only smoke material add `--smoke` and use `smoke-seed-1` as the output name.
The generator's own manifest records the version, settings, tokenizer and digests.

## S2 replay (model calls)

Supply `GLM_API_KEY` through the environment before running a replay. Replays use a fresh
store and refuse nonempty run directories. The fleet-v2 arm changes only
`LCM_SUMMARY_PROMPT_VERSION=2` from the fleet arm. Existing arms and controls remain.

```bash
python3 -B "$KIT/s2/run_s_lcmx.py" --arm LCMX-fleet-v2 \
  --seed 1 --run d1-r1 --lane glm --reader glm --checkpoints 176,304
```

Run both arms for seeds 1/2/3 and labels `d<seed>-r1` / `d<seed>-r2`. Store completion
wall receipts in a caller-owned `decision/logs` directory with names
`s2-<arm>-d<seed>-r<rep>.log.wall`, containing `start <unix_seconds>` and
`exit 0 end <unix_seconds>` lines. Scoring excludes missing/failed receipts.
For config inspection only, use `--arm ALL --seed smoke-1 --slice 10 --dry-run`.
See [S2](s2/README.md) for replay, snapshots and probe isolation.

## Offline scoring and paired analysis (no model calls)

`EXISTING_RUN_ROOT` is an existing `lcmx-runs` directory. `EXISTING_LOG_ROOT` contains
its completion receipts. These commands read existing material/runs and write scores,
loss classifications, reports and analysis into the chosen output directory only.

```bash
python3 -B "$KIT/decision/score_decision.py" \
  --run-root "$EXISTING_RUN_ROOT" --logs "$EXISTING_LOG_ROOT" \
  --material "$TRACK_S_MATERIAL" --out "$TRACK_S_OUT/decision" \
  --arms LCMX-fleet LCMX-fleet-v2 --seeds 1 2 3 --checkpoints 176 304
python3 -B "$KIT/decision/analyze_paired.py" \
  --run-root "$EXISTING_RUN_ROOT" --logs "$EXISTING_LOG_ROOT" \
  --material "$TRACK_S_MATERIAL" --decision-root "$TRACK_S_OUT/decision" \
  --arms LCMX-fleet LCMX-fleet-v2 --seeds 1 2 3 --checkpoints 176 304 \
  > "$TRACK_S_OUT/paired.json"
```

Pass `--load-log` to include timestamped host-load observations. Pairing is by seed and
run index. Each axis reports exact two-sided McNemar on paired items and an exact
per-run sign test (wins favor the second arm; ties excluded from the p-value).
`v1`/`v2` and `b_v1_only`/`c_v2_only` always denote first/second CLI arms, irrespective
of their names. Continuity compares items only at event rows shared by both arms and
excludes the identical system-slot host instruction. Latency reports completed
compactions and positive-wall noncompacting sweeps separately, with sample counts.
Level-3 provenance and r1/r2 spread remain separately reported.
Missing requested pairs mark the analysis `INCOMPLETE`; isolation or reader-pin failures, failed forced S4 checkpoints, auth refreshes, and a reused S4 home with `config.toml` fail the run.
Incremental scoring maintains `decision/manifest.json` with receipt hashes and scoring times; reports ignore and list unmanifested checkpoint JSONs, while legacy directories without a manifest retain their existing behavior and report `manifest: absent`.

### Release over release (Phase D, D2)

D2 pairs the same arm on two product trees: the previous GA and the candidate. Replay each
tree into its own output root (`PREV_ROOT`, `CAND_ROOT`), score each root once, then pair them.

```bash
# Previous GA tree, then the candidate tree: same arm, seeds 1/2/3, runs d<seed>-r1/-r2 each, one wall receipt per run.
replay() {  # <root> <checkout> <commit>
  mkdir -p "$1/decision/logs"
  for seed in 1 2 3; do for rep in r1 r2; do
    wall="$1/decision/logs/s2-LCMX-fleet-d$seed-$rep.log.wall"
    echo "start $(date +%s)" > "$wall"
    TRACK_S_OUT="$1" S2_PRODUCT_WORKTREE="$2" S2_PRODUCT_SHA="$3" \
      python3 -B "$KIT/s2/run_s_lcmx.py" --arm LCMX-fleet \
      --seed "$seed" --run "d$seed-$rep" --lane glm --reader glm --checkpoints 176,304 \
      && echo "exit 0 end $(date +%s)" >> "$wall"
  done; done
}
replay "$PREV_ROOT" "$PREV_CHECKOUT" "$PREV_COMMIT"
replay "$CAND_ROOT" "$CAND_CHECKOUT" "$CAND_COMMIT"
for root in "$PREV_ROOT" "$CAND_ROOT"; do
  python3 -B "$KIT/decision/score_decision.py" \
    --run-root "$root/lcmx-runs" --logs "$root/decision/logs" \
    --material "$TRACK_S_MATERIAL" --out "$root/decision" \
    --arms LCMX-fleet --seeds 1 2 3 --checkpoints 176 304
done
python3 -B "$KIT/decision/analyze_paired.py" --material "$TRACK_S_MATERIAL" \
  --arms LCMX-fleet LCMX-fleet --labels prev cand --seeds 1 2 3 --checkpoints 176 304 \
  --run-root "$PREV_ROOT/lcmx-runs" --decision-root "$PREV_ROOT/decision" --logs "$PREV_ROOT/decision/logs" \
  --second-tree "$CAND_ROOT/lcmx-runs" "$CAND_ROOT/decision" "$CAND_ROOT/decision/logs" \
  --expect-shas "$PREV_COMMIT" "$CAND_COMMIT" \
  > "$CAND_ROOT/d2-paired.json"
```

`--second-tree RUN_ROOT DECISION_ROOT LOGS` reads the second arm from the candidate root;
`--labels` (distinct; default the two arm names) key `per_arm`, `loss_classes` and `trees`.
Every `p` is rounded for display and has an unrounded `p_exact`. The gate reads `d2.verdict`
(`INCOMPLETE`, `REPEAT_SEEDS`, `INCONCLUSIVE`, `BLOCK` or `PASS`; only `PASS` is green) and, per checkpoint, `d2.cp-<n>.p_exact` and
`effect_pts_exact` (candidate minus previous). Only cp-304 blocks; a significant cp-176 effect of
at least 5 points in either direction sets `placebo_fires` and makes D2 `INCONCLUSIVE`.
D2's unit is the run, stratified by seed: the facts of a
run share its compactions, so they are correlated (the run-level variance was 3–25× the
independent-fact variance at cp-304 on real runs). A run's kept share is kept / scored facts; the effect is
the mean over seeds of the candidate's mean run share minus the previous tree's, and `p_exact` is the
exact stratified run-level permutation test (`test`): every within-seed split of a seed's 4 runs into
2 + 2, 216 splits for 3 seeds, so the minimum reachable p is 2/216 ≈ 0.0093. Every seed needs both runs
on both sides; otherwise `p_exact` is null and the verdict is `INCOMPLETE`. `d2.cp-<n>.run_shares` and
`<cp>.run_level` show the runs. The per-fact statistics are diagnostics only (`d2.cp-<n>.facts_per_fact`,
`diagnostic_only`): the exact sign-flip test on per-fact share differences (`fact_sign_flip_p_exact`),
the sign test (`sign_test_p_exact`) and the per-occurrence McNemar (`occurrence_mcnemar_p_exact`, also
in `axes.facts_all`) all assume independent facts. `d2.spread_over_0.10` lists, per label,
each `cp-<n>/seed-<n>` whose r1/r2 facts-kept spread exceeds 0.10 (`REPEAT_SEEDS`); repeating those
seeds, and the inconclusive outcome, is the operator's step. `--expect-shas` (required with
`--second-tree`) binds each arm to its product commit. The verdict is also `INCOMPLETE` when a
checkpoint/seed spread is unmeasured (`d2.missing_spread`, e.g. a missing receipt), a counted run
records another commit (`d2.sha_mismatch`), an admitted score's recorded receipt hash differs from
the selected tree's run receipt (`d2.receipt_mismatch`, e.g. a decision root from another tree), or,
with `--second-tree`, the configuration the arm applies differs between the trees (`d2.config_diff_keys`;
single-tree runs compare different arms on purpose; the tokenizer is part of the configuration), a counted run
replayed other material than the analysis reads, or a material file no longer matches the hash its manifest lists or
is named outside its seed directory (`d2.material_mismatch`; the runner records `material_sha256`; file mismatches are
reported before any material is parsed), or the analysis omits a D2 seed or checkpoint
(`d2.missing_required`; D2 is seeds 1/2/3 at checkpoints 176 and 304). Repeated `--seeds` or `--checkpoints` values
stop the analysis with an error. With `--second-tree`, each tree's decision root and logs must sit in its run root's
tree, or the analysis stops with an error. `d2.effective_config_diff_keys` names the keys of the runs' recorded
`config.json` that differ; it is a diagnostic, not a verdict input, because a product default that changes between
releases is the change under test. It is `null` when any run lacks a readable config, and
`d2.effective_config_unavailable` names those runs. Host load is also a diagnostic, not a verdict input:
with `--second-tree`, pass one `--load-log` that covers both trees' run windows.

The historical decision runner accepts `glm|s4 <seed> [lossless-checkout] [CLI-auth-file]`;
`run_seeds_2_3.sh` accepts those last two inputs and retains its existing scheduling.
The stub2k gate retains its historical rc3 SHA requirement and writes below
`TRACK_S_OUT/stub2k-gate`. `render_decision.py --report-notes <directory>` reads the
caller's frozen `report-unit-notes.md/json` inputs. Scoring external runs uses
`score_decision.py --external-root <root-containing-lc-runs-and-codex-runs>`.

## External arms and offline checks

[S1](s1/README.md) runs the actual pinned lossless-claw checkout supplied by the caller;
[S4](s4/README.md) uses the installed CLI with caller-supplied authentication.
External arms are reported, never used as the per-release gate.

The Claude lane refuses to run on a host with managed Claude Code configuration because managed hooks and instructions apply even in safe mode.

The Claude summary lane uses the selected CLI (`CLAUDE_BIN` or `PATH`). Because the lane moves `HOME`, it reads the account's keychain search list from the account's own preferences and searches those keychains in order for macOS sign-in. It passes the product's exact system text with `--system-prompt` and sends the transcript on stdin. The config stays isolated under `TRACK_S_OUT`, with settings sources, memory, tools, MCP and session persistence disabled. Each call uses a fresh empty directory under `TRACK_S_CLAUDE_CWD_BASE` (default: the system temporary directory), attempts to remove it afterward, and reports whether it was removed. The lane refuses bases with `CLAUDE.md`, `AGENTS.md` or a `.claude` directory in their ancestry. On a host whose home directory contains `.claude`, set `TRACK_S_CLAUDE_CWD_BASE` to a directory outside home, such as the per-user temporary directory. The checkpoint route bar rejects missing frozen-summary artifacts and scans present summaries for working-directory paths, machine paths, and operator markers absent from the covered source rows. Run `run_views.py --route-smoke --lane claude:<model> --out <fresh-directory>` with the replay's product pin and arm to make one synthetic call and print its route metadata, full reply, and verdict. The smoke accepts paraphrases with the required nonce envelope and details line, and checks for route markers and CLI persona phrases absent from the input.

```bash
python3 -m pytest "$KIT/scorer/tests" -q -p no:xdist
ruff check .
```

The scorer uses only the standard library; offline fixtures require pytest and numpy.
Scratch follows `TMPDIR`. Score reproduction proves kit portability and measurement
consistency; it establishes no product-quality, release or runtime claim.
