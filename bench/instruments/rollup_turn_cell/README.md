# Rollup builds per turn

This offline cell measures how much time the host spends in the registered
`post_llm_call` hook and `compress()`. It compares the base tree with the
candidate at setting 0, then compares setting 1 with setting 0.

Each child seeds 1,386 first-depth summary nodes across the 60 UTC days ending
three days before today. Each summary has one source message stored with its
fixture day's timestamp. The fixture models history written before the rollup
triggers existed. The child clears the synthetic session's pending source events before
seeding stale day rows for the 30 most recent populated days, or all populated
days if there are fewer than 30. It verifies those exact rows, zero pending
events and zero other rollup rows before driving turns. It also checks that
the product's day-content test finds content on every populated day.

The child sends 40 exchanges, two seconds apart, and calls
`compress(force=True)` after turns 10, 20, 30 and 40. It
checks that every compaction called the model stand-in and published a new
summary node. The same six-message fresh tail, 1,500-token leaf threshold and
offline token estimate apply to every arm.

The rollup model stand-in sleeps for three seconds or the timeout passed by
the product, whichever comes first. The additional `on` cycle sets a shorter
rollup timeout and records the model's timeout exception. Its files live in
`on/timeout/` and its latencies stay out of the regular percentiles. The
foreground compaction stand-in answers immediately.

## Arms

| Arm | Product tree commit | `LCM_ROLLUP_BUILDS_PER_TURN` |
| --- | --- | --- |
| `base-1`, `base-2` | Base | 0 |
| `off-1`, `off-2` | Candidate | 0 |
| `on` | Candidate | 1 |

The runner records each tree's commit, checkout status and clean status.
Each child imports the stand-in host from its product tree's
`bench/instruments/gate_kit/live_rows/`. At exit each child hashes the files
actually loaded from that tree's `bench/` directory, using the paths and
contents of modules in `sys.modules`, sorted by relative path. The child
excludes `bench/instruments/rollup_turn_cell/` from the hash because every arm
uses the same instrument. The reader voids a reading if any child's hash is
missing or the hashes differ.
The reader takes two distinct commit hashes or prefixes of at least nine
characters, prints them with each arm's recorded commit, and voids a run if an
arm has a commit mismatch, is outside a Git checkout or has local changes.
The two runs of each control arm measure noise at the same session size.

## Run one reading

Use a bench server with separate clean product checkouts. Run these commands
from the checkout containing the instrument, which can also be the candidate
checkout. Set `BASE_TREE` and `CANDIDATE_TREE` to the product checkouts and
`OUT` to a fresh output directory.
Keep `OUT` outside both product checkouts: a file written inside a checkout
can make it dirty, and the reader voids a reading taken from a dirty checkout.
For the reading that gates a release, the candidate is the commit on main
that merges the look-back slice (1c). The base is that candidate with the
look-back merge and then the builds-per-turn merge (1b) reverted with
`git revert -m 1` in a local commit that is never pushed. Use base
`b75442bd1` and candidate `4875f7f1e` to attribute a failure to the
builds-per-turn slice alone.

```bash
python -m bench.instruments.rollup_turn_cell.run --reading \
  --base-tree "$BASE_TREE" --tree "$CANDIDATE_TREE" --out "$OUT"
python -m bench.instruments.rollup_turn_cell.read \
  --base-commit "$(git -C "$BASE_TREE" rev-parse HEAD)" \
  --candidate-commit "$(git -C "$CANDIDATE_TREE" rev-parse HEAD)" \
  "$OUT/base-1" "$OUT/base-2" "$OUT/off-1" "$OUT/off-2" "$OUT/on"
```

The runner launches each arm once per round and rotates the starting arm.
It runs four regular rounds, then the separate timeout cycle. A candidate with
look-back discovery also runs an idle cycle in `on/idle/`. Before the idle
turns, the product builders prepare ready daily rollups for the populated
fixture days and ready rollups for the closed weeks and months those days
span. The idle cycle sends 40 exchanges at the same spacing without compaction.
Both extra cycles stay out of the regular percentiles. For a single-arm
run, use `run --arm on --tree "$CANDIDATE_TREE" --out "$OUT"` with the same module
path. The runner requires an empty output directory. Set `--cycles`, `--turns`,
`--spacing`, `--sleep` and `--nodes` for a rehearsal. The reader returns 3 for a
rehearsal or a void result, 1 for a failure and 0 for a pass.

`meta.json` records each child's starting one-minute load, fixture counts,
harness hash, and whether it wrote a traceback. It also records the expected
number of fixture days and, after the final drain, the total number of day rows
for the session and how many fixture days have rows. A full-size reading is
VOID unless every child reports zero pending events, 30 stale day rows, zero
other rollup rows and 60 expected fixture days. `DONE` marks a completed arm.
`turns.jsonl` and
`compactions.jsonl` record elapsed times and whether a build was already in
flight at call entry. Each compaction row records `model_calls`, the number
of foreground stand-in calls during `compress()`, and `nodes_published`,
the session's summary node count after compaction minus its count before.
`holds.jsonl` records the background pass's write
transaction and DAG lock intervals. `builds.jsonl` ties those holds to each
build and records model-call intervals and the fields from `LCM rollup build`.
Each observed maintenance pass writes to `passes.jsonl`, with its cycle,
origin, wall and builder times, their difference, builds started, frontier
reads and discovery state at entry. Discovery state is null on trees without
the look-back code.
The rows contain timings and counts without conversation text.

## Gates

Percentiles use nearest rank over the pooled regular cycles for each arm.
Base and off noise are the absolute p95 differences between the matching
repeats.

| Gate | Decision |
| --- | --- |
| G1 | The larger off hook p95 is at most the larger base hook p95 plus the larger of base and off noise, with a 1 ms floor. |
| G2 | The on hook p95 minus the larger off hook p95 is at most off noise plus 10 ms. |
| G3 | The on compaction p95 minus the larger off compaction p95 is at most the largest of base compaction noise, off compaction noise and 25 ms. VOID if any arm has no compaction time. |
| G4 | No writer or DAG lock hold overlaps a rollup model call in the same child and thread. The longest on writer hold is under 250 ms. The longest DAG hold is reported without a duration bar. Overlap and duration checks include the extra cycles. VOID if any arm's regular cycles record zero writer holds or zero DAG holds. |
| G5 | In each regular on cycle, at least 20 builds start, at least half that cycle's turns start with a build in flight, and at least one of its compactions starts with a build in flight. Base and off start zero builds from turn ends. |
| G6 | Every arm has four regular cycles. Every child's starting load is at most 2.0 and zero children wrote a traceback. |
| G7 | In regular on passes started before discovery finished, the p95 of time outside the builders is under 100 ms. VOID if any regular cycle has no such pass or ends without a day row for every populated fixture day. |
| G8 | In idle passes started after discovery finished, wall time p95 is under 20 ms and there are zero frontier reads. VOID if fewer than 20 such passes ran or any of them started a build. |
| G9 | The larger off compaction p95 minus the larger base compaction p95 is at most the largest of base compaction noise, off compaction noise and 25 ms. VOID if any control arm has no compaction time. |

G7 and G8 are measured when the candidate has look-back discovery, set to 90 days. Discovery
has finished when the coverage entry includes yesterday through at least 90
days before today, in UTC. The reader reports both gates as `not measured` on
earlier candidates.

A G1–G4, G7, G8 or G9 failure outranks a void gate only when every arm the gate
compares passes its own G5 and G6 checks. G3 counts all five arms because its
allowance uses the base arms' compaction noise. A timeout cycle without a
capped call voids the outcome only when there is no such failure. Wrong trees,
nonstandard parameters, rounds run out of order and unreadable arms always
void the outcome.

The reader reports hook p50 and p99, the longest writer and DAG holds, build,
request and estimated token counts, and the number of turns and compactions
that started with a build in flight for each arm. G9 reports the signed
difference and allowance for the compaction cost at setting 0. The 25 ms floor
for G3 and G9 was chosen after a dry run on a development machine and before
any bench reading. G1, G3 and G9 report the margin in ms when timing data is
available. G1 adds "within 1 ms of its bar" when the absolute margin is under
1 ms. G3 and G9 add "within 5 ms of its bar" when the absolute margin is under
5 ms.

For each arm the reader sums compactions, foreground model calls and nodes
published over the regular cycles. G3 prints the signed difference. When on
is faster than the larger off p95 by more than the allowance, G3 passes and
adds an informational note with the work totals for on, off-1 and off-2 side
by side. The counts show whether on's compactions did less work.

The cell calls the plugin directly, uses a stand-in model, and covers one
synthetic session size. Real host overhead, provider latency and rate limits,
and sessions larger than 1,386 summaries are outside this measurement. The
fixture uses first-depth summaries, so G7 does not measure the cost of the
day-content test on merged summaries.
A lock hold is timed from just after the lock is taken until just after it is
released, so a recorded hold can differ from the true one by the scheduler
delay at either edge. The runner records each product checkout's commit and
clean state when it builds the arms, before the first cycle, and the reader
checks that the run happened as specified. A file changed in a product
checkout during the run goes unseen unless it is one of the stand-in host
files the harness hash covers. Values edited in the result files after the
run, and rows lost from the hold, build and pass tables, also go unseen. So
take a reading from checkouts nothing else writes to and read it in place
right after the run.

## Tests

Run `python -m pytest -q bench/instruments/rollup_turn_cell/tests` from the
instrument checkout. Set `ROLLUP_CELL_BASE_TREE` to a base checkout for the
base fixture test. Set `ROLLUP_CELL_TREE_WITHOUT_LOOKBACK` and
`ROLLUP_CELL_TREE_WITH_LOOKBACK` to candidate checkouts without and with
look-back discovery, respectively. Use absolute paths for all three variables.
