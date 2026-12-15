# Rollup builds per turn

This offline cell measures how much time the host spends in the registered
`post_llm_call` hook and `compress()`. It compares the base tree with the
candidate at setting 0, then compares setting 1 with setting 0.

Each child starts one fresh synthetic session with 1,386 summary nodes spread
over 60 UTC days and 30 stale closed-day rollups. It sends 40 exchanges, two
seconds apart, and calls `compress(force=True)` after turns 10, 20, 30 and 40. The child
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
The reader takes two distinct commit hashes or prefixes of at least nine
characters, prints them with each arm's recorded commit, and voids a run if an
arm has a commit mismatch, is outside a Git checkout or has local changes.
The two runs of each control arm measure noise at the same session size.

## Run one reading

Use a bench server with separate clean product checkouts. Run these commands
from the checkout containing the instrument. Set `BASE_TREE` and
`CANDIDATE_TREE` to the product checkouts and `OUT` to a fresh output directory.
This example uses the maintainers' pins for slice 1b alone. For slices 1b and
1c together, use the same base and the commit on main that merges slice 1c as
the candidate.

```bash
python -m bench.instruments.rollup_turn_cell.run --reading \
  --base-tree "$BASE_TREE" --tree "$CANDIDATE_TREE" --out "$OUT"
python -m bench.instruments.rollup_turn_cell.read \
  --base-commit b75442bd1 --candidate-commit 4875f7f1e \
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

`meta.json` records each child's starting one-minute load and whether it wrote
a traceback. `DONE` marks a completed arm. `turns.jsonl` and
`compactions.jsonl` record elapsed times and whether a build was already in
flight at call entry. `holds.jsonl` records the background pass's write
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
| G3 | The on compaction p95 minus the larger off compaction p95 is at most off noise, floored at 2% of that off p95. |
| G4 | No writer or DAG lock hold overlaps a rollup model call in the same child and thread. The longest on writer hold is under 250 ms. The longest DAG hold is reported without a duration bar. This gate includes the extra cycles. |
| G5 | In the regular on cycles, every cycle starts at least 20 builds, at least half the turns start with a build in flight, and at least one compaction starts with a build in flight. Base and off start zero builds from turn ends. |
| G6 | Every arm has four regular cycles. Every child's starting load is at most 2.0 and zero children wrote a traceback. |
| G7 | In regular on passes started before discovery finished, the p95 of time outside the builders is under 100 ms. VOID if any regular cycle has no such pass. |
| G8 | In idle passes started after discovery finished, wall time p95 is under 20 ms and there are zero frontier reads. VOID if fewer than 20 such passes ran or any of them started a build. |

G7 and G8 are measured when the candidate has look-back discovery, set to 90 days. Discovery
has finished when the coverage entry includes yesterday through at least 90
days before today, in UTC. The reader reports both gates as `not measured` on
earlier candidates.

A G1–G4, G7 or G8 failure outranks a void gate only when the arms supporting
that failure satisfy their own validity checks. The reader also reports hook p50 and
p99, the longest writer and DAG holds, and build, request and estimated token
counts per arm.

The cell calls the plugin directly, uses a stand-in model, and covers one
synthetic session size. Real host overhead, provider latency and rate limits,
and sessions larger than 1,386 summaries are outside this measurement.
