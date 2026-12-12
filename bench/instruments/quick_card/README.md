# Quick scorecard

The quick card drives a synthetic session through real compaction. It uses the live-rows host
and sleeping stand-in summarizer, plus the product's post-turn preparation hook. Run from
the repository root with a new output directory outside both product trees.

```sh
python -B -m bench.instruments.quick_card.run \
  --tree "$TREE" --config prep --shape screenshot-restart --restart-clearing kit --out "$OUT" --smoke
```

- `aligned` ingests a fresh history in host order. `restart` reloads the same history through the kit's cold
  restart form, which strips timestamps from assistant and tool rows and prunes older results.
- The screenshot shapes replace one tool result on each selected turn with a synthetic inline image
  and caption. The defaults are `--screenshot-turns 10,13 --screenshot-chars 14000`. A screenshot turn
  must be at or before the last restart (13), because a later one is never replayed. Hermes's
  `_durable_content` joins the text parts and one `[screenshot]` marker per image with newlines.
  Both shapes use `--restart-clearing kit` and reject `host`. Host clearing preserves part lists,
  so it cannot produce the cleared cases below. The JSON records the form of each replayed
  screenshot, its pair IDs and the offsets of appended rows.
- `kit` uses the scaled live-rows seed, which starts with rows hidden from the host and runs the kit's
  cold binds before the scored turns.

`--restart-clearing host` is the default for other shapes. It models what remains after one pass
of the host's transcript salvage. The kit's prune position marks where that pass ran, so the
model clears every string output longer than the limit before that position except for the
newest few tool results there and leaves all outputs at or after it whole. The two limits are read from
the product's constants in the tree under test (200 characters and two tool results today).
`--restart-clearing kit` clears every tool output before the kit's prune position. The option
applies to driven restarts that clear outputs and to the `kit` shape's seeded restart list and
cold binds. The card records the setting in JSON and Markdown, along with the two limits when
using host clearing. With `--restart-form unchanged`, driven restarts and the score-start cold
bind clear nothing, while a seeded `kit` run still ingests the restart list built with the chosen
clearing. A run without any restart clears nothing. In a two-tree run the build tree applies its own
limits and the card records the scoring tree's.

| Screenshot case | Replay under test |
| --- | --- |
| Recent text form, default turns | `screenshot-restart` replays the caption and `[screenshot]` marker. The replay can append copies after a cold bind. |
| Recent original parts, default turns | `screenshot-restart-parts` keeps the original text and image parts as a control. |
| Old, default size (`--screenshot-turns 3`) | Cleared placeholder for a large screenshot |
| Old and small (`--screenshot-turns 3 --screenshot-chars 400`) | Cleared placeholder for a row stored as a part list |

Use the default copy reporting for the text-form shape. Use `--max-copies 0` only when the comparison specifically requires a zero-copy replay.

Without `--build-tree`, `--tree` builds and scores the session with no score-start restart.
With `--build-tree X`, X builds the store and runs the warm-up and initial restarts in a separate
process. At score start, the scoring tree cold-binds that store using the selected restart form
and clearing rules for every shape, including `aligned` and `kit`. Use `--build-tree X --tree X`
as the same-tree baseline for a mixed run. The card records the restart count by phase and the JSON
records both commits.
The oldest tree tested is v0.31.2.

Session-shape options, all off by default: `--turns N` sets the scored turns (smoke then raises the
prep and spend limits to at least 2x and 3x the driven turns); `--restart-after 10,13,45` restarts after
those turns, warm-up and scored turns counted together (empty for none; `aligned` and `kit` restart only
when given); `--restart-form unchanged` re-sends the host view as it is and `stamped-cleared` clears old
tool outputs but keeps every timestamp; `--same-reply` makes every final reply `Done.`; `--leading-system`
starts the first host view with one system row. With any of them the JSON adds `real_compactions`
(the turns whose pass stored a summary), `restarts` and, for `--leading-system`, each pass's and restart's head role and system-row index.

`--id-mode shadow-keep|shadow-fresh|on-keep|on-fresh` adds host message IDs and sets the matching
product UID mode. A durable-text screenshot replay retains its ID with `keep` and receives a new
one with `fresh`. The seeded `kit` shape cannot use host IDs. `--in-place-boundary` sends a compression
boundary before each driven cold restart and records the count of boundaries the engine kept.

`default` leaves preparation off and uses the shipped threshold. `prep` enables background preparation
with a 0.666 trigger and a 0.165 depth target. Both set isolated store and externalization paths and
disable embeddings. `card.json` records the effective configuration, overrides, resolved token
thresholds and sizes. Without `--smoke` the stand-in uses its normal 44.4-second minimum latency.
Smoke drains the worker after each turn, lowers stand-in latency and raises the prep and spend limits.
`--stand-in-floor` and `--soft-seconds` are smoke-only knobs for checking the timeout path.

- **Unnoticed** records blocked seconds per synchronous `compress` call, foreground model calls,
  ready leaves and target checks. PREP reads the current sweep's depth telemetry and marks an
  over-trigger call without a sweep as a miss. DEFAULT checks the returned prompt against the trigger
  using the kit's host token estimate. Unassessed calls show `—`. The promotion shares use the final
  counters after shutdown counts unused leaves as wasted. Decided includes promoted, rejected and
  wasted leaves. The second share uses all prepared leaves. The JSON includes the pre-shutdown
  counters and refusal details. If the engine omits tried verdicts from its log, the card counts
  those attempts as unlisted.
- **Kept in store** compares IDs and hashes from the first ingest through warm-up, restarts and
  scored turns, including payload files. Every row appended during replay counts as a cold-bind
  copy. Use `--max-copies N` to fail when the count exceeds N. By default, the card reports copies
  and they leave the exit code unchanged. Scored duplicates use logical row keys independent of
  timestamps. A mismatch between scored rows added and new host rows, a scored duplicate, or any
  lost or changed row or payload fails the run.
  `--inject drop-row`, `--inject drop-row-in-warmup` and `--inject drop-row-at-restart` exercise
  the row-loss checks. Use a driven restart shape or an explicit build tree for the restart injection.
  `--inject drop-row-at-restart` deletes the oldest user row (preferring a quiet conversation when
  present), and a tree may store more rows again as a result.
  `--inject change-scored-row` changes the first scored user row midway through scoring.
  `--inject change-warmup-row` changes the second warm-up user row after warm-up turn 4.

`card.md` summarizes the run. Waits, calls per pass and target in one pass are smoke figures in smoke
mode. The stand-in writes filler and the driver uses one synthetic seed, so live-host behavior,
provider timing and summary quality need their own measurements. Lane 2 covers kept in view and
prompt validity.

`default-no-prep` uses shipped defaults with `LCM_BACKGROUND_LEAF_PREP_ENABLED=0`. The card pairs
refusal details with the rejection logged just before them and flags the tool-group refusal signature. Kept in
reach counts stored messages covered by active summaries or raw host rows, with an all-leaves
fallback when summary rows are present but none identifies a node. Kept in reach keys a tool row by
its call ID, so a pruned or rewritten host result with the same call ID still counts the stored
original toward what compaction keeps in reach regardless of what the host shows. The `kit` shape's
seeded windows are outside that measurement. If a measured window contains a composite summary row,
such as a summary mixed with an objective or other message content, the run's reach is void.

## #3255-shaped cell

Run `python -B -m bench.instruments.quick_card.cell_3255 --tree "$TREE" --out "$OUT"`
with a new output directory outside the tree to run both arms.

Run `python -B -m bench.instruments.quick_card.history_3255 --tree "$TREE" --out "$OUT" --variant S --config prep --id-mode on --cycles 1`
with a new output directory outside the tree. Variant S rewrites the replayed tool result under its existing UID.
Variant P preserves its content. Both omit the same plain assistant row on each cold restart.
Use `default` for the tree's preparation setting or `default-no-prep` to force preparation off.
The runner writes passes, preparation counters, refusal chains, and store reach checkpoints to `history.json`.

## P2 shadow comparison

Add `--p2-shadow` to compare the tree's unwired ranked ingest classifier to the engine.
The classifier sees the current host history plus the whole turn before preflight can ingest
the user row. At cold binds it sees the replay view. Kit seeding binds are outside the observation.
Each new store ID can match the newest available host row for its logical key, including assistant
tool-call IDs. Compaction may replace rows in the view during the turn. The comparison counts
occurrences from the original view.

| Bucket | Meaning |
| --- | --- |
| `both_new` | P2 said new and the engine appended a matching row |
| `both_known` | P2 said skip or replay and the engine appended no match |
| `p2_known_engine_stored` | P2 said skip or replay and the engine appended a match |
| `p2_new_engine_known` | P2 said new and the engine appended no match |
| `deferred` | P2 returned the reason `deferred`. This bucket does not distinguish whether the engine stored the row |
| `error` | Classification or mapping raised. The card records the type and up to 120 characters once per failed view. Its rows contribute to no bucket |
| `unmatched_stored` | New stored row in the observed conversation and session with no remaining host match |

The JSON reports counts per turn and overall, plus aggregate P2 `reasons` and `verdicts` (`new`,
`skip`, and `replay`) for successfully mapped views, including deferred verdicts.

A separate subprocess repeats the run with P2 disabled. The neutrality check compares only the
`messages` table's logical row keys and the pass records at each checkpoint. Tool result keys use
call IDs in place of result content, and pass records omit blocked time. The card records the first
difference when the runs diverge. If the baseline fails or cannot be read, both cards are still
written, with `neutral: null` and a JSON `baseline_error` containing the type and up to 160 characters.
The comparison uses synthetic host views without host UIDs.

## P2 overlay comparison

Use `--system-row-predicate` with `--p2-overlay` to exclude generated system rows from the overlay view (default off).
Add `--p2-overlay` to observe actual ingest calls, including any during session start,
preflight, compaction and cold binds. Calls marked `no_view` by the engine are excluded.
The observer keeps the last two resolved ingest vectors and the last two compaction
vectors with emission rows per lineage in bench state. Each NEW reference requires a
row committed by that call. Retained compaction rows require the same unchanged input
object or a digest unique in both lists. Ledger bindings, emissions and stamps come
from the synthetic store. Add `--p2-shadow` to run the original comparison alongside it.

The card counts head rules and runs across every ingest view. Failed classifications
count as unclassified. A hook error, an ingest exception or early return, or a compaction
whose emission vector cannot be recorded can leave a gap. The card counts these under
`skipped_views` and records a reason per skipped call. After the first disagreement or gap, later views count under
`divergence_affected` and are excluded from the agreement buckets. Counts from those
later views cannot predict the wired classifier: the overlay continues with missing
or unresolved occurrences where the wired classifier would have applied its own plan.

The card also counts retained rows with no proven reference and views where P2's
`next_occ_id` fallback reads an empty column. A separate run checks neutrality
against the unobserved engine, including with `--p2-overlay-fault`. The synthetic host
adds timestamps to most fresh user, assistant and tool rows, and the classifier reads
those timestamps. The cold-rebuilt list drops timestamps from assistant and tool rows.
Live-host behavior and the effects of applying the write plan require separate evidence.

## #3466 cold deliveries

`python -B -m bench.instruments.quick_card.run_cases --tree "$TREE" --out "$OUT" --cases all`
runs the synthetic occurrence probes. Each case cold-binds a fresh engine to a store left open
without a session-end flush. The card reports new-row loss and replay copies separately by ID mode.
It splits each loss by whether an equal product row digest exists in the same session and checks
the new user row's stored host timestamp in stamped cases. KEYED means the row carries a host key
(a timestamp or a `message_uid`), not that the keys were proven different or that the engine could
use them: in uid mode `shadow`, the default, the engine does not recognise rows by `message_uid`, so
read KEYED beside the cell's id mode. UNKEYED is the M2 limit.
The overlay reads the classifier without applying its plan. Neutrality compares checkpoints,
final stored rows (payload files by content without `created_at`, lineage keys by structure),
host UID bindings and engine scores across the active, disabled and faulted runs. It requires no
observer errors in the active run and at least one in the faulted run. It does not compare ledger
tables or the ingest cursor. An engine content-level loss stops the matrix after neutrality is
recorded. `--allow-engine-loss` is for the withdrawn-alias control.
