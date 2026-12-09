# Quick scorecard

The quick card drives a synthetic session through real compaction. It uses the live-rows host
and sleeping stand-in summarizer, plus the product's post-turn preparation hook. Run from
the repository root with a new output directory outside both product trees.

```sh
python -B -m bench.instruments.quick_card.run \
  --tree "$TREE" --config prep --shape screenshot-restart --out "$OUT" --smoke
```

- `aligned` ingests a fresh history in host order. `restart` reloads the same history through the kit's cold
  restart form, which strips timestamps from assistant and tool rows and prunes older results.
- The screenshot shapes replace one tool result on each selected turn with a synthetic inline image
  and caption. The defaults are `--screenshot-turns 10,13 --screenshot-chars 14000`. Hermes's
  `_durable_content` joins the text parts and one `[screenshot]` marker per image with newlines.
  Both shapes preserve clearing by the kit's restart form. The JSON records the form of each
  replayed screenshot, its pair IDs and the offsets of appended rows.
- `kit` uses the scaled live-rows seed, which starts with rows hidden from the host and runs the kit's
  cold binds before the scored turns.

| Screenshot case | Replay under test |
| --- | --- |
| Recent, default turns | Durable text in `screenshot-restart`, original text and image parts in the `screenshot-restart-parts` control |
| Old, default size (`--screenshot-turns 3`) | Cleared placeholder for a large screenshot |
| Old and small (`--screenshot-turns 3 --screenshot-chars 400`) | Cleared placeholder for a row stored as a part list |

Without `--build-tree`, `--tree` builds and scores the session with no score-start restart.
With `--build-tree X`, X builds the store and runs the warm-up and initial restarts in a separate
process. At score start, the scoring tree cold-binds that store using the kit's restart form for
every shape, including `aligned` and `kit`. Use `--build-tree X --tree X` as the same-tree baseline
for a mixed run. The card records the restart count by phase and the JSON records both commits.
The oldest tree tested is v0.31.2.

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

## P2 shadow comparison

Add `--p2-shadow` to compare the tree's unwired ranked ingest classifier to the engine.
The classifier sees the current host history plus the whole turn before preflight can ingest
the user row. At cold binds it sees the replay view. Each new store ID can match one host
row, using the scorecard's logical keys and assistant tool-call IDs. Compaction may replace
rows in the view during the turn. The comparison counts occurrences from the original view.

| Bucket | Meaning |
| --- | --- |
| `both_new` | P2 said new and the engine appended a matching row |
| `both_known` | P2 said skip or replay and the engine appended no match |
| `p2_known_engine_stored` | P2 said skip or replay and the engine appended a match |
| `p2_new_engine_known` | P2 said new and the engine appended no match |
| `deferred` | P2 returned the reason `deferred` |
| `error` | Classification raised. The card records the type and up to 120 characters, once per failed view |

A separate subprocess repeats the run with P2 disabled. The card compares stored row keys and
pass records at each checkpoint, omitting elapsed timing, and records the first difference if
the runs diverge. The comparison uses synthetic host views without host UIDs. It exercises the
current classifier only, including its limit on what can be decided while parts are deferred.
