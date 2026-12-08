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
- `screenshot-restart` replaces one result with a synthetic inline image and a caption. Hermes's
  `_durable_content` joins the text parts and one `[screenshot]` marker per image with newlines.
  The replay uses that durable text for the screenshot and the kit's restart form for the other rows.
  `screenshot-restart-parts` is the control and replays the original text and image parts. Neither
  screenshot scenario assigns message UIDs. The JSON reports the original screenshot row, replayed
  pair IDs and the offsets of all rows appended during the binds.
- `kit` uses the scaled live-rows seed, which starts with rows hidden from the host and runs the kit's
  cold binds before the scored turns.

By default, `--tree` builds and scores the session. Pass `--build-tree "$BUILD_TREE"` to build the store
and run its warm-up and initial restarts in a separate process. The scoring tree then cold-binds
that same store with the saved host view before it starts the scored turns. The JSON records both
commits and identifies which phase ran each restart.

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
- **Kept in store** compares IDs and hashes across each cold bind and across the scored turns, including
  payload files. Every row appended during replay counts as a cold-bind copy. Scored duplicates use
  logical row keys independent of timestamps. The card compares scored rows added with new host
  rows. A mismatch, a scored duplicate, or any lost or changed row or payload fails the run.
  `--inject drop-row` and `--inject drop-row-at-restart` exercise the two row-loss checks. Use a
  driven restart shape or an explicit build tree for the restart injection.

`card.md` summarizes the run. Waits, calls per pass and target in one pass are smoke figures in smoke
mode. The stand-in writes filler and the driver uses one synthetic seed, so live-host behavior,
provider timing and summary quality need their own measurements. Lane 2 covers kept in view and
prompt validity.
