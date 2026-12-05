# S2: engine-direct replay

See the [kit recipe](../README.md) for required environment inputs and offline scoring.
The clean product checkout comes from `S2_PRODUCT_WORKTREE`; its exact commit is checked
against `S2_PRODUCT_SHA`. The driver registers it as `hermes_lcm`, supplies the host
auxiliary-client seam, and routes model calls through the repo-local harness lanes.
No installed host code or product source is edited.

In `--paired-views` mode, the same exact HEAD check applies. The seam permits
edits under `bench/` and `tests/` and refuses tracked or untracked changes
elsewhere. Each paired open view copies the plain results and sends a separate
question for each plain answer that normalizes to `I don't know`. The match is exact on purpose:
only the abstention string the batch format offers triggers a re-ask. A plain answer
that abstains in other words is not re-asked and is counted under "wrong but not
re-asked" in the second-pass report (the plain view's scorecard gives its class). Compare
paired open outputs with runs using this protocol. The `sol-low` reader runs at low effort
unless `S2_READER_EFFORT=medium` is set. The paired open views use a second
reader under `second-pass-reader-scratch` whose `S2_SECOND_PASS_READER_EFFORT`
defaults to the plain reader's effort (low or medium). Each reader checks its
own CLI model/effort read-back and the run summary records both by checkpoint. A paired
open view's reader calls and usage cover its second pass only; the copied answers' cost
stays with the plain view.
The open view offers ten tools named by the product's tool descriptions and
recall guidance. They are `lcm_grep`, `lcm_expand_query`, `lcm_describe`,
`lcm_recall`, `lcm_expand`, `lcm_load_session`, `lcm_recent`,
`lcm_compile_evidence`, `lcm_evidence_pack`, and `lcm_compute`. The expanded
tool list sets a new baseline for paired views and standalone `-open` arms.

- `--single-ask` requires `--paired-views` and reads every scheduled probe
  with tools at row 304 only. The plain reader stays at low.
  `S2_SECOND_PASS_READER_EFFORT` sets the open reader's effort.
- `--exact-call-view` requires `--single-ask` and adds
  `<arm>-open@exactcall` after the base open view. It adds exact tool calls
  to the rendered expand hints and shares the base view's snapshot and
  product recall guidance.

The fake-route oracle takes its search query from the question's last word and
uses the answer key for literal matches. It follows clipped hits through
`lcm_expand`, including externalized payload references returned when opening a
row. The smoke checks the tool wiring and scorer. C1 and plain score 0 of 60 by
construction because all planted facts precede the tail and the fake summaries
contain none. See the [paired-view recipe](../README.md#paired-views) for the
driver and its optional guidance file.

The paired driver's “right value given” count reads the reader's raw answer
and bypasses the kit's duplicate-row and timeout rules. Those cases do not
arise in paired mode.

For seed 1, the full transcript is about 281,000 and 622,000 tokens at the two
checkpoints by the character estimate. Both exceed the pinned real reader's
272,000-token window minus its 16,000-token answer reserve. The first checkpoint
is close to the limit, and whether it fits depends on the tokenizer loaded by
the real lane. C0 is `UNAVAILABLE` where the fit check fails. The real score table
omits its columns when neither checkpoint fits.

```bash
KIT=bench/instruments/compaction_probe/track_s
python3 -B "$KIT/s2/run_s_lcmx.py" --arm ALL --seed smoke-1 --slice 10 --dry-run
python3 -B "$KIT/s2/run_s_lcmx.py" --arm LCMX-fleet-v2 \
  --seed 1 --run d1-r1 --lane glm --reader glm --checkpoints 176,304
```

Config inspection makes no model calls; replay uses the supplied lane and reader.
Output is below `TRACK_S_OUT/lcmx-runs/<arm>/<seed>/<run>`; config inspection uses
`TRACK_S_OUT/s2/dry-run`. Material is read from `TRACK_S_MATERIAL/<seed>`.

Arms are the retained `s2lib/arms.py` config inputs. Fleet-v2 inherits the fleet env
and adds only `LCM_SUMMARY_PROMPT_VERSION=2`; `<arm>-open` enables public-tool probes.
C0 supplies the full admitted transcript (unavailable when it exceeds the reader window);
C1 supplies only the fresh tail. Historical unsupported-arm labels are preserved.

Each run creates a fresh store, feeds genuine-role rows, ingests at host model-call
boundaries and invokes compaction only at the engine's own preflight gate. The system
row stays in the system slot. Every sweep records before/after tokens, node provenance,
escalation levels, summariser calls and continuity. `is_compaction=false` means no
summary publication, even if the sweep took time.

At each `--checkpoints` row, the store and payloads are snapshotted and checked
with before/after digests. Plain arms answer from the frozen context. Standalone
open arms use public tools on a fresh clone per batch. Paired open arms clone
per re-asked probe and again on retry, with the remaining tool budget.
`results.jsonl`, `summary.json`,
`config.json`, assembled contexts, answers, continuity and engine logs remain run outputs.

For paired v3 checkpoints the driver reads coverage from the frozen store in
read-only mode. It maps each scheduled transcript row to its stored message by
content, including the frozen payload for an externalized tool result. It
follows source edges from the leaf to a node actually rendered in the view and
writes node and per-fact coverage to `coverage.json` for each store-backed view.
The arm checkpoint's `frozen-summaries.json` preserves the full text of every
node, including ancestors that no longer appear in the rendered view. Gold
matching ignores case, punctuation, and whitespace, and takes the value before
a trailing reason.

`--lane codex:<model>[:<effort>]` and `--lane claude:<model>` select the summary
route separately from the reader. Paired runs, deep arms, and explicit CLI
route forms record the resolved route in the summary. Per-call receipts record
the actual effort used by Codex. With the fake lane,
`S2_FAKE_SUMMARY_FILL=1` preserves the synthetic fact lines in the request and
pads to about 75% of the requested summary size at four characters per token;
a value between 0 and 1 pads to that share instead.
`S2_FAKE_SUMMARY_RATIO=<leaf>:<merge>` sizes each summary from its input instead:
input over the leaf ratio for a leaf, over the merge ratio for a merge (a call
whose input holds earlier fake summaries). Set one of the two, not both.
Their observed depth covers the offline experiment only.

`prefix60k.py <material-seed-dir>` freezes the first eligible 60k-token workload row
once and refuses to overwrite it. `--prefix60k` replays that frozen workload without
probes. Its timing population stays separate from full-stream and wiring-only smoke data.
