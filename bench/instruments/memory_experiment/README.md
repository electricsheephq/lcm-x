# Memory experiment, stage 1: a store as of T

Stage 1 of the memory experiment's harness ([RULE.md](RULE.md): D1 as far as the file of cases, D2, D3). From a
closed copy of an LCM-X store, its folder of saved tool results and a file of cases, it builds one new private
store for each moment T (the point just before a person's message), holding what the copy held at T. No model,
no network, no product code change; every later stage opens these stores with the product's read-only classes.

## What it does

- **The time of T** is the store time of the turn, for everything. A message's time is its store time, or for a
  row the import script brought in (`lcm_imported_messages`, `lcm_imported_summaries`) the time of its import:
  an import puts old rows at the end of the store with their old dates, and that is no clock fault.
- **A clock set back after T leaves the moment out** (reason "a clock was set back after T", for each of its
  cases): a message placed after the turn whose time is more than `STEP` = 5 seconds before T. Text written after
  T can then carry a time before T, and the store cannot tell the two apart. Nothing is cut back to fit.
- **Messages:** every message whose place in the store is before the turn AND whose time is not after T, in store
  order, with its old id. The turn itself is not stored; the question lives in the private case file and is added
  once, in stage 2. A case's answer is checked by the same rule.
- **Summaries:** every summary created before T whose sources, down to the messages, are kept, and with no
  summary of a lower number known to be later: by its own time, or by a source placed at or after the turn or
  timed after T. A summary stays with its session unless a handover moved it: from the session that owns it today,
  the rotation links are followed back to the first session that had messages before T (the case's own session
  counts, even at its first message). Only when no such session is found does the session of its newest source
  decide, the case's session winning a tie in the case's conversation.
- **Links:** a rotation link (no time) is kept when both sessions had messages before T; `session_lineage`,
  `message_relations`, `host_uid_bindings` and `lcm_message_copy` rows also need both ends kept and a recorded time
  before T.
- **Saved results:** a new folder with only the files that kept messages name, written before T, and present when
  the naming row was stored, copied with their file times. A file that a transcript collection attached to a row
  never counts: the collection is always a later update of that row, whatever the times say. A missing one
  leaves out every case of the moment when the case's conversation names it, and any case whose answer names it,
  wherever the file belongs.
- **Every row left out is counted:** `record.json` holds, per moment, `left_out` by kind (messages, summaries,
  links, relations, saved results) and fixed reason (`asof.LEFT`), with absent file references counted separately as `absent_references`, so that what is kept and what is left out add
  up to the source. A summary that falls because a source fell is counted under its source's reason.
- **Left empty:** lifecycle state, ledgers, rollups, vectors, notes and assertions, query views, trajectories,
  every other metadata key. A table the builder does not know that holds rows stops the run.
- **Indexes** are filled by the product's own triggers, checked with the full-text `integrity-check` (rank 1),
  and the store is closed in rollback-journal mode and opened once with `probe_capabilities`.

Each case left out gets one fixed reason (`asof.REASONS`). `record.json` is public: ids, counts and reasons only,
checked against an allowlist; it also holds, per moment, the SHA-256 of the store, of the moment file and of the
folder of saved results (names, bytes, file times), and a hash of the moment's own counts. `verify` refuses a
folder that does not match them, an entry whose counts do not match their hash, and counts that differ from what
the rebuilt store shows by itself; a copy of the output must keep the file times.
Everything else in the output folder is private (mode 600/700). The output folder may not lie inside a live
profile or inside this repository.

## What a store cannot show (today's state, limited to what existed before T)

- A summary repaired after T keeps today's wording, size and producer (`summary_node_provenance`).
- "Created before T" is read as "published before T where the store records it": a summary's time is the later
  of its creation and its provenance row's time. A summary prepared before T and published after it, with no
  provenance row (the product writes one only with an escalation level), keeps its creation time and is kept.
  The product records publications since release v0.24.8 (1 October 2026), and only for summaries written
  after a store was upgraded to it; an earlier summary counts from its creation, and an imported one from its
  import.
- Who owned a summary at T, where no rotation link records the handover (a carry-over without a link): the
  session of its newest source.
- When a rotation link was made: kept if both sessions had messages before T.
- A message changed after T (a host time, sender or source filled in later, a move to another session or
  conversation) keeps today's row; a transcript collection after T makes its file missing.
- A row deleted after T (a session purge or reset) is gone; summaries over it cannot be shown and are left out.
  A deleted summary is counted where its provenance or import record remains, using the later time if both
  remain, and still witnesses summary order. One dated before T is counted as "deleted after T", otherwise as
  "after T". Deleted messages are not counted as present; a summary without either record leaves no trace to count.
  The reason word says more than is known: a summary
  deleted before T is counted under it too. The total is right.
- `verify` sees a count of the record that was changed by accident. It does not see one that was changed together
  with its hash, where the count cannot be taken again from the rebuilt store (rows left out, times).
- **What a clock can still hide.** A clock set back after T is seen only through a message stored after the
  turn. Summaries, saved results and links written after a step back, but dated before T, stay hidden in two
  cases. The step is no more than `STEP` (5 seconds). Or no message is stored after the turn while the clock is
  wrong: summaries written between the step and the next message, or a store that ends there. Inside `STEP`,
  the order rule sees a step only when a summary over a row after the turn has the lower number. A summary or file
  whose own time is wrong while every message around it is right is not seen at all.
- **The cost on real stores.** A row with an old store time and no import record reads as a clock set back, and
  leaves out every earlier moment whose T is more than `STEP` after that row's time. The store's one-time
  backfill copies the store's own write time, and every version of the import script records its rows, so what
  remains is a clock stepped back by more than `STEP`, or rows written from outside the product. `survey` gives
  the count before any build.
- Store order is taken as the order of writing: the product only ever adds rows with higher ids.
- A saved result's owner session and metadata merged into it after T are today's; files found only by call id
  (no message names them) are not copied.
- The new store's own keys (`schema_version`, `fts_stem_state`, `fts_integrity_checked_at:*`) carry build time.

## Clocks on the reading path (stage 2 sets each to T or switches it off; stage 1 only lists them)

Found by running the reader's five tools under a traced `time.time` and by searching the modules they load
for `time.time`, `time_ns`, `datetime.now`, `utcnow`, `strftime('%s','now')`, `unixepoch(`, `CURRENT_TIMESTAMP`
and `datetime('now')`; `time_ns` used only to name new files is left out:
- Python wall clock in ranking: `store.py:390`, `store.py:407`, `store.py:419` (message hybrid and FTS sort keys),
  `dag.py:94`, `dag.py:110`, `dag.py:123` (summary sort keys), `tools.py:158` (combined sort key),
  `tools.py:4983` and `tools.py:5794` (`lcm_recall`).
- The database's own clock, `strftime('%s','now')`, in hybrid ranking SQL: `store.py:367`, `store.py:3783`,
  `dag.py:79`. Freezing Python's clock does not change these.
- Calendar "now" for relative dates and day windows: `rollup_periods.py:367`, `recent.py:480` (`lcm_recent`),
  `summary_stamps.py:203` (dated summary lines in the prompt), `inspect_tools.py:349` (stale-rollup age).
- Saved-result lookup by call id: `externalize.py:1436` (`time_ns`, which decides whether a file has settled).
- File times: `tools.py:1779` orders old-style saved-result names (without a date in the name) by the file's
  modification time; the build keeps those times when it copies.
- Not on the five tools' path, listed for stage 2 to judge: `tools.py:6266` and `tools.py:6286` (embedding
  health, read by the doctor command), `adaptive_retrieval.py:771` (how long an adaptive retrieval state lives,
  in the engine), `query_view_store.py:586` (query views, left empty in the new store), `command.py:619`
  (retention scan). Stamps that only write a new row's time are left out.
- Deadlines use `time.monotonic` (for example `tools.py:496`); they bound work, not what counts as now.

## What the copy needs

A closed, standalone SQLite snapshot (no `-wal`, `-shm` or `-journal` beside it, no writer, not inside a live
profile) and a copy of the profile's `lcm-large-outputs` folder. The source schema may not be newer than this
checkout's. The cases file has one JSON object per line: `turn`, `expected`, `holds` (id or null), `kind` (`old
fact`, `changed fact`, `rule`, `action`, `no answer`), optionally `question` and `stale`.

## Commands

From the repository root, with `SCRATCH` an isolated scratch folder holding an empty `home`, `STORE` the snapshot,
`PAYLOADS` the copied `lcm-large-outputs` folder, `CASES` the private case file and a fresh `$SCRATCH/out`:

```bash
sqlite3 -readonly "$STORE" "PRAGMA integrity_check; SELECT value FROM metadata WHERE key='schema_version';"
HOME="$SCRATCH/home" HERMES_HOME="$SCRATCH/home" python -B -m bench.instruments.memory_experiment.run survey \
  --store "$STORE" --cases "$CASES"
HOME="$SCRATCH/home" HERMES_HOME="$SCRATCH/home" python -B -m bench.instruments.memory_experiment.run asof \
  --store "$STORE" --payloads "$PAYLOADS" --cases "$CASES" --out "$SCRATCH/out" \
  --rule bench/instruments/memory_experiment/RULE.md
HOME="$SCRATCH/home" HERMES_HOME="$SCRATCH/home" python -B -m bench.instruments.memory_experiment.run verify \
  --out "$SCRATCH/out"
```

Each moment's store is `out/moment-<turn>/store.sqlite3`; open it with `home` beside it as the Hermes home so the
reader finds the saved results. `verify` checks each store again: nothing placed at or after the turn and no time after T (an earlier
message may carry T's own time), whole indexes, the
product's read-only open, and optionally that none of the given words appears anywhere. `survey` reads only
ids, roles, times and import records and prints, through an allowlist, how many messages are imports and how
many of the person's turns (or of the cases' turns) this store would lose to the clock rule.

The `--cases` option for `survey` is optional. To also scan for marker words, add `--words "$PRIVATE_WORDS_FILE"`
to `verify`, setting `PRIVATE_WORDS_FILE` to a private file of words first.

## Disk and time

Each moment costs about one copy of the store up to T, word indexes included. A generated store of 300,000
messages (103 MiB, 3,298 summaries, 100 saved results) with 20 evenly spread moments, on an M4 Pro: `asof` took
27 s in all (0.1 to 2.4 s a moment, 220 MiB memory) and wrote 1.1 GiB (5 to 104 MiB a store); `verify` with one
word took 13 s. Reserve about the store's size times half the number of moments, plus the saved results kept.

## Proof

`tests/` runs two generated conversations (one handed over twice, one whose conversation id goes on in a new
session without a handover) twice each: stopped at T, and to the end and then rebuilt as of T, at three turns in
all. Every stored field of every summary, its provenance, the messages, the links between messages and sessions,
the saved results byte for byte, and a fixed set of `lcm_grep`, `lcm_describe`, `lcm_expand`, `lcm_recall` and
`lcm_load_session` calls are compared. Marker words that exist only after T must appear nowhere in the rebuilt
store; taking out any one rule of D2 lets its marker in, and `verify` alone sees each except the order of
summaries. Further tests cover a clock set back once or twice, rows imported with old dates, the count of every row left
out, an artifact changed after its record, a row put into a lower slot, a file attached by a later update,
the first message after a handover, a summary carried without a handover link, deleted sources, and a store with
the product's lazily made tables. Guards kept for inputs the product never makes, with no test: a copy marker
pointing to a later row, a summary source type other than messages or summaries, a cycle of summaries, a
symlinked saved result, a ref holding a path, and the build's own index check (the triggers fill the indexes;
`verify`'s check is tested). A deleted source is also caught by the time rule, so its own guard is doubled.
