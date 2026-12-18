# Memory experiment, stage 1: a store as of T

Stage 1 of the memory experiment's harness ([RULE.md](RULE.md): D1 as far as the file of cases, D2, D3). From a
closed copy of an LCM-X store, its folder of saved tool results and a file of cases, it builds one new private
store for each moment T (the point just before a person's message), holding what the copy held at T. No model,
no network, no product code change; every later stage opens these stores with the product's read-only classes.

## What it does

- **Messages:** every message stored before the turn, in store order, with its old id. The turn itself is not
  stored; the question lives in the private case file and is added once, in stage 2.
- **Summaries:** every summary created before T whose sources, down to the messages, were all stored (or
  created) before T. A summary of the case's conversation belongs to the case's session; any other stays in its
  session if that session had messages before T, else goes where its newest source is.
- **Links:** a rotation link (no time) is kept when both sessions had messages before T; `session_lineage`,
  `message_relations`, `host_uid_bindings` and `lcm_message_copy` rows also need a recorded time before T.
- **Saved results:** a new folder with only the files that kept messages name and whose recorded time of writing
  is before T. A missing one named in the case's conversation leaves the moment out; elsewhere it is counted.
- **Left empty:** lifecycle state, ledgers, rollups, vectors, notes and assertions, query views, trajectories,
  every other metadata key. A table the builder does not know that holds rows stops the run.
- **Indexes** are filled by the product's own triggers, checked with the full-text `integrity-check` (rank 1),
  and the store is closed in rollback-journal mode and opened once with `probe_capabilities`.

Each case left out gets one fixed reason (`asof.REASONS`). `record.json` is public: ids, counts and reasons only,
checked against an allowlist. Everything else in the output folder is private (mode 600/700).

## What a store cannot show (today's state, limited to what existed before T)

- A summary repaired after T keeps today's wording and producer (`summary_node_provenance`); sources are equal.
- Who owned a summary at T: taken from its sources, as above. A store with empty conversation ids falls back to
  the case's session and its rotation predecessors.
- When a rotation link was made: kept if both sessions had messages before T.
- A message changed after T (a transcript collection, a host time, sender or source filled in later, a move to
  another session or conversation) keeps today's row; a collection that wrote its file after T makes it missing.
- A row deleted after T (a session purge or reset) is gone; summaries over it cannot be shown and are left out.
- Store order is taken as time order: a message stored before the turn with a later clock (a clock step, two
  writers) is kept, and summaries are compared on the turn's own store time.
- A saved result's owner session and metadata merged into it after T are today's; files found only by call id
  (no message names them) are not copied.
- The new store's own keys (`schema_version`, `fts_stem_state`, `fts_integrity_checked_at:*`) carry build time.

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
HOME="$SCRATCH/home" HERMES_HOME="$SCRATCH/home" python -B -m bench.instruments.memory_experiment.run asof \
  --store "$STORE" --payloads "$PAYLOADS" --cases "$CASES" --out "$SCRATCH/out" \
  --rule bench/instruments/memory_experiment/RULE.md
HOME="$SCRATCH/home" HERMES_HOME="$SCRATCH/home" python -B -m bench.instruments.memory_experiment.run verify \
  --out "$SCRATCH/out" [--words PRIVATE_WORDS_FILE]
```

Each moment's store is `out/moment-<turn>/store.sqlite3`; open it with `home` beside it as the Hermes home so the
reader finds the saved results. `verify` checks each store again: nothing from T or later, whole indexes, the
product's read-only open, and optionally that none of the given words appears anywhere.

## Disk and time

Each moment costs about one copy of the store up to T, word indexes included. A generated store of 300,000
messages (103 MiB, 3,298 summaries, 100 saved results) with 20 evenly spread moments, on an M4 Pro: `asof` took
24 s in all (0.1 to 2.2 s a moment, 180 MiB memory) and wrote 1.1 GiB (5 to 104 MiB a store); `verify` with one
word took 5 s. Reserve about the store's size times half the number of moments, plus the saved results kept.

## Proof

`tests/` runs one generated conversation twice: stopped at T, and to the end and then rebuilt as of T. Summaries,
messages, links and a fixed set of `lcm_grep`, `lcm_describe`, `lcm_expand` and `lcm_recall` calls are compared;
marker words that exist only after T must appear nowhere in the rebuilt store, and taking out any one rule of D2
lets its marker in.
