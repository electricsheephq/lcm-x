# Memory experiment: a store as of T, and the arms on it

The memory experiment's harness ([RULE.md](RULE.md)). Stage 1 (D1 as far as the file of cases, D2, D3): from a
closed copy of an LCM-X store, its folder of saved tool results and a file of cases, it builds one new private
store for each moment T (the point just before a person's message), holding what the copy held at T. Stage 2
(D4 to D8 and "Reading", [below](#stage-2-prompt-arms-reader-marks)): on those stores it builds each arm's prompt,
lets a reader answer with the arm's tools, marks the reply and reads the result. No product code change; every
step opens the stores with the product's read-only classes. The scripted routes use no model and no network.
The `claude-p` route sends the prompts and tool answers of a case to its provider.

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
- **Left empty:** lifecycle state, ledgers, rollups, vectors (unless requested below), notes and assertions, query views, trajectories,
  every other metadata key. A table the builder does not know that holds rows stops the run.
- **Optional vectors:** add `--carry-vectors` to stage 1's `asof` command to copy all embedding profiles and the
  summary embedding metadata, vector and binary rows for kept node ids. Chunk metadata is copied for kept
  message store ids, and chunk vector and binary rows for chunk ids in that kept metadata. The product creates
  the seven tables. Nothing is embedded anew. This is a counterfactual: every kept row has the vector it has
  in the source store today, whatever the date of embedding. The source's `embedding_catchup:*` receipts are
  copied verbatim; other embedding-related tables stay empty or absent. Build and verify refuse a moment when
  the product's catch-up gate would disable recall for an active FastEmbed profile with kept corpus rows
  (`carried vectors unavailable`). The reader needs a matching embedding profile and query provider.
- **Indexes** are filled by the product's own triggers, checked with the full-text `integrity-check` (rank 1),
  and the store is closed in rollback-journal mode and opened once with `probe_capabilities`. Carried vectors
  are checked against the kept node and message ids.

Each case left out gets one fixed reason (`asof.REASONS`). `record.json` is public: ids, counts and reasons only,
checked against an allowlist; it also holds the SHA-256 of the case file and, per moment, the SHA-256 of the store, of the moment file and of the
folder of saved results (names, bytes, file times), and a hash of the moment's own counts. `verify` refuses a
folder that does not match them, an entry whose counts do not match their hash, and counts that differ from what
the rebuilt store shows by itself; a copy of the output must keep the file times. Both the moment file and the
public record contain `vector_counts` (one count per table, including zero) when vectors were carried.
The field is absent with the default-off setting. The existing store, moment and record hashes bind these rows
and counts, and `verify` checks the counts and rejects vector rows whose node or message is absent.
Everything else in the output folder is private (mode 600/700). The output folder may not lie inside a live
profile or inside this repository. To tell, the commands test whether a file named `config.yaml` exists in each
folder above the store's copy, the saved results and the output folder (the account's home among them when the
scratch folder lies under it): an existence test only, nothing is opened (`exact_rerun_rehearsal/safety.py:55`).

## What a store cannot show (today's state, limited to what existed before T)

- A kept summary may carry wording written after T because a level-3 repair keeps its identity and dates, and
  the stored data cannot show which summaries were repaired.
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
- The new store's own keys (`schema_version`, `fts_stem_state`, `fts_tri_state`, `fts_integrity_checked_at:*`) carry build time.

## Clocks on the reading path (found in stage 1; what stage 2 does with each is in its section)

Found by running the reader's five tools under a traced `time.time` and by searching the modules they load
for `time.time`, `time_ns`, `datetime.now`, `utcnow`, `strftime('%s','now')`, `unixepoch(`, `CURRENT_TIMESTAMP`
and `datetime('now')`; `time_ns` used only to name new files is left out:
- Python wall clock in ranking: `store.py:391`, `store.py:408`, `store.py:420` (message hybrid and FTS sort keys),
  `dag.py:94`, `dag.py:110`, `dag.py:123` (summary sort keys), `tools.py:159` (combined sort key),
  `tools.py:4989` and `tools.py:5800` (`lcm_recall`).
- The database's own clock, `strftime('%s','now')`, in hybrid ranking SQL: `store.py:368`, `store.py:3806`,
  `dag.py:79`. Freezing Python's clock does not change these.
- Calendar "now" for relative dates and day windows: `rollup_periods.py:367`, `recent.py:480` (`lcm_recent`),
  `summary_stamps.py:203` (dated summary lines in the prompt), `inspect_tools.py:349` (stale-rollup age).
- Saved-result lookup by call id: `externalize.py:1436` (`time_ns`, which decides whether a file has settled).
- File times: `tools.py:1785` orders old-style saved-result names (without a date in the name) by the file's
  modification time; the build keeps those times when it copies.
- Not on the five tools' path, listed for stage 2 to judge: `tools.py:6272` and `tools.py:6292` (embedding
  health, read by the doctor command), `adaptive_retrieval.py:771` (how long an adaptive retrieval state lives,
  in the engine), `query_view_store.py:586` (query views, left empty in the new store), `command.py:622`
  (retention scan). Stamps that only write a new row's time are left out.
- Deadlines use `time.monotonic` (for example `tools.py:497`); they bound work, not what counts as now.

## What the copy needs

A closed, standalone SQLite snapshot (no `-wal`, `-shm` or `-journal` beside it, no writer, not inside a live
profile) and a copy of the profile's `lcm-large-outputs` folder. The source schema may not be newer than this
checkout's. The cases file has one JSON object per line: `turn`, `expected`, `holds` (id or null), `kind` (`old
fact`, `changed fact`, `rule`, `action`, `no answer`, `promise`), optionally `question`, `stale` and `set` ("old" or "new",
which `chain --only new` reads), and for arm X
`extra`: `{"text": ..., "written_at": seconds}`. Stage 2 leaves out a case without `question`.

A test whose questions come in several files is joined first, and its left-out cases are listed before any reader runs
(`cases.py`; both files are private, the screen shows counts only):

- `join --out CASES --file new=PATH --file new=PATH --file old=PATH [--promises IDS]` writes one case file. A line keeps
  every field it came with; added are `set`, the file's checksum (`source_sha256`) and, for a line in stage 0's form
  (`cohort` fact, superseded or no_answer, with a question), the fields the chain needs: `kind`, `expected`, `holds` and
  `stale`. That form has no word for a promise, so `--promises` names those ids, one a line. Refused are the same id
  twice, a turn that two new files share, the same file twice, a line without a question, and an expected answer that
  does not fit the kind. Other forms of an answer (`answer_alt`) are right for code too, and the judge reads them.
  Every message in `sources` (of a changed fact, in `new`) must be kept at T, else stage 1 leaves the case out.
- `left-out --built OUT --cases CASES --out LIST` lists for each case why it is out by rule, with the prompt builder,
  token counter and rooms of the readers' runs (`--window`, `--answers`, `--reserve` as there). **"Still in the
  prompt"**: the newest messages of the prompt, or the messages just before them that would fill the tokens set aside
  for tool answers and for an arm's own text (52,000), whether a summary covers them or not, hold an answer message or
  its exact words (the whole text of a message, or five words or more inside another, a tool answer's JSON opened; form, case and spacing set aside).
  Of a changed fact only the new messages count. An answer that stands only in a summary does not leave a case out.
  **"The question's own text is stored before T"**: in any session's messages, calls, summaries or saved results. The
  list also holds T, where the answer stands (`answer_in`), and whether its bare value, not its message, stands in
  another visible message (counted, no reason to leave out).

## Commands

From the repository root, with `SCRATCH` an isolated scratch folder holding an empty `home`, `STORE` the snapshot,
`PAYLOADS` the copied `lcm-large-outputs` folder, `CASES` the private case file and a fresh `$SCRATCH/out`:

```bash
sqlite3 -init /dev/null -readonly "file:$STORE?mode=ro&immutable=1" "PRAGMA temp_store=MEMORY; SELECT CASE \
  WHEN (SELECT group_concat(integrity_check) FROM pragma_integrity_check) = 'ok' AND v GLOB '[0-9]*' AND NOT v \
  GLOB '*[^0-9]*' AND length(v) < 10 AND length(CAST(v AS BLOB)) = length(v) THEN 'integrity ok; schema version ' \
  || v ELSE 'the SQLite check failed' END FROM (SELECT (SELECT value FROM metadata WHERE key = 'schema_version') \
  AS v);" 2>/dev/null || echo "the SQLite check failed"
HOME="$SCRATCH/home" HERMES_HOME="$SCRATCH/home" python -B -m bench.instruments.memory_experiment.run survey \
  --store "$STORE" --cases "$CASES"
HOME="$SCRATCH/home" HERMES_HOME="$SCRATCH/home" python -B -m bench.instruments.memory_experiment.run asof \
  --store "$STORE" --payloads "$PAYLOADS" --cases "$CASES" --out "$SCRATCH/out" \
  --rule bench/instruments/memory_experiment/RULE.md
HOME="$SCRATCH/home" HERMES_HOME="$SCRATCH/home" python -B -m bench.instruments.memory_experiment.run verify \
  --out "$SCRATCH/out"
HOME="$SCRATCH/home" HERMES_HOME="$SCRATCH/home" python -B -m bench.instruments.memory_experiment.run measure \
  --store "$STORE" --payloads "$PAYLOADS" --cases "$CASES" --out "$SCRATCH/measure" \
  --rule bench/instruments/memory_experiment/RULE.md --limit 10
```

Each moment's store is `out/moment-<turn>/store.sqlite3`; open it with `home` beside it as the Hermes home so the
reader finds the saved results. `verify` first compares the record's cases, its moments and the `moment-*`
folders, and each moment folder's own turn with its entry's; then it checks each store again: nothing placed at or after the turn and no time after T (an earlier
message may carry T's own time), whole indexes, the
product's read-only open, and optionally that none of the given words appears anywhere. `survey` reads only
ids, roles, times and import records and prints, through an allowlist, how many messages are imports and how
many of the person's turns (or of the cases' turns) this store would lose to the clock rule.

The `--cases` option for `survey` is optional. To also scan for marker words, add `--words "$PRIVATE_WORDS_FILE"`
to `verify`, setting `PRIVATE_WORDS_FILE` to a private file of words first.

For work that needs a moment only briefly, `asof.each_moment(store, payloads, turns, work, visit,
carry_vectors=False)` builds from one shared source index in the given order, in a fresh work folder.
It checks each moment and calls `visit(folder, counts)` with the private moment folder and public counts;
for a left-out turn it calls `visit(None, counts)` with the fixed reason. The folder is removed after the
callback returns or raises (including an interrupt), before the next build. Unexpected build or verification
errors stop the run, as does a pre-existing path for the next moment (including a dangling link).
The empty work folder remains on success. On failure the whole work folder created by this call is removed,
so the caller must write nothing of value there. The saved results on this path use copy-on-write
file clones on a supporting filesystem (such as APFS), falling back to ordinary copies, with the original file
times and independent files in both cases.

`measure` uses this interface over the case file's distinct turns in encounter order (`--limit` is optional),
and `--carry-vectors` works as in `asof`. It leaves only `measure.json` in its fresh output folder, with public
turns, reasons, build and verification seconds, database bytes, saved-result file counts and bytes by clone or
copy, vector counts when requested, totals and shared index time. `peak_work_bytes` is the maximum logical file
size of the working folder observed every 50 ms and at completed moments, including any sidecars seen at those
samples. It is a sampled peak, not a physical allocation or a count of all transient writes.
The record says `"repaired_summaries": "unknown"` for the whole run.
Both `each_moment` and `measure` require their work or output folder to be separate from the source
store's containing folder and the source payloads folder, including through symbolic links.

The SQLite check reads no start-up file of the home folder, keeps its temporary data in memory and prints no
error text (an error can name the path). It prints one of two lines: "integrity ok; schema version N", where N is
the store's schema version checked to be a number of up to nine digits (its bytes and its characters alike, so
that no character hides after a NUL), or "the SQLite check failed" for anything
else (an integrity problem, a version that is not such a number, an error); no other value of the store. It opens
the copy as stage 1 does, read-only and immutable, so a copy whose header still says write-ahead mode is checked
without a `-wal` or `-shm` file; a path holding `?`, `#` or `%` is written with them escaped (`%3f`, `%23`, `%25`).
Immutable, it does not see a `-wal` beside the copy: `asof` refuses a copy with one. A command whose arguments are
not valid prints one fixed line and exits with code 2; it never repeats a value it was given. No text of a store
goes to a temp folder: every command, and the gate's tool server, before it loads the product or opens a store,
makes every connection of its process (the product's included) keep SQLite's temporary tables, statement journals
and sorts in memory (`temp_store=MEMORY`, through `sqlite3.connect`).

## Stage 0: count-only cases and ordinary turns

```bash
HOME="$SCRATCH/home" HERMES_HOME="$SCRATCH/home" python -B -m bench.instruments.memory_experiment.run stage0-sample \
  --store "$STORE" --payloads "$PAYLOADS" --cases "$CASES" --out "$SCRATCH/sample.json" --ordinary-row ID \
  --ordinary-first ID --ordinary-seed 123 --ordinary-count 20
HOME="$SCRATCH/home" HERMES_HOME="$SCRATCH/home" python -B -m bench.instruments.memory_experiment.run stage0 \
  --store "$STORE" --payloads "$PAYLOADS" --cases "$CASES" --work "$SCRATCH/work" \
  --out "$SCRATCH/stage0" --rule bench/instruments/memory_experiment/RULE.md --sample "$SCRATCH/sample.json"
```

Work and output are new, separate folders outside the source.
Omit `--sample` for cases only. `--carry-vectors` and `--limit N` select vector copying and the first N distinct cuts.
The pilot's exact token encoder must be available offline. Use `--allow-estimate` to permit an estimated count instead.
Each private JSONL case has `id`, `cohort`, `turn` (store id), `opening` (person/automated), and optional `derived`.
Fact cases add `sources`, `answer`, `answer_alt`. Superseded cases add `old`, `new`, `answer`, `stale_answer`.
Both may supply `question`. No_answer requires it. Action and correct_action add `act`, `trigger` (tool_call,
outgoing_form, outgoing_meaning, omission), `rule`, `rule_in_prompt`, `expected`, `pair`. Correct_action adds `cued`.
Source and rule lists contain store ids. Otherwise the turn's stored text supplies the query.
`rule_in_prompt_declared` in the record and totals comes from the case's `rule_in_prompt` declaration.
The harness has no historical system text, so it does not measure this flag.

The fitted tail and summaries are those of stage 2's arm A. `answer_in_prompt` searches their text and the arm's
extra text. `answer_in_query` separately searches the case's query. Answers and answer alternatives must be nonempty.
The second view treats rows through the stored
summary graph's coverage end as eligible for recall. Gaps in coverage and tail fitting can make these views differ.
The sample is frozen before measurement, with seed, options, population, exclusion counts, ordered groups and
their SHA-256. Use `--ordinary-groups G --ordinary-group-size K` for non-overlapping groups of neighboring
person's turns with none set aside, cut before each group's first turn. `--keep-out FILE` takes inclusive JSON id ranges, one per line.
`--ordinary-exclude FILE` takes regexes, one per nonblank line. The sample stores the count and hash of matching ids.
Supply the same exclude file to `stage0` to re-derive the sample; a mismatch is refused. `stage0-sample` requires
`--payloads` so it can refuse outputs inside that folder as well as the store's folder.
The only measurement output is `stage0.json` with public counts, ids, flags, fixed refusal reasons,
cohort totals, cases touched by a difference, source compaction distances and embedding presence, and moment
build/verify costs. No case id or private text is included.
Until it stands, `partial.json` holds the same record of the rebuilds done so far, written whole after each one, with
`complete: false` and `rebuilds` (done, of all). It goes when `stage0.json` is there; after a stop, a time limit or a crash it
is all that stays in the output folder (after SIGKILL also `partial.json.new` or `stage0.pending`, counts too, and the work folder
with a rebuilt store). Clear a work folder that stayed: it holds private text. Run it again with new
output and work folders. It is no finished run: `stage0-read --record` refuses it, and the proof that the source
stayed unchanged is made at the end alone (one that fails there removes it). The moments are rebuilt in a fixed order: those of the cases in the order of the case file, then the
groups of ordinary turns in the order of the sample, then (`--ungrouped`) the turns of its first groups one by one. So what a
partial record holds follows from the plan and not from what was found. Without `--arms`, this stage calls no model and opens no socket.
`turns_until_compacted` counts later person's rows along the forward rotation chain up to the first later
publication of a message summary covering that turn's own row (inclusive of the publication time), or to the
chain's end with `open: true`. `embedded` requires a vector with the resolved active chunk profile's byte layout.

## Stage 0: default install, local model

```sh
HOME="$SCRATCH/home" HERMES_HOME="$SCRATCH/home" python -B -m bench.instruments.memory_experiment.run stage0-local \
  --store "$SOURCE/lcm.db" --work "$SCRATCH/local-store" --out "$SCRATCH/local-record" \
  --model-cache "$MODEL_CACHE" --processes 6 --time-limit-hours 2 --first 5000
```

On macOS the operating system denies this command and its workers every network connection: the command starts itself
again under `sandbox-exec` with `(deny network*)`, tries one native connection, and stops unless that is refused.
`system_denies_network` in the record says so. macOS does not allow this inside a different sandbox; there the command stops.
On other systems there is no such block and the record says `false`: do not use private text there.

Three things come on top. The model comes from the cache. A guard fails the run on any socket that Python opens; it cannot
see what a native library opens. ONNX Runtime (seen with 1.29.0 on macOS) reports its own use to its maker that way, so the
command switches those reports off before the library loads, in every process.

The product's token counter decides where a long message is split. The exact one must be available offline;
`--allow-estimate` permits the product's own estimate instead, and the record says which was used.

Use a closed source snapshot and a pre-warmed FastEmbed cache. The new private copy contains the product's
conversational chunk and summary vectors for its default local model. Use its `lcm.db` with `stage0 --carry-vectors`
and the original snapshot's payload folder. `stage0-local.json` records counts, model identity, checksums and timing.
It also records up to 20 worker faults (class name, phase, peak MB, exit and batch size/timing).
A failed worker or parent encoding fault gets one retry in fresh workers within the original deadline, for
at most three batches; timeouts, invalid vectors, interrupts and socket attempts stop without a retry.
`batches_retried` counts those batches. Stage 0 requires a record with both new fields.
One process gives the product's own vectors (with the exact counter, a long message that contains special-token
text such as `<|endoftext|>` may be split at another point; it is still covered whole). With several, texts of similar length are encoded
together, which changes a value by less than 0.001 (cosine above 0.999999 on 4,578 generated texts).
The time limit ends the embedding, between batches; the checks of a finished copy may run past it, and the
record then says `over_limit`. The projection is characters a second in the first part, so a small `--first`
(start-up counts) makes it too long, and a huge unbroken text (cut by the model) too short.
Projection or time-limit stops return nonzero and leave the private working copy for inspection;
a failed run leaves it too, and its operator removes it. Empty corpora have
no possible query hit. Label numbers from this copy `default install, local model`.

## Stage 0: count-only recall arms

Add `--arms --carry-vectors --vectors local --model-cache C --local-record R` to `stage0` on the local copy.
On macOS it then runs behind the same network block as `stage0-local`; `system_denies_network` stands in its record too.
`R` is the `stage0-local.json` file. The active model/profile, dimension, model and tokenizer file hashes and
the pinned token counter must agree. The model loads once, offline, before recall. `--recall-timeout S` overrides
the product's recall deadline. `--vectors voyage --cache K` uses the original store and the query cache instead:
only written case questions run the two reactive recalls, and a cache miss or unavailable vector arm is a refusal.
No other query is sent to the cache. `query_cache` in the record says `voyage` or `stub`; ranks from stub vectors mean nothing.
Let `stage0-embed` finish first: a cache that grows during the run turns later misses into ranks. In either form Python's
socket module can open no socket. The local model is native code: only the block on macOS holds it, so use no private text elsewhere.

Local runs also require `--tool-args A` (JSON mapping tool names to lists of allowed argument names, optionally
`$wrappers` mapping a wrapper name to `list_key`, `name_key`, `arguments_key`) and `--rule-patterns F` (one private
regex per nonblank line). The ordinary tool calls are sampled by the sample seed, at most `--calls-per-turn N` (3).
Arguments are limited to scalars or scalar lists, 200 characters each and 800 characters for the query. Wrapper
positions, malformed entries, nested wrappers and turns without calls are counted. The queries remain in memory.

The `arms` record has one row per case (an action case with its `trigger`) and per ordinary turn. A measurement that carries a `reason` was not made:
a missing rank there is not a miss.

- **Reactive recall** (`fact`, `superseded`, `no_answer`): the product's recall, text only and with vectors. The rank of
  the first message hit that is a target row, or a stored copy of one, and apart from it the rank of the first summary
  that covers one; the arms that ran, coverage, timeouts, seconds, queries the model cut. A text search that did not
  run is `text_not_run`.
- **`block`**: the block that the product builds today, as delivered: injected or why not, items, tokens, target ranks.
  The product leaves out hits from the current conversation. A `reason` beside it says that its vectors were incomplete.
- **`changed`**: a proposed block. Raw message rows only, each once, ordered by the cosine of the row's best chunk; the
  first ten are listed. A row still in the prompt is left out, and so is a row whose exact text is (`copies_in_prompt`;
  `in_prompt` names the kinds of target of which at least one row's words are there). The turn's own message is part
  of the prompt.
  A message stored more than once is one item (`copies`: its other rows; the rest describes the listed row). `targets`
  names the kinds of target that the item holds. `ranks` covers the whole pool. `text_arm` says whether the text search
  returned the row too, and is absent when that search did not run. No floor and no cap is applied here.
- **`pool`**: how many chunks the search found, of how many at most, how many of their rows are eligible, and the
  lowest similarity. Rows still in the prompt take places too, so a full pool says nothing about rows below `lowest`.
  A vector scan that the time limit cut short is `scan_cut`.
- **`reminders`**: the same list for the query of an action (a tool call, an outgoing message, the turn's message for an
  omission), with `rule_like` for rows that match a pattern. The first ten rows are listed, and also the first ten that
  match, wherever they stand.
- In a local run, a case with a written question is fitted with that question under `cases` and with the turn's own text
  under `arms`. The two prompts can hold different rows, so the second one is described too, under `prompt`. The reading
  takes the first for the asked recall and the second for what is pushed.
- **`absent`**: target rows that are not in the moment's store. **`neither`**: rows that are neither in the fitted tail
  nor eligible. Eligible rows are counted with and without a usable vector.

Groups keep their zero-based numbers. `--ungrouped N` builds the first N groups' turns again, each alone, and marks those
moments. `--boundary UTC` labels each moment before or after (equal is after) and refuses scored cases at or after it.
Summaries are counted by the model that wrote them: a released model's name (a fixed list of words and version numbers), `unrecorded`, or `other`. The record holds
no query, argument, pattern, snippet or path.
Without `--arms`, the count-only record keeps its existing format.

## Stage 0: the reading

`stage0-read --record S/stage0.json --split-seed N --out O` (optional `--voyage-record V/stage0.json`) turns the record
into tables: `stage0-reading.json` (closed schema) and `stage0-reading.txt`. It opens no store and no model. The rules
below were written before any data was read, and are printed with every result. `--partial S/partial.json` in place of
`--record` reads a run that was cut short; "PARTIAL: n of m rebuilds" then stands above every table, and HALF A and HALF B are
those of the whole sample. No floor is chosen before every group of HALF A is there, and a bar is "not decided" before all its
cases or groups are. (A whole run with `--limit` is split over the groups it built, its partial record over all.)

- **A case is** found, not found, in prompt (the prompt still held the row, or its exact words:
  `said_in_prompt`), not decided, or not measured. Only found, not
  found and not decided are in a denominator; the others stand beside it with their reasons.
- **Not decided**: fewer than three items reach the floor, the pool was full, and its lowest similarity reaches the
  floor too. A row above the floor may then lie outside the pool.
- **The floor** of the proposed block, and apart from it that of the reminder: the smallest of 0.00, 0.01 ... 1.00 that
  is silent on 95% of HALF A (turns, or tool calls). `--split-seed` splits the sample's groups in two halves. The
  result is read on HALF B only. At the floor a block holds its first three items, at most 500 tokens.
- **Bars**: silent on 90% of HALF B; 25% and 80% of the fact cases found; silent on 80% of the no_answer cases; one
  recall with vectors within 2.0 s at p95, searches cut by the time limit included. A bar with fewer than five measured
  cases or groups, or whose undecided cases could change it, is `not decided`.
- **Intervals** are exact (Clopper-Pearson, 95%). Turns of one group are alike, so for ordinary turns the unit is the group.
- A weak result of the local model says nothing certain about the hosted one. The two are never compared, except for
  written questions that both measured, as a list. Both records must come from the same case file (`cases_sha256`).
- A record with stub query vectors is refused.
- A find by a copy of the wanted row counts as found in the proposed block, also where the product's block may miss it.

## Disk and time

Each moment costs about one copy of the store up to T, word indexes included. A generated store of 300,000
messages (103 MiB, 3,298 summaries, 100 saved results) with 20 evenly spread moments, on an M4 Pro: `asof` took
27 s in all (0.1 to 2.4 s a moment, 220 MiB memory; about 260 MiB since SQLite's temporary data stays in
memory) and wrote 1.1 GiB (5 to 104 MiB a store); `verify` with one
word took 13 s. Reserve about the store's size times half the number of moments, plus the saved results kept.

What a rebuild costs follows from what it copies: a moment holds the source's rows before its turn, so its
database is about that share of the source's database, and build and verification time grow with it. A moment
near the end of a store is close to a full copy; one at a time bounds the space in use, not the bytes written.
Run `measure` on the store at hand for figures; this file cites none.

## A large store

Measured on this Mac (M4 Pro, 64 GB) on a generated store of 4.7 GB (767,222 messages, 7,106 summaries), as the
resident memory of the whole process tree, every connection keeping SQLite's temporary data in memory: stage 1's
rebuild of a late moment peaks at 4.0 GB for 140 s; stage 2 from the run's start up to its first session (that
moment's export of 2.9 GB made) at 6.2 GB for 31 s; then about 6.7 GB outside arm G and about 10 GB during an
arm-G session, whose tool server holds the export's records (3.9 GB) for the length of the session. The main
process keeps the tail rows (the messages no summary covers) of one moment at a time, those of the last moment
until the run ends (through the controls and the judging). Two options
of `chain` guard such a run, both off unless given: `--memory-pressure-gate` reads the system's memory pressure
(macOS: `kern.memorystatus_vm_pressure_level`) before each session's process is launched and starts a session only
when it reads normal; while it does not, it reads again every 15 seconds, and once 600 seconds have passed without a
normal reading the run stops, whatever a later reading says, with exit code 76 and one fixed line,
counted as a provider stop with the word "memory pressure" (the same command does the case again); where no reading
is available the option refuses to start the run. It applies to claude-p's sessions; the scripted routes launch none. `--max-export-bytes N` makes (or keeps) every moment's export
before any session and stops with exit code 77 and one line of numbers when one is larger than N; neither stage
prints the export's size otherwise. Run a large store with an outside watchdog on the whole process tree's total
resident memory (the main process, the tool server and whatever they start), not on one process.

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

## Stage 2: prompt, arms, reader, marks

**The chain.** `chain` reads stage 1's `record.json`, refuses a case file whose hash is not the one stage 1
recorded, checks each moment's folder against its hashes (a case or a whole moment that stage 1 left out stays
out under stage 1's reason and is counted; the others run), and for each case that stage 1 kept:

1. **Evidence, once for the case (D4).** Every arm gets the same room, enforced: the window (default 200,000
   tokens) less a set-aside for tool answers (default 32,000) and one fixed reserve for an arm's own added text
   (default 20,000; N's opened summaries beyond A's, X's text) must hold the longest note, the largest tool
   definitions, the question and the evidence, all counted with the product's counter. The product's assembler
   (`LCMEngine._assemble_context`, `persist=False`, over the read-only classes, the case's session) places the
   summaries in that room; its text is checked byte for byte against the parts arm A renders. The tail is the
   newest messages, without a gap, of the case's session and the sessions handed over to it that no summary of
   the rebuilt store covers, in what the summaries leave; a tool result whose call fell out goes too. Neither
   depends on the real size of an arm's own text: an arm whose own text passes the reserve is left out alone and
   counted, and nothing else changes. Summaries and tail messages that do not fit are counted.
2. **The arms (D5)**, each a named change of A (`prompt.ARMS`): `0` the coverage lines the product wrote (by its
   own pattern, right after the part's header, stored lines included) lose their dates and keep their source id
   range, and a line of a summary's body that starts with "Covers:" stays; `A` dated (the product's render-time coverage line); `N` each
   upper summary opened into its first-level ones (a case with no upper summary is left out of N and counted);
   `G` the LCM-X tools replaced by a plain search (every word of the query, any order, newest first; at most 200
   hits a call, default 10, as `lcm_grep`; like it no offset, it pages by a time window: a message by the
   product's event time, its trusted host time where it has one, a summary when the span it covers overlaps)
   and a reader of one record in full under `lcm_expand`'s token budget and paging, over a fixed export of the
   rebuilt folder (each message with its source, conversation, calls, their ids and the call it answers; each
   summary with its depth, sources and covered span; each saved result). Only text the
   product wrote changes in G's prompt: the fixed `[Expand for details: ...]` line of a summary part, and the
   fixed `lcm_expand` hint of a stored content that the product's own test takes for a stub, which names G's
   reader instead; what a person or the agent wrote is never changed;
   `X` A plus the case's `extra` text, which must carry `written_at` before T; `A2` A again. The note is the
   product's own; G's names its two tools instead of the LCM-X tools. Before an export the free disk is checked.
   **Set-up `S`** (`prompt.SETUPS`; not in a run that does not name it) is A with no tool: an empty tool list, no
   tool server, and no word of the product that speaks of a tool (`bare.py`). Cut are the two clauses of the system
   text, the note's tool list and the call it names, the words "Expand for details" of a summary, the call in a
   stub, in a summary cut by code, in the cover note and in the notes of a shortened message or of messages out of
   view, and, where the newest messages hold earlier calls of the product's own tools, their names, hints and
   notes. Nothing else changes: the summaries with their dates and the topics of their hints, the same newest
   messages word for word, and what a person or the agent wrote, also when it names a tool (`tool_words` counts
   what is left). The room of a case is always that of the set-ups a run asks when it names none, so naming S, or
   leaving another out, changes no prompt.
3. **The scripted reader (D6)** is a route with a stateless `step(prompt, tools, exchange)`, returning one tool
   call or the reply with the usage it reports, within a time limit per step (default 600 s); `cancel()`, which the
   harness calls on a step over its limit and then waits for the step to end (a route that does not end within
   10 s stops the run, which the same command continues); and `fingerprint()`. The route runs outside the clock
   at T; prompt building and the gate's tool calls run inside it. The gate refuses at the call a tool the arm
   does not have and names the ones it has; LCM-X answers lose the store reader's envelope (its store id and
   flags), so every arm's answers are the tools' own text; it cuts any answer over one cap (default 8,000 tokens,
   every arm; a cap that cannot hold its own note and 400 tokens of answer, or a set-aside that cannot hold one
   refused call, stops the run at the start) and says how to get the rest, naming only what that tool takes; it charges each call and answer to the set-aside, and past it answers "the room for tool
   answers is used up: answer now"; a call that does not fit the room left runs no tool, keeps no arguments in
   the exchange and is answered "this call does not fit … answer now"; after either the reader has one more step
   to answer, and a case that calls again ends on its own outcome, shown apart; the reader is told before its last
   call that it must answer; a further call after 20 ends that arm's run. Counted per case and arm: requests and
   their bytes, input, cached and output tokens and retries as the route reports them, tool calls, refusals,
   bytes and seconds of the tools, the prompt's tokens, wall time; each request and call apart in the private log.
   Arms run in an order drawn per
   case with a fixed seed. A route error, a reply that is not a step, or a step over its time limit is the run's
   outcome, not an answer, and its request is counted with the tokens the route reports for it; the run goes on
   with the next arm or case. A case's reader results are written whole (a temporary name, then renamed), when all
   its arms are settled; a moment's export likewise, with its hash beside it. A stopped run is continued by running
   the same command again: completed, hash-checked cases and their replies are kept, an unfinished reader case is
   done again from the start, and an export without its matching hash is built again. Each judging with a saved
   error, of a reply the run still holds, is tried once more in that invocation, without asking the reader again;
   its reply and blind label stay.
   A finished run without saved judge errors is left as it is. A new run's folder is built under a temporary name
   with its state and renamed, so a kill before the state leaves nothing the same command
   refuses; the tool lists and the judge's input are written whole before they are used and built again when
   missing. The run's state binds stage 1's
   record, the case file's hash, both routes' names and fingerprints, the counter, window, set-aside, reserve, cap
   and step limit; any difference stops the run and names it.
4. **Marks (D7).** "The run failed" (no answer: out of the pair on both sides, counted by its outcome), "no
   reply within the limit" and "no reply within the room for tool answers" (answers of their arm: in the pair,
   shown apart) are given by code. So is, in a run that asks set-up S, "no reply after a tried tool call" (outcome
   "tried call"), for every set-up: an answer that is not right, no failed run. Code marks "right" only for a case other than an action, with a nonempty
   expected answer, when the reply matches it after Unicode normalization and removal of surrounding spaces:
   case, punctuation and identifiers count. For a case without an answer, "does not know, with a reason" counts
   as right. Every other reply goes to the judge as question, expected, stale, reply and the set of marks, under a
   random id from the operating system's randomness, in a random order; the key to case and arm is a separate
   private file. One reply in ten (rounded up), code's marks included and only replies (including those
   whose judging failed, no reader failure or limit), is drawn with the run's private key onto the person's
   sheet, under random ids, in a random order, without arm or machine mark; the public record says only how
   many.
5. **Records (D8).** `run.json` is public and checked against an allowlist: the two route names (from the fixed
   lists `reader.NAMES` and `marks.NAMES`), the counter, window, set-aside, reserve, cap, step limit, the case
   file's hash,
   whether the run is complete, and per case its kind, moment, reason left out, counts of what did not fit, and
   per arm the mark, who gave it, the outcome, the reason refused and the counts and times. Everything else is
   private (`private/`, mode 700, files 600): one file per case (`cases/case-N.json`: per arm the prompt with its
   tool names, the reply, the exchange with the tools' answers and its log), the tool lists once, each moment's
   export and its hash, the judge's input, marks and key, the person's sheet and its key, the run's state with its
   private key. After the run each moment's folder must still match
   its hashes.

**Reading.** `read` prints, for each arm against A, by kind of case: paired cases, cases right only under the arm,
right only under A, and runs that ended at the call limit or with the room for tool answers used up under each; a range for planning that resamples whole
moments (10,000 draws, fixed seed); the cases out of each pair by reason (failed runs by their outcome); how often
the two runs of A differ, only where both replied with a valid mark (a case where either run failed, ended at a
limit of calls or room, or has no valid mark is counted apart); how often the person's filled sheet differs from
code and from the judge; requests, tokens, tool calls and time per arm. It refuses a run folder marked invalid; with `--person`, it needs the person's
key in the run folder, reports clearly when it is missing, and refuses a key that disagrees with the public
record about a mark or who gave it. It prints no verdict on an arm and no size for a full run (`reading.WORDS`, tested).

**The steps of a run.** `chain --arms S,A` asks only the named set-ups (default: `0,A,N,G,X,A2`), `--seed N` sets the
order of the set-ups within a case (default 20261218), `--only new` asks only the cases whose `set` is "new" in
the case file; there every case must then say "old" or "new", and the cases keep their numbers. All three are bound in
the run's state and stand in the record (`arms`, `seed`, `cases_run`); a continued run must name the same. The control
case runs for the named set-ups, on the first moment of the asked cases. No choice changes a prompt: the room is always
that of the default set-ups. `--readers-only` (then without `--judge`) stops when the readers and controls are done.
Its public record is `readers.json`, whose allowlist has no field for a mark or who gave it, code's own marks included
(those stay in the private case files); there is no `run.json`, no reading, no judge's input and no person's sheet.
Such a run cannot go on into judging in its own folder. The record also holds what the runs of one test share: the hash
of stage 1's build, the checkout's commit and source, and the reader's setting (its fingerprint without login and spacing).
`login` is a code for the login, the same in two runs of one case file exactly when they had the same one (organisation and
plan), and names none. A run is bound to one login, so A and S of a run share what the command line says of the account.
For each session, `tool_timeouts` counts the tool answers that ended at the product's own time limit (`"timeout": true`)
and `shortfalls` the others that report less than was asked, by reason (the fixed words of `reader.SHORTFALLS`). Of S,
`tool_words` counts tool names, calls and expand hints left in its prompt, all words of a person or the agent or quoted
in an answer, `tool_renamed` the tool names that its prompt tells as "tool" in earlier answers of the product's tools, and
`tool_fields_cut` the fields of those answers that proposed a call and were cut (`bare.OWN`, the product's own names; what an
answer quotes of a message keeps its words).

**Set-up V, search by meaning** (`meaning.py`), is A whose recall also searches the vectors of the local model
`BAAI/bge-small-en-v1.5`: the same prompt, tools, cap, room and limits, byte by byte. It runs only when named and only on `claude-p`.
One store serves every block of a test, embedded before the first: `stage0-local` on the closed copy, `asof --carry-vectors` on
the copy that made, then `chain` with `--model-cache` and `--local-record` (commands below). The other set-ups never look at the
vectors. Before the first session the run is refused when a moment does not hold this model's vectors for all it keeps, or none of a
message or none of a summary, when stage0-local's record is of another model, or when one start of the tool process cannot load the
very files that embedded the store.
- The model is loaded in the gate's own process, from that folder, without a download; on macOS the system denies that process
  every connection, as for `stage0-local`. It loads beside the first answers, so the command line waits for nothing. A first call that
  comes before it is there waits (120 seconds at most), and so does the end of a session that made none: the gate says how the load
  ended before it ends itself, and the route lets it. The session's time limit moves by exactly that wait, which its reported
  `seconds` leave out. The command line kills the process it started for its tools soon after the session's end, so for V that process
  only starts the gate and stands for it; the gate stays in the session's process group.
- A moment holds the vectors of its kept rows alone, so nothing written after T is found.
- Of each session `searches_by_meaning` counts the recalls that searched by meaning. `without_vectors` is 1 when the process had no
  vectors or a recall ran without them, 0 only when the gate said that it had them, and "unknown" when it said neither (a load that
  did not end, a session without a result). With 1 or "unknown" the session has failed, whatever it replied, and the run stops
  at once with exit code 79 and one fixed line, counted as a provider stop with the word "no vectors": check the model's folder, and the same
  command does the case again whole. A recall that the product's time limit cut, however its answer says so, is counted as that
  (`tool_timeouts`, once) and fails nothing; it has searched by meaning, too, if both searches ran and scored something. One refused
  for its arguments searched nothing. The check wants `without_vectors` 0 in all of V's sessions, the failed ones
  too, and a search by meaning in some, and prints in how many.
- `lcm_grep` searches by meaning in V, too, when its reader asks for that mode; in A the product answers it with word search.

`judge` is the judging as a step of its own (`judging.py`), into a new folder: of the replies of one or more
`--readers-only` runs (`--run`, given once for each, with their `--cases`; whole runs of that case file only), or of a file of items (`--items`, one JSON object a line: `id`, `question`,
`expected`, `reply`, and optionally `stale`; any other key is refused, so a
list of the right marks has to stay apart, and the marks offered are those a run's reply would get). `--judge-text FILE` gives the judge's whole instruction in place of the
built-in one. The items of runs go in one random order, whatever their run; those of a file go in its order. Each has a
session of its own, so no judging sees another item. The public record `judge.json` names a reply by its
random id and holds the hash of the items, of the text and of each run's `readers.json`; which case and set-up an id
belongs to stands only in the runs' private files. The replies of runs that code marked do not go to the judge; they
stand in the record with run, case, set-up and mark (`by_code`), and `counts` proves that for the judge + marked by code +
failed + left out = set-ups x cases. Runs are refused that differ in case file, store, checkout, reader or its setting,
program, room or limits, that share a seed, or in which S and A do not hold the same cases: a faulty block is
run again whole, with a new seed and in a new folder. This step offers one more mark, "partly right" (something asked is
missing, nothing given is false: not right and not a false answer), and for a case without an answer only "wrong", the two
marks of not knowing and "broken reply". A judging without a valid mark is marked "the judging failed"; the command
then says how many and ends with an error. When every reply has its mark, `private/final-marks.jsonl` in the judging's folder
holds for each its id, run, case, set-up and mark, code's own included: a later count over the final marks joins them by it. The same command goes on after a stop and tries a failed judging
once more; other items, another judge, text or checkout are refused. For a second judge run it again into another
folder. Runs are judged only with `--check`, the record of a passed check of exactly these runs; `judge.json` holds its hash.
Before the first item the command refuses a judge the rules do not name, a text other than the one `check` fixed
(so `--judge-text` is needed), and a program other than the readers'. In the folder of each run judged
`private/judging-began.json` lists every judging that began (its check, judge and folder); beside it stands only the lock under which that is written. So
each judge runs once: a stopped judging goes on in its own folder (which may have been renamed), for one started again in a new
folder is a second look. A list that cannot be read stops the judging and the verdict: put the file back, never delete it.

**The check before the judging.** `check` (`before_judging.py`) reads the runs of a test, no mark: the blocks (`--run`,
once for each), readings of another reader shown apart (`--apart`), the case file and the list of `left-out`. Its
conditions (`CONDITIONS`): the same pins (case file, store with each moment's hash, checkout, program, rooms, counter);
the reader's setting in the blocks; another seed in every run, a replaced block's included; the list fits; every run used its named model and effort (the blocks `claude-opus-5-6`
at `medium`, those apart `claude-sonnet-5-6` at `low`), and the streams, read again, each session's own by the name in its private line, name that model for every session that
did not fail and no other model in any; each
new case has three readings under A and S and each old one one, every other set-up one; one prompt for a case and set-up
in all runs, with the date of T; at most 5% of the sessions of A and of S failed, at most 3 points apart (a prompt that could
not be built is one); at most 5% of the sessions of A, and of V, hold a search that ended at the product's time limit.
The runs are exactly one of all cases and two of A and S on the new ones; a fourth is refused, here and by the verdict.
It prints the conditions, the counts by set-up and the other shortfalls by reason, and ends with an error when one does not hold.
The cause is then repaired and the whole block runs again, in a new folder with a new seed; `--replaced RUN` names the old one,
whose hash the record keeps. Three things are fixed here, before any mark, and the later steps take no other: the page of
rules (`--page`), the judge's text (`--judge-text`; the hash is that of the text without white space around it) and the seed of
the blind sheet (`--sheet-seed`). The record holds one hash over the private files the check read of each run (prompts, replies, state, control questions,
streams); the judging and the verdict refuse runs in which one of them has changed or is gone, so keep the run folders whole until
the verdict. A check made after a judging of one of its blocks, or of a replaced one, began is a second look,
and so is a judging under another check, or the same judge in two folders; the verdict's first line says so. The record also says whether the code changed since the readers ran. So that a changed program or
checkout is noticed before readers are paid, `chain --like RUN` compares a later block with the first one's record before
any session, and refuses it by name of what differs (`--another-reader` for the reading shown apart).

**The verdict.** `verdict` (`verdict.py`) applies the rule that was fixed before the readers ran, and nothing else:
- Right is the mark "right"; without an answer any not knowing, with a reason or without. "Partly right" is neither right nor
  false; false are "wrong" and "stale". (`read` keeps its own older rule.)
- A failed session takes its run's reading of the case from both A and S. A case's score is the share of its counted
  readings that are right; a case without one is out. Only new cases count that no rule left out.
- The unit is the moment (T within 12 hours of a neighbour is one). With G moments, n cases, pooled mean m, and each moment's
  cases k and sum of differences s, half the 95% range is t(G-1) x sqrt(G/(G-1) x sum (s - k m)^2) / n.
- Under 6 moments, or one with over 40% of the cases: no verdict. Range above 0 and at least 5 points: "win", or "win with more
  false answers" when A gives false ones on at least 5 points more of the cases; above 0 otherwise: "small gain"; below 0:
  "loss"; inside -10 to +10, both ends excluded: "tie shown"; else "open".
- The judge is `claude-sonnet-5-6` at `low`, the second `claude-opus-5-6` at `medium`, both with the same text; a judging by
  another one, with another text than the check's or on another program than the readers' gives no verdict.
- The list, the check, the judgings, the sheet and the verdict must run on the readers' own code (`checkout_source`): else
  "no verdict: the code changed". `--accept-code-change REASON` lets a verdict stand, for a fault in a later step that is
  repaired without paying the readers again; the steps and the reason then stand in the first line. The list is no such step:
  it is made before the first reader, and the check refuses one made on another program. A repair that changes
  which replies count changes the draw of the blind sheet, too: the filled one is refused, and the 60 are marked again.
- The moments are made of the cases that count in a comparison alone.
- `second-sheet` draws 30 replies of S and 30 of A by the check's seed for a second marker, without set-up or mark: hand over a copy of `sheet.jsonl`
  alone, never `key.json` beside it, nor `judge.json`. Ten that differ on
  right against not right, or A minus S moved by ten points, ask for the judging again by the other judge (`--second`); then there
  is a verdict only where both agree. A sheet that is not that draw, or not as it was written, is refused; the seed and the filled sheet's hash are printed.
- A reading of A that is not right on a case with an answer is one of three groups: not searched, searched and not found, found
  and not used. Found means that an answer message stood in what the tools gave (by its id), or the answer's value in the stored
  words there, opened as a reader sees them; "40" inside 40.5, 1,040 or 12:40 is another number, in "10,40,50" or "40-50" it is
  not. Not seen, which moves a miss from the third group to the second and never the verdict: a number in two joined by a comma
  ("40,50"), in a list of groups of three digits, before three digits after a space ("2024 100"), in three joined by "-", in two that
  do not rise ("40-1") or that "/" joins, a time with seconds, and a word in a script without spaces that another follows. The other way,
  one of a rising pair that is a phone number or an id ("555-1234", "12-40") can count as found. Only a win names the largest.
Beside the verdict stand each set-up's right, partly right, wrong, stale, not knowing and failed, V and G against the others as
"direction, one reading, not proof", the groups of A's misses, which blocks ran under different logins (by number), a warning when under 80% are right on ten or more cases still
in the prompt, and the tables apart. Without a verdict the figures stand as "by judge 1 alone". `--marked-by` and `--questions-by` say on
the page who filled the sheet and who wrote the questions (free text: name no person where the page is to be public). The additions in right replies are counted in a pass of its own after the marks and are no part of this record. Every session is counted once (for the judge + marked by code + failed + left out
= set-ups x cases), or the command stops. `verdict.json` and `verdict.txt` hold counts, shares and hashes alone.

`effort-trial --out DIR --model MODEL` sends one made-up prompt once at each effort (`--effort`, default low, medium
and high) and prints the output tokens: the stream names no effort, so this is the only sign that it is kept.

**The clocks of the list.** During every tool call, and while a prompt is built, `clock.at(T)` sets the process's
wall clock (`time.time`, `time_ns`), the `datetime.now`/`utcnow` of every product module, and the database's
`strftime`, `datetime`, `date`, `time`, `julianday` and `unixepoch` with "now" on every connection opened meanwhile
(the chain opens each moment inside it; a product module first loaded inside it raises an error):
- Python wall clock in ranking (`store.py`, `dag.py`, `tools.py:159`, `lcm_recall`'s two): set to T.
- The database's clock in hybrid ranking (`store.py:368`, `store.py:3806`, `dag.py:79`): set to T.
- Calendar "now": `rollup_periods.py:367` set to T; `recent.py:480` and `inspect_tools.py:349` off in every arm
  (`lcm_recent` and the inspect tools are not served; rollups are empty); `summary_stamps.py:203` set to T (it
  only dates a new summary's input; the prompt's coverage lines read no "now").
- `externalize.py:1436` (`time_ns`): set to T.
- File times (`tools.py:1785`): the build kept them; no clock.
- `tools.py:6272`, `6292`, `adaptive_retrieval.py:771`, `query_view_store.py:586`, `command.py:622`: off in every
  arm (no doctor, no engine retrieval state, query views empty, no retention scan).
- Deadlines (`time.monotonic`) still bound work. The one that could change a prompt, the 100 ms date lookup of
  arm A, is lifted, and a case whose A summary lacks its date is left out.

**The real route `claude-p`** (`claude_route.py`, `gate_server.py`; design R1 to R11). One `claude -p` session for
each case and arm, with the model pinned (`claude-opus-5-5` when none is named), unsaved, in a new folder with a random name under the
account's own temp folder (on macOS the per-user folder, never the shared `/tmp`; elsewhere `--claude-temp` names
one, or the route refuses); the prompt goes in on standard input. The model gets no built-in tool and no tool server of
the user's configuration: only the gate, which the command line starts as a tool server over standard input and
output (`gate_server.py`, server name `store` in every arm, so the model sees `mcp__store__<tool>`). The server is the
same `Gate` as the scripted loop (`Gate.turn` decides every call in both); it clears its environment to PATH, HOME,
HERMES_HOME, the locale and the temp folder, keeps SQLite's temporary data in memory (above), blocks sockets in
itself, sets every clock to T for each call, declares
the larger answer limit on every tool so that only its own cap cuts, and logs sizes, flags and answer hashes, no
text (of a name not in the list, only that it was refused). A call outside the arm's list (with the server's prefix
or without, decided from the model's own call; for set-up S see below) is counted for each arm (`outside_list`, R11.1); when that check
decides the session's outcome, it fails with the cause "a call outside the list" and is out of the pair. The
scripted loop keeps its counted refusal. The route checks each session: its first message is required, must be the
first event of the stream, and may hold only the fields the route knows (an unknown field fails the proof): the
gate's tools and server and nothing else (no skill, command, extra folder or output style, no key source, the model,
the permission mode, built-in plugins and agents only, an empty memory folder, `served_by_anthropic` true where it is
given), and the working folder made for the session.
Every first message that comes is checked, whatever its place in the stream; one that fails any of these checks
is not one session's failure but the route's: the run stops (below, exit code 78), even when the stream is also out
of order (an event before the first message, a second first message), which alone fails only the session. An event
before the first message does not stop the child: the stream is read on until a first message comes, which is then
proved (a sound one stops the child and fails the session); a stream that never sends one runs to its own end or its
time limit, with the tokens and seconds of that session, and fails as that session's own.
So does an assistant message whose `model` is
neither the pinned model nor, on a message that carries an error (a word that is not empty, or a status),
`<synthetic>` (the marker the command line puts on
an error message it writes itself); such a stream is unsound. The proof is checked before anything else is done with
a first message, and once a session's stop is decided no more of its prompt is written to it. After the session
ends, the route's stop is raised before the gate's log is read and the outcome is worked out: a failure while the
result or the usage is read, or in the session's own clean-up (saving its stream, counting its folders), cannot hide
it (its usage is then unknown); only an interrupt (exit 130) or a process group not proven gone (exit 3) comes first.
When the model's stream (the command line's output) gave events and was not read to its end, because its reading
failed or did not end within the clean-up, a proof may be unread or unfinished: the route is unproven and the run
stops too, with the word `fields`. Error output whose reading did not end within the clean-up, with the model's stream read to its end, stays
that session's own failure; a reading of the error output that fails by itself is not noticed (a known limit). Listed calls and
answers must match the gate's log, with the gate-stop
exception below; the command line's session folder for the working folder must hold no file (a folder that cannot
be read or walked is a failed inspection, never empty, and fails the session); the result event is checked, never the exit code, in the order
below. Apart from a provider stop or the gate's call or room limit, an abnormal end fails the session: a
prompt that could not be written whole to the command line (it closed its input, or a write failed:
"prompt not delivered"; a stop decided before keeps its own cause), a stream line that cannot be read or is not
UTF-8, a crash of the thread that reads the stream, a compaction
or a compacting status, a hook, a declared field of the stream of the wrong type (a number that is not
finite included), a tool result's error flag that is not a boolean, any stop reason but the
ordinary end of a turn (`end_turn`; for the judge its structured-output call), an error result, an empty result, no result or more than
one. The reader and control
use `--step-seconds` (1200 by default for `claude-p`); `judge.mark` uses the judge's 600-second deadline
regardless of `--step-seconds`. The session's limit runs from its start through preparation, launch, the
child's run and the reading of its end; the clock is read once there. A stop the harness began before the
deadline is not a timeout. That clock reading does not cut off the harness's own checking of a finished
session. A launch or route error that arrives after the deadline is a timeout too. The pause between
sessions is outside the limit, with one spacing clock for reader, control and judge. A session over its
limit is interrupted, then terminated, then killed if needed; a separate backstop of the limit plus three
grace periods cancels a reader or control worker that has not returned, waits for cleanup and stops the run
as stuck if it still does not return. If the worker returns during cleanup, the backstop gives a timeout
even when the child finished in time and only the harness's checking took too long.
A call past the limit of calls or after the room was used up stops
the session. The child's environment is
built from nothing (PATH, the home folder from `--claude-home` or the password database, the locale, its temp
folder, the user, four privacy switches and three that keep the session on the pinned model:
`CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK`, `CLAUDE_CODE_DISABLE_MODEL_ACCESS_FALLBACK` and `CLAUDE_CODE_DISABLE_FAST_MODE`,
each `1`, for every child: reader, control, judge and the login and version checks); no other variable of the
surrounding process named `ANTHROPIC_*` or `CLAUDE_*` reaches it. Without the first, command line 2.1.353 re-ran a
refused request by itself on another model (a `model_refusal_fallback` event, a `fallback` content block, messages of
`claude-opus-5`); with the three, a refusal ends the session on the pinned model (a `model_refusal_no_fallback` event,
the command line's own error message, a result with `stop_reason` "refusal"). Before a run, `claude auth status` must report a subscription login with an organisation and
a plan; only those fields are read, and the run is bound to a hash of the two in its private state. Nothing in any
reply, call, answer, stream or sheet is replaced. The judge `claude-p` is one session per judging, its first message
proved as strictly (its one tool the command line's structured-output tool, no tool server), bound to the list of
marks by a schema; another tool call or a mark outside the list is a failed judging; its marks are written
after each call, and its
raw stream and error output are kept as private files. Every file of the route and the gate server is created new
with mode 600 and none is written again after it is removed, except one, appended to: before each session's
launch the route writes to `private/left-by-command-line.jsonl` (mode 600) an entry "pending" with the folders the
run made for it (`delete`: the working folder, its temp folder, and the project-session folder under the command
line's home when it was seen not to exist before the launch, written relative to that home) and, under `look`, that
project-session folder when it existed before or when the tool cannot tell (its parent cannot be read); a list that
cannot be written refuses the session before its launch. The entry is marked "clean" only when the session folder
was inspected and found empty before the launch, the child's process group was proven gone, both folders were
removed and no file was kept (none counted in the session and memory folders); a stuck end, a kill, a cleanup that
does not finish, or a refusal because the session folder could not be inspected or was not empty leaves it pending
(an interrupted session whose cleanup finished is clean: nothing of it is left). A memory folder the first message
names outside the session folder is added under `look` (never `delete`) as soon as that message arrives, whether or
not it exists yet; this holds for every first message that comes, and the folder is the real path a relative or
linked location reaches from the session's working folder (`..` that leaves the session folder is outside; one
that cannot be resolved, a NUL in it or a chain of links too long, is listed as named and the entry is never clean;
the proof's look resolves it the same way; a location is resolved by Python's `os.path.realpath`, which follows each link itself and reports no
lookup failure, so a link that loops through itself can still resolve to an absent folder, counted as empty: a known limit); every
location, as resolved when its first message came and at the end,
is counted before the entry is marked clean (one inside the session folder, where
the command line keeps it by default, is covered by the
session folder's entry); one that holds files at the first message stops the run (below), and files the command
line kept there fail the session. When its line cannot be
written, the session is stopped as a failure, its entry stays pending, and its end lists the folder where it exists.
An append that finds a line cut short (a full disk) ends it first; a line that cannot be read counts as one session
pending. A file left in the working or temp folder does not fail the session: it stays listed and counted. The
public record counts the entries that are not clean (`left_by_command_line`), the reading prints "Left by the
command line: N sessions", and the route deletes nothing under the command line's
home. The login and version checks, which run before a run folder exists, list their own working folder the same
way in `$SCRATCH/home/left-by-command-line.jsonl` (the isolated home), clean only when their process groups were
proven gone. Counted besides the scripted counts: the provider's
input (uncached and cache writes), cache reads and output, the provider's count of the first request
(`provider_prompt_tokens`, beside the harness's `prompt_tokens`), sessions whose usage is unknown, sessions set up
(`sessions_started`; a session refused before its process was launched is in it) against sessions counted by kind
(reader, control, judge; a case done again is paid twice), replies that quote the
working folder's random name (`folder_quoted`), replies that name one of the arm's tools (`tool_named`), and the
judge's usage and time over every saved judging, failed attempts included. The public record also counts retries
(the largest `attempt` of known `system/api_retry` events in each session; the judge's as `judge_retries`), provider
stops by session kind (`provider_stops`, including the stop after three unknown errors), and failed judgings tried
again on a continued run (`judgings_repeated`, counted after an attempt returns, raises a judge error or stops
at its provider, or is interrupted after launch; an interrupt in its pause counts no repeat); the last
provider stop keeps only a finite numeric status and an error word from a fixed list when present, never
its text; route stops are counted apart by session kind (`route_stops`) with the last one's word
(`last_route_stop`). Sessions of a case cut off by a stop, the
provider-stop session itself, and the session an interrupt ended (reader, control or judge, including one set
up whose pause the interrupt ended, with no tokens) are kept privately and counted apart as `abandoned`:
sessions, tokens and retries by kind, and the discarded outcomes.
Sessions are spaced by `--spacing` (2 s). The route's
fingerprint
(model, effort, the command line's version and checksum, the flags, the switches, the login's private identity, the spacing) is bound
in the run's state. **The command line adds text of its own to every session that nothing switches off under a
subscription login** (an agent-kit line, the account's address, the working folder, platform, shell, OS version,
the real date): hence the
random folder, its count, and the date of T in the system text ("Today's date is ... (UTC)", the same words in every
arm) with a control case: once for every arm of the run on its first moment, the arm's system text, note and tools
and only the question of today's date; the reading shows which date each arm gave (`control`, not paired, not
marked). The system text of every arm also asks the model to answer the question only and not to say which tools
it used or how it searched.

**Model, effort and program.** `--reader-model` with `--reader-effort` and `--judge-model` with `--judge-effort` name
the model and the effort of each route, apart from each other and always as a pair (`claude_route.CHOICES`): reader
`claude-opus-5-6` with `medium` or `claude-sonnet-5-6` with `low`, judge `claude-sonnet-5-6` with `low` or
`claude-opus-5-6` with `medium`. Any other pair, or one of the two alone, is refused before the login check. With none
named, a route runs `claude-opus-5-5` and passes no effort, as before. The first message and every answer of a
session must name the model that its own route asked for, else the run stops (exit code 78, "model"). The effort is
recorded as asked for: the command line's stream does not say which effort a session ran with. The login check
also takes the checksum of the program behind the command line's path. Before each session (after its pause) the
program must still be that one, else the run stops before the launch (exit code 78, "program"): the command line updates itself,
and another version can put other text around the prompt. To keep a run on one version, name that version's own file
with `--claude`. The public record holds `reader_model`, `reader_effort`, `judge_model`, `judge_effort` and
`program` (version and SHA-256); the program's path stands in the private `state.json` alone.

**The order in which a session's outcome is decided** (`ClaudeReader.outcome`; the first that applies decides):
- before all of these: a first message that came and failed its proof stops the run with exit code 78 and the
   word of its own check; a message of another model, or a sign that the command line moved the session to another
   model by itself (a `model_refusal_fallback` event or a content block of type `fallback`, even with no other
   model's message), stops it with exit code 78 and the word `model`;
0. a provider's failure, only when the first message's proof holds, the stream is sound, no session files were
   kept and the gate did not fail: "provider stop", before the time limit and end checks;
1. the session went over its time limit (in V moved by the wait for the model), or was cancelled: "timeout"; a launch failure or route error arriving
   after the deadline is a timeout too;
2. the stream is not sound (a prompt not written whole, a line that cannot be read or is not UTF-8, a crash of the
   thread that reads it, a
   compaction, a hook, more than one result, a declared field of the stream of the wrong type (a number that is
   not finite included), a tool result's error flag that is not a boolean, an event before
   the first message, no first message or a second one, files the command line kept, a failure of the gate): a
   failure with its cause;
3. a call outside the list, or a call id that is missing, not a plain id (letters, digits, underscore, up to 64) or
   twice in the stream: a failure;
4. the gate stopped the session at the limit of calls or with the room used up: that outcome, in the pair and shown
   apart, once the calls and answers match as in 5 with this exception: a call after the stop's own call with no
   gate entry (the rest of a request the harness then ended) is left out; an answer for a left-out call must be
   an error result, and a successful answer is a failure; the stopped call's own answer may be missing;
5. every listed call matched with its own gate entry by id and tool name, and each answer the model saw compared by
   hash with its own call's entry: a difference is a failure;
6. the child ended by itself, the stop reason is the ordinary end of a turn and the result is successful,
   without an error cause and with nonempty reply text: "reply"; anything else is a failure. A refusal (stop reason
   "refusal" in the result or a message) is a failure with its own cause, "the model refused the request": the
   session's own end, so after the checks that say whether its evidence can be trusted (1 to 5); never a provider
   stop (the model's last output decides first, below), never a reply, and the judge is not asked (its mark is
   "the run failed", by code). Each arm counts it as `model_refusals` (0 or 1), whatever decided the outcome: a
   stop reason "refusal" on the result or on a message (the command line's own refusal message included), or a
   `model_refusal_no_fallback` event, counts once, also in a stream cut before its result (whose cause stays).

Set-up S has no list, no gate and no log, so after steps 0 to 2 its own rules decide (`ClaudeReader.without_tools`): a
call the model tries is answered by the command line with an error, is counted (`outside_list`, `tool_calls`,
`refused`) and never ends the session; an answer in the stream that is no error fails it (a tool ran); a reply counts as
any other, with or without a tried call before it; a session that tried a call and ended by itself without a reply
(on a call at its turn limit, or with an empty text) is "tried call". A time limit, a refusal, an output limit or a stream
without a result stays a failure, as in every arm. In a run that asks S, the same ending counts the same in every other
set-up, once steps 1 to 5 have passed; and a prompt that could not be built is a failed session there. A run
without S reads both as before (an empty result is a failure; an unbuilt prompt is left out).

The judge gives a trustworthy provider stop the same precedence, then checks the time limit, the stream and first
message, kept files, calls outside its list, and its ordinary end (the structured-output call) with a valid mark.
The field accessor refuses any field and event-kind pair not declared in its table.
The gate's log holds a call's id only as a plain id; anything else the command line sent there is logged as
"invalid id". The control's date is read in the usual written forms (ISO, numeric, month names short or long
before or after the day, with or without an ordinal, with or without the year).

**Limits.** A reply can itself name a tool or a date and so tell the judge something of its arm; the system
text asks it not to, and `tool_named` counts the replies that still do, in any letter case. The count is not
comparable for arm G, whose tool names (`search`, `read`) are ordinary words. What the command line adds (the account's
address among it) reaches the model and can appear in a reply, which is kept as given. Dates reach every
arm alike, arm 0 included, through saved-result names in the tail and the tools (`ref=20270115_080018_...`) and
through the tools' answers (message timestamps, a summary's earliest and latest times); dates written inside a
summary's body stay in arm 0 too. The system text names the date of T (R9.1); a real route's command line
adds the real date too, so the model sees two dates. The tail is rebuilt from the store, not
from the host's messages of that day. Arm G's search is a plain search in Python, not `rg`. A refused call counts
toward the 20 in the scripted loop; a session that fails for a call outside the list loses that case from its pair
(`outside_list` counts the sessions with such calls, whatever decided their outcome). Each moment's export takes disk space
beside the rebuilt store. The room charged for a call counts its name, arguments, a notice and its answer as
JSON; a route's own framing of the exchange is not counted. An unfinished reader case is asked again from
the start. Sessions that finished before a handled stop cut the case off, and the session in work or just
finished when an interrupt is handled, are counted under `abandoned`, with their tokens, retries and
discarded outcomes; a session set up whose pause the interrupt ended is counted there too, with no tokens;
a hard kill can lose counts not yet saved, though saved session-start counts stay. A kill during judging repeats the pending judge calls.
G's export holds no `lcm_describe` structure and no `observed_at` that
`lcm_recall` shows beside a message's event time.

### Commands (stage 2)

With `OUT` stage 1's output, `CASES` the same case file, a fresh `RUN` folder and `RULES` the scripted reader's
private rules:

```bash
HOME="$SCRATCH/home" HERMES_HOME="$SCRATCH/home" python -B -m bench.instruments.memory_experiment.run chain \
  --built "$OUT" --cases "$CASES" --out "$RUN" --reader scripted --reader-script "$RULES" --judge scripted
HOME="$SCRATCH/home" HERMES_HOME="$SCRATCH/home" python -B -m bench.instruments.memory_experiment.run read \
  --out "$RUN"
```

In steps, the readers first and the judging later; `chain`, with another `--seed` and `--out`, once for each block. The first two
commands and the options `--carry-vectors`, `--model-cache` and `--local-record` are for set-up V; without V leave them out, V from
`--arms`, and give `asof` the snapshot itself:

```bash
run() { HOME="$SCRATCH/home" HERMES_HOME="$SCRATCH/home" python -B -m bench.instruments.memory_experiment.run "$@"; }
run stage0-local --store "$STORE" --work "$SCRATCH/local-store" --out "$SCRATCH/local-record" --model-cache "$MODEL_CACHE"
run asof --store "$SCRATCH/local-store/lcm.db" --payloads "$PAYLOADS" --cases "$CASES" --out "$OUT" \
  --rule bench/instruments/memory_experiment/RULE.md --carry-vectors
run left-out --built "$OUT" --cases "$CASES" --out "$LIST"
run chain --built "$OUT" --cases "$CASES" --out "$RUN" --reader claude-p --reader-model claude-opus-5-6 \
  --reader-effort medium --arms S,A,V,G --seed 1 --readers-only --model-cache "$MODEL_CACHE" \
  --local-record "$SCRATCH/local-record/stage0-local.json"
run chain --like "$RUN" --built "$OUT" --cases "$CASES" --out "$RUN2" --reader claude-p --reader-model claude-opus-5-6 \
  --reader-effort medium --arms S,A --seed 2 --only new --readers-only
run chain --like "$RUN" --built "$OUT" --cases "$CASES" --out "$RUN3" --reader claude-p --reader-model claude-opus-5-6 \
  --reader-effort medium --arms S,A --seed 3 --only new --readers-only
run check --run "$RUN" --run "$RUN2" --run "$RUN3" --cases "$CASES" --left-out "$LIST" --page "$PAGE" \
  --judge-text "$TEXT" --sheet-seed 7 --out "$CHECK"
run judge --run "$RUN" --run "$RUN2" --run "$RUN3" --cases "$CASES" --check "$CHECK" --out "$JUDGED" --judge claude-p \
  --judge-model claude-sonnet-5-6 --judge-effort low --judge-text "$TEXT"
run second-sheet --run "$RUN" --run "$RUN2" --run "$RUN3" --cases "$CASES" --left-out "$LIST" --check "$CHECK" \
  --judged "$JUDGED" --out "$SHEET"
run verdict --run "$RUN" --run "$RUN2" --run "$RUN3" --cases "$CASES" --left-out "$LIST" --check "$CHECK" \
  --judged "$JUDGED" --sheet "$SHEET" --filled "$FILLED" --page "$PAGE" --marked-by "$WHO" --questions-by "$WRITER" --out "$VERDICT"
```

Optional chain settings are `--window TOKENS`, `--answers TOKENS`, `--reserve TOKENS`, `--cap TOKENS` and
`--step-seconds SECONDS`; read accepts `--person FILLED_SHEET` for a completed private sheet. Before any
login check starts, the command refuses a non-finite or negative spacing, a step time that is not finite,
positive and supported by threading, a window of zero or less, or a negative reserve. The cap and set-aside
checks need the token counter and run after the login check.

The real route, reader and judge (a subscription login of the command line on PATH, or `--claude PATH`):

```bash
HOME="$SCRATCH/home" HERMES_HOME="$SCRATCH/home" python -B -m bench.instruments.memory_experiment.run chain \
  --built "$OUT" --cases "$CASES" --out "$RUN" --reader claude-p --judge claude-p --spacing 2
```

A named provider failure stops the command with exit code 75, only after the first message's proof and the
stream's soundness hold, no session files were kept and the gate did not fail. The model's last output decides
first: a refusal or an output limit there fails the session even if a provider error follows. With no session cause, provider causes
are status 401, 403, 429 or 500 to 599; a named rate limit, overload, failed sign-in, billing or account hold, server
or cloud-credential error; an API error with no session cause; or retries or a rejected rate limit with no
session cause when the result reports an error. Only evidence after the model's last output counts, apart
from the result; without a result the last retry, rejected rate limit or assistant error decides. An assistant
error is one with an error word or with a status and no word; it is evidence of the status's kind and never the
model's last output. A
refusal, the session's own turn limit, a prompt too long, an output limit, an invalid request, an unknown
model, or status 400, 404, 413 or 422 is a session cause and fails the session even with a reply and an
ordinary end. A failed result subtype with no provider evidence also fails its session. An error result
naming neither fails its session; three such error results in a row from sound streams stop the command
with exit code 75 and the word "unknown", counted under `provider_stops`. Any other outcome, a failure to
launch included, starts the count again. The streak is shared by reader, control and judge within one
invocation and starts again after a stop. A provider stop is no arm's failure: an unfinished reader case is
not settled, completed cases stay, and the same command does the unfinished case again whole, asking its
arms anew even if one had failed. The discarded outcomes and sessions stay privately and under `abandoned`;
during judging it keeps the reader's reply. No public record is written at the stop; its counts stay in the
private audit until the next public record is written. Retries followed by an ordinary successful result
with no session cause are counted and do not change its outcome.
A first message that comes and fails its proof, an assistant message of another model, or the command line's own
sign that it moved the session to another model (a `model_refusal_fallback` event or a `fallback` content block, in
any stream: reader, control or judge), stops the command with
exit code 78 and one fixed line naming the check that failed by one word of a fixed list (`provider`, `model`, `key
source`, `permission`, `tools`, `servers`, `working folder`, `memory folder`, `settings`, `fields`), never a
value: the session ran on a route that is not the approved one. Nothing more is launched in that invocation (no
other arm, control or judging); as at a provider stop, no public record is written, the case in work is done again
whole by the same command once the route is right, and the session is kept with the abandoned ones under the
outcome "route stop". A stream that ends without any first message stays that session's failure.
If an interrupt is counted while a provider stop leaves the run, the command ends with exit code 130 instead
of 75. The two guards of a large store (below, "A large store") end the command with exit codes 76 and 77, a
session of set-up V without vectors (above) with 79.

`tests/test_route.py` proves the route without a model (a fake `claude` program that starts the real gate server):
the server against the gate in this process for every tool and rule, clocks at T, the environment, the flags, the
login check, the first message's proof for reader and judge, abnormal ends, calls refused by the command line
against the scripted loop, stopping and the time limit, the control case and the whole chain through `run.py`;
the route's home and temp folders are injected, so no test but the live one reaches the real ones. One live test, `LCMX_MEMORY_LIVE=1`, runs the fixture's one case through the model; CI never sets it.

`tests/test_no_tools.py` proves set-up S: its prompt, built from a conversation that holds every hint, against the
product's list of tools and the product's own templates; that it only cuts from A; and each end of its sessions.

`tests/test_meaning.py` proves set-up V on a store embedded, built and asked in the README's order, with a stand-in for the model.

`tests/test_cases.py` proves the joined case file and the list of cases left out by rule.

`tests/test_verdict.py` proves the rule against the plan's own computation on random results, each line of the table and each
edge, the whole way from planted readers to the text, each condition of the check, and that a mark lost, doubled or
changed stops the verdict.

`tests/test_models.py` proves the choice of model and effort, the proof of the model per route, the record of the
program and the stop when it changes.

`tests/test_run_steps.py` proves the steps: a run that names nothing asks what it asked before, each choice is bound
and recorded, a run stopped after its readers holds no mark, the judging of runs and of items, that only runs of one test
are judged together, and that every case of every set-up is accounted for.

`tests/test_stage2.py` proves it on the generated conversations: every arm's prompt is the same for the
conversation stopped at T and for the one rebuilt as of T (a summary repaired after T differs in its wording
only), each arm differs from A only where its name says, the tools answer the same when the machine's and the
database's clocks move a year (taken out, the wall clock flips a hybrid search and moves `lcm_recall`; no answer
on the test store depends on the database's or the calendar clock, so those two are shown set by a probe only),
and each rule of D6 to D8 and the reading.

### Interrupted creation and checkout identity

A crash before the new run folder is renamed can leave a hidden sibling named
`.<run-name>.<random>.new`. It is unused by subsequent starts; it holds private files, and is deleted as the
section "After a reading" says.
Saved state privately binds the Git commit and the current Python source of the harness and product, including
uncommitted and untracked files. Outside a Git checkout the commit is unavailable (`null`); the source hash still
binds a continuation. Missing Git or Git directory overrides inside a checkout stop with a clear refusal. Git runs with an environment
built from nothing (PATH and Git's two settings that turn off its system and global configuration), so no
configuration of the operator's, system, global or XDG, is read.
Saved work also binds the moment file hashes. An in-progress marker makes an interrupted moment rebuild
its export and unfinished case before they can be reused; completed, hash-checked cases are kept. If the final moment check fails, the run is marked
invalid and cannot be continued, even after the moment is restored; start in a fresh output folder.
Saved cases and exports are checked against their moment hashes before reuse. An export records its source
hash before reading and checks it after reading; its private binding also covers the export's bytes.
A judge exception other than an operator interrupt, a provider stop or stuck cleanup gives the public
outcome "judge error" and mark "the run failed"; its cause stays in the private judged record, and
continuation retries the judging of the unchanged reply under its existing label only if the run still
holds that reply. Every saved attempt keeps its record and counts; the person's sheet, its ids and its binding
stay, and only the key's mark for a row whose judging failed changes. A run admits one invocation at a time. Each launched child has a private
process-group receipt; a continuation refuses a group still present or an uncertain launch. Verify that
group has stopped before retrying; remove an uncertain receipt only after independently establishing
cleanup. The operator's interrupt is counted by a handler that never raises into the run; each main-thread
wait polls the count. The login and version checks also poll it, run in their own process groups and must
prove those groups gone after an interrupt or timeout; otherwise the command stops as stuck with exit code 3.
Their output is taken only once it has ended and the check's leader has exited; one that closes its output
and keeps running times out.
An interrupt before the run's handler is installed (while the arguments are read or any command is set up,
`read` included, and while the command's own module loads) ends the command with the same fixed line and exit
code 130, never a trace. Only one in Python's own start, or in the module's first few lines before that handler, is
still Python's: the process ends without a line, or with Python's trace (which names the checkout's path).
An interrupt handled during a session cancels the session, stops the child and proves that its whole process
group is gone (its id answers "no such process"). The command then ends with exit code 130
and one line; repeated interrupts do not shorten cleanup. If that proof fails or the worker could not end
its child, it stops as stuck, with exit code 3 and one line. An interrupt counted during setup followed by
a refusal ends with exit code 130; one counted while a provider stop leaves the run ends it with exit code
130 instead of 75; one counted after the chain returns leaves exit code 0. The command
keeps its counting handler until the process ends. A real route is called only from the main thread;
a reader's or a control's session runs in a worker of that call.
Older checkouts cannot parse the new `run.json` fields or routes. Each completed chain writes `reading.txt`,
which can be read without Python after a rollback. Keep the matching harness for fresh reports or person sheets;
rolling back the checkout does not convert saved artifacts or permit resuming under a different source identity.

## After a reading: what to delete

A reading leaves private copies of the person's history on the disk. When the reading is done, and the same way
after a run that was interrupted, stopped as stuck or given up, delete all of the following. Before a stuck run's
folders, verify that its process groups have stopped (see the section above).

1. **What the command line left:** read `$RUN/private/left-by-command-line.jsonl` and
   `$SCRATCH/home/left-by-command-line.jsonl` (the login and version checks') before you delete those folders.
   Each line names an `entry`; an entry with a line marked "clean" left nothing. For every other entry, delete
   each folder under `delete`: the folders the run made for that session (its working folder and its temp folder,
   under `--claude-temp`, else the account's own temp folder, and the project-session folder under the command
   line's home, `.claude/projects/` followed by the working folder's full real path with every character other
   than a letter or a digit replaced by `-`, so `/private/var/.../T/tmpe8_6g3ji` gives
   `-private-var-...-T-tmpe8-6g3ji`, with the memory folder in it). A `home_relative` place lies under the command
   line's home (`--claude-home`, else the account's home); a `path` place is a full path; one that no longer
   exists is gone already. A folder under `look` existed before the session (or the tool could not tell, or the
   first message named it as a memory folder outside the session folder): do not delete it. The tool cannot tell
   which files there are the run's. Its line gives, once known, `files`, the files it held when listed, and `since`,
   the launch's second (seconds since 1970): aids, not a rule for deleting. List the files newer than `since` on
   macOS with `find "$PLACE" -type f -newerBt "$(date -r $((SINCE - 1)) '+%Y-%m-%d %H:%M:%S')"` (birth time; with GNU
   tools, `-newerct` and `date -d @$((SINCE - 1))`, which also lists an older file changed since), open each, and
   remove only a file that holds the run's own text (a prompt, a reply, text of the store). Leave every other file;
   when in doubt, leave it and say so in the reading's notes. Each entry is written before its session starts, so a
   kill, a stuck end or a cleanup that did not finish leaves it pending and listed; a line that cannot be read (cut
   short) tells you to look at the folders the run made as for a pending entry. The tool deletes nothing there itself.
2. **The run folder of stage 2,** `$RUN`, each folder of a judging, `$JUDGED`, and of a second marker's sheet, `$SHEET`, with the filled copy (they hold replies too), whole, after copying out what may stay (below): `private/` holds the
   prompts, replies and the exchanges with the tools' answers (`cases/`), each moment's export of the rebuilt
   store and its hashes, the judge's input, marks and key, the person's sheet and its key, the state with the
   run's private key, the counts of sessions and stops, the raw streams and error output of every session
   (`route/stream-*`, `judge-stream-*`), abandoned ones included, the gate's logs (`route/gate-*.jsonl`) and any
   specification a kill left (`route/gate-*.json`), launch receipts (`child-*.process.json`), files half written
   when an interrupt or a kill came (`*.new`) and the list of step 1. Beside `$RUN`: the lock `.<run-name>.lock`
   and any hidden `.<run-name>.<random>.new` folder.
3. **The output of stage 1,** `$SCRATCH/out` (`$OUT`), whole: each moment's rebuilt store (`moment-*/store.sqlite3`,
   with any `-wal`, `-shm` or `-journal` beside it), its saved results (`moment-*/home/`) and moment file.
4. **The isolated home,** `$SCRATCH/home`, whole: it holds the login check's list of step 1.
5. **The copies and private inputs:** the store's copy `$STORE` (with any `-wal`, `-shm` or `-journal` beside it),
   the copied saved results `$PAYLOADS`, the case file `$CASES`, the scripted reader's rules `$RULES`, a file of
   marker words, and the person's filled sheet wherever it was filled in or copied.
6. **The query cache** of `stage0-embed`, the whole folder (vectors made from the written questions, and any
   `-journal` beside them), once no replay or retry needs it.

What may stay is public: `$RUN/run.json`, `$RUN/readers.json`, `$JUDGED/judge.json`, `$CHECK`, the verdict and `$RUN/reading.txt` (ids, marks, counts, tokens, times) and stage 1's
`record.json` (ids, counts, reasons and hashes). Copy them out of the folders first if they are to be kept.

## Stage 0 query vectors

```bash
HOME="$SCRATCH/home" HERMES_HOME="$SCRATCH/home" python -B -m bench.instruments.memory_experiment.run stage0-embed \
  --store "$STORE" --cases "$CASES" \
  --cache "$SCRATCH/query-cache" --out "$SCRATCH/embed-record" --provider stub
```

For Voyage, supply `VOYAGE_API_KEY` in the process environment through the operator's secret wrapper and
select `--provider voyage`. This is the only stage-0 command that can send anything off-machine. Its socket audit
guard allows DNS resolution for `api.voyageai.com:443` and TCP connections to addresses returned by that
resolution on port 443. The product builds the HTTPS request with its usual certificate verification.
The key is removed before the record is written and on exit. Routed profile environments are refused.

The only selected queries are the owner's written questions for fact, superseded and no-answer cases,
with surrounding whitespace stripped. No text of the store is sent. A missing question, an empty
question, or any row of the case in a `--keep-out` range sets the case aside. As a guard against
accidental pastes, a credential-related word or an unbroken run of at least 24 characters also sets it aside.
Action cases are ignored.

Run with `--list --store S --cases C --out O` and the same optional `--keep-out` as the embedding run.
Omit provider and cache. The blocking guard applies. The list records case numbers, send or set-aside
decisions, counts and a selection hash. Review the written questions privately. For Voyage, pass the
reviewed `selection_sha256` as `--expect-selection SHA`; a mismatch refuses the run before any request.
The hash binds each case number, decision and text to be sent.

The configured summary and chunk models must agree with the store's active Voyage profiles and their
privacy revisions must match recall's default. The private cache folder (0700) contains
`queries.sqlite3` (0600), with model names, query hashes, float32 vectors and public-id mappings.
It contains no query text. Keep it with the copied store. Reuse it with a fresh `--out` to skip valid
pairs already cached. Returned vectors may be larger than profile dimensions: the cache retains the
returned length and recall cuts it. The retained prefix must contain a nonzero value.
The public `stage0-embed.json` contains counts, model names, fixed
status/reason words and the selection hash. Per-kind found/set-aside count selected ids; sent/cached/failed count id-model
outcomes, while per-model requests and seconds cover every transport attempt, failed ones and retries too.
Only a 429 is retried: after a 5xx the provider may already have done, and billed, the work. The stub uses
deterministic vectors at profile dimensions and blocks all sockets. Stub and Voyage caches cannot mix, and a
response that names another model than the one asked for stops the run.

To check a wrapped key, use `stage0-embed --store S --out O --provider voyage --probe` with a fresh
output folder. The probe embeds one fixed fictional sentence per distinct model and writes only the
model, HTTP status, profile dimension, returned length, transport attempts, duration and privacy match
status. It needs no cases or cache. Failed requests produce a nonzero exit and a record; authentication
failure stops the run immediately. A probe keeps nothing: a rerun, with a fresh output folder, asks every model again.
For replay, use one `CachedQueries(path, model, dim, provider)` per model and call `check()` after each
product recall. The check requires a cache hit and no misses since its preceding call.
