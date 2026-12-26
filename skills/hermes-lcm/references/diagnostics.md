# Diagnostics

`lcm_recall` reports `degraded: true` with a `summary semantic index catching up`
or `chunk semantic index catching up` reason while the last backfill pass recorded
a backlog for that identity. The summary reason includes `(N rows not yet embedded)`
when the count is known. Bounded chunk passes record whether work remains.
With the local FastEmbed index recall still uses the vectors that exist, and
while more than 200 messages are missing, `indexed` at the top of the answer says how many they cover.
On cloud stores with an existing chunk record, recall reports
`chunk semantic index catching up` from append until catch-up embeds the new rows.
Non-FastEmbed uncertain rows report `<corpus> semantic index has N rows awaiting /lcm embed backfill --apply --retry-uncertain --corpus <summary|chunks>`.
For inactive cloud catch-up and remote Ollama, only manual chunk backfill
clears the append marker and only `--retry-uncertain` resends uncertain rows.

Use read-only product tools before changing configuration or running an apply path.

## Fast path

1. `hermes plugins list`: confirm `hermes-lcm-x` is enabled and the selected context engine is `lcm-x` (`lcm` is the deprecated alias; `lcm_doctor` flags it under `identity_migration`).
2. Send one normal message if the session has not been bound since restart.
3. `lcm_status`: inspect runtime identity, database path, context pressure, summary/store counts, filters, and lifecycle state.
   `dag.nodes_by_escalation_level` counts the session's summary nodes by the level that produced them (`1`, `2`, `3`, plus `unrecorded` for nodes written before the record existed); a growing `3` count means summaries are being truncated rather than written by the model.
   `token_counter` names the active token counter: `counter` is `tiktoken`, `char_estimate`, or `not_loaded` before anything has been counted in the process, with its `encoding` and loader `state` (`ready`, `unavailable`, `loading`, `not_started`). `lcm_doctor` repeats it as an informational `token_counter` check that always passes.
   `hidden_only_streak` counts passes that publish summaries but free no host row. It clears on a session reset, a conversation change, a pass that consumes a host row, or when pressure falls under the trigger. While the streak is positive, `hidden_only_last_pass` reports the latest `frontier_store_id`, `leaves`, `hidden_rows`, and `hidden_rows_left`. The last field is an upper bound or null when unknown. `/lcm status` shows the streak and estimate from the first hidden-only pass.
   `overflow_recovery_failed` reports whether the most recent forced overflow recovery failed (exceeded the assembly token cap or hit a recovery-floor shortfall); `overflow_recovery_failed_at` is the UTC ISO-8601 time of the most recent failed recovery, kept until session reset. A cleared `overflow_recovery_failed` (`false`/`no`) alongside a retained `overflow_recovery_failed_at` means a prior failure cleared rather than an active failure. `/lcm status` prints both fields only while the flag is set or a failure timestamp is retained.
4. `lcm_inspect`: inspect current-session lineage, frontiers, fresh tail, externalized-ref readability, and skip/no-op reasons without retrieving content.
5. `lcm_doctor`: run database, FTS, lifecycle, configuration, and context-pressure diagnostics. `embedding_provider_health` warns when the configured provider cannot run in this process; see [docs/embeddings-setup.md, "Install consent, updates and recovery"](https://github.com/electricsheephq/lcm-x/blob/main/docs/embeddings-setup.md#install-consent-updates-and-recovery) for the embedding-dependency recovery note. With an available cloud provider it also warns when the store has no active vector identity for it or the identity carries an older privacy revision (`embedding_identity_stale` in the detail). It checks the summary identity, and the chunk identity once the store holds chunk vectors; `stale_tasks` names which is stale. When a requested semantic arm is stale, recall skips that arm, marks the answer degraded with an `embedding_identity_stale:` reason and answers from the arms that remain (full text when no semantic arm is left). Run `/lcm embed warmup`, then `/lcm embed backfill --apply` for summary-only staleness; add `--corpus chunks` for chunk-only staleness or `--corpus both` when both are stale. Chunk apply commands on cloud providers also require `--confirm-raw-text` on every invocation: this acknowledges sending raw message text to the named cloud provider, even with provider-input privacy enabled. Inspect the emitted `remedy` and consent warning before applying it. Repeat the backfill apply only while `remaining` is above 0 and each run lowers it. Stop on `status: partial`, `status: error`, or `status: failed`, or if `remaining` stops falling, and inspect the warnings, errors, and detail output. A stale arm the query did not request changes nothing. An unavailable provider is reported first, because warmup cannot succeed until it is fixed. With fastembed configured, the detail also carries `embedding_readiness: model: <state>; coverage: <embedded>/<eligible> summaries`. The model state is `present` (the active profile is the configured local model), `preparing` (background preparation is running: the check warns, and recall answers from full text until it finishes), `unavailable(<reason>)`, or `not prepared (run /lcm embed warmup)` (no active profile for the configured model, including one left by a different model).
   `compaction_progress` warns at three hidden-only passes, with the streak and latest pass, including `hidden_rows_left`. `/lcm doctor` shows the same estimate as an observation. Compaction must reach rows the host still holds before the chat can shrink. `/new` starts a fresh chat and the old one stays searchable with `lcm_recall` or `lcm_grep` with `session_scope=all`.
   `overflow_recovery` is a warning-only check reported by `lcm_doctor` and `/lcm doctor` while `overflow_recovery_failed` remains set (including its retained `overflow_recovery_failed_at` timestamp when available). Stored rows remain intact; inspect `lcm_status` and recent `LCM overflow recovery` warnings, or start a fresh chat with `/new` / raise the context or assembly budget. A subsequent recovery that fits or a session reset clears the warning (session reset also clears `overflow_recovery_failed_at`).
   When present, `dag.cover_notes` in `lcm_status` and the `cover_notes` line in `/lcm status` and `/lcm doctor` count the session's cover notes and their stored messages without a summary. Page through a cover note with `lcm_expand` or search its stretch with `lcm_grep` before answering from it. If the note figures cannot be read, `lcm_status` reports both `dag.compression_ratio` and `dag.cover_notes` as `"unknown"`.
6. `lcm_doctor` with `action: repair_level3`: read-only scan for level 3 truncation fragments and their condensed ancestors in the foreground session. Each page returns at most 50 `flagged` nodes and 50 `ancestors`, with `total_flagged`, `total_ancestors` and `next_cursor` when more remain; pass that integer as `cursor` for the next page. It writes nothing and refuses `apply`. The operator's slash command `/lcm doctor repair level3` keeps the store-wide view. `/lcm doctor repair level3 apply` re-summarises each group in place, backs up once before the first save attempt, and schedules enabled rollup maintenance after repairs. Suggest it to the user, never run it yourself.

The `records` check reports an absent optional records file, a refused format, or its
format, size, attached/unattached counts and pending purge intents. Message counts
still count canonical `messages`. A normal store never creates this file. Operator
backups include an existing `<database filename>.records` as `<backup filename>.records`;
restore both together. Recorder snapshots exclude records. See
[the records container](https://github.com/electricsheephq/lcm-x/blob/main/docs/records.md).

The user can type `/lcm status`, `/lcm map` and `/lcm doctor` for the corresponding views: in a chat app a short form, in Hermes' terminal or desktop app the full one. The other `/lcm` commands are locked until the operator sets `LCM_ENABLE_SLASH_COMMAND=1`.

From the first missing-lineage refusal, `compaction stuck` shows the streak, when it began and how many tokens are waiting, when those details are available.

For repeated `selected leaf chunk lacks raw store lineage` refusals, the status
hint points to `/lcm doctor repair stuck-window`. That preview shows only the
match count, the first and last stored IDs, and the boundary ID, or why the
window cannot be reset. The user can run `/lcm doctor repair stuck-window apply`
to arm the current session. A matching compaction pass can remove the copies
from active context after a leaf publishes. The originals stay stored,
summarized and searchable. If the preview reports `ambiguous_occurrence` or
`unstamped_unproven`, the user can start a new session. `unstamped_unproven`
means the bounded search could not establish a unique original for an
unstamped row.

After `apply`, restart any other process that compresses this session, for
example a second gateway on the same store. Until it restarts, that process does
not see the armed reset, and its passes keep refusing as before. Nothing is
lost.

LCM treats a host message UID as the message's identity. A host that reuses a UID
with the same timestamp and byte-identical payload, including API content, will
see the copy treated as the same occurrence. Its stored original remains
available. Only the user can arm the reset through the slash command.

Look for `LCM stuck-window reset armed` and one `LCM stuck-window reset:`
warning per applying pass. `reset not applied` reports a failed row check,
`reset cancelled` reports a changed window, `reset adopted` records that the
copies left the host list, and `reset expired` ends the attempt after three
passes without publication or adoption.

Raw-message date filters work with or without the event-time index. Preview the
number of messages with `/lcm doctor repair event-index`. Build the index with
`/lcm doctor repair event-index apply`; it can hold the SQLite write lock while
it scans the messages table. Repeating the apply reports `present` when the
index already exists.

When `/lcm` runs with session context, it compares the task-local session profile with the serving engine's captured home through the host profile helper. Different known profiles refuse every command, reads included: run it from a process launched for that profile. Equal known profiles keep normal output, including cold starts with no resident engine. If either profile is unknown, read commands (`status`, `help`, `doctor clean`, `doctor clean lifecycle`, `doctor dedupe`, `doctor source`, `doctor retention`, `rotate`, `rollups`, `preset show`, `preset suggest`) run, and when no session engine resolved they append `store: …` naming the opened store; inspect it before relying on the result. Write commands, including plain `doctor`, fail closed unless a resolved session engine is bound to the invoking session. Without session context (a local CLI), commands run against the process engine and append the store line.

## SQLite WAL-reset advisory

`/lcm status`, `/lcm doctor`, and `lcm_doctor` warn under `sqlite_wal_reset` when Python links an affected SQLite version (#1085). In WAL mode with several connections, whole recently committed transactions can vanish. Upgrade to a Python with SQLite 3.51.3 or newer, 3.50.7+ on the 3.50 branch, or 3.44.6+ on the 3.44 branch.

On those versions the plugin switches off SQLite's automatic checkpoint and checkpoints by itself: at the same size (500 pages) and at close, and only while a second connection holds the write lock. If the lock is busy, it skips the checkpoint and the next commit tries again, so the WAL file can grow a little longer. Every process that writes to the store needs this version, so restart all of them after an update. An upgrade to a Python with a fixed SQLite is still the better repair, because other programs that write to the file do not follow the rule.

## SQLite connections and file descriptors

In `engine.py`, `_ensure_storage` opens storage lazily;
`_bind_storage` creates the message, DAG and lifecycle stores (three core
connections per bound engine). `clone_for_agent` creates a separate runtime engine,
so count clones that actually opened storage, not unused prototypes. The core
stores open their handles through `sqlite_session.py`
`open_connection`. Optional assertion/entity stores each add one; query views and
adaptive retrieval share a query-view connection. Vector stores and temporary
rollup, tool, integrity and embedding work can add more. Pending tails can retain
engines or detached stores; a compaction still running at shutdown can delay close.

Use `lsof -nP -p "$PID"` for each process, matching the configured database path
from `lcm_status`. Count numeric FD rows with that exact NAME separately from WAL,
SHM, `mem` and deleted-file rows. Do not infer a fixed connection-to-FD ratio or
declare a leak from a flat count. Compare repeated samples with agent/maintenance
activity; investigate sustained growth or deleted descriptors. See the operator
guide's "SQLite connection and descriptor counts" section.

## Survival-fit history

`lcm_doctor` returns durable survival-fit history in the top-level `survival_fit` field,
or null when no fit is recorded. This is history, not an entry in `checks`, and does
not affect `overall`; the slash command `/lcm doctor` likewise leaves its status
unchanged. The record includes `last_reason` and `last_cause` when recorded.
`lcm_status.last_survival_fit` describes the latest fit in the current session, or
null after a session boundary, with `reason` and an optional `cause`. Durable doctor
history can outlive that session. Rows removed from live context remain stored
verbatim and searchable through `lcm_grep` and `lcm_load_session`.

## Safe mutation order

For cleanup, repair, source normalization, or rotate:

1. run the read-only preview;
2. inspect exact candidates and paths;
3. create/confirm a backup;
4. obtain user authorization for the specific apply operation;
5. run one bounded apply and verify integrity afterward.

Cleanup apply is separately feature-gated. Never infer permission to enable it from a diagnosis request.

## Common states

- `/lcm status` can report `last_compression_failure_reason: session_owned_by_other_window`. The
  `last_compression_noop_reason` and the `/lcm doctor` compaction observation explain that another conversation
  owns the rows this window tried to summarize. Keep only one window compacting a session until #2938 is fixed (#1250).
- `two_window_replay_copies` counts unstamped repeats and exact stamped copies in sessions shared by multiple windows.
  The `lcm_doctor` detail includes `unstamped`, `stamped_exact`, total rows, and affected sessions, with up to 20 session IDs and 50 store IDs per session.
  Genuine repeated messages without a stamp or host UID can also be counted. See the v0.30.5 known issue
  in [Session lifecycle](session-lifecycle.md).
  The check scans at most 20,000 in-scope rows, the most recently written sessions first, and reports a partial count past that limit.
- LOCAL catch-up: `/lcm status` exposes `embedding_incremental_last_pass`; doctor readiness includes the database's maintenance outcome. `model_preparing`, `model_unavailable`, `lease_held`, `circuit_open` and `row_backoff` describe deferred work; `no_progress`, `model_prepare_exhausted`, refusal/error or `queue_capacity_exhausted` need inspection. `local_model_kept` and `auto_register_superseded` are no failures: the store holds another local model's vectors, and the doctor says which `LCM_EMBEDDING_MODEL` to set, with `LCM_EMBEDDING_PROVIDER=fastembed`; do not run `/lcm embed warmup` for it, which replaces that model. Summary coverage alone does not certify chunk coverage. Full-text recall remains available while semantic coverage is incomplete.
- Unbound status after restart: send a normal message, then check again.
- `LCM shutdown drain timed out ... child=<12 hex> has up to N handed-over row(s) not yet stored ... (#2483)`: a delegated
  child's early store was still waiting on a busy database when the engine shut down. Those rows are lost only if
  the process ends before the store lands; the hashed id names the child, never its session id.
- `LCM live delegated-child store skipped: the child's engine now serves another profile ...`: the child's engine was
  rebound after the child started, so LCM-X wrote nothing early. The child's rows still come from its end store.
- Database exists but stays empty: verify plugin enablement, `context.engine`, profile, database path, and ignore/stateless patterns.
- Weak exact recall: verify source rows exist, query construction/scope is correct, summary health is sound, and embedding coverage/provenance matches the requested mode.
- Conflicting summary and raw evidence: prefer the newer exact raw evidence and inspect lineage.
- Path B/context-engine schema log: expected on hosts where plugin-registry handlers do not receive active messages; context-engine schemas and dispatch remain the healthy route.
- Proactive recall injects nothing and `lcm_status` shows `proactive_recall.privacy_policy_errors > 0`:
  a deterministic embedding-privacy configuration fault, not load shedding. Check the
  `LCM_SENSITIVE_PATTERNS` catalog (nonempty, recognized names) and whether the registered
  vector revision matches the current posture; re-run `/lcm embed warmup` after any change.
