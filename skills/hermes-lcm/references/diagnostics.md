# Diagnostics

`lcm_recall` reports `degraded: true` with a `summary semantic index catching up`
or `chunk semantic index catching up` reason while the last backfill pass recorded
a backlog for that identity. A count is included when known; bounded chunk passes
record only whether work remains. Successful catch-up clears the reason. Ordinary
automatic ingest lag and identities with no recorded pass do not add this reason.
Non-FastEmbed uncertain rows report `<corpus> semantic index has N rows awaiting /lcm embed backfill --apply --retry-uncertain --corpus <summary|chunks>`.
Ingest marks an existing chunk backlog when automatic chunk passes cannot run; manual backfill clears it.

Use read-only product tools before changing configuration or running an apply path.

## Fast path

1. `hermes plugins list`: confirm `hermes-lcm-x` is enabled and the selected context engine is `lcm-x` (`lcm` is the deprecated alias; `lcm_doctor` flags it under `identity_migration`).
2. Send one normal message if the session has not been bound since restart.
3. `lcm_status`: inspect runtime identity, database path, context pressure, summary/store counts, filters, and lifecycle state.
   `dag.nodes_by_escalation_level` counts the session's summary nodes by the level that produced them (`1`, `2`, `3`, plus `unrecorded` for nodes written before the record existed); a growing `3` count means summaries are being truncated rather than written by the model.
   `token_counter` names the active token counter: `counter` is `tiktoken`, `char_estimate`, or `not_loaded` before anything has been counted in the process, with its `encoding` and loader `state` (`ready`, `unavailable`, `loading`, `not_started`). `lcm_doctor` repeats it as an informational `token_counter` check that always passes.
   `hidden_only_streak` counts passes that publish summaries but free no host row. It clears on a session reset, a conversation change, a pass that consumes a host row, or when pressure falls under the trigger. While the streak is positive, `hidden_only_last_pass` reports the latest `frontier_store_id`, `leaves`, and `hidden_rows`.
4. `lcm_inspect`: inspect current-session lineage, frontiers, fresh tail, externalized-ref readability, and skip/no-op reasons without retrieving content.
5. `lcm_doctor`: run database, FTS, lifecycle, configuration, and context-pressure diagnostics. `embedding_provider_health` warns when the configured provider cannot run in this process; see [docs/embeddings-setup.md, "Install consent, updates and recovery"](https://github.com/electricsheephq/lcm-x/blob/main/docs/embeddings-setup.md#install-consent-updates-and-recovery) for the embedding-dependency recovery note. With an available cloud provider it also warns when the store has no active vector identity for it or the identity carries an older privacy revision (`embedding_identity_stale` in the detail). It checks the summary identity, and the chunk identity once the store holds chunk vectors; `stale_tasks` names which is stale. When a requested semantic arm is stale, recall skips that arm, marks the answer degraded with an `embedding_identity_stale:` reason and answers from the arms that remain (full text when no semantic arm is left). Run `/lcm embed warmup`, then `/lcm embed backfill --apply` for summary-only staleness; add `--corpus chunks` for chunk-only staleness or `--corpus both` when both are stale. Chunk apply commands on cloud providers also require `--confirm-raw-text` on every invocation: this acknowledges sending raw message text to the named cloud provider, even with provider-input privacy enabled. Inspect the emitted `remedy` and consent warning before applying it. Repeat the backfill apply only while `remaining` is above 0 and each run lowers it. Stop on `status: partial`, `status: error`, or `status: failed`, or if `remaining` stops falling, and inspect the warnings, errors, and detail output. A stale arm the query did not request changes nothing. An unavailable provider is reported first, because warmup cannot succeed until it is fixed. With fastembed configured, the detail also carries `embedding_readiness: model: <state>; coverage: <embedded>/<eligible> summaries`. The model state is `present` (the active profile is the configured local model), `preparing` (background preparation is running: the check warns, and recall answers from full text until it finishes), `unavailable(<reason>)`, or `not prepared (run /lcm embed warmup)` (no active profile for the configured model, including one left by a different model).
   `compaction_progress` warns at three hidden-only passes, with the streak and latest pass. Compaction must reach rows the host still holds before the host context can shrink.
6. `lcm_doctor` with `action: repair_level3`: read-only scan for level 3 truncation fragments and their condensed ancestors in the foreground session. Each page returns at most 50 `flagged` nodes and 50 `ancestors`, with `total_flagged`, `total_ancestors` and `next_cursor` when more remain; pass that integer as `cursor` for the next page. It writes nothing and refuses `apply`. The operator's slash command `/lcm doctor repair level3` keeps the store-wide view; `/lcm doctor repair level3 apply` backs up first, then re-summarises each group in place and schedules enabled rollup maintenance. Suggest it to the user, never run it yourself.

If optional slash commands are enabled, `/lcm status` and `/lcm doctor` expose the corresponding operator views.
All three views warn under `sqlite_wal_reset` when Python links a SQLite version affected by the WAL-reset bug (#1085). In WAL mode with several connections, whole recently committed transactions can vanish. Upgrade to a Python with SQLite 3.51.3 or newer, 3.50.7+ on the 3.50 branch, or 3.44.6+ on the 3.44 branch.

When `/lcm` runs with session context, it compares the task-local session profile with the serving engine's captured home through the host profile helper. Different known profiles refuse every command, reads included: run it from a process launched for that profile. Equal known profiles keep normal output, including cold starts with no resident engine. If either profile is unknown, read commands (`status`, `help`, `doctor clean`, `doctor clean lifecycle`, `doctor source`, `doctor retention`, `rotate`, `rollups`, `preset show`, `preset suggest`) run, and when no session engine resolved they append `store: …` naming the opened store; inspect it before relying on the result. Write commands, including plain `doctor`, fail closed unless a resolved session engine is bound to the invoking session. Without session context (a local CLI), commands run against the process engine and append the store line.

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
- LOCAL catch-up: `/lcm status` exposes `embedding_incremental_last_pass`; doctor readiness includes the database's maintenance outcome. `model_preparing`, `model_unavailable`, `lease_held`, `circuit_open` and `row_backoff` describe deferred work; `no_progress`, `model_prepare_exhausted`, refusal/error or `queue_capacity_exhausted` need inspection. Summary coverage alone does not certify chunk coverage. Full-text recall remains available while semantic coverage is incomplete.
- **A setting you added has no effect, and `ignored_config_yaml_lcm_keys` is
  empty.** An empty ignore list only means nothing extra sits inside the top-level
  `lcm:` section; it is not proof your key was recognized. A key nested under
  `context:` (for example `context.lcm_context_threshold`) sits outside the section
  the engine reads, so it is neither honored nor reported. Confirm the home and
  spelling from `lcm_status.config_sources`, which names the exact source per field
  (`env`, `config_yaml:lcm.context_threshold`, `config_yaml:compression.threshold`,
  or `default`). Trust `config_sources` over `config.yaml` when the two disagree.
- **`lifecycle_fragmentation` warns with `stale_lifecycle_current` /
  `stale_lifecycle_finalized` counts that grow between restarts.** Expected
  bookkeeping, not corruption: the lifecycle table keeps one row per conversation,
  and a conversation that never ingested a message keeps a row pointing at a session
  with no raw messages and no summary nodes. Confirm by the arithmetic —
  `lifecycle_rows - distinct_message_sessions` approximates the stale count — and by
  reading one sample session with `lcm_load_session`, which returns zero messages.
  The rows are tiny and the report is read-only; leave them unless an explicit
  backup-first cleanup flow exists. Unclean gateway shutdowns (SIGKILL, adapter
  crash) skip the finalize step and add one row per restart, so a steadily rising
  count points at the exit path, not at LCM. The count is self-limiting on
  current versions: automatic GC for empty lifecycle rows is on by default
  (`LCM_EMPTY_LIFECYCLE_GC_ENABLED=true`), firing at
  `LCM_EMPTY_LIFECYCLE_GC_THRESHOLD` rows (default `200`) for rows at least
  `LCM_EMPTY_LIFECYCLE_GC_MAX_AGE_HOURS` old (default `24`). A warn well under the
  threshold is expected and needs no action; do not hand-prune ahead of it.
- **A threshold change does not move the trigger the way the fraction implies.**
  `threshold_tokens = context_length × threshold`, so a wrong `context_length`
  moves the trigger by the same factor, and an `LCM_MODEL_THRESHOLDS` fraction
  multiplies the wrong window rather than correcting it (a route assumed to be
  `256000` compacts at `0.40 × 256000 = 102400`, not `0.40 × 1048576 = 419430`).
  Hermes probes the provider's `/v1/models` for the real window and caches it;
  the log line `Cached context length <model>@<base_url> -> N tokens` is the
  probe succeeding. When it fails it logs `Could not determine context length
  for model '<model>' (base_url=…) — falling back to 256,000 tokens` and uses
  that fallback silently, which is the dangerous case: a 1M route then compacts
  at roughly a quarter of the intended point. Read `lcm_status.context_length`
  and `context_length_source` before trusting `threshold_tokens`, and pin the
  window with `model.context_length` in `config.yaml` (the override the warning
  itself names) when the probe cannot supply it. A model absent from the static
  context table in `agent/model_metadata.py` is not automatically broken — the
  live probe usually covers it — but one that is absent *and* fails the probe is
  being compacted against a guessed window.
- **A large-window model compacts far earlier than its window implies.** Check
  the agent log for `Could not determine context length for model '<id>' ...
  falling back to 256,000 tokens`. Hermes probes the provider's `/v1/models`
  for the real window and caches it; when that entry omits `context_length` the
  probe fails, Hermes warns once per model+endpoint and assumes 256,000. LCM then
  computes its trigger from 256k, so `LCM_CONTEXT_THRESHOLD=0.75` compacts at
  192k on a model that may actually serve 1M — a 4x error with no signal beyond
  that log line. Confirm with `lcm_status.context_length` and
  `context_length_source`; a value of exactly 256000 on a model you believe is
  1M is the tell. Pin `model.context_length` in config.yaml to make it
  deterministic, and do so in the same session you add any provider whose model
  metadata is unknown. A delisted or renamed model fails this probe every time
  (62 consecutive warnings over four days in one observed case), so a per-model
  `LCM_MODEL_THRESHOLDS` key alone does not protect the trigger.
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
