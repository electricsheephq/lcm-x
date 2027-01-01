# Session lifecycle and rotate

Hermes `/new` starts a new host session. LCM-X binds that session to its own lifecycle row and may carry eligible higher-depth summaries into the new current-session context. Source eligibility and exact expansion still come from descendant raw messages; carried summaries do not rewrite source ownership.

Do not promise that `/new` deletes historical LCM data. Earlier rows remain in `lcm.db` unless an explicitly authorized cleanup removes them, and they remain available through bounded cross-session recall.

## Stopped-turn persistence

`on_turn_complete` ingests interrupted turns immediately on the already-bound
engine; completed and failed-only callbacks do not ingest. Under the stable-use
lease, the original session/conversation binding must still match. Ownership also
requires a positive ingest cursor, no pending reset or cursor reconciliation, and
a cached replay-identity prefix matching the supplied history.
Histories ending in a user row also wait for catch-up: retry can still merge
that open tail with the next prompt, so ownership alone does not prove it stable.
Unproven, unbound, ignored or stateless histories wait for normal catch-up;
callback metadata never binds or rebinds a session. Eligible rows are durable and
searchable before the callback returns, with `note_turn_complete` in `finally`.
Errors log only their class and do not escape host finalization; no leaves are
prepared here. A host failed-turn boundary appended after the callback is stored
once by the next completed turn or a session-end flush supplied that final history.

After plugin unload (`ctx.on_unload`), physical SQLite and pooled vector
handles are released at rest while surviving per-agent clones keep their
logical session, cursor, pending-tail, and compaction-refusal state intact.
Late host calls reopen the existing database in place under a reference-counted
storage lease, run the same ingest/compaction/tool paths as before unload, and
release handles again once all concurrent leases exit. Across fresh-import
reloads on the same `PluginManager`, hooks continue resolving surviving clones
through a manager-scoped weak registry and revalidate the selected binding
under the engine's lifecycle lock. The request middleware also recognizes
these chats when deciding whether to suppress native compaction. When a
chat survives in the same home, the replacement opens the existing store
so read-only lookups work between turns. Disable releases that writer.

When the last registration for a profile unloads, surviving clones can
still ingest and use text recall. Queued embedding jobs may be discarded;
messages stored while disabled can lack vectors. After re-enable, the next
session start schedules catch-up for enabled embeddings and rollups.

## Interrupted delegated children

A delegated child (sub-agent) is stored at its turn end, its session end, and
before its own compaction. Since #2482 a live child is also stored early, at
`pre_llm_call` and before every model call (`pre_api_request`), so a child cut
off by a kill, a restart or a clean host exit keeps every row it handed over.
This runs only for a child that bound its own engine in this process as a
delegate and whose root holds a `subagent_start` record. The rows are written
through that engine, and only while it still serves the profile it served when
the child started. Otherwise the child keeps the end-of-turn path. The store
runs on a worker thread that the hook waits for at most about 2 s. A store that
finds the database busy is retried a few times. Engine shutdown waits up to 5 s
for a live-child store before it closes.

Named loss limit (#2483): a child's rows after its last completed store are
lost if the process ends first, either while its tools run or while a store
waits on a busy database at shutdown for more than 5 s. Do not promise more
than that for an interrupted child.

## CLI reset-time bind host contract

The minimum Hermes capability for CLI `/new` rebinding is a reset-time call to
`bind_session_state(session_db, session_id)` with the new, nonempty session id,
after `on_session_reset`. This is a capability requirement, not a version-only
check. LCM-X requires Hermes 1.0.3 or newer, and the pinned
Hermes 1.0.3 host implements it in `AIAgent.reset_session_state` (`run_agent.py`).

For nonempty history, `CLISessionMixin.new_session`
(`hermes_cli/cli_session_mixin.py`) calls `on_session_end(old, history)`, changes
the host session id and performs a bare agent reset. The bare call to
`AIAgent._transition_context_engine_session` does not call `on_session_start`;
`AIAgent.reset_session_state` then offers the new id to the engine through
`bind_session_state`. Gateway starts use `on_session_start` directly.

`LCMEngine.bind_session_state` (`engine.py`) uses only the explicit id; it does
not adopt or write the host session database. After the foreground session is
finalized, it starts the new binding through `_on_session_start_unlocked`.
Empty-history `/new` skips the end hook: `_on_session_reset_unlocked` records
the exact old binding, and `bind_session_state` permits finalization only with
that reset proof and no stored or attempted ingest, summary, frontier, or prior
lifecycle activity. Live foregrounds, auxiliary sessions and duplicate binds
cannot use this path to replace the foreground or reset its ingest position.
Initially ignored or stateless sessions can pass the same empty-reset proof;
the target session filters are applied at the new bind.

An empty, missing or `None` id is a detach request (#1675). Hermes sends it to
the engine of a fork of its own: a background review, `/btw` or a plugin's side
question. That engine is never the chat's; every agent has its own. It stays
detached for good and is treated as a stateless session: it stores nothing more
(one empty session row from its start stays), and Hermes' own compressor shortens
the fork's list in memory. Hermes never shortens a plugin's side question, which
is a single request. The fork goes on
under the id of the chat it came from, so later session starts, ends, resets and
binds on this engine are left out. The log has one INFO line,
`LCM detached the engine of a Hermes fork`. An engine whose chat has
begun a turn, or that was bound to a chat with stored rows, is no fork's: it
refuses with `NotImplementedError` and goes on storing. Older versions of LCM-X refused the
request: Hermes then logged `background-review compressor detachment failed;
keeping compression DISABLED` with a traceback, and a fork that outgrew the
model's window ended with an error.

## Compaction commits

Any non-delegate window can see `session_owned_by_other_window` in status and an observation in doctor when all
conflicting rows belong to the session and one other conversation with a lifecycle record owns them. For a window
bound to a recorded rotation predecessor, the check also includes rows from that predecessor chain. Until #2938 is fixed,
compact a session from one window using the conversation ID that owns its rows. Use that same conversation when
resuming the session (#1250).
The returning session-id window treats validated receipt rows as its own for host UID recognition when enabled in mode `on`.
Equal timestamps prove only the receipt's ordered prefix. In every UID mode, a receipt or provisional proof can
require ingest to re-store a whole tool group, including its opening call, when it cannot prove a held result.
A new result may still join an unanswered call already owned by the receiving conversation.
After a re-own, the returning conversation can store a new result without its gateway-owned call.
The tested cases kept one such orphan across six cold restarts. The live turn's host view still carries
the gateway's call, so the model sees the result. When the call is absent, provider-facing assembly drops the
orphan and emits a stable prefix on repeated assembly. The full result stayed in the store and recall recovered
it after two more restarts. The returning window's compaction refuses the mixed view as a designed back-off
for gateway-owned rows. It refuses the same way when there is no orphan.
On a stamped provisional handoff, the result stays with the gateway and the call stays with the session-ID window,
each stored once with one constant orphan.
Across six cold restarts, a returning window's own receipt-backed compacted replay added no rows. After rollback to v0.30.4,
an unstamped replay of the returning window's compacted view can still add a copy on each restart.

**v0.30.5 known issue (#1250).** When two windows share a session, cold replays can store unstamped rows
again, one copy per unstamped retained or later row. The first two restarts can also store up to two
copies of tool rows with their original stamps. The short-tail probes measured 1 to 6 extra rows per
cold restart with no loss. Keep one window per session until #3128 is fixed.
The `two_window_replay_copies` doctor check counts unstamped repeats and exact stamped copies. A genuine new message that repeats
earlier text without a stamp or host UID can also be counted.
The check scans at most 20,000 in-scope rows, the most recently written sessions first, and reports a partial count past that limit.

Hermes commits a compaction by calling the session-end hook with the list it compressed, then the compression-start hook. LCM-X treats that call as a commit, not a session end. It does not re-store those rows. The session keeps its identity, published frontier and ingest position across the boundary, both when Hermes keeps the session id (in place) and when it rotates to a new one. A genuine session end (exit, `/new`, or an end after a cancelled compaction) still finalizes the session. It also pauses this engine's background embedding maintenance: queued passes are dropped and nothing new is scheduled until the next live bind re-arms it (a compaction commit leaves maintenance running; see `architecture.md` for the shutdown and process-exit waits). A session that resumes later continues from the frontier it finalized itself, never another session's.

At process exit, scheduler work and orphaned local encoder workers share one deadline.
A timed-out encoder holds its worker slot until it finishes. Exit waits for that slot
only within the remaining deadline; it does not guarantee that native inference stops.
The drain does not fence new slot acquisitions after it returns, including a preparing
model or a late recall query embed (see [#1832](https://github.com/electricsheephq/lcm-x/issues/1832)).
Embedding failure counts and the first warning belong to each database. Deferred passes
preserve them. A pass with no failure in any corpus that embedded rows or completed resets
the count and re-arms the warning; a failure in any corpus counts as a failure, even
if another corpus wrote rows.
Status and doctor label unsent claimed rows and dispatches owned by a live lease as `in flight`.
A dispatch with an expired or missing owner is `uncertain`, as is a recovered uncertain marker.

The native recovery writer was retired in v0.25.0. Native adoption proofs and replay-snapshot digests that older versions wrote are still read, so a host replay of an adopted native summary reconciles after a restart or rotation.

## `/lcm rotate`

`/lcm rotate` is a read-only preview of the tail-preserving frontier for the
active session. It keeps `session_id` and `conversation_id` and reports the
configured fresh tail, pre-tail message count, current and planned lifecycle
frontier, and rolling backup path. The preview refuses ignored or stateless sessions.

`/lcm rotate apply` is refused on Hermes (#1141): Hermes reloads its own
transcript after a restart, so advancing the frontier without summaries leaves
rows LCM-X cannot map. No backup is created and no lifecycle state is changed.
Use `/compress here N` to summarise everything except the most recent N messages.
If an earlier LCM-X already rotated this session and Hermes restarted since, compaction can stop on rows below that frontier and `/compress here N` will not repair it: start a new session with `/new` (raw rows stay recoverable via `lcm_load_session`; in-place fix tracked in #1184).
Raw source rows remain recoverable through `lcm_load_session` and `lcm_expand`.

Use a separate session when the user wants a new active conversational boundary.
