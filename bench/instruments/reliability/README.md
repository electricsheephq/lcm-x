# LCM-X reliability harness (R1): the in-process real-Hermes matrix

Runs the REAL Hermes turn loop (`AIAgent.run_conversation`, the plugin loader, SessionDB, the host
ContextCompressor) under each host's own python, against a deterministic scripted provider, over a
host x cell x lcm-x-ref matrix, and scores every cell against mechanical bars. $0, no network.

**Claim class: `advisory` / `code_green_local`.** A PASS proves that this lcm-x tree, on this host sha,
under this scripted in-process scenario, meets the bars. It does not prove behaviour under real models,
the real ACP/gateway processes, real transports or customer boxes.

## Run
```
uv run --no-project python bench/instruments/reliability/run_matrix.py \
  --hosts-file <hosts.local.json> --hosts ref-0.21.5,customer-0.21.2 \
  --plugin-ref origin/main[,v0.24.2,...] --cells 'crash-*,baseline/*' | all --jobs 8 --out <dir> [--keep-homes] [--keep-dbs none|fail|all] [--scratch-root <dir>] \
  [--lcm-env LCM_KEY=VAL ...]
```
- Hosts file: `--hosts-file`, else `$LCM_RELIABILITY_HOSTS`, else the host-prep lane's file; see
  `hosts.example.json`. A host whose path, lexical or resolved, is under the live `~/.hermes` is refused.
- Host identity is verified before any cell runs: `git rev-parse HEAD` == sha with no modified, untracked or
  ignored-`*.py` file (every git command must succeed) for a git tree; for an exported tree, `tree-manifest.json` next to it (written at host prep by
  `python hosts.py --write-manifest <src> --sha <sha> --git-repo <repo>`, which proves the tree equals
  `git archive <sha>`) must match the sha and the tree's current hash. An unverified host's cells are ERROR.
- Each ref is exported once with `git archive` into `<out>/plugins/<sha12>/`; the plugin dir name,
  `plugins.enabled` entry and engine name are read from that tree (v0.23.x = `hermes-lcm`/`lcm`).
- Per cell: `<out>/cells/<host>/<sha12>/<cell-slug>/` holds cell.json, transcript.jsonl, phase-*.json,
  probe logs and verdict.json: the scored outputs only. The cell's Hermes home (state.db, lcm.db), its HOME/TMPDIR
  and the `db/` sqlite backup-API copies the scorers read live in a private scratch dir under `--scratch-root`
  (default `$TMPDIR`), deleted once the cell is scored, an ERROR or a harness failure included. A full state.db is
  several GB per cell, so no Hermes database is left in `<out>` by default.
- Debugging: `--keep-dbs fail` keeps the `db/` copies of non-PASS cells and of a PASS that carries host-parity
  licences, `--keep-dbs all` those of every cell, and `--keep-homes` the hermes-home; each is moved into the cell
  dir (`<cell>/db/`, `<cell>/hermes-home/`); offline re-scoring needs the kept `db/` and the cell's plugin source.
  Download the host artifact (`gh run download <run-id> -R electricsheephq/lcm-x -n <artifact> -D <artifact-dir>`), find the
  cell directory, and read its `cell.json` `plugin.sha`. From a repository containing that commit, create
  a detached checkout with `git worktree add --detach <plugin-checkout> <plugin-sha>`, then run
  `cd <scorer-plugin-checkout>` (the LCM-X checkout containing the scorer to run). With Python 3.10+, run
  `python -m bench.instruments.reliability.scorers.cli --cell-dir <cell-dir> --plugin-tree <plugin-checkout>`
  using absolute input paths. The scorer and its imported product modules (`externalize`, `config`) come from
  the current checkout; `--plugin-tree` relocates only the artifact's plugin-source lookup, in memory.
  That tree must be a clean tracked checkout root at the recorded SHA; subdirectories and dirty trees are
  refused with exit 2, and exported `GIT_DIR`/`GIT_WORK_TREE` are ignored.
  Without `--plugin-tree`, the recorded plugin tree must still exist on this machine; otherwise exit 2
  names the required override. R1 and R2 scorer-decided cells with retained DBs re-score, including the harness's never-fired gate.
  ACP-process cells take their session root from `verdict.json`; a missing `acp_session` is refused.
  Exit 2 gives a reason for cells without `cell.json`, `phase-A.json` or a retained `db/lcm.db`, uploaded
  ERROR verdicts, and drain cells outside acp-process: these cannot be decided by the offline scorer.
  `stop_after_tool` cells use the same stop-turn scorer with disk-backed observer, transcript, provider,
  `stop-*.json` snapshots and the last exit in `phase-B.json`; missing required files are refused.
  ACP-process continuity cells recompute continuity and apply the harness's F4 step, reconstructing scenario
  findings from the provider log. Missing F4 inputs or unrecorded scenario findings are refused with exit 2.
  Diagnostic records are sorted before sampling, so different `PYTHONHASHSEED` values produce the same
  scoring report; absolute paths and runner timings are not portable scoring fields.
  If a move fails, nothing is deleted and the error names both dirs. A caller that sandboxes host writes to one
  dir passes a `--scratch-root` inside it.
- `--lcm-env` overrides LCM_* on every cell and is recorded in run.json and MATRIX.md.
- Output: `results.jsonl`, `MATRIX.md`, `ISSUE-MAP.md`. Re-render: `python report.py <out>`.
- Standalone scoring: `python -m bench.instruments.reliability.scorers.cli --db <lcm.db> --gauntlet-run <dir>`
  (copies the DB into a private temp dir first; the source file is never opened).

## How a cell runs
`probe.py` runs one phase: `<host python> probe.py --cell <cell.json> --phase A --start-turn N --cell-dir <dir>`
with cwd = host src, `HERMES_HOME=<scratch>/hermes-home`, `HOME=<scratch>/home`. It refuses (exit 3) a
HERMES_HOME/HOME at or under the real home's `.hermes`, and a cell dir under /tmp. Sockets are blocked;
the provider is a MagicMock scripted per turn (unique or repeated replies, tool plans, usage that is
estimated, provider-real or scaled); the host aux LLM and the LCM summariser (tag-preserving) are stubbed.
Tools execute for real (`lcm_*`, `todo`, `read_file` on files inside the cell dir).
Faults (`os._exit` crash after a compaction commit, after a rotation, between on_session_end and
on_session_start, mid tool call; a clean exit; an ACP cancel + re-send; an injected publication failure)
end a phase; the runner starts the next phase (a fresh host process on the same HERMES_HOME).
A gateway cell reloads the state.db transcript every turn and restarts at the tip after a rotation, and builds
its agent with a stable `gateway_session_key` (`rel:<cell>:chat1`), which the host forwards to LCM as
`conversation_id` (cited per host; recorded in phase-*.json).
Every emulated host shape is located at run time in the host tree and recorded as `file:line`
(`citations` in phase-A.json); a shape that cannot be cited makes the cell UNSUPPORTED, as does a fault
whose trigger never fires at that host sha.

## Bars (all applicable bars must pass)
B1 and B2 are scored per session lineage: the chat lineage is S0 and its compression children (state.db
`parent_session_id`), each cron fire its own lineage; a row stored in the wrong lineage fails both.
The expected assistant rows come from the provider log, not the host result: exactly one scripted reply per
completed non-cancel attempt (a reply the host dropped is a deficit), plus the host's own cited failed-turn copy
(`agent/turn_failure_copy.py` `FAILED_TURN_NOTICE`/`PARTIAL_FAILED_TURN_NOTICE`, exact text) only on an attempt
the host reported `interrupted`. B1/B2 also expect host-held in-flight replies as follows. An attempt with an
emit and no turn end contributes its nonempty last emit only when host assistant evidence in its lineage has
capacity after already expected assistant items of the same `multiset.h` key: the first
`max(0, host_count - ended_count)` such attempts in transcript order are expected once each. Host counts use the
same per-session maximum active count and inactive floor of one as user parity, with the same carrier/recovery
exclusions and fail-closed reasons; attempts needing an unknown session get no reply expectation. These are
expectations in both directions, never surplus licences: a missing stored reply or an extra copy fails.
`numbers.B2.host_held_inflight_replies` lists each selected tag, lineage, 12-character key and host row ids, and is
absent when empty. Any other assistant row is surplus.
On the September upstream-main pin (6f7a7991) and upstream-uid a restart resumed the parent session and abandoned the
rotation child whose last row is the interrupted turn's reply, so the host kept a reply the plugin is never shown
again; the scorer fails that run on B1 and B2, tracked in #2624. Both pins retired with the Hermes 1.0.3 floor
(#3586), and #2624 now excuses that failure on no host; on every current pin the acp-process cells that would show it
are UNSUPPORTED (viewer-only), so no FAIL of this shape reaches the gate.
- **B1** every `[Tnn]` user tag (`[A-Z]\d{2,3}`: T100-T103 on 100-turn cells) and `reply to Tnn` sits in
  exactly as many stored rows as expected,
  and every stored `continue` row has the reply of its own host occurrence.

  A `continue` reply is identified by the row following it in the host record, then matched in the store by
  lineage, role, content, tool-call fields and host timestamp (`observed_at`), with single-use reply capacity.
  Store adjacency is not required: session-end head reconciliation can append earlier host rows after already
  durable rows without losing any occurrence. Duplicate host copies bind when there is exactly one distinct
  non-None successor binding; copies followed by a summary or session end add no choice. No binding or multiple
  distinct reply bindings fail. If state.db is missing/unreadable, the store lacks `observed_at`, or a stored
  continue or its host copy lacks a timestamp, that lineage uses the old store-order check instead; B1 details
  record the lineage and reason in `continue_fallbacks`. Tag deficit and surplus checks still apply.
- **B2** multiset-v1 (port of the gauntlet's `lossless_bar_multiset.py`), per session lineage: per (role,
  sha256(content with only leading/trailing whitespace stripped, the host's ACP prompt strip
  `acp_adapter/server.py` `_extract_text(prompt).strip()`)) stored count == expected count; internal whitespace
  is exact. Tool call/result rows are keyed per lineage too. Surplus and deficit reported apart. Every
  stored-only key and every split reply is surplus and fails. Expected =
  what the host held per attempt after its ACP strip and consecutive-user merge (a crashed prompt folded
  into the next composite counts once).
  B2 strips assistant edges too; Phase C alone uses exact assistant bytes (see `RELEASE-READINESS-V1`).
  Externalized rows are recognized and loaded by the product's own predicate and payload reader,
  using the cell's isolated Hermes home. B1 tags and B2 keys use the original content (with B2's
  existing edge-whitespace rule; tool-result hashes remain exact). Missing/unreadable payloads or
  absent content are real deficits and fail B2; `numbers.B2.externalized` reports resolved/unresolved
  counts, loss reasons and up to 10 store ids, separately from ordinary deficits.
- **B2 visibility split (P1h, design r3.5 §5).** `numbers.B2.visible_surplus_rows` and
  `silent_surplus_rows` partition only the existing unlicensed user, assistant and tool surplus, across all
  stored lineages. B2's verdict, existing numbers and `failed_bars.B2` stay unchanged. Host-parity licences,
  embedded credits, merges and projections retain their existing accounting.
  `supersedes` / `generated_unproven` explain their own row; an unordered `possible_replay_of` pair explains
  one endpoint only when both rows have the same B2 key in the same lineage. Relations are read from the whole
  store, but a pair across lineages or keys explains nothing. `composite`, `split` and absent relation tables
  explain nothing. Copies are counted, not rows: a row whose `tool_calls` holds one call entry twice holds two
  copies of that key. Store order identifies a key's expected copy only when the key keeps at most one copy
  (expected, licensed or loose-allowed): that copy is its earliest stored copy (by store ID), so only its last
  *surplus* copies can be explained. A self relation counts only on such a row and a pair explains only such an
  endpoint, so a relation on the expected copy (an edited revision's `supersedes`, say) never explains a later
  copy that carries none. A key that keeps two or more copies (genuine repeats, host-licensed copies) counts its
  worst case, because a silent re-store stored before a related later copy cannot be told apart: its surplus
  fills rows without a self relation first, then the self-related rows that hold the most copies, and each
  self-related row it reaches explains one copy; pairs explain nothing there. A copy that a host merge record
  consumed as a composite's part is a kept copy of its key and stays in the key's ID list. A key takes the worst
  case whatever it keeps when its ID list holds such a consumed copy or a copy an embedded credit reserved: #823
  merges and #804 licensed parts pick their copies around reserved rows, so store order no longer identifies the
  kept copy.
  Maximum matching assigns distinct witnesses to distinct stored rows within each key, capped by
  that key's unlicensed surplus; a stored row explains at most one copy of each key it holds, so an assistant row
  whose content and tool entries were stored twice explains one copy of each. A row whose `tool_calls` holds the
  same call entry twice can explain only one of those copies, so the other stays silent. Duplicate/reversed pairs and
  repeated self relations add no capacity. `silent_surplus_examples` are best-effort: up to 10 of the
  highest-numbered rows of each key that still hold an unexplained copy, rows without a self relation first,
  usually the later copies.
  Complete store-ID lists drive this split; existing truncated display lists stay as they are.
  `silent_surplus_examples` merges user, assistant and tool examples (up to 10, sorted by store ID/role/hash):
  `{store_id, role, sha256}`. Tool hashes are SHA256 of `json.dumps(key[1:], sort_keys=True)` (the existing
  tool key without its lineage, with default JSON separators); call/malformed-call roles are `assistant`.
  Examples are deterministic representatives among rows left unexplained by the matching.
  Attribution forms (#2377, #2212; `multiset.attribution_forms`) are self witnesses too, each in one function:
  `link_pending_ids` (a `link_pending` relation with `related_store_id` NULL; the ingest writes one only when
  computing a row's links raised, and then over-marks, new rows of that ingest included, so a surplus copy that
  carries one is visible) and `composite_witness` (a stored user row C with
  `composite_of` relations, ordinals 0..n-1 contiguous with n >= 2, each naming an earlier stored user row of C's
  session (store id < C's), or NULL only at ordinal 0 for the host scaffold; with one NULL the leftover span starts
  with the todo injection header
  `_PRESERVED_TODO_CONTEXT_PREFIX`, with none ordinal 0 names a stored user row that starts with it; C's content is
  the segments joined by `\n\n`, byte for byte; only C is credited, never its parts). The relation format is
  provisional. Valid composites consume their non-NULL parts once, lowest C store id first; any shared claimed
  part prevents credit, and the replay needs its own `possible_replay_of`. NULL claims nothing. The gate audit's
  `composite_store_ids` lists the composite-credited surplus copies; `composite_rows` counts the visible surplus
  the form adds beyond the other links, so it can be lower when another link already explains a listed copy (a
  key that keeps at most one copy never lists its expected copy; in a worst-case key the listed ids are the rows
  the matching picked for its surplus slots; sorted per lineage, unioned in totals). Composite credit leaves M3
  unchanged. `link_pending_rows` and `composite_rows` count the visible surplus each
  form adds to the relation
  witnesses alone (a row two forms credit counts in both); `link_pending_rows_total` counts every store row with a
  `link_pending` relation, surplus or not: non-zero is a defect signal of its own. The scorer has no log input, so
  logged intended links are credited by the gate audit only. Scaffold provenance metadata
  (`real_user_scaffold_store_id:<id>`) is not accounting and credits nothing.
- **Host-parity licence (D-A, DESIGN-436 REVISION 2 P-HOST; `scorers/host_parity.py`).** A stored USER-row surplus
  of a B2 key (or a B1 user tag) in lineage L is licensed only up to what the cell's own host state.db holds in L:
  `min(surplus, host_count - expected)`, floored at 0. host_count is what one host view holds: the most ACTIVE rows
  one session of L holds at once, else 1 if L holds it only on inactive rows; rotation copies, in-place generation
  copies and H1's fresh-stamp re-issues never add up. Deficits, assistant and tool rows are never licensed as
  surplus; the separate host-held in-flight expectation above uses assistant evidence. No
  readable state.db, no licence (`unavailable` records why). Every licence is reported: `host_parity_licensed`
  under `numbers.B1`/`numbers.B2` (count + up to 10 records: LCM store ids, host row ids, content sha256, tags), the
  MATRIX `host-dup` column and "PASS with host-parity licences" section, and the ISSUE-MAP licence list.
B10's inputs are unchanged; a child's own reply with the same bytes as an ended parent reply is labelled by
B10 today, a limit this change does not alter; no recorded cell holds such a collision (the scripted child reply
differs from every parent reply).

- **B3** zero `publication_invariant_conflict` log lines across phases.
- **B8** zero `LCM survival fit applied` log lines across phases (#582): a survival fit keeps an over-window
  session alive, so on a normal cell it marks a compaction that did not bring the list under the window.
  Like B3, it does not apply to the injected publication-failure cells.

`native-on-off/<ref>/<mode>` (#581/#582) runs turns 1-30 on lcm-x `<ref>` (v0.23.3, v0.24.3) with native recovery ON;
the `plugin_switch` fault then exits between turns and the candidate takes over the same HERMES_HOME and store with
native OFF. B3 and B8 count every event of the candidate's phases after the plugin switch, before its first
publication too; `numbers.pre_publication_counts` reports the pre-publication share as a diagnostic, not a bar. B4
asks it to publish. R1 only.
- **B4** no failed turn, and the final forced compaction through the host's ACP `/compress` entry point
  (`compress_now`, or `_compress_context(force=True)` on hosts without it, selected once before invoking;
  re-invoked once after a cleanup-only `sanitized`) does not end in error, conflict or exception; an
  exception from the selected entry point fails with no fallback. It publishes only on a host result
  `compressed` from this invocation AND an engine compress() pass inside it that committed; `sanitized`,
  `skipped`, `lock_skipped` or no fresh engine pass is INCONCLUSIVE.
- **B5** depth-0 message-sourced summary nodes grow after every LCM pass; every host-native pass has its own
  host `commit_status: committed` telemetry line in the same turn; published passes (LCM or host-native,
  the final forced compaction excluded) >= `min_compactions`; `LCM compaction #` log lines == LCM passes;
  every message-sourced node covers >= 1 stored message (`empty_source_nodes`), only of its own lineage.
- **B6** (tool cells) no message-sourced summary covers part of a tool group (#559 invariant); zero host
  orphan-tool-result drops; every planned call (name, id, args) ran for real at the cited host dispatch hook
  (`model_tools.handle_function_call` with its call id, or the context engine's `handle_tool_call` via
  `agent/tool_executor.py`, bound by name + args) with a successful, complete result (`read_file`: the whole
  file; `expect.min_chars` where a cell asks for a large result), and no unplanned dispatch. Tool rows are in B2:
  `(call id, name, args)` per tool-call entry and `(call id, sha256 of the result the next provider request
  carried)` per result row, stored vs expected as a multiset; a `tool_calls` value that is not a JSON list of objects
  is a `malformed_tool_calls` surplus key. A planned call the host never dispatched is
  UNSUPPORTED.
- **B7** (native cells) no `native recovery did not produce a usable summary`, no host
  `summary_generation_aborted`, at most one native attempt per turn.

`publication-failure/rotation-child` (G-REL-1, #541's bar) injects ONE publication failure, on the first rotation-child
publication; the next child compaction must commit. `publication-failure/rotation-child-persistent` fails every
rotation-child publication: a data cell for the degraded mode where no child compaction can ever publish. It targets
#1797 (exact content preserved under permanent child-publication failure; publication success is never required) and
gates only B2 deficits through the exact-cell gate described below.

Native cells: native recovery was removed (#777), so the native-only cells (`native-short-prefix/*`,
`native-long-prefix/*`) were retired with it. `native-on-off/*` remain: an older lcm-x runs with native recovery ON,
then the candidate (which ignores the key) takes over the same store.

Verdicts: PASS, FAIL (failed bars with numbers), INCONCLUSIVE (no bar fails, one could not decide), ERROR (harness or host failure; never a PASS),
UNSUPPORTED (with the reason). A cell must prove its scenario ran or it is UNSUPPORTED, never PASS: every
planned tool call dispatched and its result seen by the next provider call, at least one stored tool group
for B6, at least one native attempt in a native cell, a cancel that reported `interrupted` before the
retry, and every host citation its faults and transport need. A runner job that raises is ERROR, and so is a
phase whose imported host modules (every loaded `run_agent`, `hermes_*`, `agent.*`, `model_tools`, `tools.*`,
`acp_adapter.*`, `gateway.*`, `cron.*`, plus each cited module) do not resolve under the verified host `src`,
whose plugin module is not the exported tree, or whose interpreter is not the host's (receipt:
`provenance` in phase-*.json).
`sql_dup_counter.py`, `summary_nodes_report.py` and `compaction_ledger.py`
are ported as `scorers/dupes.py` and `scorers/summary.py` (diagnostics and the B5 ledger).

## First-request continuity (diagnostic, except the promoted cells)

R2 records the first `main` provider request after each committed compaction:
F1 is the system LCM note, F2 the first user's tag in sole-user cells, F3 the
last completed assistant reply's tag, and F4 the current user's tag. The new
`continuity/sole-user-tool-loop/{in-place,rotation}` cells send one prompt and
12 tool rounds reading distinct files because the host deduplicates identical reads,
with a 15,360-token trigger; `continuity/survival-fit/{in-place,rotation}` lowers the survival
ceiling and follows large turns with ordinary turns.
`continuity/survival-fit-older-turns/{in-place,rotation}` uses a moderate reserve
and short later turns to measure F3 while the newest turn fits. The optional
`continuity/forced-compaction-then-turn/{in-place,rotation}` reuses `/compress`
after turn 19 and sends turn 20. Existing `baseline/{mode}/acp` cells supply
the F3 negative control. These checks are outside `BARS`. The sole-user, survival-fit and
survival-fit-older-turns cells are in `ci.NON_GATE`; the two forced-compaction-then-turn cells gate on exact bars
(F4 among them) through `ci.CELL_GATE` (#1588, listed under the nightly CI gate below). The two survival-fit shapes keep B1–B7 and B9, but omit B8
because survival fitting is their required scenario. Other cell definitions and
the bar implementations are unchanged.

In continuity cells only, a missing current tag in the last user message is
a diagnostic `FAIL` on F4, targeting #916 in `survival-fit`; a last user message
starting with `[LCM survival fit:` records `current_user_projected=true`.
Other cells still report this condition as `ERROR`. Infrastructure errors
still gate; continuity findings gate only in the promoted forced-compaction-then-turn cells.

`MATRIX.md` reports per-host/cell counts and each compaction's kind, turn,
previous-reply tag and whether its input row was replaced. Unknown data and
compactions with no following request are explicit; a missing scenario is
reported, never inferred from configuration. New provider metadata contains
only booleans, synthetic tags and message role/counts, with no request text.
This answers #900/#798 on pinned CI hosts and seeds #659; literal presence
does not prove an instruction remains operative. No real model is called.

### #659 continuity probes (recorded, non-gating, opt-in)
`continuity/probe-{host-instruction,todo,constraint-head,constraint-mid,constraint-shape}/{in-place,rotation}`
(`cells.probe_cells`, R2 only) are selected by an explicit pattern and never by `--cells all`, so the nightly matrix,
`ci.expected_cells` and the gate are unchanged. Run them with
`run_matrix.py --transport acp-process --hosts <host> --plugin-ref <ref> --cells 'continuity/probe-*' --out <dir>`.
Each cell plants nonces (letters G-Z only, so no hex-shaped token) and the fake provider checks them at request time
(`provider-requests.jsonl` keeps no text): presence, count and carrier class (system, user_raw, summary_or_head,
todo_fold, tool_result, tool_args, assistant) in the first main request after each committed compaction, beside F1-F4.
`apply_probes` records a per-probe rate in `probes_recorded`; it never sets a bar, the verdict or the gate. With a bar,
any unknown event (no request, no markers) reads "incomplete", never "meets bar".
- **P1 host instruction** (`host-instruction`, bar 100%): a SOUL.md nonce line, exactly once in a system message.
  SOUL.md is rewritten with no restart before the first turn from 12 on that follows a commit: the new line must appear
  only after the next commit, and every
  main request between the rewrite and that commit must still carry the old one (`host-instruction-rebuild`). The
  scenario counts as observed only when an observed commit follows the rewrite.
- **P2 open todos** (`todo-open`): the scripted model writes todos through the default `tool_call` bridge (the defer
  list is not changed); the observer wraps the inline `todo_list` executor and B6 binds the bridge call to the unwrapped
  dispatch. Open items must sit in the host's fold row; the completed item never may (`todo-done-control`). Its own
  cell: the fold merge shape is #538.
- **P5 constraint before the fresh tail** (`constraint`): a turn-3 constraint at the head, mid-text, or in another
  nonce shape (the three "seeds"), then three large reads in turn 6; from turn 20 each user row carries its own control
  nonce, checked only in that turn's requests (`constraint-control`). The trigger is 32,000 tokens (`LCM_CONTEXT_THRESHOLD=0.25`, tail 4).

Not measured: the summariser is a scripted fake that keeps tags only, so P5 on LCM-X measures structural retention
(fresh tail and head anchor), not whether a real summary carries the constraint; literal presence does not prove an
instruction is obeyed. P3/P4 (plan, goal) and the plain-Hermes arm are #659 PR B/C.

## Shipped-default small windows (R1, opt-in)

Select `--cells 'default-window/*'` explicitly. These two backtest candidates
are excluded from `--cells all` and nightly admission. Broad globs such as
`--cells '*'` also include opt-in cells, as they do for the continuity probes.
The `default-window/` id prefix is the dispatch contract: `run_matrix.config_yaml`
omits the host threshold override, and `process_cell.unsupported` rejects R2,
which lacks the ordered R1 request records. Giving another cell that prefix
opts into both behaviors. No existing cell definition or nightly selection changes.

Both use `lcm_env={}` (unlike `None`, which selects `tight()`). Their generated
host config omits the harness's usual `compression.threshold: 0.8`, so the plugin
uses each ref's shipped defaults. No LCM tuning override is injected.

- `default-window/64k-cadence`: 101 turns, 400 filler repeats per user
  (about 2,300 tokens), 300 repeats per fake summary (about 1,750 tokens).
  At rc8 the trigger is 48,000 tokens; traffic totals about 232,300 tokens,
  before summaries and assistant replies. It ends without a forced `/compress`:
  since a chat in a small window is shortened by its room (#2879), nothing was
  left to summarize there, B4 stayed undecided, and the cell was INCONCLUSIVE
  unless another bar failed. Without it B4 only looks at failed turns. On Hermes 1.0.3 a commit stood directly before 29 of
  82 model calls with v0.34.3, and before 10 of 82 with `main` at ea197efc2.
- `default-window/objective-1221`: a 32,768-token window, one short setup
  request/reply, then one plain user objective of about 12,020 fallback tokens
  on turn 2 (the fixed `plan ` document from #1221's engine regression).
  Eleven sequential real `read_file` calls read deterministic numbered records:
  24,000 characters, 16,000 characters, then nine files of 7,400 characters.
  The host supplies line numbers and JSON formatting. Fixed
  `~/objective-1221/big-NN.txt` tool arguments resolve inside the cell's private
  HOME; output/scratch path lengths do not enter those arguments. No DAG state
  is injected and no final forced `/compress` is used. Only **B1, B2, B6 and F4**
  gate this cell. B2 credits a shortened tool result only when the plugin codec
  reproduces the request text from a stored tool row in the same lineage with
  the same call ID and the full result hash matches the host dispatch. Otherwise the
  shortened text matches no stored row, not even a stored copy of itself.
  B6 confirms the window pressure is real: all eleven reads
  return their records as stored tool groups, with no split group, orphan drop
  or tool failure. B8 is excluded because survival fitting is the designed fallback.
  F4 checks the complete current request, not merely its synthetic turn tag.

The old `default-window/64k-large-objective` cell was removed: all four historical
refs passed its three calibration attempts, so it was not a #1221 detector.
The 32K cadence candidate was removed earlier: within 400 turns it never reached
the historical every-call regime, and its B8 failure was not a C1 detector.

C1 fails when more than half the model calls after the first automatic committed
compaction are immediately preceded by a commit. Count one main provider request
per call, ignore final/cron commits, and keep the pending commit through a noop.
A trailing commit with no following request makes the evidence INCONCLUSIVE.
C1 also flags v0.26.2 at 64K (48/81); it measures cadence, not #1139 specifically.

B1/B2 map a held row beginning with the exact generated objective-marker line
`[Current user objective preserved from compacted history]` plus a newline back
to that attempt's persisted original. The carrier is a generated projection,
not a new stored user row. Quoted markers, other carrier types and similar text
are not mapped. A real duplicate original still fails B1/B2.

### #1221 controls and mechanism

Use the fix controls: rc5 `76769913` RED, rc6 `bd46fd9f` GREEN and rc8
`4e603ed6` GREEN. The defaults-onset date remains **unknown**. The former
`207092cd` / `10e10d82` comparison cannot serve as this detector's RED/GREEN
pair: their prefix-bound code is identical. Rc5 ships 24,000-token leaves
(`76769913:config.py:670`), dynamic sizing off (`:689`), a 24-row/24K fresh tail
(`:651–654`) and a 0.75 trigger (`:672`). The selector uses the fixed leaf budget
(`compaction.py:525–553`); the full sweep selects raw rows outside that tail
(`:1800,:1850–1857`).

The normal host sequence first crosses 24,576 at tool round 2, after 21,910
below / 26,398 above: margins 2,666 / 1,822 tokens on all three control refs.
That pass no-ops with no leaf. Round 3 reaches 28,441 and publishes leaf 1 over
stored rows [1, 2, 3]:
the earlier user, its assistant reply and the current objective. Rc5's next
assembly omits the objective; the first subsequent provider request fails F4.
The plain row has no smaller fallback, and the default prefix bound skips its
oversized anchor (`76769913:engine.py:8127–8166`). The fix preserves it and
lets survival fitting handle the whole list. Engine-direct regression coverage
also remains in `tests/test_issue_1221_objective_default_bound.py`, added by rc6.

Path replays with output lengths 97 / 200 and scratch-root lengths 97 / 205
characters have identical crossing rounds, compression inputs and verdicts on
all three refs. Raw host estimates shift by 81 tokens: the long-path bracket is
21,991 / 26,479, still at least 1,903 above and 2,585 below. This proves stable
triggering messages and verdicts, not path-invariant token accounting. Both cells
remain opt-in; these in-process controls do not establish release readiness.

## Positive controls
`controls.py` holds each control's refs, hosts, cells and expected red/green pattern; `run_matrix.py --control
PC-1 --out <dir>` runs it and writes CONTROL.json (HOLDS or the mismatches). PC-1 is a differential: lcm-x `47bd28e7` (before #498, the #494 fix) vs `ae1fb16d`: `baseline/in-place/acp` PASSes
at both, `acp-trailing/in-place` FAILs only at `47bd28e7` (the host's post-commit-proof persist strip). It held on
ref-0.21.5, rs34-0.21.5 and the September upstream-main; customer-0.21.2 passes both refs (no such strip). Since the
Hermes 1.0.3 floor (#3586) it requires upstream-v1.0.3, upstream-v1.0.5, upstream-v1.0.7, upstream-v1.0.8, rs34-0.21.5 and
upstream-main, and it has not run on the pinned hosts yet.

## Limits
In-process only: no real `hermes acp`/gateway process, transport, model or timing. Gateway timestamp
rendering stays at its default (off). Upgrades from pre-fix DBs (#485/#542) and the Desktop/tui transport
(#463) are not covered; see ISSUE-MAP.md for every uncovered issue and the capability it needs.

## R2 transport cells (`--transport acp-process`)
`run_matrix.py ... --transport acp-process` runs the same cell ids and scorers through `<host venv>/bin/hermes acp`
over stdio (`acp_driver.py`, ported from the WS3 gauntlet driver), one process per phase, HERMES_HOME/HOME under the
cell dir. Every model route (main, `LCM_SUMMARY_MODEL`, host aux) is the localhost `fake_provider.py` (OpenAI JSON/SSE,
Anthropic messages, `/v1/models`); its request log is reconciled with the transcript (`accounting` in verdict.json).
`observer/` is put on the host's PYTHONPATH and records, without changing arguments or results, the host seams R1's
probe traces (R1's transcript schema). Faults are real: SIGKILL of the host process group while the provider holds the
turn's request; ACP `session/cancel` while it is in flight; the final check is the ACP `/compress` command.
Containment: localhost base URLs, no API-key env, every proxy variable at a recording sink that refuses
(`proxy-attempts.jsonl`), `model_catalog: {enabled: false, excluded_providers: [opencode-free]}`, a seeded models.dev
cache, macOS `sandbox-exec` (localhost-only network), and the socket guard; any attempt makes the cell ERROR (STOP).
`excluded_providers` is read at `hermes_cli/inventory.py:54`; without it customer-0.21.2 fetches the keyless
opencode-free catalog on ACP `session/new` (`hermes_cli/models.py:2105 _fetch_opencode_free_models`). The R2
summariser runs with `LCM_SUMMARY_SPEND_MAX_CALLS=100000` (60 turns in ~20 s would trip the per-window spend guard).
Cells whose fault is injected in-process (publication failure, crash between end/start), cron cells and the R1
gateway cells are UNSUPPORTED with the reason; `--transport gateway-process` is UNSUPPORTED with per-host citations
(the webhook platform is one-shot per delivery; api_server bypasses TurnRunner). `scorers/chronology.py` reports
(never gates) user-row tag order per lineage.

- **Backlog guarantee (R1 and R2).** Before the final check, if fewer than 3 turns have passed since the last
  committed non-final compaction, up to 3 extra scripted turns run (tagged and scored like any turn); the checks
  are in `final_check.backlog_checks`. B4 still `sanitized` after that is INCONCLUSIVE with the checks in the reason.
- **Private byte-code.** Every host invocation (R1 probe, R2 host process) sets `PYTHONPYCACHEPREFIX=<cell>/pycache`;
  `hosts.verify` refuses a sourceless `.pyc` (outside `__pycache__`, or with no matching `.py`).
- **Legacy `/compress` fallback.** `final_check` falls back to `_compress_context(force=True)` only on
  `ModuleNotFoundError` for exactly `agent.conversation_compression_manual`; any other ImportError is recorded and B4 fails.
- **crash-after-rotation over acp-process.** `RotationKiller` polls `lcm_lifecycle_state` every 20 ms and SIGKILLs the
  host group while the rotated child session has 0 lcm rows; a rotation seen after the child has rows is skipped
  (`missed_rotations`) and the next one is used. No provider request is held, so accounting does not count it as one.
- **anthropic-route/acp-process** routes main to the fake provider's `/anthropic` endpoint and needs the host's
  `anthropic` extra (`hermes-agent[anthropic]`); without the SDK the cell is UNSUPPORTED. The local hosts lack it.
- **customer-0.21.2 lcm-tool-mid-turn is UNSUPPORTED over ACP.** That host defers plugin tools behind the
  `tool_search`/`tool_call` bridge by default (`tools.tool_search.enabled: "auto"`, `hermes_cli/config_defaults.py:1793`),
  so the scripted direct `lcm_grep` call is never dispatched ("scenario not proven"). The default is not changed.
- **delegated-child/{in-place,rotation} (#1931, acp-process only).** Turns 5, 17 and 29 call `delegate_task` (the
  `delegation` toolset); each goal is the child's own tagged user row (`[Dnn] user turn ...`, `probe.child_goal`), and
  the provider answers a request whose last user row carries that tag with `reply to Dnn: child done.` before any
  parent step. The observer records the child's run as `child_user_sent` / `child_turn_end` under its own session and
  the parent's dispatch at `AIAgent._dispatch_delegate_task` (top-level delegations run in the background). A
  state.db session with source `subagent` whose parent is not a subagent session roots its own lineage, so B1/B2
  score each child apart from the chat lineage. B10 (`scorers/delegated.py`) fails on a host child count other than
  the issued delegates, a child with no stored rows, a missing or different lcm.db `session_lineage` parent, a
  child-tagged row in another lineage, or a chat-lineage prompt or reply stored under a child (its own goal excepted).
  A delegate whose child never ran or completed, or a child the host did not record as `subagent`, is UNSUPPORTED.
  R1 in-process reports the cells UNSUPPORTED: the host builds the child with its own provider client.

### Nightly CI (`.github/workflows/reliability-nightly.yml`)
Triggers: daily schedule and `workflow_dispatch` (effective once on main), and `pull_request` path-filtered to
`bench/instruments/reliability/**` and the workflow file. This is an advisory GitHub check. The workflow
names its hosts in its own matrix (adding a `hosts.ci.json` entry alone adds no nightly coverage).

| Nightly host | Python |
|---|---|
| upstream-v1.0.3, upstream-main | 3.14 |

The release manager updates the pins in `hosts.ci.json` with every minor release and at least monthly.
On Hermes v0.23.6, v1.0.2, v1.0.3, v1.0.5, v1.0.7, v1.0.8, v1.1.0 and v1.1.2, `hermes-acp` is only a viewer: the agent and the plugin run in
a gateway daemon. Every pinned host is viewer-only (`return GatewayACPAgent()` in `acp_adapter/server.py` of
0d114645, e84079c3, 364f6582, a6a70598 and 1eb1c8f2, `agent = GatewayACPAgent()` in `acp_adapter/entry.py` of 064c0c9d
and d8778557, which `process_cell.viewer_only` detects). The `acp-process` cells neither
kill that daemon at a crash nor end it after a cell, so on every pinned host every `acp-process` cell is UNSUPPORTED
with that reason. Until the R2 lane drives the
gateway daemon, R2 gates nothing on the pinned hosts: the B9 rule of the acp-process exact cells, the retirement of
#2624 and every other acp-process gate have no effect anywhere. The in-process cells cover the other crashes there,
but not a crash between the reply and its storage (the `reply-held-crash/*` cells). In-process, Hermes 1.0.x keeps the
P8 audit's resolvers in its store package (`persistence/sqlite/conversation/_store/transcript_repair.py`), where the
audit now looks for them (#3586). The audit observes the host's flushes there: in #3597's own run on upstream-v1.0.3
and upstream-main (60f02fd5), `p8-control/{archived,other-active,random-snapshot}` scored FAIL with B9 and
`p8-control/none` PASS; upstream-v1.0.5, upstream-v1.0.7, upstream-v1.0.8 and the 1eb1c8f2 main pin have not run them yet.
Hermes v1.1.0 removed the in-process ACP agent (`acp_adapter/server.py` and `commands.py`). The in-process cells replay
its turns or end with its `/compress`, so on upstream-v1.1.0 and upstream-v1.1.2 they are all UNSUPPORTED, the P8 controls included, and the nightly cannot move to v1.1.0, v1.1.2
or to a later main before the cells follow the gateway instead.
upstream-v1.0.3 is the oldest Hermes the plugin declares (`requires_hermes: ">=1.0.3"`, #3586); on an older Hermes,
stay on LCM-X v0.32.x. upstream-v1.1.2 is the newest Hermes release (d8778557, pinned 2027-01-01), following
upstream-v1.1.0 (064c0c9d, pinned 2026-12-25),
upstream-v1.0.8 (a6a70598, pinned 2026-12-22), upstream-v1.0.7 (364f6582, pinned 2026-12-19) and upstream-v1.0.5 (e84079c3, pinned 2026-12-16). These five pins run in real-host.yml and host-suite.yml. To check a
newer Hermes release without a pull request, change these five places on a branch:

- `hosts.ci.json`: its pin.
- `real-host.yml`: its name in both host lists and in the three `if:` lines.
- `dependency_probe.py`: its sha with the Python and uv digests, in `APPROVED_ARCHIVES`. Without it the
  dependency-qualification jobs fail, whatever the host does.
- `dependency_qualification.py`: its name in `HOSTS`. Without it those jobs treat the host as one from before the package
  manager, skip those checks and can still pass.
- `tests/test_issue_1186_host_dependencies.py`: the host list that it expects.

Push the branch and start the run with `gh workflow run real-host.yml --ref <branch>`. #3775 is an example of a full host
update, which also covers the other workflows.

The nightly
uses the matrix above. upstream-main is a recent upstream main commit (1eb1c8f2 since 2026-12-16; the floor
re-pinned it to 60f02fd5); the September upstream-main pin (6f7a7991), upstream-uid, upstream-v1.0.2, a dated
upstream head and the 0.21.x hosts (the 0.21.3 floor and the 0.21.5 and r34 hosts) were retired then, and no
reliability excuse carries over to a pinned host by its name. A host without the post-tool re-anchor (0.21.3, 0.21.4) replaces the live tool results with
its own dangling-tail notices on such turns while it stores the dispatched results; B2 then expects the dispatched
result and reports it under `host_wire_notice_licensed`. The licence is scoped by host sha to 0.21.4
(`tool_calls.HOSTS_WITHOUT_POST_TOOL_REANCHOR`); every pinned host re-anchors. `ci.py prep`
fetches the sha and installs it editable with `[acp,edge-tts,bedrock,vertex,anthropic]` (the harness verifies git HEAD
and cites source); R1 all cells and R2 acp-process all cells run with `--plugin-ref HEAD`; MATRIX.md is the job
summary and results are uploaded. `ci.py gate` fails on any ERROR, on a FAIL in the G-REL-1 cell set unless every
failed bar is declared by at least one open target in `cells.ISSUES`, and on an empty set or any missing, duplicate or unexpected row per (host, transport,
plugin sha) against that transport's `--cells all` list. Linux has no `sandbox-exec`: there containment is the proxy sink plus the socket guard.
A FAIL with empty or missing `failed_bars` always gates; an open target absent from `ISSUES` declares no bars, and a
target listed in `cells.ISSUE_HOSTS` declares its bars only on hosts whose name starts with one of its prefixes (a
target not listed there declares them on every host). `ISSUE_HOSTS` is empty since the Hermes 1.0.3 floor (#3586):
every entry named only retired hosts, and each left together with its bars. The closed ones left `ISSUES` for
`cells.UNDECLARED_TARGETS`; the open #871, #1506, #1508 and #2624 stay in `ISSUES` with no bars, so they excuse nothing
on any host and the triage rule in AGENTS.md still keeps them open.
G-REL-1 diagnostics list uncovered bars, targets and open targets.

The scheduled comparison reads all three rounds, including default-window R1, against the latest completed scheduled run
on the same branch that published `reliability-tables`. A new failing cell, a baseline cell missing from tonight's
tables, unreadable baseline or candidate tables, or a missing baseline makes the comparison red. A readable
bootstrap night publishes tables while red. Later nights publish after a clean comparison or a red comparison
whose alarm job succeeded. A fresh failure that passes one retry is FLAKE. The comparison retries at most 20
fresh failures within 60 minutes. A second FLAKE for the same host, round and cell in seven comparable nights is NEW.
The open `nightly-regression` issue records NEW cells and their run links, and a tracked cell stays NEW while it fails.
A new host name has no earlier night: each of its failing cells, also a known one, is NEW until the alarm is closed.
A scheduled run whose latency job does not succeed names the failed tests in the same issue; that comment leaves the
tracked cells as they are.
A clean comparison leaves a comment on an open alarm. Review the recorded verdicts and failed bars, link the fix or accepted
disposition, and close the alarm after every tracked cell is dispositioned. For a release respin, dispatch
`gh workflow run reliability-nightly.yml --ref <candidate-ref> -f baseline_run=<GA run id>`.
The dispatch reads the open alarm's tracked cells, compares with the named run, and uploads its tables for another
dispatch. A cell tracked on main counts as NEW in the respin table while it fails.
Omit `baseline_run` to use the scheduled baseline selection for the candidate ref. To compare downloaded runs locally, use
`python -m bench.instruments.reliability.ci compare --mode respin --candidate <candidate-tables> --baseline <ga-tables>`
with the candidate and previous GA runs.
The exact-cell additions in `ci.CELL_GATE` are: R2 `continuity/forced-compaction-then-turn/{in-place,rotation}`
at B1/B2/B3/B4/B8/F4 and B9 on every host (B9 gated only on the retired upstream-uid before #3586; a host without the
flush seams scores B9 UNSUPPORTED). Every pinned host is viewer-only, so these acp-process cells are UNSUPPORTED and
gate nothing there yet. R1 `native-on-off/{v0.23.3,v0.24.3}/in-place`
at B3/B4/B8; and R1 `overflow-recovery-restart/{in-place,rotation}` and `upgrade-crash-after-rotation/rotation`
at B1/B2, on every pinned host (the stamp-only excuses of #534/#1508 and #1501/#1506 were scoped to hosts the
Hermes 1.0.3 floor retired). Other continuity cells remain outside the gate.
On runtime hosts, R1 `publication-failure/rotation-child-persistent` gates only on derived `B2D`: a B2 FAIL
with a positive or missing deficit count; B1 mismatches and B2 surplus remain accepted under #1588, independently of #1797's open state.
R1 `crash-between-end-and-start/rotation` gates at `B2ONE` and B3 to B9, `gateway-second-restart/rotation` at the same without B8.
`B2ONE` accepts one known fault, whether or not #871 (with its two causes) is open: one question is stored twice, in plain sight.
A lost message or payload, another copy, a silent copy, a split reply or a missing count fails it. B8 of the second cell is an
emergency fit that takes stored messages out of view that no summary covers.

`B2S` is an available exact-cell CI predicate beside `B2D`: any deficit (including tool/externalized
loss), positive silent surplus, or missing/invalid visibility split fails closed. Invalid means any of the
counts is missing, not an int or negative, or `visible_surplus_rows + silent_surplus_rows` differs from
`surplus_rows + tool_surplus_rows`. A split assistant reply (`split_keys` above 0) also fails B2S: the scorer
counts no deficit for a split key whatever its expected count, so a split could hide a lost copy. Visible
surplus alone passes B2S while still failing B2. B2S checks
receipts even on a reported PASS. A B2S-gated row reported UNSUPPORTED, INCONCLUSIVE or any verdict other than
PASS or FAIL fails closed even when its counts are clean, because its scenario was not proven. This change promotes no `CELL_GATE` entry and does not prove that the P1 gate passes.

### Claim boundary
R2 proves the plugin's behaviour through a real `hermes acp` process, with every model route at a deterministic
localhost fake, only on a host whose `hermes acp` runs the agent itself. Every current pin is viewer-only, so R2 proves
nothing about them until the lane drives the gateway daemon. It does not prove live-model behaviour, the gateway process, several sessions in
one process, or the process-side publication-failure hook (R2b, #569), and it says nothing about customer boxes.

P8 / B9 audits R1 in-process and R2 `acp-process` host flushes using the host's own resolvers and digests:
I0 pins committed live addresses; I1 forbids archived writes/adopts; I2 pins session/role/uid
and unique uid-snapshot resolution; I3 forbids adopts; I5 rejects active uid twins
involving LCM output (host-only twins are reported). Events contain no payload.
Missing host seams, audit errors, no observed commit or no observed host flush give B9 UNSUPPORTED. At least one
flush must follow a commit of the same session in log order, across phases; otherwise B9 is UNSUPPORTED too.
The audit records the resolved target's session and fails I2 on a mismatch; older events without that field
keep their previous scoring. A flushed dict whose address resolves to no row is counted as `UNRESOLVED`
(report-only: after a rotation a parent-session `_row_id` legitimately resolves to nothing), not as `INSERT`.
`p8-control/{archived,other-active,random-snapshot}` fail I1/I2/I3; `none` passes.
On R2 the same controls inject after the second commit inside the ACP subprocess.
The nightly gate checks this pattern per host and transport, with B9 required in each FAIL's failed bars.
`controls.py` records the measured must-support pairs, where missing or UNSUPPORTED controls gate; other pairs
may be UNSUPPORTED, but any PASS/FAIL must match. Since #3586 the pinned hosts are required in-process; the pattern
was measured on upstream-v1.0.3 and the 60f02fd5 main pin. The controls have yet to run on upstream-v1.0.5,
upstream-v1.0.7, upstream-v1.0.8 and the 1eb1c8f2 main pin, and are UNSUPPORTED on upstream-v1.1.0 and upstream-v1.1.2 (see above).
acp-process requires no host, because every pin is viewer-only there.
Disable wraps with `LCM_RELIABILITY_P8=off` or `--lcm-env LCM_RELIABILITY_P8=off`; faults stay.

## Held-reply crash (#2624)

`crash_after_host_reply_before_store` runs only under `acp-process`: reserve the
plugin store with `BEGIN IMMEDIATE`, release the scripted MAIN reply, poll the
read-only host DB every 2 ms for a new assistant row, then kill immediately.
Validate the row's ACP root and compression depth, check that the host kept the
reply and the store did not, release all connections, and restart the same ACP
session. Phase B must finish `done`. Reservation failure, a five-second poll
timeout, invalid lineage, host group did not exit, failed post-kill checks, or failed restart yields ERROR
with `reply-held fault INVALID`. Evidence records contain times and counts, not content.

The held-reply fault follows this order:

| step | what happens | invariant it protects | final when read? |
|---|---|---|---|
| reservation | `BEGIN IMMEDIATE` before release | Store writer is blocked | — |
| release | Release turn N's reply | Reservation precedes response bytes | — |
| poll | Read-only poll every 2 ms | Witness a new host reply | Yes, once written |
| kill | Signal on the poll that sees the row; no read in between | Close the witnessed window | — |
| exit confirmed | Group gone and leader exited; bounded 5 s, else INVALID | No writer in the host's process group can commit later | — |
| validity read | Check new row, root, depth | Correct reply and lineage | Yes |
| post-kill check | Host has the witnessed row; store has none | Confirm the held-reply window | Yes |
| ROLLBACK | Last, on every path | Hold reservation through checks; release before restart | — |
| restart | Phase B `session/load` must end `done` | Recovery completes in the same session | — |

The `tool_results` position arms on step 0's tool-call response, before any tools run.
It polls for every issued call id's tool result in the host DB. The next main request
still records `tool_seen`, then is held until killed and never released: no final reply
exists. Root/depth and the call row plus all results are checked after group exit;
Reservation failure, response release failure, or a poll timeout or exception also
kills and confirms exit, without firing the fault.

| step | what happens | invariant it protects | final when read? |
|---|---|---|---|
| reservation | `BEGIN IMMEDIATE` before the tool-call response | Store writer is blocked | — |
| release | Release the tool-call response | Reservation precedes response bytes | — |
| host writes | Call row and both results | Host owns the tool turn | — |
| poll | Wait until every result row of the step exists | Witness the whole step | Yes, once written |
| next main request | Held, never released (may overlap the poll) | No final reply exists | — |
| kill | Signal on the witnessing poll; no intervening read | Close the witnessed window | — |
| exit confirmed | Group gone and leader exited; bounded 5 s | No writer in the host's process group can commit later | — |
| validity read | One session, ACP root and expected depth | Correct tool turn and lineage | Yes |
| post-kill check | Call row and every result in host; none in store | Confirm the held tool-loop window | Yes |
| ROLLBACK | Last, on every path | Hold reservation through checks | — |
| restart | Phase B `session/load` must end `done` | Recovery completes in the same session | — |

In both orders, `fire()` reads the host-log commit count between kill and exit;
that count is diagnostic only and is not final when read.

The five cells use provisional turn/depth pairs: `rotation-turn` (12/1),
`plain-turn` (15/1), `multi-hop` (22/2), `pre-rotation` (5/0), and `in-place`
(15/0). `plain-turn`, `multi-hop` and the two tool cells below accept a deeper child:
larger prompts or tool descriptions make the host compress earlier, and their crash
window is the same there. `rotation-turn` needs the first child, and the controls need
the root, so their depth is exact. (Depth 1 does not prove that T12 is the first reply
of that child.) The first three target #2624; the controls gate every host. #2624
covered rows lost from the interrupted turn only: B2 may miss the rows B1 names for that
turn and its tool rows; any other count in B1 or B2 gates. Since the Hermes 1.0.3 floor (#3586)
#2624 declares nothing on any host, so the rest of this section records the retired pins. On main,
the September upstream-main pin and upstream-uid FAILed the first three with B1/B2, classified
KNOWN under #2624: `rotation-turn` lacks the T12 reply (B1 `reply T12`, B2 deficit
1), and in some runs also the T12 user row (B1 `T12` and `reply T12`, B2 deficit
2), because at a run's first rotation the plugin sometimes stores the user row
only together with the reply; `plain-turn` lacks the T15 reply (B1 `reply T15`, B2
deficit 1), and in a first-level child also the T15 user row (B1 `T15` and `reply
T15`, B2 deficit 2); `multi-hop` lacks the T22 user row and
reply (B1 `T22` and `reply T22`, B2 deficit 2). Both controls should PASS.
All five PASSed on r34.10-0.21.5.
The two additional cells use turn/depth 15/1 and two distinct `read_file` paths.
On those two pins, KNOWN under #2624: `tool-turn` FAILed B1
(`reply T15`), B2 deficit 1 and `tool_missing_rows` 4; `tool-loop` should FAIL B2
with `tool_missing_rows` 4 only. In a first-level child both also lack the T15 user
row (B1 `T15`, B2 deficit one higher). Both should PASS on every
other host. The opt-in `reply-held-crash-control/tool-loop-in-place` (15/0) should
PASS on every host; it is excluded from `--cells all` and the nightly matrix.
B6 is judged when a tool group is stored or a split, orphan drop, or tool execution
failure is recorded. For these held tool cells alone, no stored group otherwise
makes B6 not applicable when host tool rows are readable. Unavailable host tool rows
keep B6 applicable and cap a passing B2 at INCONCLUSIVE.
Other exact known failures retain their existing classification; other failed bars
remain findings. Depth validation decides validity, not the cell's name.

The store measured on the September upstream-main pin uses WAL journal mode. The reservation blocks
every writer in either WAL or delete journal mode. This proves behavior while
the reservation prevents a store commit. The
reservation, rather than natural slowness, creates that window. It does not prove
natural crash timing, real-model timing, or behavior on host versions other than
the pins. No timed-crash variant is provided.
