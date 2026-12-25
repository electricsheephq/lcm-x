# Configuration and activation

LCM-X is a general Hermes plugin and a context engine. Both identifiers must be
active:

```bash
hermes plugins enable hermes-lcm-x
hermes config set context.engine lcm-x
```

If you edit Hermes' `config.yaml` by hand instead, add `- hermes-lcm-x` to the
`enabled:` list inside the `plugins:` block, and set `engine: lcm-x` inside the
`context:` block. Add a block or list only if the file has none: with the same
name twice, Hermes can't read the file and goes on with its last good settings,
or with its defaults if it has none.

Migrating from v0.23.x (`hermes-lcm` / `lcm`, BREAKING in v0.24.0): stop Hermes,
update the code, replace `hermes-lcm` with `hermes-lcm-x` in `plugins.enabled`,
set `context.engine: lcm-x`, then start Hermes. Keep `hermes-lcm` listed only
when `plugins/hermes-lcm` is this same checkout; with a separate older copy
installed, LCM-X logs `Another LCM generation is already loaded` and stays inert.
A config that enables only `hermes-lcm` no longer loads LCM-X: Hermes logs
`Context engine 'lcm' not found — falling back to built-in compressor`. The
existing `lcm.db` is untouched, but turns handled while Hermes runs without
LCM-X are not in `lcm.db` and their compacted content may not be recoverable, so
update the config before restarting Hermes after the update. Legacy
`context.engine: lcm` still works through an alias with a warning and an
`identity_migration` field in `lcm_status` / `lcm_doctor`.

Restart Hermes after changing plugin or context-engine configuration. Verify with `hermes plugins list`. `lcm_status` shows the active settings before the first message. After a normal message it also shows the session and the store.

## Installation

An existing source checkout can install profile-aware plugin and skill links with
the [source installer](https://github.com/electricsheephq/lcm-x/blob/main/scripts/install.sh). Run it from that checkout;
set `HERMES_PROFILE=myprofile` to select a named profile.

The installer exposes both:

- `plugins/hermes-lcm-x` for plugin loading;
- `skills/hermes-lcm-x` for normal skill discovery (the skill name stays `hermes-lcm`).

It refuses conflicting paths rather than overwriting an existing install, reuses
an existing `plugins/hermes-lcm` link to the same checkout, and prints migration
steps for a legacy install without deleting anything. With Hermes available, it
enables core through the host (updating `config.yaml`) unless a separate older copy
requires migration first. It natively installs the optional local-embeddings
companion with host-owned consent; failure prints a retry while core stays usable
with full-text recall. After any other install, for example from Hermes' catalog, the package is missing:
the agent's first `lcm_recall` answer in a store and `lcm_doctor` then name one command
that installs it as printed. Context-engine selection remains manual. `HERMES_PROFILE`
selects the named profile; with a root-shaped home, unset or `default` selects the root despite a sticky
active profile. `HERMES_HOME` sets that root; printed commands preserve both choices.
A profile-shaped `HERMES_HOME=<root>/profiles/<name>` selects that profile; a conflicting `HERMES_PROFILE` is refused before links.
The installer requires canonical lowercase, unpadded ASCII profile names
(1–64 letters/digits, `_` or `-` after the first character). Use
`HERMES_PROFILE=default` with the source installer for `Default` or
`HERMES_PROFILE=work` with the source installer for padded `Work`; other spellings are
refused before links or host calls. Native Hermes CLI aliases remain available.

## High-impact controls

Under `lcm:` in `config.yaml`, `large_output_active_replay_stub_threshold_tokens`
(first sight; default 10,000) and `large_output_active_replay_stub_aged_threshold_tokens`
(at compaction; default 2,000) accept integer token thresholds of at least 500.
Their corresponding `LCM_` environment keys take precedence. Invalid values keep
the declared default and report a configuration warning. Aged `0` uses the first-sight
value; an aged value above first-sight is capped at first-sight when used.

`lcm.recall_summary_event_time` (default `false`) gives `lcm_recall` summary hits
`event_time_start`/`event_time_end` from their sources' host times;
`LCM_RECALL_SUMMARY_EVENT_TIME` takes precedence, and an invalid YAML value keeps
`false` with a configuration warning.

Local embeddings are on by default, with provider `fastembed`. The configured
model remains empty; only fastembed supplies the effective default
`BAAI/bge-small-en-v1.5`. Explicit models win with an explicit provider; runtime
model-only input stays unconfigured. Non-local providers require an explicit
model and `LCM_EMBEDDINGS_ENABLED=true`. Invalid enable values resolve OFF with a
warning; a set-but-blank value also resolves OFF, without a warning. config.yaml `lcm.embeddings_enabled` is ignored; use the environment key.
Non-local proactive overrides also require explicit enablement. A held cloud
profile requires restoring its settings with `LCM_EMBEDDINGS_ENABLED=true`, or
switching to the local model with `/lcm embed warmup`; no automatic takeover occurs.
Set `LCM_EMBEDDINGS_ENABLED=false` to opt out without loading/downloading a model.
To use another local model, set `LCM_EMBEDDING_PROVIDER=fastembed` and `LCM_EMBEDDING_MODEL`, then restart Hermes. The
worker prepares the model, registers it and indexes the store again in the background. Until that is complete,
`lcm_recall` finds the messages not yet done by their words only; `lcm_status` (`embeddings.local_index`) and `/lcm status`
(`embedding_local_index`) show how many are done. The former model's vectors are kept. To go back to the shipped model,
name it (`BAAI/bge-small-en-v1.5`): a process that names no model never replaces the store's. A model that cannot be
loaded changes nothing in the store; the status names the model and the reason. If two processes on one store name
different models, the one that started later wins, and `lcm_recall` in the other finds messages by their words only
until its restart.
Preparation and catch-up run in the background. Until the model is ready, recall uses full
text with `degraded=true`, the reason and actual coverage. During catch-up it uses the finished
part of the index together with full text, as soon as a pass has noted how far that part reaches;
summaries-only requests wait for the index of the summaries, not for the messages.
Local embeddings enabled by the product default adapt `lcm_recall` to full-text
immediately on hosts with at most 2 effective CPUs (affinity and cgroup quotas).
This includes summaries-only fallback, reports `cpu_limited`, and keeps background
catch-up running. Explicit `LCM_EMBEDDINGS_ENABLED` values and programmatic
configs take precedence. `embeddings_enabled_explicit` is internal loader
provenance, not an environment/YAML setting. Neither recall timeout nor scan budget changes.
Proactive recall stays inert on these hosts unless a nonblank provider override is set. Doctor
separates model readiness from index coverage and treats preparation/healthy CPU limits as
information. For an explicit opt-in on a small host:

```bash
export LCM_EMBEDDINGS_ENABLED=true
```

### OpenAI's own compaction (a Hermes setting)

`compression.codex_responses_native` belongs to Hermes, not to LCM-X. With a
Codex sign-in its default `auto` asks OpenAI to compact the chat a little before
LCM-X would. LCM-X takes that instruction out of the requests of its own chats,
so `auto` and `false` both work. With an explicit `true` LCM-X leaves it in and
makes almost no summaries; set it to `false` and restart Hermes to change that.
The `openai_own_compaction` line of `/lcm doctor` shows which case applies.
LCM-X needs its summary model in these chats: OpenAI no longer steps in while it
is down. In a chat OpenAI compacted before the update, LCM-X makes the missing
summaries over its next compactions. In a long one OpenAI's sealed item can leave
before they cover every older message; until they do, the model does not see the
rest, which stays stored. `/compress` speeds that up. Details:
[operator guide](https://github.com/electricsheephq/lcm-x/blob/main/docs/operator-guide.md).

### Free cloud embeddings (Voyage AI)

Local FastEmbed stays the default and needs no account. Voyage AI offers every
account 200M free tokens per model for `voyage-4-lite`, `voyage-4`,
`voyage-4-large`, and `voyage-context-4`. Set these in Hermes' environment:

```bash
export LCM_EMBEDDINGS_ENABLED=true
export LCM_EMBEDDING_PROVIDER=voyage
export LCM_EMBEDDING_MODEL=voyage-4-lite
export VOYAGE_API_KEY=...
```

Restart Hermes. The worker registers and indexes eligible history on session
bind. OpenAI-compatible providers also need `LCM_EMBEDDING_BASE_URL`. Check
progress with `/lcm status`. A change to `LCM_EMBEDDING_STORE_DIM` alone needs
`/lcm embed warmup`. Cloud privacy filtering is off
by default for provider-bound copies (opt in with `LCM_EMBEDDING_PRIVACY_ENABLED=true`);
durable storage stays raw. See
[Voyage setup, key creation and current limits](https://github.com/electricsheephq/lcm-x/blob/main/docs/embeddings-setup.md#option-1--voyage-ai-free-tier).

`LCM_EMBEDDING_AUTO_CATCHUP_ENABLED` defaults to `true`. The worker registers
missing or changed cloud profiles, then continues catch-up in bounded passes.
With FastEmbed and its model loaded, a turn that stored new messages also starts a
background pass for them; the turn does not wait for the vectors. At default settings
no such pass starts on machines with two CPUs or fewer.
When cloud catch-up is inactive, registered summary profiles use single-pass
maintenance and cloud chunks require manual backfill.

`LCM_EMBEDDING_REQUEST_FILL` accepts `0` through `1` and defaults to `0` (off).
For example, `LCM_EMBEDDING_REQUEST_FILL=0.5` targets half of Voyage's request
token and input limits during manual chunk backfill with `--apply`. Both Voyage
embedding endpoints support the setting. Other providers ignore it. The last
selected message can take the run past `--limit` by its remaining chunks.
A dry run selects whole messages the same way; rows an interrupted run left
claimed are recovered only by `--apply`. With fill on, the `--apply` report
adds `outer_batches`, the number of outer batches the run built.

Use [docs/operator-guide.md](https://github.com/electricsheephq/lcm-x/blob/main/docs/operator-guide.md) as the complete current source. Start with:

- `LCM_CONTEXT_THRESHOLD` (default `0.75`): when normal context pressure triggers compaction;
- `LCM_TURN_START_DEFER_CEILING` (default `0`, env only) defers otherwise threshold-eligible
  automatic passes during tool turns while prompt pressure is below this share of the active model
  window. A nonzero setting must be finite, positive and below `1 - LCM_SURVIVAL_RESERVE`.
  Invalid values disable deferral and appear once in `config_source_warnings`. The tool-turn
  phase comes from the Hermes `post_api_request` hook: a `finish_reason` of `tool_use` or
  `tool_calls` for the host's current turn arms it. Each response that reports usage clears it
  until the hook re-arms it, so without that signal (a dropped or refused hook) the gate uses
  normal trigger behavior. Hermes skips that usage call for a response without usage (unless a
  compaction verdict is pending), so such a response does not clear the phase. Its
  `post_api_request` hook still runs: a `tool_use` or `tool_calls` reason keeps the phase armed,
  any other reason for the host's current turn clears it and ends the deferral episode. If no hook
  observation for the current turn reaches LCM-X (the hook was dropped, carried no session or turn
  id, or named another turn), the phase the previous tool response armed stays.
  The usual gates apply at turn start,
  at or above the ceiling and during forced overflow.
  Starting a foreground compaction pass clears the tool-use phase until the next tool-use response.
  So if a foreground pass at or above the ceiling, or on forced overflow, leaves the prompt above the
  trigger, the host's next
  pre-API check in the same turn can start another pass, as with the setting off. The host's progress
  latch and attempt cap bound it; that pass logs no deferral line and does not move
  `turn_start_deferred_checks`.

  LCM-X checks the ceiling against the live trigger, including after Hermes or
  the LCM assembly cap lowers it. The effective ceiling is the lower of the
  configured ceiling and any assembly cap, where forced overflow takes over.
  LCM-X warns when the effective ceiling is at or below the trigger (inert) or
  above an absolute or lowered trigger (unanchored). Both warnings include the
  token values and name the cap when it limits deferral. Global and per-model
  ratio triggers below the effective ceiling are quiet while they retain their
  window-derived value. The first deferral in each episode logs at INFO and
  subsequent deferrals log at DEBUG. An episode runs from its first deferral until a foreground gate
  check that does not defer, the turn's final response, the turn end, a foreground pass or a session
  reset. When enabled, `/lcm status` shows the
  configured ceiling as a share and in tokens beside the trigger, plus
  `turn_start_deferred_checks`, the number of gate checks deferred since the
  last session bind or reset (a side-channel session's bind resets it too).

- `LCM_FRESH_TAIL_COUNT` (default `24`) and `LCM_FRESH_TAIL_MAX_TOKENS` (default `24000`): newest messages kept raw, and their token cap;
- `LCM_LEAF_CHUNK_TOKENS` (default `24000`): maximum raw material per leaf compaction group, except that a summary covering only stored messages the chat no longer shows may read up to 10/3 of it (at most 80,000 tokens, never above 40% of a known window, never below this value; see the operator guide);
- `LCM_THRESHOLD_FULL_SWEEP_ENABLED` (default `true`): the threshold full sweep;
- `LCM_SUMMARY_PREFIX_TARGET_TOKENS` (default `0`) sets the threshold sweep's summary-frontier budget. A positive value overrides the ratio. With the tokens setting not positive and the ratio at `0`, the budget is one leaf capped at a quarter of the compaction threshold (#1139). When the fixed part of the prompt (system prompt and tools, observed as the host's count minus the messages LCM-X counts) takes more than half of the threshold, and this budget and the fresh tail do not both fit into the rest, the cap is a quarter of the rest, and at least a twelfth of the threshold. If the fresh tail and two more turns do not fit beside that, the budget stays as it was. The largest fresh tail that a compaction met in the chat counts, and the largest size of a turn (fresh tail divided by the user messages in it) (#2854).
- `LCM_SUMMARY_PREFIX_TARGET_RATIO` (default `0`, env only) sets the summary-frontier budget as a share of the model window when the tokens setting is not positive.
- `LCM_DEPTH_TARGET_RATIO` (default `0`, env only) lets an automatic threshold sweep stop its leaf passes at a whole-prompt estimate expressed as a share of the model window. It is off at `0` and requires a target below the trigger. While the target is active, freed tokens are scaled by the host figure minus the booked fixed load over LCM-X's count (clamped 1-4), and, with the foreground settings at their defaults, a bounded catch-up may admit further summary calls once the pass has stored progress, up to about 210 s from `compress()` entry minus the finalization reserve (each extension call capped at 85% of the summary timeout); an enabled Hermes idle limit caps that window, and turns catch-up off when it leaves less than the 120 s hard bound; forced, overflow and recovery passes keep the base budget. Both window ratios accept values from `0` up to but excluding `1`. Known issue with a target set: a pass can make more leaf calls, so each pass has more chances to meet [#2869](https://github.com/electricsheephq/lcm-x/issues/2869) (see the v0.31.0 release notes).
- `LCM_BACKGROUND_LEAF_PREP_ENABLED` (default `false`, #787 slice 1): prepare leaf summaries off-turn above P = threshold − 0.15 × window and publish matching leaves at the threshold crossing with no model call. With merge preparation and a depth target it starts as soon as one whole leaf lies above the target, if that is earlier; a chat that ends before its next compaction then has made up to 32 summaries that nobody used. While a chat is more than 15 % of the window below the threshold, it leaves half of the calls to the other chats of the same database, as long as one of them ended a turn in the last ten minutes. `/compress` without a topic uses the prepared summaries too, also below the threshold: with a depth target and merge preparation it goes down to that target without a call. Above L it is content once the chat is down to L. Below L it asks the model only if the ready summaries cover less than its one call would. With both preparations and a depth target such a `/compress` stores the merges that are ready. Below the threshold it asks for one, at most, and only if no ready leaf fitted and the summaries take more than twice their target, so more small summaries can stay in the prompt than before. An immediate answer comes first: over L, such a `/compress` is content once the ready summaries bring the chat down to L, and over the threshold once it is down to the target, although its calls would have gone lower (at 60 % of 200,000 tokens with one ready summary 98,524 tokens instead of 82,121 afterwards; at 90 % 63,505 instead of 23,746). `/compress <topic>` asks the model itself; prepared summaries that still fit afterwards wait for the next compaction without a topic. Stored preserved objectives and task lists can appear inside a prepared leaf. Preparation stops when one would start the next leaf. What is prepared also lies in a small file per chat in `<database>.prepared` (readable by its owner only), so a restart doesn't lose it; it is checked at the next start. Deleting a session empties the folder, and it can be deleted at any time. A version from before this folder doesn't know it, so after going back to one delete it by hand. If the host view implies different coverage, the mismatch ends promotion and foreground compaction resumes. The default low water is L = threshold − max(2 × chunk, 0.1 × window). During automatic threshold sweeps, preparation aims at a positive depth target below L. Promotion uses the active depth target when set and L otherwise. `LCM_BACKGROUND_LEAF_PREP_MAX_CALLS` (default `8`) and `LCM_BACKGROUND_LEAF_PREP_WINDOW_S` (default `600`) bound its own spend guard; preparation also waits while the foreground guard has fewer than 2 calls left. At the limit preparation holds back and starts no backoff (#3443): the held job waits and goes on once enough calls have left the window (the other admission checks still apply), also in a session that stays idle, until all is ready or its session goes on. A summary that failed, or found no call left for its next try, is begun once more. Each job it holds back counts as `held_by_spend_guard` in the `lcm_status` tool's `background_leaf_prep` block, with one INFO line per window. At most 64 chats wait for preparation in one process; past that the one waiting longest is dropped and counted as `jobs_dropped`;
  When a chat's prepared leaves are refused or passed over twice in a row, preparation keeps at most one leaf ready for that chat until a compaction uses one. `brake_trips` counts this, and one INFO line marks the start and one the end;
  Preparation yields during marked turns and `compress()`. A call already admitted keeps its normal timeout. Turn completion or session end clears the mark, with a one-hour fallback. Each prep call logs estimated input, source and summary tokens, elapsed seconds and outcome at INFO. Provider usage is unavailable on this path.
  Quota or billing refusals pause prep for the profile for `LCM_SUMMARY_SPEND_BACKOFF_SECONDS` (default `1800`). The failed call records `outcome=quota_stop` and emits a WARNING with IDs and the backoff duration.
- `LCM_BACKGROUND_MERGE_PREP_ENABLED` (default `false`): with leaf preparation enabled, prepare merges after the leaf step, even when the leaf level rule prepares no leaves. Merges use at most half the shared call window, a merge call needs more than half of the limit left and at least two calls, so a limit of 1 allows none. That changes with a depth target once the prepared leaves are enough for the next compaction: due merges then go before further leaves and may use every call left in the window. A last-resort merge result is retried only after the sources or summary route change. Turn ends plan merges only when they already enqueue a preparation job. Compaction can publish matching merges from memory without a model call. With `LCM_DEPTH_TARGET_RATIO` set as well, an automatic compaction that used prepared leaves makes no model call once the prompt is at or below the low water L (or the depth target, if that is higher); a merge that is due then waits for the background until the summaries reach twice their budget; above that, a due merge is made in front (#3439). `/lcm status` reports `prepared_merges`, `cached_merges`, `published_merges` and `dropped_merges` under `background_leaf_prep`. A leaf or merge that is finished after a compaction has moved the chat on is kept if it still fits (`late_leaf_kept`, `late_leaf_dropped`, `late_merge_kept`, `late_merge_dropped`).
- `LCM_TEMPORAL_ROLLUPS_ENABLED` (default `true` from v0.27.0) enables background day, week and month rollup summaries for closed periods. The first session bind creates the rollup tables. Set `false` to opt out. A pass is requested at session bind, at the end of a compaction, when a leaf summary is published outside a compaction, after a level 3 repair, and when a stateful thread uses `lcm_recent` to read a closed day of the active session whose rollup is missing, stale or failed. Automatic attempts use the rollup spend guard and a 60-minute cooldown per row. Failed rows wait for the cooldown. A rollup that every summary model refused for size at both levels is parked and makes no further summary calls until its sources or one of its LCM-X summary settings changes, or until `/lcm rollups rebuild` is run. While Hermes allows one compression call at a time (`auxiliary.compression.max_concurrency: 1`), no rollup is built automatically, because a compaction would wait for the build. LCM-X needs the plain number there: `true` or a `${VAR}` reference can mean 1 to Hermes and nothing to LCM-X. Set the value to 2 or more if the model can serve two requests at once, or remove the line; no restart is needed. There, `/lcm rollups rebuild` warns first and builds with `apply`, and no later pass finishes what it leaves open: rebuild by name and in this order, missing days, then `week`, then `month`, each once it is over.
  - With `LCM_ROLLUP_BUILDS_PER_TURN=0` (the default, also used for negative values), a row restaled inside the cooldown after a regular build can get one early retry after compaction. A pass after compaction may request follow-ups for the remaining closed days, weeks and months and for early retries. It does so only while the spend guard has more calls left than twice the larger of the calls spent and `LCM_ROLLUP_BUILDS_PER_PASS`. Follow-up passes make calls only while more than twice that setting's value remains. A first pass that runs out of time before it builds anything is retried once.
  - A positive `LCM_ROLLUP_BUILDS_PER_TURN` requests a pass at the end of each completed turn and replaces the session's allowance for all automatic build starts. With a positive compaction threshold, the turn end withdraws the allowance and skips the pass request when the last prompt size the engine recorded reaches the threshold. That size excludes the turn's final answer and the next user message. If their addition brings the prompt to the threshold, the pause misses that crossing and a rollup model call can run alongside compaction. The per-turn allowance still applies. The recorded size is the prompt size in the last report Hermes made with usage for the session's own conversation. A compaction that Hermes completes (an automatic one, an overflow recovery or a manual `/compress`) clears it until a response with usage is reported, and an attempt that Hermes rejects, for example because it made no progress, leaves it as it was. A switch to another session or conversation or a reset sets it to zero, and a model switch leaves it as it was. A response without usage never raises it: Hermes skips the usage report for such a response unless a compaction verdict is pending, and then the report sets the size to zero. So a provider that never reports usage does not start the pause, except after a switch from a model whose provider did report. A turn that does not reach the turn-end step, such as an interrupted one, leaves the allowance as it was. A session whose turns keep ending with a recorded size at or over the threshold stays paused, and no automatic rollup build starts in this mode; an operator's rebuild still runs.
  - In per-turn mode, every pass can pick up an early retry for a row restaled inside the cooldown after a regular build. Passes request no follow-ups. Work still pending after the session's last turn waits for its next completed turn. A session bind has no allowance of its own. Each process keeps allowances for at most 256 sessions. If the process drops a session's allowance, automatic passes for that session build nothing until its next completed turn. The per-pass and spend limits still apply. The operator's rebuild is exempt from the turn allowance.
  - `LCM_ROLLUP_FROM_FIRST_LEVEL` (unset by default): when unset or invalid, the store decides: a store whose rollup tables this release made builds days from first-level summaries, weeks from days, and months from weeks and edge days; a store that already had the tables keeps the older way. `true` or `false` wins on every store. `/lcm rollups` shows the way and what decided it in `days_built_from`. Do not set `false` on a new store and unset it later: the days built meanwhile hold up their week and month until they are rebuilt by hand.
  - `LCM_ROLLUP_LOOKBACK_DAYS` (default `90`) applies in per-turn mode. Zero or negative values allow unlimited look-back. Catch-up discovers missing closed days and builds eligible periods by most recent end, with day, week, then month on ties.
    The window includes its edge day, today's date minus the look-back. A look-back of 1 covers yesterday, 13 covers the last full week on any weekday, and 61 covers the last full month. If a session can sit idle for days, add that many days to the look-back.
    Weeks and months must lie wholly inside the window and discovered range, with at least one day row and all day rows ready. Coverage is in memory and discovery walks again after restart. Existing day rows can build at any age. The window leaves invalidation and reader requests unrestricted.
    In per-turn mode, automatic maintenance skips building or rebuilding a week or month outside the window or crossing its edge, even if a day rebuild makes it stale. Readers fall back to its days. In a store that counts in local days, such weeks and months are built, too.
    `/lcm rollups rebuild` builds directly at any age. In per-turn mode, automatic passes finish a week or month that the rebuild deferred or did not attempt only if the period lies entirely inside the window. For a period outside the window, run the rebuild for that week or month again once its days are ready, or set the look-back to 0. Where Hermes allows [one compression call at a time](https://github.com/electricsheephq/lcm-x/blob/main/docs/operator-guide.md#rollups-one-compression-call), no automatic pass finishes them.
- `LCM_LEAF_TARGET_RATIO` (default `0.20`), `LCM_LEAF_TARGET_MIN_TOKENS` (default `2000`) and `LCM_LEAF_TARGET_MAX_TOKENS` (default `2000`): leaf summary target `min(MAX, max(MIN, int(source_tokens * RATIO)))`; the first summary call gets twice the target as `max_tokens`. Defaults give a fixed 2,000-token target. Setting only RATIO has no effect while MIN equals MAX and warns; set `LCM_LEAF_TARGET_MAX_TOKENS` above MIN to enable the ratio. A MIN above the default cap also needs MAX, otherwise MIN resets with a warning naming that key (#614, #1138);
- `LCM_DATABASE_PATH`: profile-local SQLite path when the default is unsuitable;
- `LCM_RECORDER_ENABLED` (default `false`, needs Python 3.12 or newer, #2243): opt-in event recorder that writes the engine calls Hermes makes, the message views and the state they read to local files under the profile, for offline replay; `LCM_RECORDER_DIR` (default `<resolved Hermes home>/lcm-recorder/` via `resolve_hermes_home()`, falling back to `~/.hermes/lcm-recorder/` when no host or `HERMES_HOME` is available) sets where and `LCM_RECORDER_MAX_BYTES` (default 20 GiB) caps all recorder writes (events, blobs, snapshots, payload copies, manifests, checkpoints and status) across every recording under `LCM_RECORDER_DIR`. Recording preserves what LCM stores and returns during ordinary calls; KeyboardInterrupt propagates and the recorder logs its own diagnostics. With the flag off nothing is imported or created. The files hold message content. See [docs/recorder.md](https://github.com/electricsheephq/lcm-x/blob/main/docs/recorder.md);
- `LCM_NATIVE_RECOVERY` (default `false`): removed in v0.25.0; ignored if set
- `LCM_SURVIVAL_FIT` (default `true`) and `LCM_SURVIVAL_RESERVE` (default `0.15`): when compaction cannot bring the list under the model window, the oldest whole user turns leave live context (an oversized newest turn is projected; after the provider has rejected a request, or from the second compaction of that turn on that stored no summary over the threshold, finished tool steps of it can leave too, oldest first) so the session survives; rows stay stored and searchable, a WARNING `LCM survival fit applied` is logged, the user is warned once (`LCM_SURVIVAL_FIT_NOTICE=log`, default `chat`, keeps that warning out of the chat) and `/lcm doctor` reports `survival_fit` as history without changing its status. The `lcm_doctor` tool returns that history in its top-level `survival_fit` field (null when no fit is recorded); it is not a health check and does not affect `overall`. `lcm_status.last_survival_fit` describes the latest fit in the current session, or null, including `cause` when recorded; doctor history retains `last_cause`. The reserve is the share of the window kept free;
- `LCM_HOST_MESSAGE_UID` (default `shadow`; `off`, `shadow`, `on`; env only): on a host whose messages carry `message_uid`, record which stored row each uid was bound to in the droppable `host_uid_bindings` table and count agreement with the existing identity matching. `shadow` writes bindings and never skips a row on a uid alone. Right before messages are stored, one whose uid is already bound to a stored row that says literally the same (the forms the host itself makes of a text count as the same: its task list joined behind a message, its own rewrite of a prompt, and a large output that LCM-X or Hermes keeps in a file) is left out, a tool call and its results only together (#1674). LCM-X's own summary block, when it comes back as a user message under the id LCM-X gave it, is left out too. Neither applies while `LCM_IGNORE_MESSAGE_PATTERNS` is set, or while the store still holds replies to messages it ignored. The bindings are also read as evidence: store-complete copy exclusion (#1124), the NULL-stamp audit proof (#1403), the tail-rewind veto for a bound stored row, and tool-segment replay binding. In every mode, an incoming `message_uid` on a row vetoes the stamp-tail rewind. `/lcm doctor` reports `host_uid_*` counts. `off`: no capture, no table writes, no counts, no log line. Under `shadow` and `on`, canonical uid evidence can also exclude a proven hidden re-ingest copy of an assistant message from leaf summary input (the row stays stored and searchable); `off` disables that. `on` is opt-in in this release. It adds byte-proven UID replay recognition, maps live rows to their bound store rows first, removes node-covered live rows when a leaf publishes, excludes UID-proven copies from summariser input, and bounds the cold cursor search. With `on`, a tool result that comes back under the same message id with text equal to Hermes' saved form of the stored image result is kept once. When you edit an earlier message in Hermes' terminal interface, Hermes can give a new tool result the id of an older one. If the new result has exactly the same text, LCM-X keeps it once, as Hermes does. This match applies only to tool results. If Hermes sends back a user message with pictures and changed content under the same id, LCM-X stores it again, as before. Both modes record count-only alias UID-conflict diagnostics. `off` performs no UID/binding reads on this diagnostic path. One read is not gated: bindings stored by an earlier `shadow` run are still read as occurrence proof for NULL-stamp audit copies (#1403) after a switch to `off`. Unknown values behave as `shadow` and warn once. No-op on hosts without uids;
- `FASTEMBED_CACHE_PATH` (fastembed's own variable, not an `LCM_*` key): the model cache the local `fastembed` provider loads from (default: the user cache directory); it may be a shared, read-only cache. A read-only cache must be pre-seeded, because preparation cannot download into it. Bge-small uses one ONNX Runtime intra-op thread; other models use two;
- `LCM_IGNORE_SESSION_PATTERNS` and `LCM_STATELESS_SESSION_PATTERNS`: storage ownership boundaries;
- `LCM_INGEST_LEDGER` (default `shadow`; `off`, `shadow`; env only): write foreground ingest bindings, stamp observations and view vectors in the ingest transaction. On a cold or reconciled start, `shadow` also uses the ledger's occurrence-proven prefix as a cursor candidate. It can only move the cursor forward past rows proven stored or skipped by `LCM_IGNORE_MESSAGE_PATTERNS`, so it can change which incoming rows are stored. Ordinary isolated ledger failures fail open; busy errors still retry the ingest, and a lost owner transaction or savepoint error still rolls it back. `off` disables setup, ledger writes and the candidate, and restores the legacy cursor choice. Unknown values mean `shadow` and warn once per process. Tail drain, delegated children and compaction write no ledger rows at P1b-2b;
- summary/embedding provider settings only after confirming credentials, cost, and data handling; see [docs/embeddings-setup.md, "Install consent, updates and recovery"](https://github.com/electricsheephq/lcm-x/blob/main/docs/embeddings-setup.md#install-consent-updates-and-recovery) for the embedding-dependency recovery note. Known cloud providers receive unfiltered copies by default under the `privacy:off` vector revision. Set `LCM_EMBEDDING_PRIVACY_ENABLED=true` to opt in to experimental filtering with a nonempty list of known patterns. `LCM_SENSITIVE_PATTERNS_ENABLED=true` separately enables irreversible durable redaction (unsupported; do not enable). A change in filter setting requires rebuilding the affected vector identity. `LCM_EMBEDDING_PRIVACY_ENABLED` also governs the query and the candidate snippets that optional cloud rerank (`LCM_RERANK_ENABLED=true`, Voyage only, off by default) sends to Voyage. The privacy transform is off by default, so they are sent unfiltered unless it is `true`.

`LCM_EMBEDDING_QUERY_PREFIX` / `LCM_EMBEDDING_DOCUMENT_PREFIX` default to `""` and apply only to Ollama and OpenAI-compatible embeddings.
Environment values override `lcm.embedding_query_prefix` and `lcm.embedding_document_prefix` in YAML; quote values such as `"search_query: "` to keep whitespace.
The provider announces a 12-hex SHA-256 digest of the JSON pair as an identity suffix; status and doctor show active sides and the digest only.
After a change or removal, restart Hermes. OpenAI-compatible providers with cloud
catch-up enabled register and rebuild automatically. For Ollama or with catch-up
off, run `/lcm embed warmup` and `/lcm embed backfill --apply` with chunk corpus
and consent options as needed.

`/lcm status`, `/lcm map`, `/lcm doctor` and `/lcm help` answer without a setting; in chat apps status and doctor give a short form without folders, chat keys or other chats. `LCM_ENABLE_SLASH_COMMAND=1` unlocks the other `/lcm` commands and the full answers for everybody who may type commands to the agent; `0` takes `/lcm` away. Destructive cleanup apply is separately guarded. Do not unlock mutation surfaces merely to diagnose a problem.

`LCM_SENDER_CAPTURE` is a non-field, profile-aware boolean toggle (default
`true`). Set `LCM_SENDER_CAPTURE=0` to disable pending sender associations;
the nullable sender columns are still added and historical rows are never
backfilled. Capture stores an unverified gateway session principal without
changing stored or delivered text.

`LCM_SQLITE_MMAP_SIZE` sets SQLite mapped-read bytes (default `268435456`,
unchanged). Set `LCM_SQLITE_MMAP_SIZE=0` on SD-card or single-board hosts: a
storage read error on a mapped page kills the process with SIGBUS, while `0`
returns a catchable I/O error. Invalid or negative values use the default with
one WARNING per process. `/lcm doctor` reports effective `sqlite_mmap_bytes`,
including SQLite's cap. Example: `LCM_SQLITE_MMAP_SIZE=0 hermes` after restarting.

Change one tuning variable at a time, then re-check `lcm_status`, context pressure, summary health, latency, and actual answer quality.

The uniform boolean/integer/float environment loader keeps defaults for malformed
values and reports them through `config_source_warnings` in `lcm_status`,
`/lcm status`, and the `lcm_doctor` configuration check. For example,
`LCM_SURVIVAL_FIT=flase` keeps `true`; the warning names the key, shows the raw
value's representation limited to 40 characters, and states the value used.
Empty or whitespace-only values in this loader keep the default without warnings,
except `LCM_EMBEDDINGS_ENABLED`: a blank value there turns embeddings off instead of
keeping the local default.
Range warnings (`LCM_CONTEXT_THRESHOLD`, `LCM_SURVIVAL_RESERVE`, `LCM_LEAF_CHUNK_TOKENS`, `LCM_SUMMARY_TIMEOUT_MS`), choice warnings (`LCM_EMBEDDING_PROVIDER`, `LCM_PREANSWER_EVIDENCE_MODE`, `LCM_EMBEDDING_STORAGE_DTYPE`, `LCM_SURVIVAL_FIT_NOTICE`), and dropped-input warnings (`LCM_EMPTY_LIFECYCLE_GC_MAX_AGE_HOURS`, `LCM_RECALL_ARM_WEIGHTS`, `LCM_MODEL_THRESHOLDS`) use the same channel without changing values or consumer fallbacks.

`LCM_CACHE_FRIENDLY_CONDENSATION_ENABLED`, `LCM_CACHE_FRIENDLY_MIN_DEBT_GROUPS`, and `LCM_LARGE_OUTPUT_TRANSCRIPT_GC_ENABLED` were removed in v0.30.0 (#1246); they are parsed and ignored. Each true flag logs one warning per process; summarized tool rows are no longer rewritten. They add no deprecation entry to `config_source_warnings`, and existing GC placeholders remain readable.

`LCM_DEFERRED_MAINTENANCE_ENABLED` is deprecated in v0.30.0 and will be removed in v0.36.0 (#1246); `LCM_DEFERRED_MAINTENANCE_MAX_PASSES` only applies while it is on. Enabling it adds one `config_source_warnings` entry without changing behavior; false or unset values and direct `LCMConfig(...)` construction add no deprecation warning. These flags are environment-only; their `lcm.*` YAML keys are ignored and shipped presets do not set them.

A setting marked "Removed v0.36.0; ignored" in the table below is still read and changes nothing. The log names it once per process: `LCM_... was removed in v0.36.0 and has no effect`. Take it out of the environment or `config.yaml`.

### Tool exposure

Both native context-engine schemas and plugin-registry registration advertise
13 tools by default. `LCM_ASSERTIONS_ENABLED=true` exposes `lcm_query_state`;
`LCM_ADAPTIVE_RETRIEVAL_ENABLED=true` exposes `lcm_retrieve`;
`LCM_ENTITIES_ENABLED=1` exposes read-only `lcm_memory` and creates the
`entity_memory_v1` family (six tables) on first flag-on open. The tables stay
after the flag is turned off; see the [ADR rollback and forget boundary](https://github.com/electricsheephq/lcm-x/blob/main/docs/entities-adr.md#d11-forget-e2).
Entity scope follows the Hermes profile name, falling back to the resolved home
path. Renaming a profile starts a new entity scope; rekey is a follow-up. Restart after
changing these loaded process flags. `LCM_DISABLED_TOOLS` (comma-separated
names) hides any tool, including a flag-enabled one, and refuses direct calls.
Calls through a cached dormant schema retain the existing disabled response.
The manifest continues to declare all 16 tools.

### Raw-message dates

- `LCM_EVENT_TIME_DATES` (default `true`) controls raw-message date filters in
  `lcm_grep`, `lcm_recall`, and `lcm_load_session`, and the by-day event-time
  checks of `lcm_recent` (which day a message counts for, and the empty-day check). It uses host time when it is on or after January 1, 2000 UTC and
  at most five minutes after storage. Otherwise it uses stored time. Before
  verifying an empty day, `lcm_recent` checks raw messages in the family and
  along up to 256 recorded predecessor hops per family session; rows with a
  different, nonblank conversation ID use stored time. Stores without the
  observed-time index use the session's stored-time index. A fallback that runs
  out of time or an incomplete chain leaves an otherwise empty day uncertain.
  Set `false` to use stored time for the three tools' date filters and to check
  only the current conversation family, by stored time, for by-day coverage.
  With the switch off, the opt-in summary event-time display
  (`LCM_RECALL_SUMMARY_EVENT_TIME`) still shows event times read from host
  observed times, while a time-bounded search uses stored time. So a summary can
  show a day that a search bounded to that day does not return.

### Recall ranking

- `LCM_RECALL_HIDE_COPIES` (default `off`): set `all` to group live marked copies in the agent's own `lcm_recall` under default hits delivery. Populate markers with `/lcm doctor dedupe mark`. Grouping happens after fusion and does not refill an arm's candidate slots. Unknown values use `off`.
- `LCM_RECALL_RECENCY_FLOOR` (float, default `0.5`; YAML `lcm.recall_recency_floor`, nonblank environment wins): lower bound in `0..1` for recall's 30-day half-life multiplier. Missing or zero timestamps receive the floor. Set `1.0` to disable recency decay. Out-of-range, non-numeric, boolean and non-finite values warn and fall back to `0.5`; YAML accepts numbers and the environment accepts numeric strings.
- `LCM_RECALL_GREP_STEMMED` (bool, default `false`; YAML `lcm.recall_grep_stemmed`, environment wins): full-text `lcm_grep` uses the Porter index when ready, with the same plain-index fallback as recall when unavailable or failing. A top-level uppercase `OR` query defaults to relevance ordering; any caller-supplied `sort` is kept. Quoted, lowercase or parenthesized OR text keeps the existing recency default. Semantic and hybrid modes retain their behavior. Omitted options preserve existing answer bytes and tool schemas. FMP accepts `--recall-option recall_recency_floor=1.0 --recall-option recall_grep_stemmed=true` at recall time.
- `LCM_RECALL_GUIDANCE` (default `v1`; YAML `lcm.recall_guidance`, environment takes precedence): `look` keeps the tool descriptions of `v1` and adds one paragraph (about 350 tokens) to LCM-X's section of the system prompt that says when to search the store before writing something; it is left out when `LCM_DISABLED_TOOLS` names `lcm_recall` or `lcm_grep`. Restart Hermes after a change; new sessions then get it. `v2` adds guidance for questions spanning conversations on all three schema paths and advertises `lcm_load_session` anchor parameters. Pass `anchor_store_id` with its owning `session_id`; a foreign anchor returns an error without rows. `before` defaults to 6 and `after` to 12, each clamped to 0..40. Existing role and inclusive stored-write-time filters apply within the window. When `has_more` is true, continue using `after_store_id=next_cursor` without the anchor; otherwise the cursor is null. With `detail="answer_ready"`, hits delivery adds `provenance.answer_ready.sessions_delivered` and `sessions_in_pool` (distinct sessions in the ranked pool plus delivered later-statement children). Compare the counts; when fewer sessions were delivered than are in the pool, call again with `exclude_session_ids` set to the sessions already read. When a hit carries a `session_hint`, use it to read around that hit. Session delivery omits the hits-only provenance instruction. Values are stripped and lowercased; unknown values use `v1`; defaults keep existing output and schemas.
- `LCM_RECALL_MIN_SESSIONS` (int, default `0`; YAML `lcm.recall_min_sessions`, environment wins), clamped 0..10: promote missing sessions into the ranked window without dropping candidates or displacing the FTS anchor. Per-call `min_sessions` overrides the key in either guidance mode; null or unparseable values fall back to it. Guidance v2 advertises the argument. `provenance.session_floor` reports requested, achieved, promoted and final delivered session counts; fitting may reduce delivery. Proactive recall, pre-answer and evidence retrieval pin it off.
- `LCM_RECALL_SESSION_HINTS` (bool, default `false`; YAML `lcm.recall_session_hints`, environment takes precedence): adds `session_hint` to answer-ready hits and summary leads, for example `lcm_load_session(session_id='session-a', anchor_store_id=42)`. Uses the anchor row's own session ID, including summary source rows, so summary rollover does not break the call. Missing source rows or failed hint reads omit only the affected hint. Independent of guidance version. Both settings affect model-called recall only; proactive recall, pre-answer retrieval and evidence wrappers keep their existing behavior. Agentic FMP runs set these keys through `--recall-option`, because that bench constructs config explicitly and ignores the environment.

- `LCM_RECALL_ARM_WEIGHTS` (default `fts=0.5,summary=1.0,chunk=1.0`): per-arm RRF weights for `lcm_recall`; see [docs/retrieval-tools.md](https://github.com/electricsheephq/lcm-x/blob/main/docs/retrieval-tools.md).
- `LCM_RECALL_ADJACENT_REPLY` (bool, default `false`; YAML `lcm.recall_adjacent_reply`, environment takes precedence): opt in to up to three next-row replies after the rank-1 raw hit and top-three question hits. Same session/conversation only, from the other role (user ↔ assistant), never older than the source by event time; skip tool, tool-call, empty and subagent replies; runs before the FTS anchor. Keeps the hit limit and candidate pool; citation, session-density and character caps remain. Internal recall and session delivery skip it. Failed reads/deadline discard the step with `provenance.adjacent_reply_unavailable`; successful moves appear in `provenance.adjacent_reply`. Not a tool argument.
- `recall_snippet_window_hits` (env `LCM_RECALL_SNIPPET_WINDOW_HITS`, YAML `lcm.recall_snippet_window_hits`) is off by default (`0`). Set N (clamped to 25) to give the first N selected message-excerpt hits in `detail="snippets"`, from chunk (vector) or keyword search, windows of up to 2,400 characters centred on the matched chunk, else the keyword match, else the query match; shorter messages come back whole. Each window carries `snippet_window` offsets, lengths and truncation metadata. Summary hits, adjacent replies and hits without hydrated content keep their existing snippets. Ranking and selection are unchanged. Larger snippets can mean fewer hits fit under `response_char_cap`; the response then sets `response_cap_truncated: true`. A skipped window read keeps the original snippets and reports `snippet_window_skipped` (`deadline` or `read_error`). Proactive recall ignores this setting. `answer_ready` and `delivery_unit="session"` are unchanged. Invalid values (including bools and negatives) warn and use `0`; environment overrides YAML.
- `LCM_RECALL_LATER_STATEMENTS` (integer, default `0`; YAML `lcm.recall_later_statements`, environment takes precedence): after final selection, place one later lexical match after each of the first N eligible message hits (chronological with time ordering). Values clamp to 5; invalid/negative values warn and use 0. Bounded FTS, same scope/exclusions, strictly later observed time (write-time fallback only when both observations are absent), never beyond the call’s wall clock. Normalized copies are skipped. Children need an exact ref unseen by the caller in delta mode and a citable ref in reference-strict mode. They ship with their source, bypass the per-session limit, and in a full window displace the last plain hit to the undelivered tail, never a linked source, another child, or the FTS-anchored hit. Each child hydrates around its own match with its own allowance; the expanded count can exceed the expanded-hit limit. `response_char_cap` still applies. Links are `later_statement_of` and `has_later_statements` (store IDs); provenance reports requested/searched/found/delivered/displaced/ms, with `later_statements_unavailable` on deadline/read errors. Read-only, no claim of replacement; internal recall and session delivery skip it. Not a tool argument; default output and schemas are unchanged.

- `recall_extra_entries` (env `LCM_RECALL_EXTRA_ENTRIES`, YAML `lcm.recall_extra_entries`; environment overrides YAML) is off by default (`0`). The value is a cap (clamped to 25); a call appends at most min(cap, floor(L/2)) extras from ranks L+1.. in snippets-only hits delivery, where L is the call's delivered limit (`limit` clamped to 25): at cap 25, L=20 → 10 extras and L=25 → 12. Extras are not counted in `total_results`; the candidate pool and rerank window are still sized from L. Each extra has exactly `kind`, `store_id`, `session_id`, `event_time`, `window` (up to 300 characters centred like snippet windows), and `extra=true`; `event_time` is the row's own host time, or null for summaries, missing rows and rows whose time was carried from a neighbour; summaries and missing rows use their own snippet. Duplicates of full hits (including `duplicate_store_ids`) or earlier extras are skipped without refill. Full hits and existing envelope fields stay unchanged; extras are dropped from the end to fit the response cap. A skipped read reports `extra_entries_skipped` (`deadline` or `read_error`). Response-cap truncation of full hits or exhausted ranking gives no extras or reason flag. Internal recall, `answer_ready` and session delivery ignore it. Invalid values warn and use `0`.
- `LCM_RECALL_FTS_ANCHOR` (default `true`, #950): with two or more arms, keeps the full-text arm's best match inside the `lcm_recall` ranked window when fusion pushed it out (at most one session displaced). The hit keeps its own score; `provenance.fts_anchor = {fired, position, delivered}` reports the move and whether the anchored hit is in the returned hits after `answer_ready` selection and the response cap (`delivered` is `null` when the anchor did not fire). Embeddings-off output is unchanged, and an `fts` weight of `0` turns it off. It is inert for `limit` below `4` (displacing one of three or fewer hits costs more than it gains; frozen in #950), and proactive recall does not use it. Set `false` to restore the previous order. Managed (evaOS fleet) profiles can set it only after a provisioning release adds it to the environment allowlist.

### Summary circuit

Each summary route (the summary model and each fallback model) has its own circuit. A route whose circuit is open is skipped until its cooldown ends. While every route is refused, a compaction that is not a forced overflow recovery writes no further leaf and no condensed node and keeps the remaining rows for a later pass (#628); a leaf whose own level 1 and level 2 results were rejected is not stored either while the survival fit can rescue the request, unless its level 3 cut is the whole source (#652); a forced overflow recovery, and a host whose model window is unknown or whose survival fit is off, still fall back to deterministic truncation. An accepted summary resets the route's counts.

For this ownership refusal, `/lcm status` shows `last_compression_failure_reason: session_owned_by_other_window`
and the reason text. `/lcm doctor` shows that text as a `compaction:` observation. The warning carries
`failure=publication_invariant_conflict`. Keep only one window compacting a session until #2938 is fixed (#1250).

A 400 or 404 saying the route cannot serve its model (unknown model, model not found, does not exist, not supported) is a configuration error (#682): it opens the route on the first failure and logs one WARNING per episode naming the provider and model the host used and whether LCM-X sent a model; a successful summary ends the episode. The fix is in the profile's `config.yaml`, not an LCM key: set `auxiliary.compression.provider` and `auxiliary.compression.model` together, or a consistent `model.provider` / `model.default` pair. `lcm_status.summary_route` shows `state` (`open`/`closed`), `seconds_left`, `last_error_class`, `provider` and `model`.

- `LCM_SUMMARY_CIRCUIT_BREAKER_FAILURE_THRESHOLD` (default `2`): provider failures (a call that raises or times out) before the route is refused;
- `LCM_SUMMARY_CIRCUIT_BREAKER_REJECTION_THRESHOLD` (default `6`, #630): results rejected for their content (empty, reasoning-only, integrity contract violated, not shorter than the source) before the route is refused;
- `LCM_SUMMARY_CIRCUIT_BREAKER_COOLDOWN_SECONDS` (default `300`): seconds an open route is refused before a retry is allowed;
- `LCM_SUMMARY_TIMEOUT_MS` (default `120000`, the host's own compression default; when unset, Hermes `auxiliary.compression.timeout` applies if configured): how long one summary call may run before it counts as a failure. The foreground time budget can cut a call shorter. While neither is set, a day rollup gets 300 seconds a call and a week or month rollup 600. For this, exactly 120 in the Hermes profile counts as not set, because older Hermes versions saved their default there; `LCM_SUMMARY_TIMEOUT_MS=120000` gives them 120 seconds.
- `LCM_SHUTDOWN_COMPACTION_WAIT_S` (default `10.0`; env only, for example `LCM_SHUTDOWN_COMPACTION_WAIT_S=0.2`): a finite nonnegative float bounding the compaction drain after shutdown acquires its existing unbounded lifecycle lease. Values above `86400` are capped at `86400`; invalid values use `10.0`. Once shutdown starts, new compactions return the host messages unchanged and active passes stop at write checkpoints. On timeout one WARNING is logged and connections remain open; call shutdown again after the active pass exits to close them.
- `LCM_FOREGROUND_SOFT_SECONDS` (default `60`; `0` = none) and `LCM_FOREGROUND_HARD_SECONDS` (default `120`; `0` or invalid = `120`) (#605): one time budget for a threshold sweep, counted from `compress()` entry. The progress call (a condensation when the summary frontier is over its target, else the first leaf) is tried while 15 s of usable time is left before the hard bound less a finalize reserve; after a stored leaf or condensed node a call starts only if its route's recent duration says it ends, with the reserve, by the hard bound and by the soft target (stop reason `soft_target_reached`). Each call's timeout is at most the usable time left. Such a condensation leaves the first leaf the route's usual time, and the soft target does not stop that leaf, its retries or its fallback models (#2955): the pass takes one summary longer, retries included, within the hard bound. With `LCM_EXTRACTION_ENABLED` it still does, because the extraction call would have no time left. Where the last condensation did not fit into the rest, the two take turns: the leaf goes first, and the condensation gets a whole pass when less than a full leaf is waiting or half a leaf would be enough. After five passes without it, it is tried beside the leaf again (#3450). A call that is cut before that usual time does not count as a hang. If single calls regularly need more than a minute, set the hard bound a little above twice the slowest one: then both run in one pass. With `LCM_EXTRACTION_ENABLED`, raise the soft target as well. A step already running is not interrupted, so a compaction can end past the hard bound: read the INFO line `LCM compaction stop:` for the seconds. On `reason=error`, a trailing `failure=` field names the known cause as one token, such as `publication_invariant_conflict` or `exception:RuntimeError` (#1180). A call cut by the budget does not count against the route's circuit, and a compaction takes one spend-guard slot; rollups use their own guard. The budget covers the sweep-off, manual `/compress`, forced overflow and recovery paths too (manual and forced use the hard bound only), and a leaf or condensation source within `LCM_L3_TRUNCATE_TOKENS` is written whole as level 3 with no call. The host idle limit, read from the profile's Hermes `config.yaml` as Hermes resolves it (a missing or unreadable `compression.context_timeout_seconds` keeps the enabled Hermes default; an enabled limit is raised to at least the greater of `auxiliary.compression.timeout` and 300 s, and a NaN auxiliary value raises nothing; zero or negative disables it; with a missing or unreadable profile `config.yaml`, an infinite limit (unquoted `.inf`, `+.inf`, `-.inf`, `.Inf`, `+.Inf`, `-.Inf`, `.INF`, `+.INF`, or `-.INF` across all YAML loaders; quoted values such as `".inf"` remain strings) or a NaN one (unquoted `.nan`/`.NaN`/`.NAN`), LCM-X keeps its own bound), caps the hard bound at that limit minus the greater of 30 s and 10% (never below half the limit), and the soft target at the hard bound; the source is recorded as `hermes_context_timeout_seconds`. The same cap applies to the depth-target catch-up window. On an identified automatic pre-API pass whose ingest reaches the deadline, the pass reports `deadline_yield` and takes the ordinary no-leaf exit (no summary call starts, and it returns the list an ordinary pass returns), keeps what ingest committed and arms neither time-budget hold; the next pass continues from there.

A published retained-occurrence escape logs one WARNING per pass naming the stored rows and the host/store order mismatch (#1162). The stop line adds `escaped=store_id:<id>,role:<role>,kind:<shown|mapped>,n:<count>` for published escapes only. The host copies stay live and the source rows stay stored; a failed summary emits neither this WARNING nor the token.

- `LCM_HOST_ROW_RECOVERY_ENABLED` (default `false`): off by default because of two known issues: live-child recovery duplicates (#2624) and task-list user-row loss during catch-up reconciliation (#2042); `true` enables background host-row recovery under a strict durable proof, recent unended failed-turn catch-up, and the ingest guard together; unproven children store nothing;
- `LCM_LARGE_OUTPUT_EXTERNALIZATION_ENABLED` (default `true` from v0.27.0): a large tool result or inline media payload is stored as a payload file under the Hermes home and its row holds an `[Externalized payload: ...]` reference; `lcm_expand(externalized_ref=...)` returns the original bytes; `false` opts out;
- `LCM_LARGE_OUTPUT_ACTIVE_REPLAY_STUBBING_ENABLED` (default `true` from v0.27.0): ingest durably externalizes a large tool result, per the two thresholds below; below-threshold size-only host adoption waits for a real compression boundary; needs externalization on; `false` opts out;
- `LCM_LARGE_OUTPUT_ACTIVE_REPLAY_STUB_THRESHOLD_TOKENS` (default `10000`) and `LCM_LARGE_OUTPUT_ACTIVE_REPLAY_STUB_AGED_THRESHOLD_TOKENS` (default `2000`; `0` = the first-sight value, never above it) (#671): with `LCM_LARGE_OUTPUT_EXTERNALIZATION_ENABLED` and `LCM_LARGE_OUTPUT_ACTIVE_REPLAY_STUBBING_ENABLED` both on (the default from v0.27.0), a new tool result over the first value is replaced by its externalized-ref stub at ingest, and at a compaction a tool result outside the fresh tail is stubbed from the aged value. The stub keeps the call row; `lcm_expand(externalized_ref=...)` returns the original. An automatic compaction at or over the threshold first tries these free cuts without a model call and returns them when the host-measured list is at or under min(threshold - leaf chunk, 0.95 x threshold): stop reason `stub_first_exit` (partial; `lcm_status` `last_stub_first_exit`, the doctor, the `LCM compaction stop:` line); the rows no leaf summarised stay stored as backlog.
- Durable ingest and host adoption are separate: if both original and replay estimates stay below the compaction threshold, a size-only replay change waits for the next threshold, overflow or independently required maintenance boundary. The host may keep carrying the original payload until then. Quarantine, ignore and sensitive-redaction cleanup still request immediate adoption; direct `compress()` callers still receive the cleaned replay.
- `LCM_STUB_FIRST_EXIT_TARGET_RATIO` (default `0`; env only): lowers the stub-first exit's target to min(threshold - leaf chunk, 0.95 x threshold, int(ratio x threshold)); cuts over it take the leaf path. `0` keeps the built-in target; a negative value, a value over `1` or a non-number keeps it with a config warning. The applied target is the one in `last_stub_first_exit` and on the stop line. Use it on a large window where an exit leaves a long live list (with a 750,000-token threshold, `0.2` exits only at 150,000 tokens or under); the share follows the active model's threshold.
- `LCM_SUMMARY_PROMPT_VERSION` (default `1`; env only): `1` keeps the original summariser prompts and 2x output ceiling; `2` opts in to the v2 prompts (six fixed headings, focus directives in the trusted policy, topic label tagged in the transcript message) and a 3x ceiling. Opt-in `3` uses version `1` with three rules when summaries are merged into a condensed node (leaves and rollups keep version `1` unchanged: a rollup is summarised at depth 0, like a leaf): keep each name with its value, keep different names separate and use the newer value for the same name, and omit whole pairs only when needed and list their names on the closing line. The merge prompt has been measured only on synthetic conversations with a stand-in model; its tighter retry has not been measured. Versions `4` and `5` keep the 2× ceiling and record rules and requests as dated events. Version `5` adds terse wording, sender-origin guidance with input stamps, a rule's end when the source states or implies one, and log-only counts of dates without a source. Each uses its own merge contract for temporal rollups and version `1` prompts for level-3 repair. Both paths omit stamps and policy context. Unsupported values fall back to `1` with a config warning. (#646)
- `LCM_SUMMARY_INPUT_STAMPS` (default `false`; env only): adds stored row IDs and times to leaf input and the current date and time to leaf and merge prompt policy. A tilde marks save time. Versions `4` and `5` warn when stamps are off because the summariser is missing the current date. Each provider call marks real leaf labels with a fresh code. LCM-X also quotes body lines that match a label pattern. A merged message shows every source ID joined by `+` and the earliest usable time. If the earliest and latest usable times are at least one minute apart, the stamp shows both. The version `5` date audit reads only `YYYY-MM-DD` dates in a reply. Its unsourced-date count excludes today and dates within one day of the node's time window. LCM-X ignores YAML entries for this setting and reports a warning in `/lcm status`.
- `LCM_SUMMARY_SENDER_PLATFORMS` (default `telegram,discord,whatsapp,whatsapp_cloud,slack,signal,mattermost,matrix,sms,dingtalk,feishu,wecom,weixin,bluebubbles,qqbot,yuanbao,desktop,local`): comma-separated sender platforms, lowercased on load. Also `lcm.summary_sender_platforms` in config.yaml. The environment takes precedence. With version `5` and input stamps, sender tags appear only when LCM-X finds sender evidence for the conversation. A tag is `USER(SENDER RECORDED)` when every covered user row has a recorded sender from a listed platform, and `USER(NO SENDER)` otherwise. Empty or invalid values warn and keep the default. Including `*` allows every platform. A recorded sender identifies the account the host named, and establishing who typed the line requires separate evidence.
- `LCM_SUMMARY_COVERAGE_LINE` (default `false`; env only): adds a first line with the time and ID ranges of the stored messages a new leaf or condensed summary covers. Enabling this leaves existing summaries as written until a later level-3 repair recomputes the line of a node it repairs. A leaf stored whole preserves source lines that match the generated format. LCM-X ignores YAML entries for this setting and reports a warning in `/lcm status`.
- `LCM_SUMMARY_COVERAGE_LINE_LEGACY` (default `false`; env only): shows the time and ID range in the prompt for a summary that lacks a `Covers:` line. LCM-X derives it from the stored source rows in `LCM_SUMMARY_TIME_ZONE` and caches it in metadata. Stored summary text stays as written. LCM-X ignores YAML entries for this setting and reports a warning in `/lcm status`.
- `LCM_SUMMARY_CITATION_DATES` (default `false`; env only): in a new summary that covers more than one local day, writes the day beside a cited message number as in `(#12 on 12-04)`, with `~` for a save time, when the line shows no date such as `12-04` or `12/04`. LCM-X leaves message numbers between backticks or in fenced code blocks as written. It needs `LCM_SUMMARY_COVERAGE_LINE=true`, `LCM_SUMMARY_INPUT_STAMPS=true` and prompt version `4` or `5`. Existing summaries keep their text. LCM-X ignores YAML entries for this setting and reports a warning in `/lcm status`.
- `LCM_SUMMARY_TIME_ZONE` (default `UTC`; env only): IANA display zone for stamps, the policy date and coverage lines, for example `Asia/Tokyo`. An unknown or unavailable zone falls back to UTC with a config warning. LCM-X ignores YAML entries for this setting and reports a warning in `/lcm status`. It is also the first source of a new store's own time zone, and with `LCM_LOCAL_DAYS=true` it sets the days of any store; a change of days rebuilds the rollups.
- `LCM_RECENT_OTHER_CHATS` (default `true`; env only): `lcm_recent` also brings the text of the other local chats of the period at the computer, and of the earlier sessions of the same conversation elsewhere. `false`: it reads the running chat only, as before. Whose chats count is in `recall-tools.md`.
- `LCM_LOCAL_DAYS` (default: by store; env only): Unset, a store that Hermes opens empty and with rollups on, with this release or a later one, counts in its own time zone, and every other store counts in UTC days. The own zone is noted at that first opening: `LCM_SUMMARY_TIME_ZONE`, else `timezone` in Hermes' `config.yaml`, else the machine's zone, else UTC. To change it, set `timezone` in Hermes and restart everything of Hermes that runs, the gateway too (a gateway that was started with another `timezone` can hand the old one to its cron jobs, and each of them then moves the store back). Each move costs about one model call for each period with content. `/lcm rollups` shows the zone and its source. `false` means UTC days on every store. With `true`, the days, weeks and months of the rollups and of `lcm_recent` are those of `LCM_SUMMARY_TIME_ZONE` instead of UTC, and `lcm_recent` names the zone in `time_zone`. The store notes the zone its rollups were built for. After a change of zone, or of this setting, the next maintenance pass marks every rollup stale and rebuilds them (except where Hermes allows [one compression call at a time](https://github.com/electricsheephq/lcm-x/blob/main/docs/operator-guide.md#rollups-one-compression-call)), about one model call for each period with content; until then `lcm_recent` answers from summaries. One store has one zone.

For agents that read untrusted content, consider keeping prompt version `5` off.
Version `5` lowers the chance that a summary reports text from tools, files or other agents as a
person's instruction. It can still happen. Quoting label-like text and adding a per-call code to
real labels are safeguards. A replay found no measured gain from the code over the version `5` rules
alone. If the stamped text cannot be coded, the summariser gets the labels without the code.
A leaf stored whole has no per-call code.

## Generated scalar environment reference

> **Unsupported/experimental: not maintained; do not enable.** Durable sensitive-pattern redaction (`LCM_SENSITIVE_PATTERNS_ENABLED`) stays off by default. It is no longer maintained, and a bug that occurs only with it enabled is not fixed. The cloud embedding privacy filter (`LCM_EMBEDDING_PRIVACY_ENABLED`) is a separate setting, and this note does not cover it. If you already enabled it, set it to `false`; rows it already redacted stay redacted, and new content is then stored without redaction.

Regenerate this table with the [reference generator](https://github.com/electricsheephq/lcm-x/blob/main/scripts/gen_config_reference.py) from the
checkout root. It lists every scalar registry entry using the declared constructor
default, without reading the environment, credentials, or host configuration.
`""` is an empty string and `null` means unset. Unset resolves to off for
`LCM_EMBEDDING_PRIVACY_ENABLED`; for `LCM_ROLLUP_FROM_FIRST_LEVEL` the store then
decides, as described above. Empty model/path defaults resolve at runtime.
`LCM_CONTEXT_THRESHOLD` and `LCM_SUMMARY_TIMEOUT_MS` can inherit host settings as
described above. Some defaults are sentinels: `LCM_FOREGROUND_HARD_SECONDS` `0` means 120 s,
`LCM_PREANSWER_EVIDENCE_MODE` `""` means `legacy_selective` when pre-answer evidence is on,
`LCM_EMBEDDING_STORE_DIM` `0` means the provider's full dimension, and `LCM_MAX_ASSEMBLY_TOKENS`
and `LCM_RESERVE_TOKENS_FLOOR` `0` mean no cap. The type is the environment parser type, so the privacy boolean
can still have an unset default.

Ranges and nonempty choices are the loader's diagnostic metadata; consumers keep
their existing clamping, fallback, and normalization rules. `—` means no metadata
in that column, not that every input is valid or that a removed option is active.
`LCM_NATIVE_RECOVERY` was removed in v0.25.0; it is parsed and ignored.
The operator guide and the prose above explain behavior and coupled settings.
The deprecation release describes deferred maintenance; enabling it still warns
without changing its behavior until removal.

<!-- BEGIN GENERATED CONFIG REFERENCE -->
| Environment key | Type | Default | Diagnostic range / choices | Deprecation |
| --- | --- | --- | --- | --- |
| `LCM_FRESH_TAIL_COUNT` | `int` | `24` | — | — |
| `LCM_FRESH_TAIL_MAX_TOKENS` | `int` | `24000` | — | — |
| `LCM_FRESH_TAIL_PRESSURE_YIELD_ENABLED` | `bool` | `true` | — | — |
| `LCM_FRESH_TAIL_PRESSURE_YIELD_MIN_OBSERVATIONS` | `int` | `3` | — | — |
| `LCM_LEAF_CHUNK_TOKENS` | `int` | `24000` | `>= 1` | — |
| `LCM_LEAF_TARGET_RATIO` | `float` | `0.2` | — | — |
| `LCM_LEAF_TARGET_MIN_TOKENS` | `int` | `2000` | — | — |
| `LCM_LEAF_TARGET_MAX_TOKENS` | `int` | `2000` | — | — |
| `LCM_CONTEXT_THRESHOLD` | `float` | `0.75` | `> 0.0`, `<= 1.0` | — |
| `LCM_INCREMENTAL_MAX_DEPTH` | `int` | `3` | — | — |
| `LCM_CONDENSATION_FANIN` | `int` | `4` | — | — |
| `LCM_DYNAMIC_LEAF_CHUNK_ENABLED` | `bool` | `false` | — | — |
| `LCM_DYNAMIC_LEAF_CHUNK_MAX` | `int` | `40000` | — | — |
| `LCM_CACHE_FRIENDLY_CONDENSATION_ENABLED` | `bool` | `false` | — | — |
| `LCM_CACHE_FRIENDLY_MIN_DEBT_GROUPS` | `int` | `2` | — | — |
| `LCM_DEFERRED_MAINTENANCE_ENABLED` | `bool` | `false` | — | Deprecated v0.30.0; removed v0.36.0 |
| `LCM_DEFERRED_MAINTENANCE_MAX_PASSES` | `int` | `4` | — | — |
| `LCM_CRITICAL_BUDGET_PRESSURE_RATIO` | `float` | `0.0` | — | — |
| `LCM_THRESHOLD_FULL_SWEEP_ENABLED` | `bool` | `true` | — | — |
| `LCM_SUMMARY_PREFIX_TARGET_TOKENS` | `int` | `0` | — | — |
| `LCM_FOREGROUND_SOFT_SECONDS` | `float` | `60.0` | — | — |
| `LCM_FOREGROUND_HARD_SECONDS` | `float` | `0.0` | — | — |
| `LCM_L2_BUDGET_RATIO` | `float` | `0.5` | — | — |
| `LCM_L3_TRUNCATE_TOKENS` | `int` | `512` | — | — |
| `LCM_MAX_ASSEMBLY_TOKENS` | `int` | `0` | — | — |
| `LCM_RESERVE_TOKENS_FLOOR` | `int` | `0` | — | — |
| `LCM_CUSTOM_INSTRUCTIONS` | `str` | `""` | — | — |
| `LCM_SUMMARY_PROMPT_VERSION` | `int` | `1` | — | — |
| `LCM_SUMMARY_INPUT_STAMPS` | `bool` | `false` | — | — |
| `LCM_SUMMARY_COVERAGE_LINE` | `bool` | `false` | — | — |
| `LCM_SUMMARY_COVERAGE_LINE_LEGACY` | `bool` | `false` | — | — |
| `LCM_SUMMARY_CITATION_DATES` | `bool` | `false` | — | — |
| `LCM_SUMMARY_TIME_ZONE` | `str` | `"UTC"` | — | — |
| `LCM_SUMMARY_SENDER_PLATFORMS` | `str` | `"telegram,discord,whatsapp,whatsapp_cloud,slack,signal,mattermost,matrix,sms,dingtalk,feishu,wecom,weixin,bluebubbles,qqbot,yuanbao,desktop,local"` | — | — |
| `LCM_EXTRACTION_ENABLED` | `bool` | `false` | — | — |
| `LCM_EXTRACTION_MODEL` | `str` | `""` | — | — |
| `LCM_EXTRACTION_OUTPUT_PATH` | `str` | `""` | — | — |
| `LCM_ENTITIES_ENABLED` | `bool` | `false` | — | — |
| `LCM_ASSERTIONS_ENABLED` | `bool` | `false` | — | — |
| `LCM_QUERY_VIEWS_ENABLED` | `bool` | `false` | — | — |
| `LCM_ADAPTIVE_RETRIEVAL_ENABLED` | `bool` | `false` | — | — |
| `LCM_ASSERTION_EXTRACTION_ENABLED` | `bool` | `false` | — | — |
| `LCM_ASSERTION_EXTRACTION_MODEL` | `str` | `""` | — | — |
| `LCM_ASSERTION_EXTRACTION_MAX_SOURCES_PER_PASS` | `int` | `4` | — | — |
| `LCM_ASSERTION_EXTRACTION_TIMEOUT_SECONDS` | `float` | `30.0` | — | — |
| `LCM_SENSITIVE_PATTERNS_ENABLED` | `bool` | `false` | — | — |
| `LCM_EMBEDDING_PRIVACY_ENABLED` | `bool` | `null` | — | — |
| `LCM_LARGE_OUTPUT_EXTERNALIZATION_ENABLED` | `bool` | `true` | — | — |
| `LCM_HOST_ROW_RECOVERY_ENABLED` | `bool` | `false` | — | — |
| `LCM_LARGE_OUTPUT_EXTERNALIZATION_THRESHOLD_CHARS` | `int` | `12000` | — | — |
| `LCM_LARGE_OUTPUT_EXTERNALIZATION_PATH` | `str` | `""` | — | — |
| `LCM_LARGE_OUTPUT_ACTIVE_REPLAY_STUBBING_ENABLED` | `bool` | `true` | — | — |
| `LCM_LARGE_OUTPUT_ACTIVE_REPLAY_STUB_THRESHOLD_TOKENS` | `int` | `10000` | — | — |
| `LCM_LARGE_OUTPUT_ACTIVE_REPLAY_STUB_AGED_THRESHOLD_TOKENS` | `int` | `2000` | — | — |
| `LCM_LARGE_OUTPUT_TRANSCRIPT_GC_ENABLED` | `bool` | `false` | — | — |
| `LCM_STUB_FIRST_EXIT_TARGET_RATIO` | `float` | `0.0` | — | — |
| `LCM_DEPTH_TARGET_RATIO` | `float` | `0.0` | — | — |
| `LCM_SUMMARY_PREFIX_TARGET_RATIO` | `float` | `0.0` | — | — |
| `LCM_SUMMARY_MODEL` | `str` | `""` | — | — |
| `LCM_NATIVE_RECOVERY` | `bool` | `false` | — | — |
| `LCM_SURVIVAL_FIT` | `bool` | `true` | — | — |
| `LCM_SURVIVAL_FIT_NOTICE` | `str` | `"chat"` | `"chat"`, `"log"` | — |
| `LCM_SURVIVAL_RESERVE` | `float` | `0.15` | `>= 0.0`, `<= 0.9` | — |
| `LCM_TURN_START_DEFER_CEILING` | `float` | `0.0` | — | — |
| `LCM_SUMMARY_CIRCUIT_BREAKER_FAILURE_THRESHOLD` | `int` | `2` | — | — |
| `LCM_SUMMARY_CIRCUIT_BREAKER_COOLDOWN_SECONDS` | `int` | `300` | — | — |
| `LCM_SUMMARY_CIRCUIT_BREAKER_REJECTION_THRESHOLD` | `int` | `6` | — | — |
| `LCM_SUMMARY_SPEND_MAX_CALLS` | `int` | `24` | — | — |
| `LCM_SUMMARY_SPEND_WINDOW_SECONDS` | `float` | `600.0` | — | — |
| `LCM_SUMMARY_SPEND_BACKOFF_SECONDS` | `float` | `1800.0` | — | — |
| `LCM_EXPANSION_MODEL` | `str` | `""` | — | — |
| `LCM_EXPANSION_CONTEXT_TOKENS` | `int` | `32000` | — | — |
| `LCM_SUMMARY_TIMEOUT_MS` | `int` | `120000` | `> 0` | — |
| `LCM_EXPANSION_TIMEOUT_MS` | `int` | `120000` | — | — |
| `LCM_DATABASE_PATH` | `str` | `""` | — | — |
| `LCM_ALLOW_SHARED_DATABASE` | `bool` | `false` | — | — |
| `LCM_EMBEDDINGS_ENABLED` | `bool` | `true` | — | — |
| `LCM_RERANK_ENABLED` | `bool` | `false` | — | — |
| `LCM_RERANK_MODEL` | `str` | `"rerank-2.5-lite"` | — | — |
| `LCM_RERANK_WINDOW_LIMIT` | `int` | `0` | — | — |
| `LCM_RERANK_MARGIN` | `float` | `0.0` | — | — |
| `LCM_RECALL_SCAN_ROWS` | `int` | `25000` | — | — |
| `LCM_RECALL_SCAN_MAX_ROWS` | `int` | `0` | — | — |
| `LCM_RECALL_SCAN_BUDGET_S` | `float` | `0.0` | — | — |
| `LCM_RECALL_REFERENCE_STRICT` | `bool` | `true` | — | — |
| `LCM_RECALL_DELIVERY_UNIT` | `str` | `"hits"` | `"hits"`, `"session"` | — |
| `LCM_RECALL_DELIVERY_ORDER` | `str` | `"score"` | `"score"`, `"time"` | — |
| `LCM_RECALL_HIDE_COPIES` | `str` | `"off"` | `"off"`, `"all"` | — |
| `LCM_RECALL_SUMMARY_EVENT_TIME` | `bool` | `false` | — | — |
| `LCM_RECALL_ADJACENT_REPLY` | `bool` | `false` | — | — |
| `LCM_RECALL_SNIPPET_WINDOW_HITS` | `int` | `0` | — | — |
| `LCM_RECALL_EXTRA_ENTRIES` | `int` | `0` | — | — |
| `LCM_RECALL_LATER_STATEMENTS` | `int` | `0` | — | — |
| `LCM_RECALL_MIN_SESSIONS` | `int` | `0` | — | — |
| `LCM_RECALL_SESSION_HINTS` | `bool` | `false` | — | — |
| `LCM_RECALL_GUIDANCE` | `str` | `"v1"` | — | — |
| `LCM_RECALL_FTS_ANCHOR` | `bool` | `true` | — | — |
| `LCM_RECALL_RECENCY_FLOOR` | `float` | `0.5` | — | — |
| `LCM_RECALL_GREP_STEMMED` | `bool` | `false` | — | — |
| `LCM_PROACTIVE_RECALL_ENABLED` | `bool` | `false` | — | — |
| `LCM_PROACTIVE_RECALL_MIN_SCORE` | `float` | `0.01` | — | — |
| `LCM_PROACTIVE_RECALL_BUDGET_TOKENS` | `int` | `500` | — | — |
| `LCM_PROACTIVE_RECALL_PROVIDER` | `str` | `""` | — | — |
| `LCM_PREANSWER_EVIDENCE_ENABLED` | `bool` | `false` | — | — |
| `LCM_PREANSWER_EVIDENCE_MODE` | `str` | `""` | `"off"`, `"legacy_selective"`, `"requirements_v1"` | — |
| `LCM_SELECTIVE_COMPILER_ENABLED` | `bool` | `false` | — | — |
| `LCM_SELECTIVE_COMPILER_MODEL` | `str` | `""` | — | — |
| `LCM_EMBEDDING_BOUNDED_SCAN_ROWS` | `int` | `2000` | — | — |
| `LCM_EMBEDDING_STORAGE_DTYPE` | `str` | `"float32"` | `"float32"`, `"int8"` | — |
| `LCM_EMBEDDING_STORE_DIM` | `int` | `0` | — | — |
| `LCM_EMBEDDING_BINARY_PRESCREEN` | `bool` | `false` | — | — |
| `LCM_KNN_PRESCREEN_MULTIPLIER` | `int` | `4` | — | — |
| `LCM_EMBEDDING_PROVIDER` | `str` | `"fastembed"` | `"voyage"`, `"voyageai"`, `"ollama"`, `"fastembed"`, `"fast-embed"`, `"openai-compatible"`, `"openai"`, `"siliconflow"` | — |
| `LCM_EMBEDDING_MODEL` | `str` | `""` | — | — |
| `LCM_EMBEDDING_QUERY_PREFIX` | `str` | `""` | — | — |
| `LCM_EMBEDDING_DOCUMENT_PREFIX` | `str` | `""` | — | — |
| `LCM_EMBED_CONTENT_POLICY` | `str` | `"conversational"` | — | — |
| `LCM_OLLAMA_BASE_URL` | `str` | `"http://127.0.0.1:11434"` | — | — |
| `LCM_EMBEDDING_BASE_URL` | `str` | `""` | — | — |
| `LCM_EMBEDDING_API_KEY_ENV` | `str` | `"LCM_EMBEDDING_API_KEY"` | — | — |
| `LCM_EMBEDDING_QUERY_TIMEOUT_S` | `float` | `3.0` | — | — |
| `LCM_RECALL_QUERY_TIMEOUT_S` | `float` | `8.0` | — | — |
| `LCM_EMBEDDING_BACKFILL_TIMEOUT_S` | `float` | `120.0` | — | — |
| `LCM_EMBEDDING_MAX_BATCH_ITEMS` | `int` | `1000` | — | — |
| `LCM_EMBEDDING_REQUEST_FILL` | `float` | `0.0` | — | — |
| `LCM_EMBEDDING_AUTO_CATCHUP_ENABLED` | `bool` | `true` | — | — |
| `LCM_EMBEDDING_QUERY_SPEND_MAX_CALLS` | `int` | `600` | — | — |
| `LCM_EMBEDDING_QUERY_SPEND_WINDOW_SECONDS` | `float` | `60.0` | — | — |
| `LCM_EMBEDDING_QUERY_SPEND_BACKOFF_SECONDS` | `float` | `60.0` | — | — |
| `LCM_NEW_SESSION_RETAIN_DEPTH` | `int` | `2` | — | — |
| `LCM_DOCTOR_CLEAN_APPLY_ENABLED` | `bool` | `false` | — | — |
| `LCM_RETENTION_ARCHIVE_DAYS` | `int` | `30` | `>= 1` | — |
| `LCM_EMPTY_LIFECYCLE_GC_ENABLED` | `bool` | `true` | — | — |
| `LCM_EMPTY_LIFECYCLE_GC_THRESHOLD` | `int` | `200` | — | — |
| `LCM_TEMPORAL_ROLLUPS_ENABLED` | `bool` | `true` | — | — |
| `LCM_EVENT_TIME_DATES` | `bool` | `true` | — | — |
| `LCM_ROLLUP_DAILY_TARGET_TOKENS` | `int` | `5000` | — | — |
| `LCM_ROLLUP_DAILY_MAX_TOKENS` | `int` | `15000` | — | — |
| `LCM_ROLLUP_AGGREGATE_MAX_TOKENS` | `int` | `20000` | — | — |
| `LCM_ROLLUP_BUILDS_PER_PASS` | `int` | `2` | — | — |
| `LCM_ROLLUP_BUILDS_PER_TURN` | `int` | `0` | — | — |
| `LCM_ROLLUP_LOOKBACK_DAYS` | `int` | `90` | — | — |
| `LCM_ROLLUP_MAINTENANCE_BUDGET_MS` | `int` | `5000` | — | — |
| `LCM_BACKGROUND_LEAF_PREP_ENABLED` | `bool` | `false` | — | — |
| `LCM_BACKGROUND_LEAF_PREP_MAX_CALLS` | `int` | `8` | — | — |
| `LCM_BACKGROUND_LEAF_PREP_WINDOW_S` | `float` | `600.0` | — | — |
| `LCM_BACKGROUND_MERGE_PREP_ENABLED` | `bool` | `false` | — | — |
| `LCM_RECALL_EXACT_RERUN_ENABLED` | `bool` | `false` | — | — |
| `LCM_ROLLUP_PAGED_READ_ENABLED` | `bool` | `true` | — | — |
| `LCM_ROLLUP_FROM_FIRST_LEVEL` | `bool` | `null` | — | — |
| `LCM_LOCAL_DAYS` | `bool` | `null` | — | — |
| `LCM_COVER_NOTES_ENABLED` | `bool` | `false` | — | — |
| `LCM_RECENT_OTHER_CHATS` | `bool` | `true` | — | — |
<!-- END GENERATED CONFIG REFERENCE -->

If Ollama listens only on IPv6, override the default `http://127.0.0.1:11434` with `LCM_OLLAMA_BASE_URL=http://[::1]:11434` or use `http://localhost:11434` as its value.

## Hand-written reference: explicit configuration readers

These entries are deliberately outside the scalar registry and generated table.
All are read by `config.py` in `LCMConfig.from_env()`; list entries accept
comma-separated values. Keep their existing source tracking and parsing rules.

| Environment key | Format / declared default |
| --- | --- |
| `LCM_MODEL_THRESHOLDS` | `model:threshold` pairs; `{}`; each threshold must be > 0 and <= 1. In `lcm.model_thresholds`, values must be YAML numbers; quoted values such as `glm: "0.35"` are skipped on every loader. |
| `LCM_SUMMARY_REASONING_EFFORT` | Empty (task/provider default); `none`, `minimal`, `low`, `medium`, `high`, `xhigh` |
| `LCM_EXPANSION_REASONING_EFFORT` | Same reasoning choices; empty (task/provider default) |
| `LCM_SENSITIVE_PATTERNS` | List; `api_key,bearer_token,password_assignment,private_key` |
| `LCM_SUMMARY_FALLBACK_MODELS` | List; empty |
| `LCM_EMPTY_LIFECYCLE_GC_MAX_AGE_HOURS` | Float; `24.0` |
| `LCM_RECALL_ARM_WEIGHTS` | `arm=weight` pairs; `fts=0.5,summary=1.0,chunk=1.0` |
| `LCM_IGNORE_SESSION_PATTERNS` | Session glob list; empty |
| `LCM_STATELESS_SESSION_PATTERNS` | Session glob list; empty |
| `LCM_IGNORE_MESSAGE_PATTERNS` | Message regex list; empty |

Explicit `openai-codex/<model>` summary, fallback, and expansion overrides select
the Hermes Codex provider when it is registered. For example,
`LCM_SUMMARY_FALLBACK_MODELS=openai-codex/gpt-5.6-luna` leaves the primary route
unchanged. Existing Hermes Codex authentication is required.
`custom:openai-codex/<model>` normalizes to that same built-in provider; it does
not select a separate custom endpoint. Other canonical provider namespaces
remain model-only unless explicitly allowlisted. An unregistered Codex prefix
also remains model-only.

## Hand-written reference: side-channel environment readers

These 15 keys are read outside `config.py`, directly or through helper
wrappers. They are not loaded into `LCMConfig`; listing them does not
consolidate or change their readers. Reader filenames are relative to the
checkout root. Credential entries list only variable names, never values.

| Environment key | Reader file(s) | Purpose | Read when |
| --- | --- | --- | --- |
| `LCM_ABSOLUTE_THRESHOLD_TOKENS` | `config.py`, `engine.py` | Absolute compaction threshold override; also settable as `lcm.context_threshold_tokens` in config.yaml; an integer env value wins, including `0` to turn the YAML pin off; empty or non-integer env values fall back to YAML | registration for YAML, provenance, and routed-profile env pins; each `_set_context_length()` call with a positive context length for live env on non-routed hosts, through model updates, session-start metadata, or cloning |
| `LCM_ENABLE_SLASH_COMMAND` | `__init__.py` | Unset: the reading `/lcm` commands; `1` unlocks all of them; `0` registers none | plugin registration |
| `LCM_RECORDER_ENABLED` | `__init__.py` | Opt-in event recorder (#2243); Python 3.12 or newer | plugin registration |
| `LCM_RECORDER_DIR` | `recorder.py` | Recording directory | plugin registration, when the recorder starts |
| `LCM_RECORDER_MAX_BYTES` | `recorder.py` | Cap on all recorder writes under `LCM_RECORDER_DIR`: events, blobs, snapshots, payload copies, manifests, checkpoints and status; each planned write must also leave 20 GiB free | plugin registration, when the recorder starts |
| `LCM_SENDER_CAPTURE` | `sender_capture.py` | Profile-aware pending sender capture; default `true`, `0` disables capture without removing columns or backfilling history | each call — pending association creation through the profile-aware boolean resolver |
| `LCM_HERMES_BASE_DIR` | `config.py` (called by `engine.py`, `externalize.py`, `diagnostics.py`) | Storage containment boundary; process-wide, never read from a routed profile | each call — storage-directory resolution or state-database containment validation; `_get_allowed_hermes_base()` also reads it when called (tests only; no production caller) |
| `LCM_IDENTITY_ANCHOR` | `config.py` (called by `identity_anchor.py`, `reconcile.py`, `engine.py`, `store_complete.py`) | Identity-anchor switch | each call — `identity_anchor_enabled()` checks during ingest, replay identity handling, and compaction |
| `LCM_FTS_INTEGRITY_CHECK_INTERVAL_HOURS` | `db_bootstrap.py` | Startup integrity-check interval | database open — startup FTS validation, after structural checks pass |
| `LCM_FTS_INTEGRITY_BACKGROUND` | `db_bootstrap.py` | Background integrity-check switch | database open — startup FTS validation, when a deep check is due |
| `LCM_EMBEDDING_BACKFILL_LEASE_TTL_S` | `command.py` | Backfill claim lifetime | each call — each summary or chunk backfill apply run, before lease acquisition |
| `LCM_EMBEDDING_BACKFILL_HEARTBEAT_S` | `command.py` | Backfill claim renewal cadence | each call — each summary or chunk backfill apply run, before lease acquisition |
| `LCM_EMBEDDING_BACKFILL_BUDGET_S` | `command.py` | Operation-wide backfill time budget | each call — each summary or chunk backfill apply run, before lease acquisition |
| `LCM_EMBEDDING_BACKFILL_BATCH_SIZE` | `command.py` | Backfill claim batch size | each call — backfill batch estimates, apply-run batch sizing, and automatic embedding-maintenance pass sizing |
| `LCM_EMBEDDING_API_KEY` | `embedding_provider.py` | Default credential variable for the compatible endpoint; name selectable via `LCM_EMBEDDING_API_KEY_ENV` | plugin registration — availability probe when compatible embeddings are enabled; also re-read at each compatible-provider `_request()` and availability probe (doctor and automatic maintenance) |

Restart the host for `LCM_ENABLE_SLASH_COMMAND` and the three `LCM_RECORDER_*` keys; the other keys take effect on
the next named operation (FTS controls on the next database open, and
`LCM_EMBEDDING_API_KEY` on the next request or probe despite its initial
registration-time check), provided the running process's environment has been
updated; changing a parent shell's environment alone requires restarting the
host to pass it the new values.

On routed profiles, registration snapshots the absolute override for that home;
model updates and clones keep that snapshot. Routed readers use the host-bound
profile mapping or that home's registration pin. LCM-X background work runs with
the profile that scheduled it.
When the host stamps a profile's secret scope without a home override, LCM-X reads every `config.yaml` key it supports (thresholds, model thresholds, reasoning efforts, the auxiliary compression timeout, embedding prefixes, and the ignored-key warning) from that profile's `config.yaml`, never the launch home's.
A multiplexed messaging gateway builds every profile's scope, including the launch
profile, from its `.env` and configured secret sources; process-only settings and
provider keys do not apply there. `hermes serve` instead supplies its captured launch
environment overlaid by the launch profile's files; LCM-X preserves that composition.
Put routed settings and provider keys in each profile's files or secret sources.
`LCM_HERMES_BASE_DIR` is the exception: the containment root always comes from the
process environment, so a profile can neither drop nor widen it.

Four additional standalone helpers in `config.py` are also outside the scalar
registry and `LCMConfig.from_env()`:

| Environment key | Reader file(s) | Purpose |
| --- | --- | --- |
| `LCM_DISABLED_TOOLS` | `config.py` (called by `engine.py`, `__init__.py`) | Call-time tool exclusion list |
| `LCM_HOST_MESSAGE_UID` | `config.py` (called by `host_uid.py`, `host_uid_emit.py`, `message_analysis.py`) | Host message-identity capture mode |
| `LCM_INGEST_LEDGER` | `config.py` (called by `engine.py`) | Shadow ingest ledger writes |
| `LCM_SQLITE_MMAP_SIZE` | `config.py` (called by `db_bootstrap.py`) | Connection-time mapped-read budget |
