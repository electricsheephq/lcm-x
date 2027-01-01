# Compaction flow and token counters

LCM-X starts a threshold sweep when prompt pressure reaches the trigger. An
optional depth target can stop the leaf passes while older raw rows are still
in the view. The summary block has its own budget, and assembly and exit fit
apply their own limits.

```mermaid
flowchart TD
  subgraph WP["Whole prompt the model receives"]
    L1["1. Fixed load: system prompt, tool schemas, injected files (host-owned, re-sent on every request)"]
    L2["2. Summary block (LCM-X; summary-prefix budget: LCM_SUMMARY_PREFIX_TARGET_TOKENS when positive, else a share of the window when LCM_SUMMARY_PREFIX_TARGET_RATIO is set, else one leaf budget capped at a quarter of the trigger, or, when the fixed load takes over half of the trigger and the rest is too small for this budget and the fresh tail, at a quarter of the rest and at least a twelfth of the trigger, if the fresh tail and two more turns fit beside that)"]
    L3["3. Raw rows and the protected fresh tail"]
  end
  ING["Turn end: ingest stores the new rows"] --> HG{"Host gate, counter A: host prompt figure >= trigger share of the window?"}
  ING --> PF{"Preflight, counter B: LCM-X count of the message list >= trigger, or a cleanup is due?"}
  HG -->|no| REQ["Request goes out unchanged"]
  PF -->|no| REQ
  HG -->|yes| CMP["compress()"]
  PF -->|yes| CMP
  CMP --> SF{"Stub-first exit, counter A' (list + fixed load): free cuts reach min(built-in target, depth target)?"}
  SF -->|yes| OUT
  SF -->|"no; free cuts staged when they reach the built-in target"| PC["Condense the summary block first if it is over its budget"]
  PC --> LEAF["Leaf pass: summarise the oldest chunk outside the fresh tail, or promote a prepared leaf"]
  LEAF --> STOP{"Stop? Counter E: host figure minus tokens freed so far"}
  STOP -->|"E plus reserves <= depth target"| CN["Condense the summary block to its budget"]
  STOP -->|"raw prefix drained"| CN
  STOP -->|"time or pass budget spent"| ASM
  STOP -->|otherwise| LEAF
  LEAF -->|"first leaf not stored, free cuts staged"| FB["Return the staged free stub-first cuts; depth target unmet"]
  FB --> OUT
  CN --> ASM["Assembly: summary block, raw rows, fresh tail"]
  ASM --> FIT["Exit fit, counter A': window and exit cap only, never the depth target; drops only rows a summary covers"]
  FIT --> OUT["Return the list; the host commits; status reports target, fixed load, after-pass estimate, met or not"]
```

| Counter | What it measures | Where |
| --- | --- | --- |
| A | Host-reported prompt size, including fixed load | `should_compress()` reads the host figure |
| B | Tokens in the message list | `should_compress_preflight()` calls `count_messages_tokens()` |
| A′ | The measured list plus fixed load | `_stub_first_exit()` and survival fit use `_survival_measure()` and `_survival_host_overhead()` |
| E | Pass estimate after the net savings from leaves and, with an active depth target, condensations | `_prepare_compression_sweep()` initializes it, `_admit_leaf_and_adopt_replay()` adjusts for a resumed prefix, and publication credits the savings |

The depth check adds the observed fixed load when the host supplied no prompt figure for
this pass. `whole_prompt_tokens_after` is the plugin's estimate of the final
list plus fixed load.
`provider_prompt_tokens_next_request` records the first positive provider prompt
count from a main-path response after the pass. A response without a positive
count leaves the field `null` while it waits for a later response. If another
compaction call, a reset or a conversation change comes first, the field stays
`null`.

A retry can stop as soon as it adopts a committed prefix that meets the depth
target. It then returns the adopted summary and skips post-leaf condensation.

While the depth target is active, the sweep scales positive token savings using
the host prompt figure minus the booked fixed load, divided by the LCM-X count
of the input list. The scale is clamped to 1–4 and defaults to 1 when the host
figure or list count is missing. Increases use the unscaled token count.

With both background preparations on, the sweep uses ready summaries toward
the target without extending the foreground budget. One exception: while a
pass has only summarized messages that are already out of view, the catch-up
below stays open until a summary covers visible ones. Otherwise, with an
active depth target and the resolved foreground defaults (60 s soft,
120 s hard), a sweep that has stored a leaf or condensed node can admit
additional calls while its estimate stays above the depth target. A call the
base budget would refuse gets a timeout of 85% of the smaller of the configured
summary timeout and the time left to the catch-up bound (the start of the pass
plus 210 s, minus the greater of the finalization reserve and 20 s), and it is
admitted only when its estimate fits that timeout. Pre-leaf condensation keeps its leaf reservation and credits the frontier
saving before the first leaf check. Each stored post-leaf condensation group
refreshes the estimate and closes catch-up as soon as it reaches the target.
Forced, overflow and recovery passes, non-default foreground settings, and
passes with the ratio unset or zero use the base admission budget.

## Prepared leaves: preparation, match and refusal

At profile load, `LCMConfig.from_env` checks the compression route, the main route when inherited,
and summary fallbacks without network access. Local, one-slot and unresolved routes default to
foreground work only (24,000 tokens, no depth target). An explicit opt-in overrides this check.
Otherwise the defaults are 40,000 tokens per leaf, a 60% depth target and 12 calls per 600 seconds
shared between leaves and merges. Explicit sizes and ratios take precedence.

Background leaf preparation (`background_leaf_prep_enabled`, on by default)
summarises chunks of stored rows from completed turns, so that a later pass can
publish them without a model call. A prepared leaf is used only when the pass
would have built the same leaf itself. A refusal normally drops the rest of the
chain, unless the worker can fill the gap as described below.
A pass with an explicit topic uses no prepared leaf or merge and
leaves them in the cache, because they were written without that topic.
Before choosing a chunk, the worker restores saved lists and objects when
the file marks their form. It reads unmarked media files as text unless the
text has the form of a saved list or object. Then it stops before the row
and lets a later compaction read the live message. It also stops before a
row whose media or tool file cannot be read.
It avoids ending a chunk between a call and a result that was stored only after a
later message: the host's list has that result at its call, and such a chunk would be
refused. A call that never gets its result holds nothing back.

For saved tool text, the worker and the turn keep a preview of the beginning
and end. Saved previews take at most an eighth of the active leaf input budget
together. On a larger first try for messages that the chat no
longer shows, the turn's previews take only the room still free under that
try's budget, because the try is sized to the time left and the window. The turn counts that try's whole text again
before sending it. If the previews would take it over that budget, it fills in whole ones, newest first, up to the first that doesn't fit, and if that is too much as well, none. A try in the turn that
follows a failed one shows no previews; the worker keeps its previews on such a try. In the
turn a source of up to twice the summary asked for, or twice
`LCM_L3_TRUNCATE_TOKENS` if that is more (4,000 tokens by default), gets none,
because a summary must be shorter than its source. If the previews of a source don't
fit into that room together, the turn shares it equally: each keeps its start and its
end (`share_previews`), down to about 100 characters. If even that doesn't fit, some
of the oldest get none, in mixed scripts also when shorter ones would have fitted. To know that, it reads the files of all of them. It
leaves the placeholder in place when the file is missing or invalid, and for a
saved list or object. The turn can tell from the ends of a saved file that it
holds a list or object and skip reading the whole file. A saved list or
object recognised this way gets no excerpt in the turn, even when it does not
decode back to its saved form; the worker still shows one. The preview room
such an excerpt used goes to the other saved texts. The worker reads a
large raw text from its file and keeps the placeholder when the file is missing.
A turn shows a user's large text as
its placeholder until the engine restarts, so the worker can read more of it
than that turn. Both cut it to the chunk limit, and a long reply beside it can
be cut too.

The worker counts a saved result by its placeholder, so one of its chunks can hold
many more of them than a chunk of the turn. Beyond the eighth, their previews take
the room that messages leave free in the chunk, and the chunk ends where both are
used up (`chunk_end` in `leaf_prep.py`). It ends early only at a boundary with at
least twice the summary asked for in front of it, because a summary must be shorter
than its source. Without such a boundary a chunk that starts at the same message ends
where it would without previews. Previews that don't fit share the room equally, and
each keeps its start and its end (`share_previews`), down to about 100 characters. In
all chats played with up to 100 large results at the default chunk size, each was read.
With very small chunks or many calls in one message some can still be missing: of 100
calls in one message at a chunk of 8,000 tokens, 54. A try after a refused one keeps to
the eighth, so it can lose some too. The room is planned from the sizes of the
messages: labels and call wrappers come on top.

A prepared chunk can still be very short or end between two questions sent in a row
(`leaf_host_unit_end`). Then it is refused and made again, as before.

When both `LCM_BACKGROUND_LEAF_PREP_ENABLED` and
`LCM_BACKGROUND_MERGE_PREP_ENABLED` are on, turn ends that already enqueue a
preparation job also plan summary merges. The worker runs the leaf step first.
Merges use at most half the shared background call window, a merge call needs more than half of the limit left and at least two calls, so a limit of 1 allows none. That changes with a depth target once the prepared leaves are enough for the next compaction: due merges then go before further leaves and may use every call left in the window. The worker can prepare merges even when the leaf level rule prepares no
leaves. A merge that returns a last-resort result is eligible again when its
sources or summary route change. A threshold sweep can publish matching
in-memory merges without a model call. Prepared leaves and merges have no topic.
A typed `/compress <topic>` asks the model directly for both.

With a depth target as well, nobody waits for work that the background can do
(#3439). A sweep that used prepared leaves also publishes the prepared merges of
deeper summaries, but only those that take the oldest summaries of their depth,
because the prompt shows summaries in the order in which they were stored. It
then ends without a model call once its estimate is at or below the low water,
or the depth target if that is higher (`_prepared_work_is_enough`). A merge that
is due but not prepared waits for the worker while the summaries stay within
twice their budget; above that the sweep makes it at once. The worker then keeps
up to eight merges instead of four, and plans behind a group that still waits
for a leaf, so deeper merges are prepared too. A sweep that used no prepared
leaf and one with a focus topic work as before.

A typed `/compress` without a topic takes the same way, also below the trigger,
if at least one prepared leaf is ready (`_typed_compress_uses_prepared`). It uses
them down to the depth target, or to the line that the same `/compress` reaches
without this rule, if that is lower. Above the ordinary low water that line is
the low water; below it, it is what the one call takes (`_typed_compress_reach`).
If the leaves got that far, it ends without a call. Otherwise, or if none fits,
it goes on as without the rule and asks the model for a leaf. In both cases it
stores the merges that are ready. Below the trigger it asks for one of its own
only if no ready leaf fitted and the summaries take more than twice their
target; above it, it merges as the ordinary sweep does. What its calls would take
is chosen by the pass itself before the first ready leaf is used (`typed_calls`).
Below the ordinary low water, the ready leaves are enough once none of those
messages is left. If some are, the next call takes at least them, also if they
are fewer than one chunk.

A compaction can run while the worker waits for the model. What is finished
then is kept if it still fits (`_still_fits`): a leaf that starts exactly where
the ready leaves end, or at the frontier when none is ready; a merge whose
sources all stand and are in no other merge. The session and the database
generation must be the same as at the start of the job. Text, order, model and
settings are checked before use, as for every prepared leaf and merge. The job
then ends, and the next turn's job starts from the new frontier.

With both preparations and a depth target, an automatic sweep can make one leaf
where a prepared leaf was refused after a promotion, even below low water
(`_refused_piece_ahead`). It skips the call if the free cuts already suffice.
For pieces larger than 24,000 tokens the ordinary call keeps its 24,000-token
limit. If the rows continue in order, the worker can finish the gap and reuse
the pieces behind it. It saves them in frontier order for the next restart.
A typed `/compress` makes no call for it and leaves the place to the next compaction.

Nothing that happens in another chat ends a job for good. A turn in any chat
holds back local, unknown and single-slot routes, even after an explicit opt-in.
Both the chat model and the summary route must be hosted because Hermes
can fall back to the chat model. The worker checks the profile at enqueue
and before each call, reusing the parsed file until it changes. It reads only
through the last stored ID at enqueue, then excludes the fresh tail. Jobs that
can publish a survival cut still wait for quiet. The queue, each piece and
each attempt check the same rule (`_blocked`). Compaction blocks new calls. A job that finds no background call left waits until enough of them
are free, without a new turn of its chat (`_goes_on_with_calls`); it doesn't look
earlier, also if a call that was kept for another chat is free before. Among the
jobs that can go on, the chat near its trigger is first, then the one whose last
call is longest ago. The same wait applies while the foreground has fewer than two
calls left. The job ends when all is ready, when its chat goes on, or at a summary
that failed or found no call for its next try twice. A quota stop delays all jobs of
the profile. A quota refusal during a turn also sends that route back to idle-only work. The summary that ran into it counts as begun: after a second quota stop
at the same summary its job ends until its chat's next turn. An engine that closes takes only the job of its own chat along (`engine_left`), unless
another engine has the same chat; the last engine of a database drops everything
that is in memory.

### After a turn

```mermaid
flowchart TD
  T["Turn ends, new rows stored"] --> P{"Preparation due?"}
  P -->|no| IDLE["Nothing is prepared"]
  P -->|yes| SL["Take the oldest whole chunk above the frontier"]
  SL --> G{"Call allowed?"}
  G -->|no| WAIT["Stop; the next turn tries again"]
  G -->|yes| SUM["One summary call, result kept in memory"]
  SUM -->|"more to cover"| SL
  SUM -->|"covered, or no room for more leaves"| RDY["Prepared chain ready for the next pass"]
```

- **Preparation due:** preparation is on, no ignore
  patterns are set, and the host prompt figure is at or above the preparation
  line (the trigger minus 15% of the window).
- **The oldest whole chunk:** stored rows above the frontier, ending at a unit
  boundary, never reaching into the fresh tail. A partial chunk waits for more
  rows.
- **Call allowed:** preparation has its own limit
  (`background_leaf_prep_max_calls` per `background_leaf_prep_window_s`), needs
  at least two foreground calls left, and needs the summary route available.
- **Covered:** down to the low-water mark plus one chunk. While threshold
  sweeps are on (`threshold_full_sweep_enabled`) and a depth target is set
  below the low-water mark, the depth target takes its place.
- **Both steps pause** when the host allows a single
  auxiliary compression call (`auxiliary.compression.max_concurrency: 1`) without an explicit opt-in,
  or while a provider quota stop is in force for the profile. Leaves also wait
  when the low-water mark is not positive or when 2,000 or more rows wait
  above the frontier.

### At a compaction pass

```mermaid
flowchart LR
  C["Prepared chain at the frontier"] --> K{"All checks pass?"}
  K -->|yes| PUB{"Publish, no model call: stored?"}
  PUB -->|"yes: next prepared leaf"| K
  PUB -->|"conflict at the store"| EX["Drop the chain; the pass ends through its publication-failure exit"]
  K -->|no| REF["Log the refusal and keep later pieces if the worker can fill the gap"]
  REF --> FG["Use free cuts if sufficient, otherwise try an ordinary leaf"]
```

The checks, in the order the pass makes them:

1. The prepared leaf belongs to this session and was made with the current
   summary route.
2. The probe passes the three checks below.
3. The real leaf input, built next, passes the same three checks.
4. The stored rows still match the digest taken at preparation.

- A pass matches prepared leaves in its ordinary leaf loop whenever
  preparation is on. It skips the match on a forced overflow pass, for a leaf
  made only of hidden backlog, and in a pass limited to no-call work.
- **The probe** walks the host list to the slice's last stored row. It is not
  cut by the foreground token budget and never enters the fresh tail.
- **The three checks** of steps 2 and 3 are the next three bullets. The real
  leaf input makes them in this order. The probe makes the tool-call check and
  the coverage check first and compares the rows last, so a probe that would
  fail both reports the tool-call refusal.
- **Exactly the slice's rows:** a leaf built here would consume the same stored
  rows the prepared summary read, no more and no fewer.
- **Tool calls keep their results:** no call is separated from its result by
  the cut (see the last paragraph of this section).
- **Every removed row covered:** each host row the publication removes is
  represented in the prepared summary's sources.
- **Stored rows unchanged:** the rows still match the digest taken at
  preparation.
- **What a refusal logs:** a refusal at one of the checks, or a conflict at
  publication, writes the rejection line with its reason. The detail line
  follows only for `host_unit_split`, the reason of a failed check. A session,
  route or digest mismatch writes the rejection line alone. Prepared leaves
  that can no longer be reached from the frontier are dropped when the chain
  is looked up, before any check: they are counted under `frontier_moved` in
  the status counters and no log line is written.

With both preparation switches on, a threshold sweep promotes ready leaves and
publishes matching prepared merges first. It then runs foreground merges before
foreground leaves, reserving time for one leaf, if the prefix started over the
cap and remains over it. Otherwise it writes foreground leaves first and uses
the remaining budget for foreground merges.
In a pass that starts under the cap, prepared merges published before the leaves
do not use up the first summary call, which starts without the time estimate check.

With merge preparation off, an oversized prefix still gets foreground
condensation before foreground leaves, after any ready chain promoted by the
sweep. Prepared leaves and merges live in memory. A small file per chat beside
the database (`prep_file.py`) carries them over a restart: it is written whole
after each change. `leaf_prep.restore` reads it while nothing is in memory: once
after a start, again after any engine on this database has ended, because that
empties the memory for all its chats, and again after this chat had to leave the
memory because the process holds too many leaves. It looks at the session start, at a
turn end and at the start of a compaction, and drops what no longer matches the
frontier, the messages or the summary settings. When the cache is empty, the next turn above the
preparation line prepares the chain again. Preparation does not
run for a window whose preparation line is at or below 30% of the window.

| Log line | Meaning |
| --- | --- |
| `LCM background leaf preparation call: ... leaf=N ... outcome=...` | One preparation call finished; `leaf` is its place in the chain; the outcome is `accepted`, `failed` or `quota_stop` |
| `LCM background merge preparation call: ... group=N sources=N ... outcome=...` | One merge model attempt finished. The line includes its plan position, source count, token counts, elapsed seconds and outcome |
| `LCM background leaf preparation quota stop: ... leaf=N backoff_seconds=...` | The provider refused the call for quota or billing. Preparation pauses for the whole profile for `summary_spend_backoff_seconds` |
| `LCM summary spend guard tripped: N calls within ...` | A spend guard reached its limit and backs off for `summary_spend_backoff_seconds`. Background preparation's own guard no longer writes this line (#3443): at its limit it is a rate limit and writes the next line instead |
| `LCM background preparation held by its spend guard: ... max_calls=N window_seconds=W` | A preparation job asked its own guard for a call and was refused (`background_leaf_prep_max_calls` calls already inside `background_leaf_prep_window_s`); a full window alone writes nothing, and the last permitted call can finish a job with no such line. The job returns, and once the oldest call has left the window the next job can try again; no backoff starts. Written at most once per window per profile; the `lcm_status` tool counts every held job as `held_by_spend_guard` (under `background_leaf_prep`). Foreground summaries are not affected |
| `LCM background leaf preparation brake on: ... refused_passes=2 ...` | Prepared leaves of this chat were refused or passed over twice in a row, with none used in between. From now on one leaf at a time is prepared for it (`brake_trips` in the status). `... brake released` follows when a pass uses one |
| `LCM promoted N prepared leaves: tokens_freed=...` | The pass published N prepared leaves |
| `LCM prepared leaf promotion rejected: reason=... leaves=N` | A chain of N prepared leaves was dropped |
| `LCM prepared leaf refusal detail: site=... slice=... tried=... first_diff=...` | The row at which the chain was refused and, where the line can tell, the check that failed (`site=match` for the probe, `site=input` for the real leaf input). For `site=match`, `tried` names the check. For `site=input`, `tried` is `na` and `empty_reason` names only the tool-group check (`removed_tool_group`) or an empty summary input (`empty_summary_input`); for the other two checks it is `none`, and `first_diff` gives the first row that differs, if one does |

The detail line is followed by up to eight unmapped host-row diagnostics with metadata and hidden store-row match counts, plus an omission count when more rows qualify.

| Refusal reason | What it means |
| --- | --- |
| `host_unit_split` | The probe or the real leaf input failed one of the three checks above. For the probe, `tried` in the detail line names the check: `unequal` (the rows a leaf would consume are not exactly the slice), `tool_group` or `removed_tool_group` (a tool call would be separated from its result), `row_unrepresented` (a removed host row is not in the prepared summary's sources). For the real leaf input, `empty_reason` is `removed_tool_group` for the tool-group check and `none` for the other two |
| `frontier_moved` | The frontier changed while the leaf was being published, or prepared leaves could no longer be reached from the frontier when the chain was looked up. The second form shows in the status counters only; no log line is written |
| `binding_changed` | The prepared leaf belongs to a different session than the one being compacted, or the session binding changed while the leaf was being published |
| `route_fingerprint_mismatch` | The summary route or its settings changed after the leaf was prepared |
| `coverage_digest_mismatch` | The stored rows the leaf covers changed after it was prepared |
| `fence_conflict` | Another publication took that position first, found while the leaf was being published |
| `stale_evicted` | The process-wide cache of prepared leaves passed 256 and this conversation's chain was dropped to make room. It shows in the status counters only; no log line is written |

The tool-group check treats a call and its result as one unit. It follows the
rows the leaf reads, including stored rows the host list no longer shows, and
then the host rows after the cut up to the next user or system row. It refuses
when a result would stay in the list without its call, or a call without any
result. A refusal at one of the checks costs the prepared chain for that pass
only: nothing is removed from the store, and the foreground summarises the same
rows. A conflict found while a prepared leaf is being published also drops the
chain, but the pass then ends through its publication-failure exit, and a later
pass handles those rows.

When a chat's prepared leaves are lost twice in a row and none is used in
between, the worker keeps at most one leaf ready for that chat, so a chat whose
leaves never fit costs one finished summary for each pass. Lost means that a
pass refused them, or that passes moved the frontier over the whole chain
without looking at it, as a forced overflow pass does (`frontier_moved`, found
by the next lookup). The first pass that uses a leaf ends this, and so does a
restart. Leaves dropped as `stale_evicted` do not count, and a pass that leaves
the chain ready changes nothing.
Prepared merges are not limited by it: they do not depend on the rows the host
shows.
