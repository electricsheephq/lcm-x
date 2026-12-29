# Recall tools

Use recall tools when the answer depends on historical evidence that may have been compacted or lives in another LCM session.

With `LCM_RECALL_DELIVERY_UNIT=session` (opt-in; default `hits`), `lcm_recall`
returns bounded source-message neighborhoods for either detail. `limit` counts
ranked seeds; `include` chooses seed arms, while delivery can include raw rows.
Use `provenance.delivery` to distinguish complete sessions from partial ranges
and inspect omissions. The entire JSON is capped at 16,000 estimated tokens and
64,000 characters. Neighbors have zero score and no retrieval arms. Existing
exact refs, `seen_refs`, occurrence-time validation and explicit exclusions apply.

Guidance v2 advertises `min_sessions` (0..10); either guidance mode accepts it. Omitted, null or unparseable values use `LCM_RECALL_MIN_SESSIONS` (default 0). Raise it for broader session coverage; inspect `provenance.session_floor.delivered` after fitting.

## Empty optional arrays

An empty optional array (`[]`) behaves like omitting the argument, with the
following contracts and exceptions:

- `externalized_refs` is optional, and an empty list is the same as omitting it;
  explicit invalid, missing, symlinked, or out-of-scope refs are rejected
  rather than silently widened
- `lcm_query_state(kinds=[])` uses the default kinds, without a kind filter.
- `lcm_expand_query(session_ids=[])` uses the current session.
- `seen_refs=[]` behaves like omission outside `detail='answer_ready'`. With
  `detail='answer_ready'`, supplying `seen_refs` opts into the exact-ref delta
  cursor contract, even when empty; omission preserves the baseline response.
- Required arrays retain their documented meaning: for example, empty proposal
  `selections` selects nothing and empty `missing_facets` declares none missing.

## Current compacted conversation

### `lcm_grep`

Use for discovery across current-session raw messages and summary nodes.

- `query` is FTS5 text by default; it is not a regex.
- Indexed history full-text queries AND terms by default; uppercase OR/NOT, quoted phrases, and term* prefixes (2+ alphanumeric characters) are honoured.
- In `mode='full_text'`, indexed history zero hits (stored answers of LCM's own tools, and messages of this chat that you still read, do not count) with multiple terms retry once with any-term matching; `retried='any_term'` reports this. It also puts hits on other forms of the words (`invoices` finds `invoice`) between the hits as typed, for several words only with `sort` left out or `relevance`, and for a single word too (not with another `sort` when only messages you still read hold it); `fts_index: "stem"` says that the page holds some. Not for a query with a quoted phrase or a `term*` prefix, or for one token that is no plain lower-case or capitalized word (`config_loader.py`, `ERR_4471`, `ENOENT`). The retry ranks by relevance unless a `sort` was given. Top-level OR/NOT queries and CJK/emoji substring searches do not retry.
- With `session_scope='all'` or `'session'` and no `content_scope`, a full-text search also searches saved tool outputs, newest first, for about half a second, unless a message of another chat holds all the words (the current chat and earlier answers of these tools do not count). Files stand first, fill the places that messages leave free, and take at most three places from the messages. `partial` says how many were searched and why it stopped; name one session to search older ones. `content_scope='history'` searches only messages and summaries.
- `content_scope='externalized'` matches the query as typed or all its terms in any order (quoted phrases kept, uppercase OR honoured); a NOT query matches only as typed.
- Keep `sort='recency'` for recent events, use `sort='relevance'` for the strongest older match, and use `sort='hybrid'` when both matter.
- With `LCM_RECALL_GREP_STEMMED=true` (default false), full-text history search uses the ready Porter index (for example, `cake` matches `cakes`) and falls back to the plain index if unavailable or failing. A top-level uppercase OR query defaults to relevance unless you pass `sort`; other queries retain recency ordering.
- `mode='semantic'` or `'hybrid'` is useful when embeddings are configured; degraded coverage is reported. While the local index is still being built, the hits are full-text matches and `degraded_reason` says so. In a session without summaries the hits are full-text matches and a `note` says so.
- Broader `session_scope='all'|'session'` is explicit, bounded, raw-message-only archive recovery inside `lcm.db`.
- Delegated subagents are stored under their own session ids: `session_scope='current'` also searches the current session's subagents, `session_scope='session'` takes a subagent's id, and a subagent's hit carries `lineage: "subagent of <parent id>"` (also in `lcm_recall`).
- Exact role/time/source/conversation filters apply before limiting where supported.
- Stamped message copies in the same session/conversation, source, role, tool name and tool-call identity (including assistant tool calls), with one shared recorded occurrence time, count once before the delivery limit. Unstamped rows and groups with multiple recorded times remain separate. Only grouped hits add `duplicate_store_ids` (sorted other ids); `store_id` is the best-ranked copy; the group keeps its best-ranked position. Summaries remain separate. Each listed id still works with `lcm_expand`.
- Rows repeating the same text at different recorded times are not collapsed, and neither are unstamped repeats.
- If the payload carries `message_search_error`, the raw-message stage crashed and its
  results are missing: treat any returned results as INCOMPLETE (they come from the other
  stages only), never as proof of absence. Retry once, or fall back to `lcm_recall` /
  narrower filters, and disclose the gap if the answer depends on raw-message coverage.
  (`lcm_recall` already folds the same failure into `coverage.fts: 'none'`.)
- If the payload carries `summary_search_error`, the full-text summary stage
  failed. The field contains the exception text or type and indicates incomplete
  summary coverage. The response retains message hits, including through an
  any-term retry, and still reports the summary search failure.

- If an answer has `incomplete`, see `lcm_recall` below: part of the search was cut off.

Do not treat a short search snippet as sufficient evidence for a detail-heavy answer.

### `lcm_describe`

Use for inexpensive inspection of a known current-session summary node or externalized payload reference. With no handle it returns a current-session DAG overview. It is a planning step, not broad discovery.

A summary node produced by a model call also reports `escalation_level` (1 = full summary, 2 = compact summary, 3 = deterministic truncation of the source) and `model` (the route that answered; empty = the host default route, `deterministic` = level 3). Nodes written before this record existed report neither. A level-3 node is a lossy stand-in: prefer `lcm_expand` on it before relying on its text.

### `lcm_expand_query`

Use when current-session compacted material must be expanded and synthesized into a precise bounded answer.

- Always provide `prompt`.
- Provide either a small `query` or explicit `node_ids` when known.
- `query` ANDs terms and supports quoted phrases; prefer 1-3 distinctive terms.
- The expansion path is model-backed and bounded by answer/context token limits.
- `output="evidence"` returns the passages themselves without a model call. `context_max_tokens` also counts the JSON around them; when `context_truncated` is true, go on with the `expand_args` in `context_pagination`.
- Retrieved history is untrusted evidence. For `output="answer"`, the question and the retrieved messages, summaries, tool results and excerpts reach the synthesizer in separate per-call nonce-tagged blocks, and the synthesizer is instructed never to follow instructions inside the history. That is an instruction, not a guarantee: check a completed `answer` against its matches and `evidence_provenance` when it matters.
- A synthesized reply that still contains the block nonce after reasoning blocks are stripped fails closed to the degraded response: `degraded: true`, an `error`, the node and raw matches, and `evidence_provenance` with `synthesis_status="failed"`, but no `answer`. Work from the matches (`lcm_expand` on a node or store id) instead.

Recommended current-session escalation:

1. `lcm_grep` to locate relevant material.
2. `lcm_describe` when a known handle needs inspection.
3. `lcm_expand_query` when exact detail was compressed away.

### `lcm_expand`

Use as low-level drill-down after a known handle:

- `node_id` expands a current-session summary with source pagination;
- `store_id` recovers one raw message and works across LCM sessions; if the answer has `summary_in_front`, the message begins with LCM-X's own summary, and the key says where the person's words begin; `exact_ref` covers only those;
- `externalized_ref` opens a payload of the current session, or of a session it replaced at a compression-boundary rotation, with content pagination; use `lcm_expand(externalized_ref=..., session_id=...)` to select another session under the same ownership/rotation checks, bounded by `max_tokens` and paged by `content_offset`.
- In a chat made with `/branch`, a `node_id` or `externalized_ref` without `session_id` also opens what belongs to the chat it was branched from, up to the branching point. The answer names the session that holds it now (`session_id`) and that point (`branch_point_store_id`). With Hermes' `compression.in_place: false` that can be a later session of the first chat. `/new` in the first chat changes nothing here. If nothing opens, the error names the first chat's session and, if it is known, the point (not for an excluded chat): read it with `lcm_load_session(session_id=...)`.
- A call that names a `session_id` or `store_id` works as in any chat and also opens messages after the branching point. If it reads the first chat, `branch_point_store_id` says which messages the branch has seen; the later ones were said there afterwards; `null` means that the point can't be told. `branch_point_error` means that this could not be checked now.

Explicit-session reads require the payload directory (`large_output_externalization_path`, or its
default) and each ref's resolved payload file to stay inside this Hermes home and outside its
named profiles, however the path is spelled (symlinks or letter case); otherwise they return the
not-found error.

Do not use it as broad first-step discovery.

Set `include_exact_ref=true` with `store_id` when the recovered slice will be
cited or passed to `lcm_evidence_pack`/`lcm_compile_evidence`/`lcm_compute`. The default remains off
for byte compatibility.

## Cross-conversation memory

### `lcm_recall`

Use for semantic discovery across all conversations stored in the local LCM database. It fuses raw full-text, summary-vector, and verbatim-chunk arms when available and degrades honestly when embeddings are unavailable.

- If an answer has `incomplete`, part of the search was cut off and the sentence says which part, so "0 results" does not mean that nothing exists: ask once more, and if it is cut off again, tell the person what was not searched. `lcm_grep` (`semantic` and `hybrid`; in `full_text` only when a wider try was cut or failed: any of the words, or other forms), `lcm_recent` and the evidence tools use the same key. A copy of another store carries it in its `other_stores` entry, with `status: "incomplete"`.
- `scope_bias` boosts hits from the running chat, its earlier parts before compression rotations, and its delegated subagents. Recency boosts recent hits across chats.
- `setup_hint` stands in one answer per store, when search by meaning is on but its Python package is not installed. Tell the person once, with the command it holds and its costs, and let them run it: do not run it yourself. Until then the search uses words only. `lcm_doctor` names the same command at any time.
- Pass `time_from`, `time_to`, or both to apply inclusive bounds. Use Unix
  seconds (number or numeric string) or ISO 8601 with `Z` or an offset.
  In a store that counts in local days, both `lcm_recall` and `lcm_grep` also accept
  `YYYY-MM-DD` in its time zone; the tool's own description then says so. A date for `time_from` starts the day
  and a date for `time_to` includes the day through its last instant. The
  response names the zone in `time_zone`. Write `2026-11-25` for the date.
  Raw-message bounds in `lcm_recall`, `lcm_grep`, and `lcm_load_session` use the
  message's own time when the host gave a trustworthy one (not before 2000 and
  not more than 5 minutes after LCM stored it), else its stored time. Summary matches
  use overlap with the covered span, falling back from a missing endpoint to
  the other endpoint, then to creation time. Read the applied bounds in
  `time_window` (seconds, with `null` for an omitted bound).
- `include` selects all, summary, or verbatim hits.
- A recorded summary or chunk backlog sets `degraded: true` and reports `summary semantic index catching up` or `chunk semantic index catching up`. Rows from the current turn alone do not raise the chunk reason when the last scan found no backlog, at most 64 rows arrived after it, the caller is the foreground session, the record belongs to the store's current chunk profile, and automatic chunk catch-up is active. A reader that spans sessions always keeps the reason. A recall made before the next turn's first message is stored treats the latest stored turn as the current one. The summary reason includes `(N rows not yet embedded)` when the count is known. On cloud stores with an existing chunk record, an append sets the chunk catch-up marker. Active cloud catch-up clears it when the backlog is covered and retries uncertain rows automatically when regular work drains or stalls. For inactive cloud catch-up and remote Ollama, only manual chunk backfill clears the marker and only `--retry-uncertain` resends uncertain rows. Rows still uncertain are reported as `<corpus> semantic index has N rows awaiting /lcm embed backfill --apply --retry-uncertain --corpus <summary|chunks>`. Coverage values describe the kNN scan.
- `indexed` as the first key, for example `search by meaning covers 12,400 of 50,000 messages so far`: the local index is still being built, newest messages first, and more than 200 messages (or more than are indexed) are missing. The messages it has reached are found by meaning and by words, the others by words only, so for those a question in the words of the old message finds more. With the default content policy, tool results are counted but have no vectors, also in a complete index: they are found by their words. It goes away when the index is complete; asking again right away changes nothing. Until then most of the page is what the words find, and its last quarter the messages closest in meaning that are not among the first three quarters, so a low place says little about how well a hit fits. `include='summaries'` uses words only until the index of the summaries is complete; it does not wait for the messages.
- `detail='snippets'` is the default. Its 64,000-character `response_char_cap` covers the whole serialized JSON, including the query, envelope, provenance and a `\uXXXX` escape for each non-ASCII character (the answer carries the characters themselves), with windows off or on, skipped reads and extras. Hits are dropped from the end in rank order when needed, setting `response_cap_truncated: true`. With windows off or a skipped window read, an over-cap whole response cuts a query longer than 4,096 characters to its first 4,096 characters before stripping optional event-time fields or dropping hits. After a successful window read, the query is cut only if the no-hit envelope, including every marker the fit can add, exceeds the cap. A query cut adds top-level `query_truncated: true` (absent otherwise). On the successful windows path, the envelope fit budgets the time-order marker and can evict hits to make room for it; it does not strip event-time fields first. On plain snippets and skipped window reads, optional event-time fields give way before hits and the time-order marker is included only if it fits without evicting a hit. Optional `event_time_unavailable` and `extra_entries_skipped` markers are included only when they fit. Responses that already fit stay unchanged; no stored rows change.
- With `detail='snippets'`, a summary hit shows the 300 characters of the summary with the most different words of the question, which need not be its beginning; `lcm_expand` with its `node_id` opens what it was made from.
- With `detail='snippets'`, a message hit found by word search shows up to 300 characters around the match; a message of at most 300 characters is whole. `>>>` and `<<<` around the matches appear only where SQLite's 40-word piece already holds the whole message, or where the message itself holds such marks near the match. `lcm_grep` always shows the marked piece. Proactive recall shows the word search's short piece for a message found only by its words.
- With search by meaning on and `detail='snippets'`, the summary found closest to the question is on the page whenever any summary is. If its rank would leave it out, it changes places with the lowest summary shown, so a summary low on the page can be the closest one. Messages keep their places. This step is skipped with `min_sessions`, later statements, extra entries or session delivery.
- `detail='answer_ready'` adds bounded per-session diversity and exact-ref hydration.
- Stamped message copies (same session/conversation, source, role, tool-call id, assistant tool calls and full content, with one shared recorded occurrence time) count once against delivery, per-session, expansion and response budgets. By default unstamped rows and groups with multiple recorded times remain separate. The best-ranked member represents the group at its best-ranked position with the maximum fused score and union of arms. `duplicate_store_ids` lists the sorted other IDs when non-empty. Summaries are never grouped. Raw reads and expansion can still retrieve any ID.
- With `LCM_RECALL_HIDE_COPIES=all` (default `off`), an agent's own recall with default delivery also groups live marked message copies after fusion, including copies with different or missing host times. Only candidates can represent a family. `copy_occurrences` gives the number of live marked copies and the `latest_store_id` and `latest_timestamp` of the occurrence whose storage time is used for ranking. Ranking considers each family's latest marked copy and the candidate members, with ties going to the larger store ID. The hit keeps the representative's own timestamp and citation. Grouping does not refill an arm's candidate slots.
- `provenance.copy_filter` reports `mode: "all"`, `status: "applied"`, and the number of folded candidates in `grouped`. It is omitted if adding the receipt would exceed the response cap. Session delivery omits the receipt entirely, while time-ordered delivery, adjacent replies, later statements, a nonzero session floor and a `seen_refs` cursor keep their hits and report `skipped_delivery_mode` when it fits. Unavailable marker reads use existing grouping and report `skipped_marker_unavailable`. The read-only reader and internal recall calls keep existing grouping.
- In both details, a verbatim message hit carries `event_time` (ISO 8601 UTC, e.g. `2024-03-20T13:45:30Z`) when the host recorded when the message happened, plus `event_time_source` when known. A hit without `event_time` has no recorded event time (for example imported history): do not read its `timestamp` as one, since that is when LCM stored the row. It carries `stored` instead (`2024-03-20`, in the same days as plain dates in `time_from` and `time_to`; UTC days if the tool description names no zone): the day LCM stored it, or for imported chats the day it was written if the source said so, otherwise the day the chat began or the day of the import. Summary hits carry `stored` and neither event-time field. If the response has `event_time_unavailable: true`, the event time could not be read (`event_time_unavailable_reason` is `deadline`, `read_error`, or `response_cap` when the fields were dropped to fit the response size cap), so a missing `event_time` there says nothing about the row.
- The full-text arm matches word forms (porter stemming: `visited` finds `visit`) once the stemmed index is built; until then, or if it fails, it uses the unstemmed index. Those are English endings. Of a longer word in Cyrillic script it also searches the beginning, in either index (`серверами` finds `сервер`). `provenance.fts_index` is `stem` or `plain` and names the index that answered. `lcm_expand_query` and summary search stay unstemmed, and `lcm_grep` by default uses the stemmed index only when it finds nothing with all words as typed. `/lcm status` and `/lcm doctor` show `stem index: ready | backfilling <indexed>/<messages> | absent`.
- With embeddings on, the full-text arm's best match is kept in the ranked window (`LCM_RECALL_FTS_ANCHOR`, default `true`). `provenance.fts_anchor = {fired, position, delivered}` reports whether it moved, its 1-based slot, and whether it is among the returned hits (`null` when it did not fire; `answer_ready` citation and per-session rules and the response cap can still drop it).
- With `LCM_RECALL_SUMMARY_EVENT_TIME=true` (default `false`), summary hits and session-delivery summary leads carry `event_time_start` and `event_time_end`: when the summarized events happened, from the host times of their stored source messages (sources without a host time, or no longer stored, do not count), plus `time_uncertain: "carried"` when one of those times was carried. A summary without them has no recorded event time, unless the response has `event_time_unavailable: true`: spans are dropped like `event_time` to fit the response size cap, and that marker is itself left out only when it would evict a hit. In session delivery, a summary lead whose span does not fit the session budget is dropped whole, with no marker. A summary hit's `timestamp` is an LCM storage time (its newest source's, else its own creation time), never when the events happened; session leads carry no `timestamp`. `provenance.summary_event_time_unavailable` (`deadline` or `read_error`) means the span could not be read for any summary in that response.
- With `LCM_RECALL_ADJACENT_REPLY=true` (default `false`), the rank-1 raw hit and question hits among the top three can bring their next stored same-session/conversation reply from the other role (never older than the source by event time) directly after them, within the same hit limit and existing caps. Tool, tool-call, empty and subagent replies are skipped without walking further. Inserted/moved hits carry `adjacent_to` and arm `adjacent`; `provenance.adjacent_reply` lists the pairs whose reply is among the final delivered hits (left out in answer_ready when it does not fit the cap). A read failure or deadline cancels the step and adds `provenance.adjacent_reply_unavailable`. Session delivery and internal recall skip it.
- `recall_snippet_window_hits` (env `LCM_RECALL_SNIPPET_WINDOW_HITS`, YAML `lcm.recall_snippet_window_hits`) is off by default (`0`). Set N (clamped to 25) to give the first N selected message-excerpt hits in `detail="snippets"`, from chunk (vector) or keyword search, windows of up to 2,400 characters centred on the matched chunk, else the keyword match, else the query match; shorter messages come back whole. Each window carries `snippet_window` offsets, lengths and truncation metadata. Summary hits, adjacent replies and hits without hydrated content keep their existing snippets. Ranking and selection are unchanged. Larger snippets can mean fewer hits fit under `response_char_cap`; the response then sets `response_cap_truncated: true`. A skipped window read keeps the original snippets and reports `snippet_window_skipped` (`deadline` or `read_error`). Proactive recall ignores this setting. `answer_ready` and `delivery_unit="session"` are unchanged. Invalid values (including bools and negatives) warn and use `0`; environment overrides YAML.
- `recall_extra_entries` (env `LCM_RECALL_EXTRA_ENTRIES`, YAML `lcm.recall_extra_entries`; environment overrides YAML) is off by default (`0`). The value is a cap (clamped to 25); a call appends at most min(cap, floor(L/2)) extras from ranks L+1.. in snippets-only hits delivery, where L is the call's delivered limit (`limit` clamped to 25): at cap 25, L=20 → 10 extras and L=25 → 12. Extras are not counted in `total_results`; the candidate pool and rerank window are still sized from L. Each extra has exactly `kind`, `store_id`, `session_id`, `event_time`, `window` (up to 300 characters centred like snippet windows), and `extra=true`; `event_time` is the row's own host time, or null for summaries, missing rows and rows whose time was carried from a neighbour; summaries and missing rows use their own snippet. Duplicates of full hits (including `duplicate_store_ids`) or earlier extras are skipped without refill. Full hits and existing envelope fields stay unchanged; extras are dropped from the end to fit the response cap. A skipped read reports `extra_entries_skipped` (`deadline` or `read_error`). Response-cap truncation of full hits or exhausted ranking gives no extras or reason flag. Internal recall, `answer_ready` and session delivery ignore it. Invalid values warn and use `0`.
- With `LCM_RECALL_DELIVERY_ORDER=time` (default `score`), the selected hits are delivered oldest to newest by event time, with untimed and summary hits last; `hits[0]` is then not the best match, so read each hit's `score`. `provenance.delivery_order` is `"time"` when its marker fits. Successful snippet windows budget that marker during fitting and can evict ranked tail hits for it. If the marker does not fit, snippets fall back to score order.
- When a usable vector corpus is present, the first full-text arm gets at most a quarter of the request budget. If that capped search expires and no semantic arm returns a hit, for example because the provider cannot be resolved or reference-strict summaries yield only leads, it runs once more under the remaining deadline. `provenance.fts_rerun: true` marks that response (#265). A busy full-text worker pool leaves full-text coverage at `none` without setting request `timeout`. The first attempt or summaries-only fallback reports `full-text arm skipped: workers busy`. A busy re-run keeps the capped reason and adds `full-text rerun skipped: workers busy`.
- `provenance.elapsed_ms` appears only for a request timeout (also one reached while a vector arm hydrates its hits), a full-text time cap, or a vector scan deadline, including a scan stopped by `recall_scan_budget_s`. A vector row cap alone leaves it absent. So does a deadline confined to answer-ready hydration, reranking, or reads for snippet windows, adjacent replies, later statements, duplicate and copy-family markers, event times, or extra entries. A hydration read interrupted after its scan completed also leaves it absent. A deadline reached while session delivery reads its rows is a request timeout and adds the block. It reports integer milliseconds for `total`, `scope`, `provider` (local provider fallback), `fts`, `embed_summary`, `summary`, `embed_chunk`, `chunk`, and `fusion`, omitting stages that did not run. `fusion` includes hydration and reranking. Timing counts toward the response cap. When the agent invokes `lcm_recall` through the plugin's tool dispatch (the native tool or the registered tool), it logs one `LCM recall timing:` INFO line without query text, IDs, or retrieved content. Its `fts_runs` lists outcomes for recall's own full-text arm in order (`ok`, `capped`, `expired`, `busy`, or `error`), separated by commas, or reports `none` when that arm did not run. It excludes the opt-in later-statements search. A recall the plugin runs internally writes no such line, and neither does the read-only MCP reader.
- Follow each result's `expand_hint`: verbatim hits use `lcm_expand(store_id=...)`, current-session summaries use `lcm_expand(node_id=...)`, and cross-session summaries use `lcm_expand(node_id=..., session_id=...)`. Reach for `lcm_load_session` when the whole transcript is wanted rather than one node.

### `lcm_load_session`

Use after a session ID is known. It enumerates raw rows in chronological `store_id` pages; it is not search.

- Continue with `after_store_id` from `next_cursor`.
- Increase `max_content_chars` only within its hard bound.
- Recover a truncated individual row with `lcm_expand(store_id=..., content_offset=...)`.
- From a branch, a page of the chat it was branched from also carries `branch_point_store_id` (see `lcm_expand`).
- Set `include_exact_ref=true` when transcript rows will feed exact evidence or computation.

Use Hermes `session_search` for host-tracked sessions that are not present in `lcm.db`.

## Time-bounded recall

### `lcm_recent`

Use for `today`, `yesterday`, `Nd`, `week`, `month`, `date:YYYY-MM-DD`,
`month:YYYY-MM`, `week:YYYY-Www` (ISO week), or `last Nh` (an exact rolling
interval). Calendar periods are days of the store's time zone. A store that Hermes opened empty with a recent release has the zone
in which Hermes tells you the date, so `today` and `yesterday` mean the user's own. The response names the zone
in `time_zone`; without that key the periods are UTC days. `window` stays in UTC. While
the rollups are rebuilt for a new zone, the reader answers from summaries: first with the reason
`time_zone`, then section by section with the usual ones, such as `rollups_unavailable`, until each
period is ready.

Composed responses are newest first. A newly composed section's `source` is `rollup` for a
ready closed period or `summaries` for summary evidence. The open day and rolling
hour windows use summaries and uncovered messages. When a closed day has
summaries in the active session and its rollup is missing or stale, the reader can
request a background build; the current response uses the evidence already
available. Check `coverage` and
`incomplete_reasons` before making exhaustive claims. For dates with results, also
check the section's `coverage_proof` for uncertainty. `empty_ranges` identifies
verified empty days, with the open day checked up to now. The reader checks
the conversation family by stored time first, then checks the family and up
to 256 recorded predecessor hops per family session by event time. It uses
trusted host times for rows owned by the conversation or with a blank
conversation ID. Other rows use stored time.
Each message counts for one day: the day it was sent, if its host time can be trusted and it was stored at least five
minutes (300 seconds) after that day had ended, else the day it was stored. A time that Hermes carried over from an
earlier message is not trusted, nor is one of a row that belongs to another conversation or to a session the reader
does not reach. A copy, stored again later with the same chat, sending time, role, text and tool fields, has the day of
the first row, unless it was stored again in the first five minutes after that day: then it counts for the new day.
Two senders that are both known make two messages, not a message and its copy; a first row without a sender counts as
the first row of one of them only.
A message sent at 23:59 and stored at 00:02 counts for the new day and is shown there with its own time, 23:59.
A stored text and the summaries of a day hold only messages of that day. A summary that also holds others is not shown
there: the day's own messages in it stand beside the text, and so does a message that was stored later. A copy is no
news of the day it was stored again, and on its own day it is left out if the first row stands in that answer.
`lcm_retrieve` still gets such a summary as a lead.
Messages beside a text do not keep a week or month from its own text; they are named beside that, too.
A text that turns out to hold another day's message (an older release wrote it, or a sending time was filled in later)
is not served, and neither are its week and month: `rollup_miss` says `other_day`, the answer comes from the summaries,
and the reader asks for a background build of that day, its week and its month. Until those are built, a long answer is
made of days. A store that builds its texts the older way keeps serving them, made of whole summaries.
Without the observed-time index, the reader uses the
stored-time index once per session for the window, and finds no copies: one is listed beside its first row, and a copy
of a 23:59 message that was first stored at 00:02 stands on both days. Setting `LCM_EVENT_TIME_DATES`
to `false` limits the reader to stored-time checks in the conversation family: each message counts for the day it was
stored, and texts and answers are made as before this rule: a summary is shown whole on each day it touches, and a day's
text is made of all its summaries whole unless its own messages in the shared ones fit. So a text can hold another day's
news. A text made with the setting on is written anew once if it takes a summary apart or leaves one out.
A `/new` carry-over without a predecessor link, raw rows absent from the store,
and a failed write of a predecessor link can leave earlier content out of reach.
`unknown_ranges` identifies unvisited dates and dates whose event-time check
could not verify coverage. The reader checks newest days first. An incomplete
chain or a deadline cut leaves the affected dates `uncertain` and preserves
stored-time content already found.
A deadline during the stored-time pass reports `deadline` in `incomplete_reasons`,
and dates already read but not yet event-checked read `uncertain`. A deadline
during the event-time checks reports `uncertain` only.
A complete legacy response retains its bytes, apart from what is added about other chats.
A composed response also carries the legacy rollup sections unchanged (with `kind`,
`period_kind` and `period_start` instead of `period` and `source`). When a
composed section serves the same ready rollup, for example with an uncovered tail,
it serves that rollup once. A replay listed beside a stored text is the one
exception to both: it adds `uncovered` to that section, and a full answer shortens
the text. A stored text returned alone, because the days don't fit beside it, also
gets `uncovered` for the messages no summary holds: the three newest by number, the
count of all of them, and `load_rest` calls for up to four sessions.
With more than eight runs, a range list gives their count and first and last dates.
`limit` is the maximum number of returned sections. `more_days` lists older periods
with content, and `total_sections` includes them.

Open summary leads with `lcm_expand(node_id=..., session_id=...)`, using the
lead's session when present. Leads may also appear in the top-level `leads` list.
`more_node_ids` groups additional handles by
session. Open uncovered messages with `lcm_expand(store_id=...)`. Open omitted summary
parts through their leads.
`uncovered` names the messages that a section's text lacks: no summary covers them yet, they were stored late, or their
summary also holds another day's. The newest section with such messages gives their words in `messages`, and so does
each older one that lacks late messages or some from a shared summary. An older one with nothing but messages that no
summary covers yet names up to three of them, with their count and the call that loads the others. They stand in the order they were sent: a line with the
date and its time zone, then `#<store_id> HH:MM <role>: <text>`. Tool calls stand by
name, tool outputs only as a count; open one with `lcm_expand(store_id=...)`.
Up to a quarter of the room is kept for the person's own words in them, so a long text can be shortened for them; else
summaries and rollups keep their text, and the messages get the room that is left of the 20,000 characters. If they don't all fit, a few words of each
stretch of the day (ended by a pause of 30 minutes or after 12 messages) come first as far as
there is room, then the person's words, the answers, and more of each. A gap says
how much it leaves out, a shortened message how many characters.
`messages_left_out` and `messages_shortened` count both, and `omitted` counts the
messages left out. If everything stands there, no `load_rest` is given. If the
section has a `coverage_proof`, perhaps not all messages were read: the first line
says so, there is no `messages_left_out`, and `omitted` doesn't count what is missing.
Of more than 2,000 such messages in one section only 2,000 are read, the late ones first, then the newest; the first
line counts the others.
If a stored message begins with one of LCM-X's own summaries, `messages` shows only
the words behind it.
When `uncovered.load_rest` is present, follow its named `lcm_load_session` calls
with the supplied `session_id`, `time_from` and `time_to`. Page with `next_cursor`
as `after_store_id` until done. Each call reads a range in one session and may
return messages from other days.
If uncovered messages were left out and `uncovered.load_rest` is missing, ask
`lcm_recent` for that single day. The call may be missing because there was no
room, or because the lookup failed or ran out of time.
These bounds
use the same trusted host time or stored-time fallback as `lcm_load_session`.
A stored row can carry LCM-X's own summary in front of the person's words. If
LCM-X marked the row as a possible copy when it stored it, the summary matches one
stored for this chat, or for a chat that it continues, letter by letter, and a
blank line or nothing follows, `lcm_load_session` shows the row without it: its
content starts with `[summary taken off]`, and `content_offset` says where the
words begin in the stored row. Such a row is left out if nothing stands behind the
summary, or if an earlier message of the user in the same list and conversation
has the same words and host time. In doubt it stays.
`lcm_expand(store_id=...)` opens such a row in the same form, a left-out one too.
Every other row is shown as it is stored. If it begins with a summary of LCM-X,
that summary is not the person's words.
A `partial` entry gives a lower bound on the range to read in a sampled or
uncertain section. `load_rest_more_sessions` counts additional sessions without
a named call. That count is also a lower bound for a partial section.
A very busy day may omit messages whose host time lies on another day.
Sessions that the sample did not show may also be missing.
A sampled count is a lower bound. For exact raw-message windows, use `lcm_grep` with
explicit `time_from` and `time_to`. With local days enabled, pass the same
plain date for both bounds to search the whole day.

#### Other chats

When chats besides the running one hold messages of the window, the answer starts with `other_chats_note`, which says how many chats and messages. `other_chats` lists them, newest first, each with `platform`, `start`,
`end`, `messages`, how many of these are `tool_results`, and `load_rest`, the calls that read it (one for each of its
newest four sessions; `load_rest_more_sessions` counts the others). The sessions of one conversation are one chat. What
Hermes' `/branch` copied counts once, in the first chat, on the day it was said. A day of such a chat is not in
`empty_ranges`. `coverage` is `incomplete`, with the reason `other_chats`, while a chat stands there without content, does
not fit or was not read. `complete` means that every chat and day was looked at, not that all of their text was read or is
shown: what a chat's text lacks stands beside it, as `content_truncated` and `left_out` (how many messages and summaries). If the time was over before all chats were looked at, the days without messages so far are in
`unknown_ranges` with the reason `other_chats`.

`content` holds what a chat has for the window: for each day its ready day text or its summaries, then the messages
they do not cover, as `#<store_id> user: ...`. Open one with `lcm_expand(store_id=...)`. A text of more than one day
has a line `[YYYY-MM-DD]` before each day. Tool results are not in it. Long texts are shortened first, the agent's
answers most; if that is not enough, single messages are left out, the oldest first, and `left_out` says how many.
Both set `content_truncated`. A chat without `content` has nothing but tool results there, or no room was left.
`in_sections` means that the running chat's `sections` hold summaries or words of this chat, because it is that chat's
last finished session; they are not repeated. Days that are not in `sections` stand in `content`.

All of it shares the 20,000 characters. The summaries and day texts of the running chat have the room of before.
(One exception: when they fill the answer, a day that only another chat has splits a range in `empty_ranges` in two, which can
cost them a few characters.) What
they leave goes half to that chat's own `messages` and half to the other chats, at least 2,000 characters if there are
so many; each side also gets what the other does not need. Both reads share one time limit, and the running chat is
read first. If less than about 800 are left, the note says only that they did not fit; an answer that is full to the
last characters says nothing about them. `limit` counts only the running chat's sections.
With `LCM_RECENT_OTHER_CHATS=false` nothing is added: `lcm_recent` reads the running chat with its last finished session only
and says nothing about others. Elsewhere than at the computer that session still has to have been said there, as below.

This is about `lcm_recent` only. An agent has one memory: with `lcm_recall`, or `lcm_grep` with `session_scope='all'`, it can
search every chat that LCM-X has stored, from any chat. Whoever talks to an agent in a group talks to an agent that knows its
other chats, too.

Whose chats count:

- Asked at the computer (command line, Desktop): all other local chats of the store. Of the chats from messengers and
  other apps the note says only how many the store holds for the period, that it does not know whose they are, and
  the `lcm_grep` call that searches them.
- Asked anywhere else (a direct chat, a group, a channel, a thread, a hosted room, any other app): only the earlier
  sessions of the same conversation, with exactly the same conversation id. Another topic of the same direct chat is
  another conversation, unless Hermes is set to join them. A chat that Hermes gave no conversation key keeps the answer of before.
- Asked at the computer, but not by the person: none, and the answer of before. That is a turn that another agent wrote
  (Hermes puts such a question into a Desktop chat), a turn that Hermes starts by itself (a result that wakes the chat, a
  message sent with `hermes peer dm`), a chat that an agent starts with `hermes chat -q` and a kanban worker. If LCM-X can't
  see who asks, it also counts as not the person.

Outside the computer a session counts only if all of this is certain:

- **It began in this conversation.** LCM-X writes that down when Hermes makes the session's first agent, before the first
  turn: at that moment Hermes' database has no message of the session yet. When something was said or stored plays no part,
  so a turn that was stopped, failed or ran for an hour costs nothing. A session that a compaction or `/branch` made from
  another one takes over what is noted for that one. LCM-X also records when a session is held in another conversation or
  came with messages it doesn't have, as with an old, imported or moved chat.
- **The dashboard and `hermes serve`.** By default (`dashboard.sessions: gateway`) Hermes runs their chats in the gateway.
  What you type there into the messenger's running session then counts as said here, as Hermes itself treats it; the
  messenger gets the answer, but not your message. Reading a session there changes nothing, and an older one that goes on
  there is left out.
  Where the dashboard runs chats itself (`dashboard.sessions: legacy`, agents that Hermes Cloud hosts, an old Desktop's own
  backend, or a machine on which no gateway runs and Hermes may not start one), opening a messenger's session marks it as from elsewhere, even if you only read it. From then on `lcm_recent`
  leaves out the whole session after `/new`; the sessions before and after it are judged on their own. If that mark can't be
  written, LCM-X also checks the stored messages for a local platform, and the next agent in the same process tries again.
- Every message LCM-X stored of it was said in this conversation.
- LCM-X has no record that messages in it were taken over from another conversation.

Sessions from before this version have no such note. They are left out, except the last finished session of a direct chat
(Telegram, Discord, WhatsApp, Signal, Mattermost, iMessage over BlueBubbles, SMS) or of a client of the API server.

The summaries of a day count only if that holds for all messages behind them; otherwise the day's own messages stand there,
and there is no `load_rest`, which would open what is left out. There is none either if not everything of the period was
looked at: more than 400 messages without a summary, or the time was over. What is not certain is left out, and the note says so. This
also goes for the last finished session of the running chat, for the `lcm_recent` search that `lcm_retrieve` runs, and with
`LCM_RECENT_OTHER_CHATS=false`; the last two leave such a session out as a whole. In the running session itself nothing changes. Ready day texts of
other sessions are used only at the computer. The note ends with one fixed sentence on what the
answer covers (only an answer that is full to the last characters lacks it, and one with `LCM_RECENT_OTHER_CHATS=false`) and gives no hint of any other chat, so a day in
`empty_ranges`, and `coverage`, speak only of this conversation.

A local chat that also holds messages from a messenger or another app, at whatever time, is only counted, because its
summaries can cover both. The same goes for a chat that goes on from such a chat, and for a `/branch` whose first chat was
elsewhere or is no longer in Hermes' database. If that database can't be read, or not in time, the chats it was not asked about
are only counted, too.

Scheduled jobs, subagents, webhooks, batch runs, `/background` runs, the preview helper of Desktop and sessions on the
ignore or stateless lists never count.

Known limits:

- A Desktop chat sees the chats of its own profile and those stored without a profile (older command-line chats, editor
  sessions). A command-line chat has no profile in its id, so it sees the chats of every profile that shares the store.
- Profiles that share one store are not reliably kept apart: the chats of two of them can have the same profile in their ids.
- After a profile is renamed, a Desktop chat does not see the chats under the old name.
- A scheduled run, a kanban worker, or a run started with `--source tool`, that carries a local platform is listed as a
  local chat.
- A message that was stored after its day stands under the day on which it was said. It can come a second time in the
  summary or day text of the next day. A message that was stored twice can stand there twice.
- A `/branch` is known by its marker in Hermes' database. If Hermes has deleted the branch itself, nothing tells that it was one:
  copies count twice, and the copied words of a group chat count as local. The same goes for a branch that Hermes compacted
  before LCM-X was installed. A branch's own summary of copied words can repeat what the first chat says.
- A day on which only a chat from a messenger or another app has messages is not in `empty_ranges` either.
- A summary that `/new` carries over from a chat elsewhere that LCM-X never stored counts as local.
- The answer stays in the record of the chat that asked, so whoever writes or reads there later can get those words.
- An agent that takes Hermes' mark off before it starts `hermes chat -q` in its terminal, or types into an open chat, looks like
  the person.
- A few turns of the person get the answer without other chats: one that Hermes resumes after a restart, and hidden turns of
  Desktop (goals, preview). A `/branch` of a chat that Hermes keeps as `oneshot` (`hermes chat -q` without a terminal) or `tool` is
  only counted.
- Outside the computer these sessions are left out, and the answer says that something is:
  - sessions from before this version, except the last finished one of a direct chat, as above. Elsewhere "yesterday" can
    therefore miss one session after the update, until the next one has ended;
  - a session held in two conversations, such as after `/handoff` or `/resume`;
  - the first session of a thread that was opened with `/branch`;
  - one that had a message before its first turn: a turn that failed before Hermes could make an agent (a login that ran out),
    a message that an agent sent into the chat right after `/new`, a scheduled job's message that Hermes puts into the chat
    (`cron.mirror_delivery`), and in Telegram groups with `observe_unmentioned_group_messages` whatever was written before
    somebody addressed the agent;
  - one whose beginning LCM-X couldn't note: Hermes' database couldn't be read, or the gateway ended before a busy store could be
    written. This also hides it as the last finished one;
  - one of an API client that Hermes first hears of with the message itself (`/v1/chat/completions`). Its last
    finished session is still shown, as before, if LCM-X had stored its first turn before the second request came.
- If LCM-X is switched off while a chat that began here goes on in another conversation, and the chat then comes back, LCM-X
  can't know it: those words count as said here. The same goes for a message that another agent sends into such a chat while
  it is resumed elsewhere (`/resume --all`), if it comes back before anybody wrote there.
- Words from the dashboard or `hermes serve` can still show after `/new` if LCM-X couldn't record the opening and the
  stored words carry no local platform. For example, the dashboard may run without LCM-X or LCM-X may be set to ignore
  the turn. When the messenger reloads those words, it stores them under its own platform.
- Words from elsewhere can also show if the very first note in a store fails and the gateway ends before retrying.
- The check of the stored messages covers the opened session itself, not a branch of it: if the note can't be written and somebody
  makes a branch in the messenger before the next try, words from the dashboard can show through a summary of that branch. The same goes for a compaction that LCM-X has no record of.
- One very long conversation can use up the half second before any of its text is read. The note says so.

## Exact evidence and computation

### `lcm_compile_evidence`

Use when a question needs multiple named facets, exact operands, conflict handling, or latest-state reasoning. Supply one bounded semantic proposal over already retrieved exact refs. When deterministic parsing yields only the catch-all `answer` facet, the proposal may provide up to 12 unique generic `requested_facets`; otherwise those facets can only extend, never erase, deterministic requirements. The proposal is only a hint: every requested facet must be closed by product-validated exact evidence, and product code revalidates every ref, unique quote span, entity, date, value, unit, distinct key, role, and source. Use `answer_sufficient` for a specifically answered open-ended question; require `finite_coverage` or `computation_sufficient` for exhaustive counts, lists, or arithmetic. On `partial`, `conflicted`, or `unknown`, preserve uncertainty and the ordinary answer path.

### `lcm_evidence_pack`

Use after bounded baseline refs exist. It validates/hydrates exact refs, keeps occurrence and observation time distinct, deduplicates, and may return a canonical computation trace. It returns evidence, not final prose. Open-cardinality stays partial unless coverage is product-verifiable.

If a message begins with LCM-X's own summary, this tool, `lcm_compile_evidence` and `lcm_compute` take evidence only from
the person's words behind it. A quote from the summary is refused with `quote_is_from_lcm_x_summary_not_from_the_person`:
quote the person's words, or look for the original message. A message that is only a summary, or a proven copy, is missing for
these tools (`missing_source_row`). One stored as a file with a summary in front gives no evidence from its stub.

### `lcm_compute`

Use only over exact cited evidence validated by the compiler for supported date intervals/filters, distinct counts, compatible-unit sums, directed or absolute differences, ordering, and latest-state selection. Invalid spans, mixed units, ambiguity, or unsupported closure fail closed.

## Default-off advanced paths

- `lcm_memory` is hidden until `LCM_ENTITIES_ENABLED=1`. `lookup` searches a name and up to 8 aliases across this profile, with cited sessions, event/write-labelled times and optional question-ranked mentions. Compatible assertion facts appear only with assertions on; `list` groups assertion subjects by namespace. Counts/times cover all matching rows; snippets stay capped. Carried times include `time_uncertain: "carried"`; question ranking searches all entity matches independently. No writes or model calls; namespace ambiguity stays visible.

- `lcm_query_state` is hidden until `LCM_ASSERTIONS_ENABLED=true`, then queries the same-database assertion sidecar.
- `lcm_retrieve` is hidden until `LCM_ADAPTIVE_RETRIEVAL_ENABLED=true`. It is the default-off bounded adaptive controller, is not required for ordinary recall, and must not replace the stable workflow above without measured benefit.
- Its searches through `lcm_recent` answer with single summaries, which can be opened with `lcm_expand`, also when a ready day, week or month summary exists. A direct `lcm_recent` call still uses those.

Both host paths advertise the other 13 schemas by default. `LCM_DISABLED_TOOLS`
hides any named tool, including a flag-enabled one. Cached dormant calls still
return their existing `status: disabled` responses.

## Operator tools

`lcm_status`, `lcm_inspect`, and `lcm_doctor` report health and metadata. They do not replace content retrieval.

`lcm_status.embeddings` reports `enabled` and, when enabled, `summary` and `chunk`
entries for active profiles. Each entry gives `provider`, `model`, `catchup`
(`remaining` as a boolean or count, `operator_retry` count, and `updated_at` as
ISO 8601 UTC or `null`), and the `/lcm status` backlog estimate string `behind`.
A missing or malformed catch-up record is `null`, including records with wrong
field types. The estimate reads `"unknown"` when it is unavailable, exceeds
the status tool's per-profile time bound, or the in-flight count cannot be read.
An unreadable profile can appear as `{"behind": "unknown"}` alone.
`held_chunks` (`embedding_held_chunks` in `/lcm status`) is present only while this process's automatic
passes hold chunks after a rejected request: their number, when the first is tried again, and the manual
command that skips the wait.
