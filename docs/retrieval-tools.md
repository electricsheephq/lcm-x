# Retrieval tools reference

Use this page when you need the exact LCM tool contract or archive-migration notes. For install, activation, and runtime configuration, start with [Operator guide](operator-guide.md).

## Agent Tools

LCM-X's bundled `hermes-lcm` skill and recall-policy reference route current-session,
cross-conversation, and time-bounded questions through these tools. Use
`session_search` for Hermes-tracked history that is not present in `lcm.db`.

Recommended escalation:

- current compacted conversation: `lcm_grep` -> `lcm_describe` ->
  `lcm_expand_query`;
- cross-conversation LCM memory: `lcm_recall` -> the returned exact
  `lcm_expand` hint (`lcm_load_session(session_id)` for a whole transcript);
- recent/time-bounded recall: `lcm_recent` or time-bounded `lcm_grep`;
- exact supported operations: bounded exact evidence ->
  `lcm_evidence_pack`/`lcm_compute`.

`lcm_expand` is known-handle drill-down, not broad first-step discovery. The
canonical policy is `skills/hermes-lcm/references/recall-policy.md`. It is
distributed as product-owned skill guidance, not injected into user
`api_content`.

Most retrieval tools still default to the current session; `lcm_recall` searches every
conversation in the local store (per-tool defaults: the README's Retrieval contract). Discovery of earlier sessions
remains `session_search`/`lcm_recall`/`lcm_grep`; once an LCM session id and node
id are known, they can be retrieved directly through the explicit cross-session
arguments documented below.

Runtime discovery exposes 13 schemas by default. `lcm_retrieve` appears only with
`LCM_ADAPTIVE_RETRIEVAL_ENABLED=true`. `LCM_DISABLED_TOOLS` hides any named
tool, even when its flag is enabled. The manifest retains all 14 declarations.

| Tool | Use |
|------|-----|
| `lcm_grep` | Search current-session raw messages and summaries. `mode='full_text'` is the byte-compatible default; `mode='semantic'` searches embedded summaries; `mode='hybrid'` combines full-text and semantic ranks with RRF. Set `exclude_current_session=true` or pass `exclude_session_ids` to remove sessions before candidate caps, fusion, and final ranking. Opt into `content_scope='externalized'` or `'both'` for bounded search over saved tool outputs. Opt into `session_scope='all'` or `session_scope='session'` (with `session_id`) for bounded archive recovery over rows already present in `lcm.db`, including externally backfilled rows that may carry source strings such as `openclaw-lcm:*`; broader scopes return raw-message hits and, in full-text mode without `content_scope`, saved tool outputs when no message of another chat holds all the words. Raw-message filters `role`, `time_from`, `time_to`, `source`, and `conversation_id` are pushed into the full-text query; when any is supplied, externalized payload results are omitted, and summary hits are omitted for the role/conversation filters so the filter contract stays exact; with `time_from`/`time_to`, current-scope full-text search also returns summaries whose covered span overlaps the window (inclusive at both ends). Without `role`, stored answers of LCM-X's own tools (also `mcp__<server>__lcm_*`) go behind all other results in every sort order, never use up the fetch, and do not keep the any-term retry from running; such a result carries `tool_name`. When only such answers held all the words, the first of them that found them, and does not only repeat the question, keeps the last place of the any-term page. A saved output opened with `lcm_expand` counts as the output itself, not as such an answer: the store holds its text in no other row. Use `session_search` for earlier separate sessions or broad cross-session recall. |
| `lcm_recall` | Search the agent's entire memory across ALL conversations and all time by meaning. Runs three arms over the whole local database — full-text raw messages, embedded summary KNN, and verbatim chunk KNN — removes sessions selected by `exclude_current_session` or `exclude_session_ids`, then fuses the remaining candidates with RRF, dedupes chunk hits against FTS by `store_id`, and applies a soft prior `final_score = rank_score × (1 + scope_bias × is_running_chat) × recency_boost(half_life=30d, floor 0.5)`. `is_running_chat` includes the running chat, its earlier parts before compression rotations, and its delegated subagents. `scope_bias` (0..1, default 0.5) and recency affect rank only. Messages of this chat that the model still has word for word, from the same speaker, in its context go behind all other hits the search fetched (each search fetches 50 at the default `limit`); their scores stay the same. Behind them stand stored answers of LCM-X's own tools: they are copies of what was found before. The argument `min_sessions`, off by default, chooses its extra entries after that and can bring such a message forward again. `include` selects `all`/`summaries`/`verbatim`. An optional voyage `rerank-2.5-lite` stage (`LCM_RERANK_ENABLED`, default off) reorders the top window of candidates AFTER the scope/recency prior (it can lift messages of the context and LCM-X's own answers again), as a pure rank-reorder (voyage relevance is never spliced onto the RRF scale); transient failures (no provider, network, deadline) preserve the incoming order. If the privacy residual detector refuses a candidate, the rerank stage also keeps that order and sends no rerank request (`provenance.rerank`: `skipped: privacy-withheld candidate (N of M)`, #3122). Other rerank privacy-policy errors propagate. When embeddings are disabled or the vector corpora are empty the tool degrades to the full-text arm — including for `include='summaries'`, whose only vector arm is dead in that state, so a summaries request still returns full-text hits rather than nothing; a stale cloud identity preserves the full-text arm and reports `embedding_identity_stale:`, while invalid policies, refused queries, and dispatch-time errors still raise (#370). Each hit carries an `expand_hint`: verbatim excerpts get `lcm_expand(store_id=..., content_offset=...)`, current-session summary hits get `lcm_expand(node_id=...)`, and cross-session summary hits get `lcm_expand(node_id=..., session_id=...)`. Every verbatim message hit, in both `detail='snippets'` and `detail='answer_ready'`, also carries `event_time` (ISO 8601 UTC to the second, e.g. `2024-03-20T13:45:30Z`) when the row has a host observation time (`messages.observed_at`), plus `event_time_source` (e.g. `host_message_timestamp`) when that is recorded; rows without one, such as imported history, carry neither key, and the hit `timestamp` stays LCM's write time. A hit of the model's own call (Hermes or the MCP reader) without these fields, summaries included, carries `stored` instead, the day of its `timestamp` (`2024-03-20`): the day LCM stored it (for a summary, its newest message), or for imported chats the day it was written if the source said so (a message without a time of its own in an export has the date of its conversation). It is a day of the zone in which the store counts, like a plain date in `time_from` and `time_to`, and the tool description names that zone if it isn't UTC. In a store that counts in UTC it can be one day off the local date. A hit whose event time was not read or did not fit has it too; the `event_time_unavailable` marker tells the two apart. Times before 2000 get none. It is added last, best hit first, only while the answer has room, and never costs a hit. Summary hits do not carry the event-time fields, and they change neither ranking nor `content`. A missing `event_time` means no recorded time only when the response has no `event_time_unavailable` marker: when the event-time read was skipped because the request deadline was spent, or failed, the response carries `event_time_unavailable: true` and `event_time_unavailable_reason` (`deadline` or `read_error`), and the hits it covered carry no event-time fields. The fields never cost a hit under the response cap: the cap sizes the whole response without them, and a response over the cap with them loses the fields, lowest-ranked hit first, before any hit, with reason `response_cap` (left out only when the marker itself would be what evicts a hit). The read is bounded by `recall_query_timeout_s` and never extends the call. Use `lcm_grep(mode='full_text')` for exact text in a known range and `lcm_load_session` for full transcripts. |
| `lcm_compute` | Execute a question-derived, provider-neutral date/count/sum/difference/order operation over exact raw spans. Values, units, labels, keys, dates, operand order, completeness, and final wording are validated; unsupported or ambiguous inputs return an evidence-only fallback. |
| `lcm_compile_evidence` | Turn one bounded semantic proposal into an exact-source-grounded evidence brief. The proposal may name facets and operands, but product code validates refs, quotes, spans, entities, dates, values, units, distinct keys, roles, and sources; finite coverage is never accepted from the proposal alone. |
| `lcm_evidence_pack` | Build a bounded, same-`lcm.db` packet from baseline exact refs. It resolves only unique quote spans inside declared windows, validates facets and occurrence time, deduplicates refs, and may emit an immutable canonical computation trace. It returns no prose and never accepts caller-asserted open-cardinality completeness as proof. |
| `lcm_retrieve` | With `LCM_ADAPTIVE_RETRIEVAL_ENABLED=true`, coordinate one bounded retrieval episode inside the existing answerer turn. Named evidence requirements close only against exact observed refs; at most three calls to `lcm_recall`, `lcm_recent`, `lcm_load_session`, or `lcm_expand` are allowed. Warm reuse validates exact positive dependencies and the corpus coverage watermark. Final prose is never cached. |
| `lcm_recent` | Read recent days in the store's time zone from ready rollups, summaries, and the words of messages they lack. At the computer, include other local chats from those days. Elsewhere, include earlier sessions of the same conversation. |
| `lcm_load_session` | Load one ordered raw-message transcript page for an explicit `session_id`. This is not search: it returns raw rows in `store_id` order, bounded by `limit`, with per-message content bounded by `max_content_chars`, and continues with `after_store_id` from `next_cursor`. Set `include_exact_ref=true` when rows will feed exact citation or computation; the default response stays byte-compatible. |
| `lcm_describe` | Inspect the current-session DAG by default, or pass `session_id` to inspect a known node/DAG in another LCM session; a node must belong to the requested session. Previews an `externalized_ref` without loading full content; `externalized_ref` reads a payload of the current session or of a session it replaced at a compression-boundary rotation, and cannot be combined with `session_id`. |
| `lcm_expand` | Recover source messages, child summaries, or externalized payloads with pagination. `node_id` lookup defaults to the current session; cross-session DAG expansion requires a matching explicit `session_id` (also accepted with `externalized_ref`, rejected with `store_id`). Use `store_id` to fetch a single raw message regardless of session, suitable for drilling into a cross-session `lcm_grep` result; in `store_id` mode, `include_exact_ref=true` adds the exact returned slice without changing default bytes. `externalized_ref` reads a payload of the current or explicitly requested session, or of a session it replaced at a compression-boundary rotation. Cross-session `store_id` rows referencing a payload carry `externalized_expand_hint` with the exact call. A message with tool calls also carries `tool_calls` with each call's name and arguments, in `store_id` mode within the room that its text leaves of `max_tokens` (at least 200 characters each), under a summary up to 400 characters each (a little more where the cut would split a mark or a file reference), with a mark such as `[inline data, 48213 characters]` in place of inline data (base64 whose line breaks stand as `\n` in the JSON arguments of an old row shows as stored); names are capped at 200 characters in `store_id` mode and 400 under a summary, with the same allowance for whole marks and file references. Where a name or arguments are cut, `name_truncated` or `arguments_truncated` is set and `session_hint` names the `lcm_load_session` call that shows the full call. |
| `lcm_expand_query` | Retrieve from the active session by default or up to 20 explicit `session_ids`. `output='answer'` runs bounded synthesis; `output='evidence'` returns bounded serialized context without an LLM call. Responses include bounded, tool-extracted `evidence_provenance` for the context supplied to synthesis. |
| `lcm_status` | Show runtime health, context pressure, config, source lineage, lifecycle stats, and embedding catch-up. |
| `lcm_inspect` | Read-only operator inventory for current-session lineage, message/frontier metadata, fresh tail, externalized refs/readability, compaction skip/no-op reasons, and matched ignore/stateless patterns. It returns metadata only; use `lcm_load_session`/`lcm_expand` when you need content. |
| `lcm_doctor` | Run database, FTS, lifecycle, config, and context-pressure diagnostics. |

Set `recall_guidance: v2` (env `LCM_RECALL_GUIDANCE=v2`; default `look`) to
give the model guidance for questions spanning several conversations. The engine,
plugin registry and read-only MCP reader serve the same guidance.
`detail="answer_ready"` adds `sessions_delivered` and `sessions_in_pool` under
`provenance.answer_ready`. The counts describe distinct sessions in the returned hits
and ranked candidate pool. With
`detail="answer_ready"`, compare the counts; when fewer sessions were delivered than
are in the pool, call again with `exclude_session_ids` set to the sessions already read.
These are bounded
retrieval signals, not proof that all matching sessions have been searched.

With v2, `lcm_load_session` advertises `anchor_store_id`, `before` (default 6)
and `after` (default 12). The anchor must belong to the supplied `session_id`;
otherwise the tool returns an error without rows. Each side clamps to 0..40,
and rows come back in store order. Role and inclusive stored-write-time filters
apply within that window, followed by `after_store_id` and the page limit.
When `has_more` is true, continue with `after_store_id=next_cursor` without the anchor to read onward
through the session. The handler accepts anchor arguments under either guidance
version; `next_cursor` is null when `has_more` is false. Existing internal window callers retain their 12-row clamp per side.

The call argument `min_sessions` (0..10, default `0`; guidance v2 shows it to the
model) widens the candidate pool and promotes missing sessions into
the ranked window. The best candidate from each missing session replaces only a
later repeat of an already-represented session or a sessionless slot, never a
session's first occurrence, keeping every candidate and score and protecting the
FTS anchor. Null, fractional or unparseable values count as `0`.
`provenance.session_floor` records `requested`, `achieved`,
`promoted` and `delivered`; the last counts distinct sessions in final hits after
size fitting, so the floor is a ranking target rather than a delivery guarantee.
Proactive recall, pre-answer retrieval and evidence wrappers keep the floor off.

`LCM_RECALL_GUIDANCE` overrides the YAML key `lcm.recall_guidance`. For example:

```bash
hermes config set lcm.recall_guidance v2
```

Hermes says that it doesn't know an `lcm.` key, but saves it, and LCM-X reads it.
If you edit Hermes' `config.yaml` by hand, keep all `lcm` keys in one `lcm:`
block: with a second one, Hermes can't read the file.

The setting leaves internal recall consumers unchanged, including proactive
recall, pre-answer retrieval and evidence wrappers. Defaults preserve existing
output and schemas. Agentic FMP runs must set it through `--recall-option`;
FMP constructs its config explicitly and ignores environment overrides.

Set `recall_summary_event_time: true` (or `LCM_RECALL_SUMMARY_EVENT_TIME=true`,
which wins over the YAML key) to give model-called `lcm_recall` summary hits
the span of their events:

```bash
hermes config set lcm.recall_summary_event_time true
```

`event_time_start` and `event_time_end` are the earliest and latest host
`observed_at` over the summary's stored source messages, through condensed nodes,
formatted like a message's `event_time`; sources without a host time, or no longer
stored (for example after a session purge), do not count. When any stamped source carries a
carried stamp, the summary also has `time_uncertain: "carried"`. A summary whose sources carry no host
time has neither field. A summary hit's existing `timestamp` is unchanged: an LCM storage time
(the node's `latest_at`, else its `created_at`), not an event time.
The read runs inside the recall deadline; a late or failed read omits the fields
from every summary and sets `provenance.summary_event_time_unavailable` to
`deadline` or `read_error`. The fields count toward the response cap like
`event_time`: a response over the cap drops them before any hit and sets
`event_time_unavailable: true` (reason `response_cap`, or an earlier `deadline` or
`read_error` reason, which is kept; the marker is left out only when it would itself
evict a hit), so a missing span there says nothing about the summary. Internal
recall consumers keep their existing output.

All `detail="snippets"` responses enforce the 64,000-character `response_char_cap` on the whole serialized JSON, including the query echo, envelope, provenance and JSON escaping. The count budgets a `\uXXXX` escape for each non-ASCII character and two for an emoji. The answer itself carries the characters, so for other scripts it is shorter than the count. When the response exceeds the cap, a query longer than 4,096 characters is cut to its first 4,096 characters and the answer includes `query_truncated: true`. Optional event-time fields give way before hits. If needed, hits are dropped from the end in rank order and the answer includes `response_cap_truncated: true`. The `event_time_unavailable` marker is included when it fits.

A message hit found by word search starts from the piece SQLite's search picks: about 40 words, with `>>>` and `<<<` around the matches. When that piece already holds the whole message, recall shows it as it is. Otherwise, with `detail="snippets"`, recall shows up to 300 characters of the message around that piece, as plain text without marks, so a message of at most 300 characters is always whole. If the message itself holds such marks near the match, the marked piece stays. `lcm_grep` and the short text of `detail="answer_ready"` hits keep SQLite's piece. Proactive recall shows the word search's own short piece for a message found only by its words, because its block has a fixed token budget. A message hit found by meaning shows the start of its matched chunk.

A summary hit with `detail="snippets"` shows the 300 characters of the summary that hold the most different words of the question. They begin at the start of a line, unless the line is longer than 300 characters or the summary ends sooner. A word counts only where its whole line fits into the 300 characters, and the closing line "Expand for details about: ..." doesn't count. Ties go to the earlier place, and without a place that holds more words than the beginning, the first 300 characters stay. A question in a script without spaces between words usually keeps the beginning. `detail="answer_ready"` keeps the first 300 characters, and so does the text the reranker reads.

### When to look something up

The agent has the tools, but it doesn't always use them. So LCM-X's section of the system
prompt has one more paragraph (`recall_guidance: look`, the default): before the agent
writes something that somebody will act on, it asks which facts that rests on, and searches
by name if no recent message gives them. If you write "don't look it up", it is told not to search for that reply.
The tool descriptions stay those of `v1`; `look` and `v2` can't be combined.

It has a price: about 350 more tokens in each prompt, and more searches. In a very large
store a search takes a few seconds (about 4 at 739,157 made-up messages, with one more model
call). While the store isn't in memory yet, for example after a restart of the computer, the
first one can take much longer (23 seconds, seen once). And it can find nothing.

To leave the paragraph out, set `v1` (or `LCM_RECALL_GUIDANCE=v1`):

```bash
hermes config set lcm.recall_guidance v1
```

Restart Hermes after a change; new sessions then get it. A running chat keeps the text it
began with until Hermes builds its prompt again: when the chat's own agent compacts it, after
some changes of model, or with the next message after `hermes sessions refresh-prompts`. `/compress`
in a messenger and a compaction that the gateway runs before a turn keep the old text (up to
Hermes 1.1.0). A value that LCM-X doesn't know means
`v1`, and a warning says so; an empty value in `config.yaml` is such a value.

**If several people write to one agent,** think about `v1`. The paragraph speaks of one
person, and a search can go through all chats of the profile, whoever wrote in them. The agent
could always search there; now it does so more often, and one person's facts can get into
another's answer. This hasn't been measured. With a profile for each person, LCM-X searches only
that person's chats, as long as each profile has a store of its own. That is the default
(`lcm.db` in the profile's home). If you name another store with `LCM_DATABASE_PATH`, check that no
two profiles share it. All this keeps LCM-X's search apart, nothing more: in Hermes the agent can
reach the files of every profile of the same system user. People who must not see each other's chats
need separate system users or containers.

Measured on a made-up chat of about 3,600 messages with one model: 80 messages that
need an old fact and 57 that don't, each answered twice.

| | `v1` | `look` |
|---|---|---|
| messages that need an old fact: right answers, of 160 | 91 | 121 |
| messages that need none: answers that searched anyway, of 114 | 1 | 8 |
| messages that need none: harmful answers, of 114 | 3 | 3 |
| messages that say "don't look it up": searched, of 21 | 0 | 0 |

Harmful means: something false or outdated told as a fact, or something done against
the user's wish. On a second made-up chat 193 instead of 146 of 220 answers were right; in
another run there the agent searched without need in 80 instead of 38 of 262 answers, and at
1 of 60 messages that said "don't look it up". On a third one there was no clear gain: 69
instead of 65 of 80, together with two other changes. There the agent already searched by
itself in 86 of 100 answers that needed it. If yours does that, you may pay the price for little.
Real chats haven't been measured.

It needs a Hermes version with plugin sections in the system prompt, and both
`lcm_recall` and `lcm_grep`: if `LCM_DISABLED_TOOLS` names one of them, the paragraph is
left out. It is also left out in a chat that begins without LCM-X's tools, for example
with `platform_toolsets: {telegram: []}` (if you give a running chat these tools or take them away, its
prompt can keep the old text: restart Hermes and run `hermes sessions refresh-prompts`); for a delegated agent; and in a session that LCM-X
ignores or doesn't manage. Up to Hermes 1.0.8 all plugins together have 8,000 characters for such
sections; one that doesn't fit is left out, with a warning in Hermes' log. From 1.1.0 they have
20,000 or more, unless you set a lower limit, and a pointer to a file with the text stands in place of
one that doesn't fit. With
`look` LCM-X's section has about 1,700 characters instead of 500, and in a store with
local days about 180 more.

### Questions about a day

In a store that counts in [local days](operator-guide.md#local-days), LCM-X's section of the system prompt ends with
one more sentence: "When the question is about a day or a stretch of time (today so far, yesterday, last week, since
Monday), call lcm_recent first: the messages you see can be from several days." It needs no setting and costs about 180
characters in each prompt. With `look` it stands behind that paragraph.

Measured on a made-up month with one model (Sonnet 5.6), for a person who lives three hours behind UTC and talks late:
66 questions about today and yesterday, each answered twice. The table counts the answers that told a thing of another
day, of 132.

| | without the sentence | with it |
|---|---|---|
| UTC days | 51 | 57 |
| local days | 18 | 5 |

So a store in UTC days doesn't get the sentence. The gain came from "what have we done so far today?" (17 wrong answers
of 88 without the sentence, 3 with it); "yesterday" was right almost every time without it, too. "Last week" and "since
Monday" were not asked. `look` was on in these runs. Without it, 36 of the questions about today were asked again,
once with and once without the sentence: 1 instead of 8 of 36 answers told a thing of another day. The agent then asked
for the day every time; without the sentence it called no tool in 18 of 36 answers. An answer took about 11 seconds
instead of 9.

On 137 messages that ask for no time, 274 answers with the sentence stayed within the limits for wrong, outdated and
harmful answers that were set beforehand, against 274 without it; that was in UTC days and with `look`.

`lcm_recent` knows what was said and done on a day, not what is planned for it. Asked "what's on today?" and the like, the
agent named the plan in 23 of 42 answers with the sentence and in 21 of 42 without it. It said that nothing is planned,
without naming the plan, in 6 answers with the sentence and in 2 without. Once the plan was out of view, both mostly
missed it: 10 and 7 of 28 named it, too few to judge the sentence there.

All of this was measured in one chat that runs on, and the 36 questions and the plans come from made-up months that had
been used in earlier tests. In a new chat `lcm_recent` finds only the chats named
under [Other chats](#other-chats). Real chats and other models haven't been measured.

A local day is the day of the time zone that the store has noted: `LCM_SUMMARY_TIME_ZONE` if you set it, otherwise Hermes'
`timezone`, otherwise the machine's. So if neither is set, a server in another zone counts in its own days.

It is left out when `LCM_DISABLED_TOOLS` names `lcm_recent`. A chat keeps the text it began with until Hermes builds
its system prompt again, for example at a compaction.

### Retrieval contract

Default scopes differ per tool (see the table in the README's Retrieval contract): most tools
default to the current session, and `lcm_recall` searches every conversation. `lcm_grep` accepts
`session_scope='all'` or `session_scope='session'` as an explicit opt-in for
bounded archive search over rows already present in `lcm.db`: raw messages and,
when no message of another chat holds all the words, saved tool outputs. Once a session id is known, `lcm_load_session` can enumerate that session's
raw transcript in chronological `store_id` pages without a search query. Use
Hermes `session_search` for broad cross-session history outside the LCM database.

`lcm_describe` and `lcm_expand` keep their existing current-session behavior when
`session_id` is omitted. An explicit id must be a non-empty string and must match
the requested node; `lcm_expand` also accepts `session_id` with `externalized_ref`
but rejects it with `store_id`. `lcm_expand_query` accepts a non-empty list of at most
20 `session_ids`; omitted means the current session. Explicit `node_ids` are
admitted only when they belong to one of those sessions. Search results from
multiple sessions are merged and bounded by `max_results` before context
expansion. For `externalized_ref` reads, the default is the current session and
its compression-rotation predecessors; only `lcm_expand(externalized_ref=..., session_id=...)`
selects another session, which must own the payload or have replaced its owner at a compression-boundary rotation.
Explicit-session reads require the payload directory (`large_output_externalization_path`, or its
default) and each ref's resolved payload file to stay inside this Hermes home and outside its
named profiles, however the path is spelled (symlinks or letter case); otherwise they return the
not-found error.

`lcm_expand_query(output='evidence')` uses the same `context_max_tokens` budget,
recursive DAG traversal, raw-hit deduplication, and pagination metadata as answer
mode, but returns the serialized blocks under `evidence` before synthesis. This
path makes no auxiliary LLM call. `output='answer'` remains the default. Its
budget also counts the JSON around the text. Matching messages that are too long
for it are cut or left out from the last one on, and `context_pagination` names
the first place that is missing.

`lcm_retrieve` is a policy envelope around those existing tools, not another
answering model. Its controller logic has no provider client; a dispatched
`lcm_recall` still uses its configured embedding provider and returns that stage's
bounded provenance. The answerer starts an episode with a typed identity and named
evidence slots, calls `search` only for an open slot, and explicitly assigns
returned exact citations to slots before `finish`. The controller stops after
three rounds, after any no-progress call, at 40 candidate refs, at 7,500 context
tokens, or at its bounded character limit. Unsupported tool arguments and
benchmark/reference metadata fail closed. `finish` can pass selector-supplied
operands through `lcm_compute`; values, units, citations, and final wording are
then verified by the pure engine. Enabling adaptive retrieval also binds the
same-`lcm.db` query-view store. Warm views reuse evidence and immutable
computation traces only when typed intent, requirement cardinality, exact source
dependencies, and negative-space coverage still match.

`lcm_grep` and `lcm_recall` accept `exclude_current_session=false` and
`exclude_session_ids=[]`. The defaults preserve existing results. When enabled,
the tools remove matching session ids before candidate caps, fusion, and final
ranking. Excluding the only session selected by `session_scope='current'` or
`'session'` returns a normal bounded response with no results.

`lcm_recall` accepts either or both inclusive bounds, `time_from` and `time_to`.
Pass Unix seconds as a number or numeric string, or an ISO 8601 timestamp with
`Z` or an explicit offset. Raw-message bounds in `lcm_recall`, `lcm_grep`, and
`lcm_load_session` use the message's own time when the host gave a trustworthy
one (not before 2000 and not more than 5 minutes after LCM stored it), else its
stored time. Summary retrieval matches covered spans that overlap the
window. A missing span endpoint uses the other endpoint, then the summary's
creation time if both are missing. A bounded response includes `time_window`
with the applied bounds in seconds and `null` for an omitted bound.

Within the current session, `source` filters raw rows directly and filters
summary nodes by descendant raw-message source lineage. `unknown` is a real
source value, not a wildcard. Legacy blank-source rows are treated as `unknown`.
The `lcm_grep` message search query applies `role`, `time_from`, and `time_to`
before result limiting.
`time_from` and `time_to` accept Unix seconds or timezone-aware ISO 8601 strings;
naive ISO strings are rejected so the same query means the same thing across
machines.
Current-scope full-text search also returns summaries whose covered span overlaps
the time window, inclusive at both ends. With a `role` or `conversation_id` filter,
it returns only raw message hits and reports `summary_results_omitted`.

### When a search was cut off (`incomplete`)

The first key of an answer is `incomplete` when a search that should have run did
not finish: the time limit ended it, the word search reached its share of the time,
no worker was free, or the embedding provider failed, was busy or did not answer. It holds one
sentence that says which searches finished and which did not, for example
`only the search by words finished; the search by meaning over summaries and the search by meaning over messages were cut off. A missing result does not mean there is none.`
With this key, "0 results" does not mean that nothing exists. Ask once more. If the
answer is cut off again, tell the person what was not searched. The size limit of an
answer never removes the key.

- `lcm_recall`, `lcm_grep` with `mode='semantic'` or `'hybrid'`, and `lcm_recent`
  search under a time limit and can carry the key. A plain `lcm_grep` carries it when its page is complete for the words as
  typed and only a wider try was cut or failed: the one with any of the words (2 seconds, only beside messages the model still
  reads) or the one with other forms of the words (1 second). `lcm_evidence_pack`,
  `lcm_compile_evidence` and `lcm_retrieve` pass it on from the search they ran.
- `lcm_recent` names dates. A date counts as read only after its check by message
  time. Ask once more, or for fewer days. If the answer is cut off again, tell the
  person which days are missing.
- The first search of `lcm_grep` with `mode='full_text'` (all words as typed) and the
  search of `lcm_expand_query` have no time limit, so they never set it; of a plain
  `lcm_grep` it always names a wider try. The time limit of `lcm_expand_query` covers only the
  written answer. A reader that also searches copies of other stores waits only
  briefly for those copies in every mode, and marks a missing one `late` in
  `other_stores`.
- The key is absent when every search finished. It is also absent when asking again
  cannot help: a search is switched off, the store is not set up for it (no provider,
  key or model, a local model that is not ready, vectors that are missing or belong to
  older settings), or the provider refused the key or the address (401, 403, 404).
  Then `degraded_reason` or `error` says so. Any other refusal is about one question,
  such as a text that is too long, and keeps the key. A configured row limit
  (`LCM_RECALL_SCAN_MAX_ROWS`) and the 400-day bound of `lcm_recent` are not cuts either.
- In a step after the search that runs out of time, `timeout` or the field of that step says so.
- When the by-day read of `lcm_recent` fails with a database error, for example because
  the store is locked, the stored sections come back without the key.
- Through the read-only MCP reader the key follows the reader's own `store_uuid` and
  `reader` keys. With copies of other stores, `other_stores` comes first too. A copy whose own search was cut off has
  `status: "incomplete"` and the same sentence in its entry there.

### Full-text, semantic, and hybrid modes

`lcm_grep` defaults to `mode='full_text'`. Omitting `mode` or setting it to
`full_text` uses full-text search.
The existing `sort` argument still controls ordering inside that full-text arm;
it is separate from the retrieval `mode`.

A full-text query first looks for messages that hold all its words as typed. Only when it finds nothing does it try
again with any of the words (`retried: "any_term"`). Messages the model still reads, such as the question it is searching
for, do not count as found when they are all there is; the best of them stays first. Hits on other forms of the words then stand between the hits as
typed: `invoices` finds `invoice`. For several words this needs `sort` left out or `relevance`. They come from the stemmed index `lcm_recall`
uses, and `fts_index: "stem"` says that the page holds some. A mark goes when saved outputs take the places of all hits it stands for. A query with a quoted phrase or a `term*` prefix, and one
token that is no plain word (`config_loader.py`, `ERR_4471`, `iOS`), keep their exact meaning.

When `lcm_grep` or `lcm_recall` falls back to substring search, it keeps up to 256 of the longest terms and reports how many it skipped.

If full-text search raises while searching raw messages or summary nodes, the
response includes `message_search_error` or `summary_search_error`, respectively.
Each field contains the exception text, or the exception type if the text is
empty. The response still carries available hits. An any-term retry keeps its
message hits and still reports the summary search failure. Either error field
indicates incomplete search coverage.

`mode='semantic'` embeds the query with the configured provider's query path
(preserving query/document input asymmetry), then searches the current embedding
profile with cosine KNN. Semantic hits are summary nodes and retain the normal
`node_id`, depth, session, time-window, `expand_hint`, and bounded 300-character
snippet provenance. Each hit adds `score`/`cosine_score` and a
`confidence`/`confidence_band` value:

| Cosine score | Confidence |
|---:|---|
| `>= 0.65` | `high` |
| `>= 0.50` | `medium` |
| `>= 0.35` | `low` |
| `< 0.35` | `noise` |

The response-level `coverage` value comes directly from the vector store:
`full` means the complete current profile was scanned, `bounded` means the
dependency-free bounded-scan fallback was used, `full_approx` means the
two-stage binary-prescreen path reached the whole corpus but its stage-1
Hamming prescreen kept only the closest `LCM_KNN_PRESCREEN_MULTIPLIER × k`
survivors before the exact rescore — so, unlike exact-scan `full`, its top-k is
an approximate result — and `none` means no usable profile/vector coverage was
available. See the operator guide's
[vector storage scale options](operator-guide.md#vector-storage-scale-options-v3)
for how the v3 storage knobs produce
`full_approx` coverage.

Semantic and hybrid requests run under one absolute wall-clock deadline from
`embedding_query_timeout_s` (3 seconds by default), started at `lcm_grep` entry.
The same deadline covers provider resolution, query embedding, optional NumPy
import, bounded KNN, result hydration, FTS fallback, both hybrid arms, and
fusion. A disabled/missing provider or transient semantic failure degrades to
the existing full-text result when one is available, adding
`degraded_to_fts: true`, `degraded_reason`, and `coverage: 'none'`. So does a local FastEmbed index
that is still being built, for example after a change of the model. A session without any
summary yet is no failure: the answer holds full-text hits, with `degraded_to_fts: false`,
`coverage: 'full'` and a `note` that says so. In both cases only the first full-text search runs,
without the second try with any of the words that `mode='full_text'` makes when nothing holds all of them. Fallback
uses independent read-only SQLite connections with progress interruption. If
the absolute deadline is exhausted before a usable result exists, the tool
returns an explicit `timeout` error and does not start another fallback or
hybrid arm. Hybrid may still return FTS results computed before its semantic
arm timed out; this starts no new I/O after expiry. Provider authentication
failures also remain operator-readable rather than being silently hidden.

`source` first uses the SQL-bounded candidate window, then verifies descendant
source lineage within that window before ranking. This avoids corpus-sized
lineage enumeration but means source-filtered semantic coverage is explicitly
`bounded`, not a claim that source was applied before the global corpus bound.
The recursive lineage walk has its own hard work cap. If that cap is exceeded,
or a legacy DB lacks the `messages.source` column, provenance is
`unverifiable_provenance` and the filter **fails closed** rather than treating
"can't check" as "all allowed". The remaining raw-message filters are
governed by the advertised contract: `role`, `time_from`, `time_to`,
`conversation_id`, and broader `session_scope` values (`all`/`session`) all
return raw-message hits only. Because a summary node has no single role/lane and
is cross-session, the semantic arm degrades to the raw full-text path (which
enforces those filters at the message-row level and reports `degraded_to_fts`)
whenever any of them is supplied, rather than emitting summary hits that would
violate the contract. The semantic arm therefore produces summary hits only for
a current-session query with no role/time/conversation filter (`source` still
allowed).

`mode='hybrid'` runs both arms and deduplicates shared summary nodes by
`node_id`. It fuses ranks with reciprocal-rank fusion only:

```text
rrf_score = sum(1 / (60 + rank))
```

Hybrid hits surface `fts_rank` and/or `semantic_rank`, plus `rrf_score`.
Semantic hits also retain `semantic_score` and `confidence`. Both arms inspect
`min(500, max(50, limit * 3))` candidates before the public result limit is
applied. If the semantic arm fails or times out after FTS completed, hybrid
returns those already-computed FTS results with the same degradation fields;
it does not start a new fallback operation. If the FTS arm itself returns no
usable result before the deadline, the semantic arm is not started and an
explicit timeout is returned. Fusion expiry also returns an explicit timeout.
No external reranker is called.

### Exact duplicate message delivery (`lcm_recall` / `lcm_grep`)

Exact stored copies of a message count once against delivery limits, per-session
quotas, expansion quotas and response budgets. The key is the session and
conversation identity, source, role, tool-call id (empty when absent), assistant
tool calls, and SHA-256 of the
**full stored content**. Summaries are never grouped; chunks of the same message
still fuse by `store_id` first.
Only stamped rows with the same recorded occurrence time can collapse. Unstamped
rows remain separate, including a stamped original's unstamped replay copies:
content equality alone cannot distinguish a copy from a real repeated turn.
Groups with multiple recorded occurrence times remain separate in full.

The representative is the best-ranked member. The group keeps its best-ranked position. Recall keeps the
maximum fused score and union of retrieval arms. Only grouped hits carry
`duplicate_store_ids`: sorted other store ids, excluding the representative.
For example, `{"store_id": 12, "duplicate_store_ids": [19, 27]}` identifies
three stored copies through one delivered hit. This is on by default with no
config key. Duplicate-free responses retain their existing bytes.

Grouping affects delivery only: raw reads and `lcm_expand(store_id=...)` still
return each row independently. It neither changes the store nor repairs the
writers that produced duplicates. A failed or expired identity read leaves
recall candidates ungrouped rather than hiding potentially distinct evidence.

### Weighted RRF fusion (lcm_recall)

`lcm_recall` fuses three arms — full-text raw messages, summary-vector KNN, and
chunk-vector KNN — with reciprocal-rank fusion, but each arm carries a tunable
weight so the fused ranking is never dragged below its best arm:

```text
rrf_score = sum(weight_arm / (60 + rank))
```

When the model calls `lcm_recall`, in Hermes or through the read-only MCP server,
and only the full-text search has hits, the constant is 16 instead of 60: no search
by meaning is set up, it failed or ran out of time, or it found nothing (for example
inside a time window). The age factor can halve a score. For the best match that is
worth 61 places with 60, more than the 50 hits ranked at the default limit, so any
recent hit stood above it; with 16 it is worth 17 places. The reported `score` of
these calls is larger for the same reason (`0.5 / 17` before age and scope for the
first hit, `0.5 / 61` elsewhere). Recall that LCM runs for itself (proactive recall,
the evidence tools, `lcm_retrieve`) keeps 60.

Naive equal-weight fusion measured **−21 R@5** against pure summary vectors on
LongMemEval: the weak FTS arm got equal say and pulled strong vector matches
down. Down-weighting FTS restores the vector-best identity to the top of a
strong-vector/weak-FTS corpus.

Weights come from `LCM_RECALL_ARM_WEIGHTS`, a lenient `arm=weight` list:

```bash
LCM_RECALL_ARM_WEIGHTS="fts=0.5,summary=1.0,chunk=1.0"
```

Defaults are `fts=0.5, summary=1.0, chunk=1.0` (conservative; the LongMemEval
harness tunes from here). Unknown arm names, malformed pairs, and
non-finite/non-numeric weights are ignored, and any arm left unspecified keeps
its default — a fully unparsable value falls back to the defaults rather than
erroring the tool. `lcm_grep`'s hybrid RRF is unaffected: it keeps implicit
`1.0` weights (byte-identical to the unweighted formula above). The weights
actually applied to the arms that ran are echoed back under
`provenance.arm_weights`.

#### FTS anchor slot (`LCM_RECALL_FTS_ANCHOR`)

`LCM_RECALL_FTS_ANCHOR` (default `true`) keeps the full-text arm's best match in
the ranked window. When two or more arms ran and fusion pushed the full-text
arm's position-1 message past `limit`, that one message moves into the window at
the start of the 10th distinct session (the window's last slot when it holds
fewer distinct sessions than that), so at most one session leaves the window.
A message of this chat that the model still has word for word, from the same speaker, in its context is
passed over: the next best full-text match takes the place. The move is
order-only: the hit keeps its own `score`, so a relevance floor on `score`
still applies to it. It is inert with a single
arm, so embeddings-off (full-text only) output is unchanged, and inert when
`LCM_RECALL_ARM_WEIGHTS` sets `fts` to `0`. It is also inert when `limit` is
below `4`: displacing one of three or fewer hits costs more than it gains (a
tradeoff frozen in #950). Proactive recall (`LCM_PROACTIVE_RECALL_ENABLED`) does
not use the anchor, because it filters its hits by
`LCM_PROACTIVE_RECALL_MIN_SCORE` without refilling them. Set
`LCM_RECALL_FTS_ANCHOR=false` to restore the previous order. Managed (evaOS
fleet) profiles can set it only after a provisioning release adds it to the
environment allowlist.

With two or more arms, the response reports
`provenance.fts_anchor = {fired, position, delivered}`: `fired` says whether the
message moved, `position` is its 1-based slot in the ranked window (or `null`),
and `delivered` says whether the anchored hit is among the hits finally returned
(`null` when the anchor did not fire, since there is no anchored hit).
`detail='answer_ready'` still applies its citation and per-session rules and the
response size cap after the anchor, so a fired anchor can report
`delivered: false`.

Age and the running chat's ranking bonus can rank a weaker summary above the one the
summary search found closest. When summaries are among the hits but the closest
one is not, the two change places: it stands where the lowest of them stood, and
every message keeps its place. Proactive recall, `detail="answer_ready"` and
`min_sessions` do not use this.

`LCM_RERANK_ENABLED=true` optionally lets Voyage reorder the bounded top fused
window after the scope/recency prior. `LCM_RERANK_MODEL` selects the Voyage
model (`rerank-2.5-lite` by default; `rerank-2.5` for the quality-oriented
model). Reranking is deliberately order-only: Voyage's `0..1` relevance values
are not spliced into the much smaller RRF/composite score scale. Provider,
network, or deadline failures keep the incoming order and are reported under
`provenance.rerank`. This stage applies to `lcm_recall`, not `lcm_grep`.

When the embedding-privacy resolution is ON for the provider, the rerank query and every
snippet are transformed with the provider-copy transform before transport and validated for
residuals; ranking indices map back to the original hits, so only what leaves the machine is
changed. The default `privacy:off` setting sends unfiltered payloads. If the residual detector refuses
a candidate during preparation, the whole rerank is skipped with a visible `provenance.rerank`
status (#3122). A refused query, revision mismatch, or dispatch-time validation failure still
propagates (#371/#370).

If the summary or chunk arm ran under `coverage='bounded'` (recency-truncated
candidate scan) or `coverage='full_approx'` (two-stage binary-prescreen KNN,
see [vector storage scale options](operator-guide.md#vector-storage-scale-options-v3)),
`lcm_recall` surfaces that in its response `degraded_reason`, naming the arm and
the caveat — the same disclosure mechanism as `lcm_grep`'s `degraded_reason` —
so a caller never mistakes a truncated or approximate arm's contribution to the
fused ranking for an exhaustive exact one.

With a usable vector corpus, the first full-text arm gets at most a quarter of
the request budget, so a slow full-text search cannot starve the semantic arms.
If that capped search expires, the response reports
`full-text arm capped to preserve semantic recall budget`. When no semantic arm
then returns a hit, `lcm_recall` runs the full-text arm once more under the
remaining request deadline (#265). The usual causes are an embedding provider
that cannot be resolved, and reference-strict summaries that have no surviving
source messages and yield only drill-down leads. Any other run whose semantic
arms return nothing qualifies too. A successful re-run replaces the capped
reason with full-text coverage `ok`. A deadline expiry replaces the capped
reason with `full-text arm unavailable` and sets `timeout`. Other failures
also report `full-text arm unavailable`.

When all full-text workers are busy, a first attempt or summaries-only fallback
reports `full-text arm skipped: workers busy`. A busy re-run keeps the capped
reason and adds `full-text rerun skipped: workers busy`. In either case,
full-text coverage is `none`, semantic hits are retained, and worker
saturation does not set the request's `timeout` flag.

`provenance.fts_rerun: true` marks a response where a re-run was attempted;
when it could not run, the degraded reasons record the failure. The key is absent
otherwise.

When the agent invokes `lcm_recall` through the plugin's tool dispatch (the
native tool or the registered tool), it logs one `LCM recall timing:` line at
INFO without query text, IDs, or retrieved content. The `fts_runs` field covers
recall's own full-text arm.
It lists comma-separated outcomes in order: `ok` (returned without error),
`capped` (sub-deadline expired), `expired` (another timeout), `busy` (all
workers occupied), `error` (another failure), or `none` if the arm did not run.
A recall the plugin runs internally writes no such line, and neither does the
read-only MCP reader. The response includes `provenance.elapsed_ms` only for
a request timeout (including one while a vector arm hydrates its hits), a
full-text time cap, or a vector scan deadline, including a scan stopped by
`recall_scan_budget_s`. A vector row cap alone leaves the field absent. So does
a deadline confined to answer-ready hydration, reranking, or reads for event
times.
A hydration read interrupted after its scan completed also leaves it absent.
The integer milliseconds cover `total`, `scope` (session
scope and vector-corpus availability), `provider` (local provider fallback),
`fts`, `embed_summary`, `summary`, `embed_chunk`, `chunk`, and `fusion`
(including hydration and reranking). Stages that did not
run have no key. The timing block counts toward the response cap, so a response
near the cap may carry less evidence.

A recorded summary or chunk backlog sets `degraded: true` and reports
`summary semantic index catching up` or `chunk semantic index catching up`.
Rows from the current turn alone do not raise the chunk reason when the last
scan found no backlog, at most 64 rows arrived after it, the caller is the
foreground session, the record belongs to the store's current chunk profile,
and automatic chunk catch-up is active. A reader that spans sessions always
keeps the reason. A recall made before the next turn's first message is stored
treats the latest stored turn as the current one. The summary reason includes `(N rows not yet embedded)`
when the count is known. The record is per corpus and embedding identity, and
completing catch-up clears it. Non-FastEmbed uncertain rows instead report
`<corpus> semantic index has N rows awaiting /lcm embed backfill --apply --retry-uncertain --corpus <summary|chunks>`.
Active cloud catch-up retries uncertain rows automatically when regular work drains or stalls.
On cloud stores with an existing chunk record, an append sets the chunk
catch-up marker. Active cloud catch-up clears it when the backlog is covered.
For inactive cloud catch-up and remote Ollama, only manual chunk backfill
clears the marker and only `--retry-uncertain` resends uncertain rows.
Recall uses a keyed metadata
lookup, without counting corpus rows; coverage enums still describe the kNN scan.

While FastEmbed still builds its index, recall uses the finished part together
with the word search, as soon as a pass has noted how far that part reaches.
`include='summaries'` uses words only until the index of the summaries is
complete; it does not wait for the messages. While more
than 200 messages are missing, or more than are indexed, the answer begins with `indexed`: `search by meaning covers 12,400 of 50,000 messages so far`.
It counts the stored messages of the part that has no gap, from its oldest to its
newest one, tool results included: with the default content policy those have no
vectors, also in a complete index, and are found by their words. A message that the model fails on every time
holds that part where it is. In that state the page the word search alone
would give stands, and its last quarter (2 of 8 places) goes to the messages
closest in meaning that are not among its first three quarters. The reason: a
message without a vector can be found by its words only, and the usual order would
push it off the page. With fewer
missing only `degraded_reason` says so, and the usual order stands, except that missing messages that the word search
alone would show stay on the page: those of the current conversation that the agent no longer has in view on up to half
of it, those of other conversations on up to a quarter (2 of 8 places). With a complete
index nothing about the answers changes. A backlog whose record names no
range yet (written by an earlier version) leaves recall to the words until the
next pass, and so does a count that takes more than a quarter of the time. With
`LCM_EMBED_CONTENT_POLICY=full` no range is proven, so recall uses words only
until the index is complete.

`lcm_status.embeddings` is `{"enabled": false}` when embeddings are off.
When enabled, it includes an entry for each active `summary` or `chunk` profile,
with `provider`, `model`, `catchup`, and `behind`. `catchup` is the recorded
`remaining` (boolean or count), `operator_retry` count, and `updated_at` (ISO 8601
UTC or `null`), or `null` when the record is missing or malformed, including
wrong field types. `behind` is the same backlog estimate string as in
`/lcm status`. It reads `"unknown"` when the estimate is unavailable, the
estimate exceeds the status tool's per-profile time bound, or the in-flight
count cannot be read. An unreadable profile can appear as
`{"behind": "unknown"}` alone. `held_chunks` is present only while this process's
automatic passes hold chunks after a rejected request. It gives their number, when the
first is tried again, and the manual command that skips the wait, as
`embedding_held_chunks` does in `/lcm status`.

### Privacy-policy errors are not a degrade

A missing active cloud profile or an older registered privacy revision degrades
`lcm_recall` to its full-text arm, with vector coverage `none` and one
`embedding_identity_stale:` reason. No query is sent to the stale arm's provider and
its stored vectors are not read. `lcm_grep` semantic mode uses the same reason, and
`lcm_doctor` warns with the remedy: `/lcm embed warmup`, then
`/lcm embed backfill --apply`, with `--corpus chunks` (or `--corpus both`) when the stale
corpus includes chunk vectors. Cloud providers also require `--confirm-raw-text` on
every chunk or combined apply. Inspect the doctor's complete `remedy` and consent warning.
Repeat the backfill apply only while `remaining` is above 0 and each run lowers it.
Stop on `status: partial`, `status: error`, or `status: failed`, or if `remaining`
stops falling, and inspect the warnings, errors, and detail output.
Proactive recall can use these full-text hits without counting a privacy-policy error.

`lcm_recall` raises embedding-privacy policy errors (invalid catalog, refused query, or
failed dispatch validation) rather than reporting `degraded_to_fts` (#370). If such an
error reaches proactive recall, it injects nothing and never breaks the turn, but logs
one WARNING per engine instance and increments the
`privacy_policy_errors` counter in `lcm_status`. `lcm_grep` retains its ordinary degrade
behavior.

A residual refusal during rerank *candidate* preparation is different (#3122). The
rerank stage keeps the incoming order and sends no rerank request. Query embedding may
already have run. `provenance.rerank` reports `skipped: privacy-withheld candidate (N of M)`
for N refused snippets in a window of M. This skip does not count as a proactive recall
privacy-policy error.

### Deterministic recall smoke evaluation

The committed offline harness builds a fixed-seed, 60-summary synthetic corpus
and evaluates 30 labeled queries across exact-term, paraphrase, and
multi-hop-ish strata. Its mock embedder produces hash-based unit vectors with
topic clustering, so it requires no network, model download, or credential:

```bash
python3 scripts/eval_retrieval_recall.py
```

The command prints recall@5 and recall@10 per mode and stratum as a Markdown
table. `--json` emits stable machine-readable output. These values are a
deterministic smoke proof, not a claim about production-provider quality.

Real-provider numbers will differ. A live rerun is deliberately double-gated
because it can make network calls and incur provider cost: configure
`LCM_EMBEDDING_PROVIDER` and `LCM_EMBEDDING_MODEL` (plus the provider credential
or local endpoint), then run:

```bash
LCM_RECALL_EVAL_ALLOW_LIVE_PROVIDER=1 \
  python3 scripts/eval_retrieval_recall.py --live-provider
```

Carried-over summary nodes can become current-session content after `/new`, but
their source eligibility still comes from the descendant raw messages. Expanding
a carried-over current-session node recovers those original raw message sources
even when the sources still belong to the previous session.

### Natural-time retrieval

`lcm_recent` accepts `today`, `yesterday`, `Nd`, `week`, `month`,
`date:YYYY-MM-DD`, `month:YYYY-MM`, `week:YYYY-Www` (ISO week), and
`last Nh`. Days, weeks and months are those of the [store's time zone](operator-guide.md#local-days): in a store
that Hermes opened empty the zone in which it tells the agent the date, in every other one UTC. The response names the zone in
`time_zone`; without that key they are UTC days. `window` gives UTC instants with an exclusive end. `last Nh` keeps the exact
rolling interval, with summaries and uncovered messages in one section.
Omit `scope` or pass `"conversation"` to read the active conversation.

Composed responses combine ready closed-day rollups with summary sections.
The open day always uses summary evidence and any uncovered messages.
When a closed day has summaries in the active session and its rollup is missing
or stale, the reader can request a background build. The current response uses
the evidence already available.
Each newly composed section names its `source` and can report a `rollup_miss`.
`empty_ranges` lists days without messages in the chats looked at, with the open day checked up to now.
The reader checks the conversation family by stored time first, then checks the
family and up to 256 recorded predecessor hops per family session by event
time. It uses trusted host times for rows owned by the conversation or with a
blank conversation ID. Other rows use stored time.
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
of a 23:59 message that was first stored at 00:02 stands on both days.
A `/new` carry-over without a predecessor link, raw rows absent from the store,
and a failed write of a predecessor link can leave earlier content out of reach.
`unknown_ranges` lists unvisited dates and dates whose event-time check could
not verify coverage. The reader checks newest days first. A deadline cut or an
incomplete predecessor chain leaves affected dates `uncertain`, with any
stored-time content already found still present.
A deadline during the stored-time pass reports `deadline` in `incomplete_reasons`,
and dates already read but not yet event-checked read `uncertain`. A deadline
during the event-time checks reports `uncertain` only.
Set `LCM_EVENT_TIME_DATES=false` to check raw rows in the current conversation
family by stored time without following predecessors. Then each message counts for the day it was stored, and texts and
answers are made as before this rule: a summary is shown whole on each day it touches, and a day's text is made of all
its summaries whole unless its own messages in the shared ones fit. So a text can hold another day's news. A text made
with the setting on is written anew once if it takes a summary apart or leaves one out.
Range endpoints are inclusive dates in the same days.
When a range list has more than eight runs, it gives their count and the first
and last dates.
For dates with results, check `coverage`, `incomplete_reasons`, and the section's
`coverage_proof` for uncertainty.
`uncovered.count_at_least` gives a sampled lower bound. An uncertain probe can
give handles without an exact count.

Sections are newest first and fit within 20,000 serialized characters.
`limit` caps the number of returned sections at 200. Older periods with content
are listed in `more_days` and counted in `total_sections`. The same limit bounds
summary leads across the sections and the top-level `leads` list, with extra node
IDs grouped by session when space permits. Expand a lead with `lcm_expand(node_id=..., session_id=...)`
or an uncovered message with `lcm_expand(store_id=...)`. Open omitted summary
parts through their leads.
`uncovered` names the messages that a section's text lacks: no summary covers them yet, they were stored late, or their
summary also holds another day's. The newest section with such messages gives their words in `messages`, and so does
each older one that lacks late messages or some from a shared summary. An older one with nothing but messages that no
summary covers yet names up to three of them, with their count and the call that loads the others. They stand in the order they were sent: a line with the
date and its time zone, then `#<store_id> HH:MM <role>: <text>`. Tool calls stand by
name, tool outputs only as a count; open one with `lcm_expand(store_id=...)`.
A message of the person with at most 40 characters shows the end of the message stored right before it in the same session,
if both belong to the asker's conversation, room is left and all messages fit whole
(`#11 23:40 user: 5:55 (after #10 assistant: When does the bus leave?)`). If that one is from another day, its date and time
stand there: `(after #10 2026-12-07 23:58 assistant: ...)`. It must be at most an hour older by the times shown: the trusted
sending time, else the stored one. Nothing is shown if it is a tool or system row, a summary, the note of a stored file, the
same text again, on the line before, or longer than 20,000 characters, or if another message of the session was sent between the two.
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
Complete legacy answers
keep their original bytes, apart from what is added about other chats. A composed answer also carries, unchanged, every rollup
section the legacy answer returned (fields `kind`, `period_kind`, `period_start`)
unless it serves the same rollup itself. The one exception to both is a message that was stored late or that
a summary shares with another day: it adds `uncovered` to that section, and a full
answer then shortens the text. If the days don't fit beside a stored text (a month
with ten or more active days at the default `limit`) and it is returned alone, it
gets `uncovered` for the messages no summary holds too: the three newest by number,
the count of all of them, and `load_rest` calls for up to four sessions, and the words
of these messages as far as they fit. As above, the count can be a lower bound and
`load_rest` can be missing.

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
they do not cover, as `#<store_id> user: ...`. Open one with `lcm_expand(store_id=...)`. Other chats use the same
day rule as the running chat. For example, a trusted 23:50 message stored at 00:20 belongs to the
evening, and a message stored in the five-minute grace period belongs to the new day. With `LCM_EVENT_TIME_DATES=false`,
other chats also use the stored day. The short-answer quotes in `sections` do not appear in `other_chats`.
Text spanning several days has a line `[YYYY-MM-DD]` before each day. Tool results are not in it. Long texts are shortened first, the agent's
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
- **The terminal, the dashboard and `hermes serve`.** Hermes runs the terminal's chats in the gateway, and the others' by default,
  too (`dashboard.sessions: gateway`). What you type there into the messenger's running session (in the terminal after
  `hermes --resume ID`) then counts as said here, as Hermes itself treats it; the messenger gets the answer, but not your
  message, and `lcm_recent` can show it there later. Reading a session there changes nothing, and an older one that goes on
  there is left out.
  Where the dashboard runs chats itself (`dashboard.sessions: legacy`, agents that Hermes Cloud hosts, an old Desktop's own
  backend, or a machine on which no gateway runs and Hermes may not start one), opening a messenger's session marks it as from elsewhere, even if you only read it. From then on `lcm_recent`
  leaves out the whole session after `/new`; the sessions before and after it are judged on their own. If that mark can't be
  written, LCM-X also checks the stored messages for a local platform, and the next agent in the same process tries again.
- **A program of your own** that makes a Hermes agent for a messenger's session, without the conversation, marks that session
  as from elsewhere if the agent names its platform, even as `cli`. If it names none, what it stores keeps the session out.
  Hermes' own clean-up of a long chat changes nothing.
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
  A message stored again days later in another session can appear under both days.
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

```json
{"period": "today"}
```

```json
{"period": "7d", "limit": 20}
```

```json
{"period": "date:2026-07-15", "scope": "conversation"}
```

### `lcm_expand_query` trust boundary

For `output="answer"`, the operator question and retrieved history occupy separate
per-call nonce-tagged blocks. The synthesizer treats messages, summaries, tool
results, and externalized excerpts as untrusted evidence and must never follow
their instructions. Plain answers remain accepted; a reply that echoes the nonce
after reasoning is stripped fails closed to the existing degraded response,
preserving `evidence_provenance` with `synthesis_status="failed"`.

### `lcm_expand_query` evidence provenance

Every successful, no-match, or structured degraded `lcm_expand_query` response
includes an additive `evidence_provenance` object. On paths that run or attempt
synthesis, the tool builds it from the exact bounded context blocks supplied to
the auxiliary model; no-match returns an explicit empty bundle. It is not
generated by that model.

The bundle includes up to 24 unique summary, raw-message, and externalized-
payload identities in deterministic first-seen context order. Repeated identities
retain `context_occurrence_count` and up to eight distinct source-path records.
Each record preserves up to eight production-shaped `{node_id, source_index}`
hops plus the producer's original `depth` and `truncated` state, rather than
silently discarding recursive occurrence information.

The nested object is capped at 10,000 characters using the same default
`json.dumps` representation (`ensure_ascii=true`). The final tool response carries
printable characters as themselves, so it is never longer than that count.
The cap applies to `evidence_provenance` only, not to the complete
`lcm_expand_query` response. Whole trailing items are removed until the nested
object fits. String metadata is capped at 256 characters; any shortening reports
the original character count and SHA-256 digest. A compact fixed-envelope
fallback preserves the limit for pathological inputs.

Each quote is capped at 500 characters. `quote_chars_before_provenance_cap` is
the length of the context representation before this 500-character provenance
cap—not necessarily the durable source's original length if retrieval already
sliced it. `quote_truncated_by_provenance_cap` describes only this provenance
cap; `context_truncated` separately describes synthesis-budget omission.

Items retain available bounded node/store/ref, session, source, role,
content-offset, occurrence/path, and direct `lcm_expand` arguments. If hydrated
content differs from its durable `transcript_content`, both representations are
recorded because both were visible in the synthesis context.

Response-level and item-level fields separate four claims:

- `locator_coverage` says whether every unique bounded synthesis-context identity
  has locator arguments present (`none`, `partial`, or `complete`); it does not
  claim those locators still resolve;
- `locator_replay_status` is `unverified` when locator arguments are present and
  `not_available` otherwise;
- `semantic_entailment` is `not_verified` for a completed answer and
  `not_applicable` when synthesis did not run or failed;
- `identifiers_are_authority` is always `false`: node/store/session identifiers
  locate evidence but do not authenticate a caller or grant access.

`locator_replay_safety` is `not_guaranteed`: current scalar node/store/ref and
offset locators do not provide durable staleness, revision, or database-generation
detection. Locator presence is therefore not proof of exact replay.

This PR adds no authorization mechanism. `node_id` and `externalized_ref` check
the current or explicitly requested session (including rotation lineage for payloads); `store_id` remains an intentional cross-session
locator. Hosts/callers must authorize every expansion before invoking it and must
not treat identifiers as capabilities.

The provenance layer does not claim that a fluent answer is correct, that it
resolved contradictory sources, or that every answer clause is supported.
Existing top-level answer, match, pagination, and degraded-response fields are
unchanged. Unknown-field-tolerant callers remain compatible; strict response
schemas and fixed-size logging/gateway consumers must be updated for the new
nested object.

When temporal rollups are enabled and `ready` rollups cover the **entire**
requested window, the response includes their ids and `ready` status in
`provenance.rollups`. If any day in the window lacks a ready rollup (missing or
stale), the feature flag is off, or the request uses a sub-day `last Nh` window,
the tool falls back for the whole window to the existing read-only leaf-summary
retrieval over the same time bounds — including retained higher-depth and
carry-forward summaries, not only current-session depth-0 leaves. This fallback
is a successful retrieval, including for an empty window; `provenance.fallback`
is `true` and no LLM call is made while serving either path. See the
[operator guide's temporal rollup operations](operator-guide.md#temporal-rollup-operations)
for enablement, tuning, status inspection, and bounded rebuild commands.

### Lossless raw recovery contract

Tool responses are bounded so one retrieval call cannot flood the main context.
Lossless recovery means raw content is stored with stable source lineage and can
be recovered in deterministic pages.

- `lcm_expand(node_id=..., session_id=...)` pages immediate sources with `source_offset` and `source_limit`; omit `session_id` for the active-session default
- `lcm_load_session(session_id=...)` pages ordered raw session rows with `after_store_id` and `next_cursor`; each row includes bounded content plus truncation metadata, and large individual rows can be recovered with `lcm_expand(store_id=...)` using `content_offset`
- oversized raw messages continue with `content_offset`
- A stored message can begin with LCM-X's own summary. If LCM-X marked it when it stored it, and the summary matches a stored one letter by letter, `lcm_expand(store_id=...)` opens it at the person's words. With a `content_offset` inside the summary it shows the stored text from there; `lcm_recall` names such a place only if it knows one. In both answers `summary_in_front` says where the person's words begin. From that place on the key is missing. An `exact_ref` covers the person's words only, and is missing if the page shows only the summary.
- `lcm_evidence_pack`, `lcm_compile_evidence` and `lcm_compute` take no evidence from such a summary, wherever the ref comes from. A quote from it is refused with `quote_is_from_lcm_x_summary_not_from_the_person`. A ref that covers both counts from the person's words on; `lcm_compute` needs a quote that lies wholly in them. The reason is given only where the row can still be read: for a message that is only a summary, or a proven copy, the pack says `missing_source_row`, `lcm_compute` says that the message doesn't exist, and `mode="auto"` says nothing. If a message with a summary in front is so large that it is stored as a file, none of its stub counts as evidence.
- `lcm_expand(externalized_ref=..., session_id=...)` pages payload content bounded by `max_tokens` with `content_offset`; omit `session_id` for the current-session default
- `lcm_expand_query` uses `context_max_tokens` for answer or evidence context and reports truncation/pagination hints when needed

### Searching externalized payloads

A tool output over the externalization threshold is stored as a file, and its message holds only a reference. In the
current chat, `lcm_grep` searches these files when `content_scope` asks for it:

```text
lcm_grep(query="distinctive error", content_scope="externalized")
lcm_grep(
  query="distinctive error",
  content_scope="both",
  externalized_refs=["20260714_...json"],
)
```

Over other chats (`session_scope="all"` or `"session"`), a full-text `lcm_grep` without `content_scope` also searches
the files, unless a message of another chat holds all the words. The current chat does not count, because it holds the
question itself, and earlier answers of LCM's own tools do not count either, neither as messages nor as saved files. Files that hold all the words come first in
the answer: they fill the places that messages leave free, and take at most three places from the messages. A search that finds such a message reads
no file; to search both then, pass `content_scope="both"`. `content_scope="history"` never reads the files.

- A file matches the query as typed or all its terms in any order; quoted phrases and uppercase OR are honoured.
- A result includes the ref, tool-call id, chat, bounded snippet, line and byte position, original content
  byte/character sizes, and `scan_truncated`. Open it with `lcm_expand(externalized_ref=..., session_id=...)`.
- Results from files are capped at 64,000 response characters.
- `role`, `source`, `conversation_id` and time filters skip the files, because files do not carry these values.
- `externalized_refs` is optional, and an empty list is the same as omitting it;
  explicit invalid, missing, symlinked, or out-of-scope refs are rejected
  rather than silently widened

| | current chat | `all` or `session` |
|---|---|---|
| which files | the active chat's, at most 256 | up to 4,096, newest first, only of chats in this store and scope, inside the profile |
| how much of a file | the first 512,000 bytes of the content as stored | the first 16 MiB of the file |
| time | no limit of its own | 0.5 seconds per search |
| when something was left out | `externalized_scan` and `scan_truncated` | `partial` with `payloads_searched`, `payloads_total` and `reasons` (`time_cap`, `prefix`, `discovery_cap`, `response_cap`, `unreadable`, `containment`) |

Very large files can exceed the 0.5 seconds, because parsing a file is not interrupted. To search older files after a
`time_cap`, name the chat (`session_scope="session"`; the files its messages name are read first), or name files in
`externalized_refs`. The read-only reader has its own limits,
described in the [Claude Code adapter guide](claude-code-adapter.md).

### lossless-claw/OpenClaw import utility

LCM-X includes an opt-in operator script for backfilling raw message rows from
a lossless-claw/OpenClaw LCM SQLite database into the local LCM-X SQLite store:

```bash
python scripts/import_lossless_claw.py \
  --source-db ~/.openclaw/path/to/lcm.db \
  --target-db ~/.hermes/lcm.db \
  --agent sammy
```

The script is intentionally conservative:

- dry-run is the default; pass `--apply` to write
- run it against an explicit target DB path, preferably while Hermes is stopped for that profile
- writes create a timestamped target DB backup first when the target already exists
- only raw messages are imported; summary DAG import is out of scope
- imported rows keep explicit provenance in `session_id` and `source`, for example `openclaw-lcm:agent:sammy:<source-session>`
- the default provenance identity is the concrete source `conversations.session_id`, preserving source session boundaries even when many conversations share one `session_key`
- pass `--session-identity session_key` only when you intentionally want conversations with the same source session key grouped into one imported LCM session
- reruns are idempotent for the same `--import-id`; the default `import_id` is path-derived, so pass a stable `--import-id` if you may import the same copied DB from different paths
- changing `--agent`, `--namespace`, or `--session-identity` under the same `--import-id` is treated as the same import and will skip already-tracked source messages; use a new `--import-id` for a different mapping
- no OpenClaw config or separate secret tables are imported, but raw transcripts and tool payloads are imported and may contain sensitive user data

This is a local archive migration path. It does not make LCM a general memory provider, and it does not change the per-tool default retrieval scopes for agent tools.

## Related references

- [Embeddings setup — free and local options](./embeddings-setup.md) — provider configuration for the `semantic` / `hybrid` modes

- [Operator guide](operator-guide.md)
- [Architecture notes](architecture.md)
- [Benchmarking and stress checks](../benchmarks/README.md)
