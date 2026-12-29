# Changelog

This file is the repository-root version history. Curated notes under `.github/release-notes/` exist for
every `v0.x` tag from v0.21.0-rc2 onward (plus a `v0.21.0-rc1` file with no matching tag today); older tags,
including the `v1.0.0-beta.*` prereleases, have none. GitHub Releases are published from tags (rc tags as prereleases).

## Unreleased

## v0.35.0 (more long chats keep compacting, and search finds more, faster)

A minor release, cut from main on `release/v0.35.0`. It needs Hermes 1.0.3 or newer, as v0.34.2 does; the rollback target is
v0.34.2. No table and no column is new. Changed at the defaults: the order of `lcm_recall`'s hits, vectors after each turn with
the local embedding model, day, week and month summaries from first-level summaries in new stores, read-only `/lcm` commands,
which chats `lcm_recall` prefers, and how much of large tool results a summary reads.

### Finding and remembering

- Changed: with the local FastEmbed model, new messages get their vectors right after each turn, in the background
  (#1014). Before, they got them only at the next session start or compaction, so another open chat could find them by
  their words but not by meaning. The turn does not wait for it. It is left out at default settings on machines with two
  CPUs or fewer. `LCM_EMBEDDING_AUTO_CATCHUP_ENABLED=false` turns it off. Cloud providers already worked this way;
  Ollama stays as it was.
- Fixed: after a failed encode, the local background passes repeated without a pause until the rows were tried again
  about ten minutes later. They now wait for that second try.
- Fixed: while the local embedding index is still being built, for example after a change of the model, `lcm_grep` with
  `mode='semantic'` or `'hybrid'` searched the finished part and called it complete. It now answers from the word search
  and says why, as `lcm_recall` does (Refs #1072).
- Changed: another local embedding model in the settings now takes effect after a restart. LCM-X registers it and indexes
  the store again in the background; before, the change had no effect until `/lcm embed warmup`. Until the new index is
  complete, `lcm_recall` finds the messages not yet done by their words only, and `lcm_status` shows how far it is. The former model's vectors
  are kept (Refs #1072, #3223).
- Fix: `lcm_recall` shows more of a message it found by its words (#2224). It showed the 40 words SQLite picks, often
  only half of the 300 characters it may show, and the answer could stand just outside. Where that piece leaves
  something out, recall now fills it up to 300 characters on both sides, as plain text without match marks. Which
  messages are found, and their order, stay the same.
- Changed: LCM-X's tools now answer in the letters of the text instead of `\uXXXX` codes. The same answer is shorter for
  every language with letters outside ASCII, by about a quarter in Russian and Arabic, and it decodes to the same
  content. An answer in plain ASCII does not change by a byte (Refs #2376).
- Fixed: `lcm_expand_query` with `output="evidence"` returned an empty page when the matching messages used up
  `context_max_tokens`, for example one very long message, or a small budget and an earlier search answer beside the
  message. Now the last matches are cut or left out until the page fits, and `context_pagination` says where to go on
  (Refs #2376).
- Fix: in a big history the first `lcm_recall` with a start or end date after a restart no longer loses its time by reading the messages one after
  the other to see which lie in the range. It compares the stored vectors first and then looks up only the best ones. The hits are the same.
  Stores with at most 128 MB of vectors, questions about chosen chats, and `embedding_binary_prescreen` work as before (#2748).
- Fix: in a big history `lcm_recall` about one day or one week, at any place in it, now reads only the stored vectors of that range. Before, it
  read all of them and looked up thousands of dates; for a day some months ago the time ran out. Hits, order and scores stay the same. A range
  with more than every sixteenth vector, or every 32nd when they lie scattered in the file, is searched as before. So are questions about chosen
  chats or sources, `embedding_binary_prescreen`, and stores that never received the times of the host (#2748).
- Fix: in a big history `lcm_recall` spends far less time in the search by meaning. It reads the stored vectors in pieces of 2 to 15 MB instead of
  one by one, and a question with a start date begins at the recent messages. The hits are the same. When many copies of one text are equally
  good, the ones stored last come first; before, rounding could change their order. Nothing changes with `embedding_binary_prescreen` on, with `int8`
  vectors, and for `lcm_grep`. The log names the first damaged vector once, and such a store is read one by one as before (#2748).
- Fix: a question with a start or an end date finds ordinary words in a big chat history again (#2748). The word search
  read message after message to look at its date, and the time ran out. An end date did not help at all. For a word that
  stands in more than 1,000 messages, `lcm_recall`, and `lcm_grep` over all sessions sorted by relevance, now take the
  messages of the range from two indexes that ordinary stores already have. Hits, order and fields stay the same. A store
  that never received the times of the host, for example with `LCM_IDENTITY_ANCHOR` off, has only one of them and is
  searched as before.
- Fix: a question with ordinary words no longer reads almost every message of a big chat history to find the best
  matches (#3003, #2951). `lcm_recall`, a question to `lcm_memory`, and `lcm_grep` sorted by relevance now rank inside
  the word index first and read only the messages that can still be among the first hits. The hits, their order and
  their fields stay the same. Where the index alone can't show that, the full search runs after it, and that search
  takes a little longer than before. This happens with a single word that stands in more than half of all messages, or
  with a filter that few messages pass.
- New: when a search was cut off, the answer says so first, in words. `incomplete` is then the first key of the answer and says which searches
  finished and which did not, for example "only the search by words finished; the search by meaning over messages was cut off." Before, such an
  answer could start with "0 results" and read like "nothing found". It covers `lcm_recall`, `lcm_grep` (semantic and hybrid), `lcm_recent`, and
  the evidence tools that ask `lcm_recall`. Answers whose searches all finished are unchanged.
- Fix: In a store that has no summaries yet, `lcm_recall` no longer reports its answers as degraded with "summary
  vectors are unavailable". `lcm_grep` in a session without summaries says so in a `note` and no longer counts it as
  degraded (#3430).
- New: `lcm_grep` over all chats, or over one named chat, now finds text in saved tool outputs (#3661, #2518).
  Tool outputs over the size limit are stored as files, and a search from another chat could not see into them. A
  full-text search now looks into these files by itself, newest first, up to 16 MiB of each file and for about half a
  second, unless a message of another chat holds all the words. `partial` says how many files it searched when it
  stopped early.
- Fix: a message sent on one day and stored on a later one is named with its number in the `lcm_recent` answer for the
  day it was sent, beside a stored text made of that day's own messages. Before, it was missing there without a word when
  the same summary held it and a message of the day (#3666). A message that Hermes
  only stored again later with its old time is not named. Texts built from whole summaries stay as they are.
- Changed: the description of `lcm_recall` says that a summary's `stored` is the day of its last message.
- Fix: a user message that Hermes kept and joined to the next one stands once, not twice, in a day's stored text built
  from its own messages (#3666).
- Fix: when `lcm_recent` leaves out uncovered messages of a day, its answer now names `lcm_load_session` calls with session and times filled in for up to four sessions, when there is room. Before, only the three newest could be opened from the answer (#3688).
- Fix: OpenAI-compatible and Ollama chunk backfill retries a request rejected with HTTP 400 or 413 in smaller pieces,
  so one chunk over the model's input limit no longer keeps the other chunks in its batch from being embedded. A
  rejected chunk is counted as failed, never truncated or marked embedded; automatic passes hold it for an hour
  before trying it again (#3751).
- New: Hermes plugins can resolve a recorded message key to its stored LCM-X source with a read-only lookup (#3754).
- Fix: a chunk backfill that stops because the chunk embedding model was changed while a rejected request was being
  split now releases its lease, so the backfill for the new model starts at once instead of being refused until the
  lease expires, 10 minutes by default (#3763).
- Changed: when `lcm_recall` shows summaries, the one its search found closest to the question now takes the place of
  the lowest one if it is missing. Before, age and the current conversation could leave it out. Messages keep their
  places (Refs #950).
- Fix: `lcm_recall` shows the part of a summary that fits the question (#950, #2224). A summary hit always showed the
  first 300 characters, and the answer often stood further down. It now shows the 300 characters that hold the most
  different words of the question. If no place holds more than the beginning, the beginning stays. Which hits are
  found, and their order, stay the same.
- Fix: in a search across several stores, a copy whose own search was cut off now says so in its entry (`status: "incomplete"` and
  the sentence of `incomplete`). Before, it stood there as "ok" with no hits and read like "nothing found".
- Fix: `lcm_grep` no longer names `history` as the default of `content_scope`. A model that sent this value only because it was the
  declared default missed the search in saved tool outputs of other chats. `content_scope='history'` still searches only the history.
- Fix: when a store keeps the vectors of another local embedding model, `lcm_doctor` and `/lcm doctor` say so and name
  the settings that help. Before, they said "failing" and named a command that is refused there.
- Fix: the note that the package for search by meaning is missing no longer says "English only" and "about 120 MB" to a person who
  chose another local model. It names that model, and it also comes after a question in non-Latin letters then.
- Fix: with session delivery (`LCM_RECALL_DELIVERY_UNIT=session`), the description of `lcm_recall` also tells the agent what
  `incomplete` means and that saved tool outputs are searched by `lcm_grep`.
- Fix: a search between two dates no longer moves what you said yesterday to the end because the assistant repeated it word for word
  today. A message counts as still in the agent's view only when it came from the same speaker.
- Fix: `lcm_grep` over other chats also looks into saved tool outputs when a message holds only one of several Chinese, Japanese or
  Korean words of the search. Before, that one word counted as "found". Such a file still has to hold the words as typed.
- Fix: in a summary that is one long paragraph, `lcm_recall` also shows words that stand on both sides of its 300th character
  together. Before, it showed the beginning, with only one of them.
- Fix: an earlier `lcm_grep` answer that found nothing no longer takes the last place on a page because the names of its fields
  (`session_scope`, `limit`) match the words of the search.
- Changed: when `lcm_grep` finds nothing with all words of a query as typed, its page now also holds messages with other
  forms of the words, for example `invoice` for `invoices`, between the hits it showed before. This also works for a
  single word. The question of the running chat, which is stored before the search, no longer counts as found; it stays
  first. A query that finds all its words, a quoted phrase, a prefix, a lone file name like `config_loader.py` or a
  lone error code answers as before (Refs #1021, #2798).
- New: When search by meaning is not installed, the agent's first `lcm_recall` answer in a store now carries the exact
  command that turns it on, so that the agent can tell you once, with the size of the download and that the model
  understands English only. An answer to a search written mostly in non-Latin letters does not carry it. `lcm_doctor`
  and the log name the same command, and a note that Hermes shows after an installation says where to get it.
- Fix: That command now runs as printed. Until now it asked you to look up a 40-character commit first.
- Fix: The local model's download is 67 MB, not "about 130 MB".
- Fixed: `lcm_recall` and `lcm_grep` no longer find their own earlier answers before the message those answers came
  from. An answer repeats the question and copies what was found, so after a few searches about the same thing `lcm_grep`
  could miss the message altogether. Stored answers of LCM-X's own tools now go behind every message, summary and other
  tool's result. They are still found when nothing else matches and with
  `role="tool"`, and a saved output opened with `lcm_expand` counts as the output itself. In a store written by LCM-X for
  Claude Code nothing changes: its tool results do not say which tool they came from.
- Fix: `lcm_recall` finds Russian messages when the question uses another form of the word: a question with
  `серверами` or `перезапуск` now also finds `сервер` and `перезапустили`. The same holds for other languages in
  Cyrillic script. Until now only English word endings were cut off. Questions without a Cyrillic word are searched
  as before.
- Changed: `lcm_recall` puts messages the model still has word for word in its context behind all other hits. They
  used to come first, because the current chat gets a boost, and could fill the page with text the model was already
  reading. The scores do not change. With search by meaning on, one place is kept for the best word hit; it now goes
  to the best one the model does not already have.
- Changed: without search by meaning, or when it failed or ran out of time, `lcm_recall` now keeps good word matches
  of older chats on the page when the model calls it. The bonus for recent messages used to move nearly every recent
  hit above a much better match of an older chat: it was worth 61 places against the best match, now 17. A changed
  fact whose newer message uses other words than the question now more often shows its old value, with its date,
  instead of nothing. The printed `score` of these calls is up to 3.6 times as large. Memory added without a call, the
  evidence tools, `lcm_grep` and every search that also found something by meaning keep their order.
- New: a hit of the model's own `lcm_recall` that has no event date (stored before v0.25.0, imported, or a summary) now
  says when it was stored: `"stored": "2026-07-03"`. Without any date a model often gave an outdated value as today's.
- Changed: `lcm_recall` finds messages by meaning while the index is still being built, as soon as a pass has noted how far the finished part reaches. Until now one missing message was enough to leave it to the words alone, on a new install with a long history for hours. While more than 200 messages are missing, the page of the word search stands, its last quarter goes to the messages closest in meaning that are not among its first three quarters, and the answer begins with how far the index has got (`indexed`). With a complete index nothing changes.
- Fix: `lcm_load_session` opens a chat quickly again when the store is very large. To find stored rows that carry LCM-X's
  own summary in front of the person's words, it read the chat to its end, and for each such row it searched the whole
  chat and the chats before it for the original. Now it reads only the summaries such a row names and looks up the one
  message with the same host time.
- Changed: such a row is shown with `[summary taken off] ` and the words alone, unless the same words of the same time
  stand earlier in the list. `lcm_expand(store_id=...)` shows it in the same form instead of answering "not found".
- New: while automatic embedding passes hold chunks after a rejected request, `/lcm status` (`embedding_held_chunks`)
  and `lcm_status` (`embeddings.held_chunks`) say how many, when the first is tried again, and which manual command
  skips the wait. With nothing held, the output is unchanged (#3764).
- Changed: `lcm_recall` no longer prefers the chat you closed last. Its ranking bonus goes to the running chat, also under the ids it had before a compaction, and to its subagents (#3996). The memory block that is off by default (`LCM_PROACTIVE_RECALL_ENABLED`) uses the same bonus, so a weak hit from the last chat can fall under its limit.
- Fix: while the index for the search by meaning is being built, a locked database no longer holds a `lcm_recall` question up for as long as five seconds, a search by meaning whose weight is 0 no longer has a quarter of the page reserved for it, and after a vector was deleted the finished part of the index counts again only once an indexing pass has checked it anew. A summary with a very long run of blanks behind a `<` no longer costs seconds.
- Fix: `lcm_evidence_pack`, `lcm_compile_evidence` and `lcm_compute` no longer take LCM-X's own summary in front of a
  stored message for the person's words. A quote from it is refused with a reason, and nothing is calculated from it.
  This also holds for references from `lcm_recall`, for those an agent still has from an older version, and for the stub of
  a large message stored as a file. A message that is only a summary, or a proven copy, is reported as missing.
- Fix: `lcm_compile_evidence` with `mode="auto"` counts something once if its message is stored a second time behind such
  a summary. Before, it gave no number.
- Fix: `lcm_retrieve` (off by default) now finds the person's words behind such a summary. Before, it took no evidence
  from such a message when it was opened without an offset, or when the summary was longer than 2,400 characters.
- Fix: `lcm_recall` can quote LCM-X's own summary that stands in front of a person's words in a stored message. If it
  knows the place, the `lcm_expand` call it suggests shows that text again; otherwise the message opens at the person's
  words. The new key `summary_in_front` says where these begin and how to see the summary. The `exact_ref` of
  `lcm_expand` covers the person's words only.

### Compaction

- Fix: On a Codex sign-in, OpenAI no longer compacts the chats LCM-X runs, apart from the one closing request when a turn reaches its limit of model calls (#1068). Hermes 1.0.3 and newer asks OpenAI to do so by default, a little before LCM-X would, so LCM-X made almost no summaries and older messages left the request without one. LCM-X now takes that one instruction out of its own chats' requests. In a chat OpenAI already compacted, LCM-X makes the missing summaries over its next compactions. In a long chat OpenAI's sealed item can leave before they cover every older message; until they do, the model does not see the rest, which stays stored. `/compress` speeds that up. While your summary model is down, OpenAI no longer steps in, so older messages leave the request without a summary until it works again. If you set `compression.codex_responses_native: true` yourself, it stays on, and the log and `/lcm doctor` say what it costs. Also in v0.34.3.
- Fixed: compression with an explicit topic writes summaries in the foreground. Prepared leaves and merges
  remain available for automatic compression while their sources still match (Refs #1145, #1409).
- Fix: fewer chats stop compacting because some of their messages were stored behind later ones, for example after a restart stored them
  again. The summary now takes the messages that are in order, and a later pass summarises the late ones. Some chats that were already stuck
  this way go on by themselves after the update, without `/new`. Others still stop, above all when many messages are late. With
  `LCM_HOST_MESSAGE_UID=on` (not the default) nothing changes yet (#1162, #3548).
- Fix: a chat moved from Hermes Desktop to a messaging chat with `/handoff` goes on compacting (#1250). Before, every
  compaction was refused once the chat was long, after paying for a summary, until the messages from before the move
  had left the view; they were in no summary. The same holds for a chat that goes on in Desktop after `/new` or
  `/branch` in the messaging chat, and for a chat begun in the terminal that goes on in Desktop. A chat with message ids
  (Hermes 1.0.3 or later) that compacted before the move no longer stores its kept messages a second time, except one
  begun in the terminal and some with ignored messages. A chat that is already stuck this way compacts again after the update. Only messages of that
  same Hermes session are taken over, and only with proof from Hermes' own session row; everything else stays refused.
  Not repaired yet: a chat that moves on from one messenger to another, and Desktop with a backend of its own beside
  the gateway. With `compression.in_place: false` it is repaired only in part.
- Fix: a chat that you come back to after `/new`, with `/resume` in a messaging chat or by opening it again in the same
  Desktop window, goes on compacting (#1250). Before, once the next chat had used the same conversation, compactions of
  the old chat were refused after their summary was paid for.
- Fix: A compaction is faster in a large store (#2854). After every summary it asked which stored messages a summary
  already covers, and each question unpacked every summary of the whole store. A pass now unpacks them once and then
  only the new ones. The answer is the same, also when a summary is deleted meanwhile.
- Fix: in a chat with very many tools or very long instructions the summaries no longer fill the room that is left (#2854).
  When the fixed part of the prompt takes more than half of the compaction threshold (48,000 tokens in a window of 128,000)
  and the rest is too small for the summaries and the newest messages, which stay whole, LCM-X now merges older summaries
  sooner: they take a quarter of the rest, and at least a twelfth of the threshold. Where that fits, such a chat compacts much
  less often. If the newest messages and two more turns do not fit beside these shorter summaries, nothing changes: a merge
  costs a call and has to save turns. LCM-X goes by the largest size they had in a compaction of the chat, so one very long
  turn, also a long run of tool calls, can bring the old limit back. The agent sees less detail of the oldest turns; every
  message stays stored and can be looked up. The fixed part is what the host counts beyond the messages, so a chat whose
  messages the host counts much higher than LCM-X can get the lower limit too. `LCM_SUMMARY_PREFIX_TARGET_TOKENS`
  and `LCM_SUMMARY_PREFIX_TARGET_RATIO` keep their meaning.
- Fix: a compaction that first merges older summaries now also writes a new one (#2955). Before, one or two merges could use up its time target (60 seconds by default). It then ended without taking a single message out of the prompt, and the next turn compacted again. Now that first summary may start until the hard limit (120 seconds by default). A single wait can therefore take one summary longer, up to the hard limit, but there are fewer of them. With `LCM_EXTRACTION_ENABLED` nothing changes.
- Changed: when LCM-X refuses a summary, the log line now also names the provider and model that Hermes reports for that
  call, as `route=<provider>/<model>` after `model=...`. Before, a profile without its own summary model showed only
  `model=<default>` or `<task-default>`. Where Hermes reports nothing, the lines stay as they were (#3390).
- New: `LCM_SURVIVAL_FIT_NOTICE=log` keeps the notice "To keep this conversation within the model's context window, N older messages left live context" out of the chat, also in scheduled runs (#3432). The log and `/lcm doctor` still show every cut. The default, `chat`, stays as it was.
- Fix: one long turn with many large tool results often ended the whole chat when the summary service failed (#3448).
  Hermes allows three compactions in one turn and closes the chat when the model refuses a request after that. While no
  summary could be written, those three made too little room. From the second such compaction of a turn on, the oldest
  finished tool steps now leave the request until it is below the threshold. Your question and the newest step stay. The
  model no longer sees the older steps in that turn; they stay stored, and search finds them. They get their summary in a
  later compaction, once the service works again and the chat is over the threshold. With a working service this also
  happens in the rare turn whose compactions find nothing they may summarise yet. A chat whose fixed part takes about
  half of the window can still close.
- Fix: `/compress`, or Hermes' own clean-up before a turn, can now be the first thing LCM-X sees of a chat: one that is older than the
  installation, or a fresh `/branch`. Hermes builds a helper agent with only the memory tool for both. LCM-X took that for the background
  memory review and stepped aside, so Hermes' own compressor shortened the chat and the older messages never reached the store. Now LCM-X
  stores the chat first and then compacts it. The background review and the curator are still told apart, by the mark that Hermes sets on
  them. What this also changes: a chat, a scheduled job or a subagent that has only the memory or skills tools is no longer skipped (a
  subagent is stored under its own id, like every other subagent). And with `cli` in `LCM_IGNORE_SESSION_PATTERNS`, the clean-up of a chat
  on another platform is no longer skipped with it (#3550).
- Changed: when a summary model's reply is cut off at the length limit and the text that arrived fails LCM-X's check, the log
  now says so by name (`fault=cut_at_limit`, with the check's own reason beside it as `parser=<code>`). Before, it named only
  what the cut text lacked, such as `no_hint`. An empty or reasoning-only reply keeps its own name. The operator guide says
  what to do when it returns often (#3752).
- Fix: a large tool result that is stored twice no longer stops compaction. When a summary would end at the first copy, its
  messages were matched to the store again on their own, the result jumped to its later copy, and the finished summary was
  refused ("source coverage is not contiguous") on every pass. The rows found for the whole list are now used instead (#3761).
- Fix: a chat goes on compacting after `/undo` or `/retry` and a later compaction that did not get through (Stop, a crash, a save that
  failed). LCM-X keeps the rows you took back, so the chat no longer matched the store row for row, the summaries that were already
  stored were not put to use, and each later compaction ended with "selected leaf chunk lacks raw store lineage" until the window was
  almost full. Rows that left the chat may now stand in between if a stored summary covers them (#3802).
- Fix: a stored summary is also put to use when the chat shows the same messages in another order or with another text than the store: a
  message that came in while the agent worked, a stopped tool call, a picture, or a reply that Hermes' own stop cut off. LCM-X now knows
  such messages by the id Hermes gives them. Before, a compaction that was stopped in such a chat made every later one end with
  `selected leaf chunk lacks raw store lineage` (#3802).
- Fix: after `/branch` in a chat that was compacted before, the agent forgot everything from before the branch at the
  branch's next compaction. The copied list begins with the first chat's summary; LCM-X took it for its own, removed it
  and had nothing to write in its place. Now that summary is treated like any message of the branch and goes into the
  branch's next summary (#3809). This also helps branches made before the update, as long as the old summary is still in
  view. The same holds for a message in which you quote another chat's summary.
- In a chat made with `/branch`, the agent can now open what stands behind the copied summary: `lcm_expand` finds it by its
  number, and then the large tool results named in the opened messages, up to the point where you branched. Answers from
  the first chat say where that point is (`branch_point_store_id`). This also works in branches made before the update
  (#3809).
- Fix: a chat whose prompt is full keeps getting its summaries (Refs #2854). With a very large system prompt and many tools, or in a
  small context window, LCM-X takes the oldest messages out of the prompt when it no longer fits, also those that no summary
  covers yet. If only the summaries and the newest messages were left then, later compactions stopped with "selected leaf
  chunk lacks raw store lineage", although every message was stored. Such a chat could write no summary any more, and hundreds of
  messages could be missing from the agent's view. Now the next compaction summarises them. These chats wait longer than before,
  because they stopped waiting only when they stopped summarising. A second `/compress` right after the first now says "no
  eligible raw backlog outside fresh tail" instead of that reason.
- Fix: a chat goes on compacting when you press Stop during a compaction, also if an earlier tool call was cut off (Refs #3802).
  A restart can store a cut tool call a second time, and no summary takes that copy in. After the Stop, LCM-X then took messages
  that already had a summary for new ones: it paid for a summary that it could not store ("selected leaf chunk lacks raw store
  lineage"), and the prompt stayed over the limit, turn after turn, until `/new`. Now an exact second copy no longer stops it.
- Fix: the agent no longer loses its whole summary when it contains one of eleven confirmation phrases of Hermes (the word "confirm"
  directly followed by "shutdown" is one), or part of it when it quotes Hermes' own memory tag or the first line of its task list. Hermes
  removes such text from user messages, and the summary message is one. It also stopped using prepared summaries in these chats.
  The summary message now shows "confirm-shutdown (expired: ask again)"; the stored summary is
  unchanged. Also in v0.34.3.
- Fix: with a slow summary model, a chat whose messages come more than an hour apart is compacted again. Hermes gives such
  a chat a new engine for each message, and that engine did not know how slow the model is: nearly every compaction waited
  for a merge that could not finish and wrote no summary. The model's pace in a chat is now kept as long as Hermes runs.
- Fix: a long chat no longer stops compacting because LCM takes its own summary for a message (Refs #3248). When a pass had
  added a summary to the block at the top of the list, the next pass could pick that block as the thing to summarise, find no
  stored message for it and give up. Compaction then paused for ten minutes, the list grew, and in the end old turns were cut
  out of the agent's view. The pass now goes past the block, after the same checks as before: every summary in it is LCM's
  own, none stands there twice, and nothing in it is newer than what is already summarised.
- Fix: a summary made during a compaction that covered more than about 13 large tool results knew only the tool, the size
  and the file name of the oldest ones. Now they share the same room, and in our tests up to 60 were read with their start
  and their end, only shorter. With many more, or in mixed scripts, the oldest can still be left out (#4000).
- Fix: when several summaries are merged into one, the request to the model now says how many there are and asks for every one of them. Before,
  some merged summaries told only the first and the agent didn't know that there was more. Merged summaries get somewhat longer. Prompt version
  `2` keeps its own words, and summaries that already exist stay as they are (#3982).
- Fix: a chat goes on compacting after a compaction was stopped or cut off, also when its summaries cover a message that LCM
  had stored late (Refs #1162). The list and the store then hold the same messages in a different order, and the next
  compaction didn't recognise them: it stopped, or summarised everything again.
  With `LCM_HOST_MESSAGE_UID=on` nothing changes.
- Fix: a chat no longer pays twice for summaries it already has when a message was stored late (Refs #1162). When a
  compaction was stopped or cut off after its summaries were stored, the next one finds them and takes the summarised
  messages out of the list. One message that LCM had stored after later ones kept it from finding them, and the whole run was
  summarised again. The late message now stays in the list, and the others go.
  With `LCM_HOST_MESSAGE_UID=on` nothing changes.
- Fix: a chat with a message that LCM had stored late goes on compacting when Hermes gives it a new session after a
  compaction (Refs #1162). The late message hid the messages behind it from the new session. Its next summary then covered
  only the late one, and compaction stood still from there on.
  With `LCM_HOST_MESSAGE_UID=on` nothing changes.
- Fix: a chat with large messages or pictures goes on compacting when Hermes puts the last reply back into the list (Refs
  #1162). Hermes keeps the reply it has just delivered in view after a compaction, though a summary already covers it. When a
  large message stood behind it, the next compaction found nothing to summarise and gave up, again and again, until old turns
  were cut out of the agent's view. The reply now leaves the list when the summaries in front of it cover it.
- Fix: after a long run of tool calls, compaction could hand Hermes an empty chat or just the latest question.
  Without a replacement summary, LCM-X restores the task-list heading. Large tool results may appear as references.
  If no cap cuts the front of the chat, opening replies and tool rows stay. Those from an ignored question
  leave only if other rows remain. If an assembly or recovery cap cuts the front, LCM-X still removes
  any replies and tool rows left at the start of the chat.
  A question attached to a preserved task list can still disappear from the active chat after a successful summary.
- Changed: when a summary fails and the chat is over its limit, LCM-X first shows old tool outputs of more than 2,000 tokens
  as references that the agent can open with `lcm_expand`, and only then lets whole turns leave the list. Before, it did so
  only when one of its summaries stood alone at the front; in every other chat turns left while old outputs stayed in full.
  Chats without large tool outputs, or with `LCM_LARGE_OUTPUT_ACTIVE_REPLAY_STUBBING_ENABLED=false`, work as before.
- Fix: a tool result stays with its call when the summarised part of a chat ends between the two (Refs #3802). After a
  compaction that was stopped or cut off, the next one took the call out of the list. Hermes then dropped the result, though
  no summary had read it. Now the call and all its results stay until a summary covers them.

### Days, weeks and months

- Fix: in chats that several people can read, `lcm_recent` shows an earlier session of the conversation only if all its messages
  and everything behind its summaries were said there. Otherwise it leaves the session out, says so, and calls no day of that
  answer empty. `lcm_grep` and `lcm_recall` use the same check, inside their own time, mainly to recognise messages that the
  model still reads. The running session is not checked, and a chat that LCM-X first stored when it was already going on
  there is shown as before (#4039).
- Changed: A store that Hermes opens empty, with rollups on, counts its days, weeks and months in the time zone in
  which Hermes tells your agent the date (#3280). "Yesterday" in `lcm_recent`, the day rollups and plain dates in
  `lcm_grep` and `lcm_recall`, which need a zone other than UTC, then mean your day. Before, they were UTC days: in Bangkok the day changed at seven in
  the morning, in New York at seven or eight in the evening. The zone is `LCM_SUMMARY_TIME_ZONE` if you set it, else
  `timezone` in Hermes' `config.yaml`, else the zone of the machine, else UTC. `/lcm rollups` shows it, if
  `LCM_ENABLE_SLASH_COMMAND=1` unlocks that command. The day in `stored`, which `lcm_recall` now shows for a hit
  without a time of its own, is one of these days, too.
- Changed: To give such a store another zone (#3280), set `timezone` in Hermes' `config.yaml` (or `LCM_SUMMARY_TIME_ZONE`,
  if you have set it: it goes first) and restart everything of Hermes that runs, the gateway too. A gateway that was started with another `timezone` can hand the old one to its cron
  jobs; each of them then moves the store back, and every move costs a rebuild. After a change the rollups are built
  again, for about one model call for each day, week and month with content. Set `LCM_LOCAL_DAYS=false` for UTC days. A
  laptop that travels does not change its store.
- Changed: Stores that exist already, or that something else fills before Hermes opens them, count in UTC days (#3280),
  unless they hold no messages and never had rollups on. `LCM_LOCAL_DAYS=true` or `false` means the same as before on
  every store. The unlocked `/lcm rollups` has one more line that says how to use your own days there.
- Changed: New stores build day, week and month rollups from first-level summaries (#3666) and not from merged summaries
  of several days. This puts facts under the day they were said on, with the exceptions named in the entry on a day's
  own messages. A store counts as new if it has no rollup tables when this release opens it with rollups on. Stores that
  already have them keep the older way. `LCM_ROLLUP_FROM_FIRST_LEVEL=true` or `false` wins on every store, and `/lcm
  rollups` shows which way a store builds. Do not set `false` on a new store and unset it later: the days built
  meanwhile hold up their week and month until you rebuild them.
- Changed: A summary call for a day may take 300 seconds and one for a week or month 600, in every store, unless you
  have set a summary time limit. With a slow model, for example a local one that writes 25 to 40 tokens a second, 120
  seconds could be too few for the weeks of a busy chat, and at 25 to 30 tokens a second also for most days of a very
  busy one. Exactly 120 as `auxiliary.compression.timeout` in the Hermes profile does not count as set, because older
  Hermes versions saved that default there; `LCM_SUMMARY_TIMEOUT_MS=120000` does. A build or `/lcm rollups rebuild`
  can take minutes, sometimes much longer. After a build that no model answered, LCM-X ends the work that this
  compaction started; the next one takes it up again. After a crash in the middle of a build, background builds leave
  that period alone for 25 minutes, not 15, in every store. If your model server takes one request at a time, a
  compaction can wait for a build and then end without a new summary: set `auxiliary.compression.max_concurrency: 1`
  (no rollup is then built by itself). `LCM_SUMMARY_TIMEOUT_MS=120000` only shortens the wait, and days, weeks and
  months that need longer then fail and are tried again later.
- Fix: Where rollups are built from first-level summaries (#3666), a build that takes longer than 5 seconds no longer
  ends the work after a compaction while other closed days, weeks or months wait. Before, it could end there, and a chat
  that compacts rarely fell further and further behind. The limit on summary calls and a failing model still end it; the
  rest waits for a later pass.
- Changed: A day rollup built from first-level summaries reads the day's own messages in place of a summary that covers
  several days (#3666), so in a chat with no more than about 24,000 tokens a day, a day holds what was said on it. A day
  longer than one first-level summary may read (24,000 tokens), and one for which this brings no usable answer, is built
  from the summaries as before. A day with such a summary and at most 512 tokens of its own is stored in its own words,
  without a model call; so are weeks and months whose days or weeks have at most 512 tokens together. For all rollups
  built from first-level summaries, a complete answer of up to 5,000 tokens is stored even if it is not shorter than its
  source; before, a very short period could wait without end. The second request for such a week or month asks for at
  most 4,000 tokens and reserves 8,000 for them (before, 10,000 and 20,000 by default), which leaves the days more room
  in a model with a small window. Days that are already built stay as they are until something makes them stale or you
  rebuild them.
- Fix: In stores that keep the older way of building rollups, closed weeks and months no longer wait for the next
  session start. After a compaction the background passes went on only while days were left, so a slow summary model,
  or more waiting weeks than one pass builds, left the weeks behind. Now weeks and months ask for the next pass too.
  A store with many old weeks waiting builds them after its next compactions, once: about 20 summary calls in a row,
  and more with a slow model, because the limit of 24 calls in 10 minutes does not brake a model that needs more than
  about 30 seconds a call.
- Fix: A week, month or day that the summary model can't finish no longer costs the days after it. Two failed calls
  pause the model for five minutes, but the failures stayed counted after the pause, and each later day then got one
  call instead of two. A slow model that writes a day only with its second, shorter call wrote no more days until
  a first call worked or Hermes was restarted. Now every day, week or month that is tried gets both of its calls,
  unless the provider can't serve the model or the limit of calls is reached.
- Fix: In stores that build the summaries of days, weeks and months the older way (stores that already had them before
  this release, unless `LCM_ROLLUP_FROM_FIRST_LEVEL` says otherwise), a quiet day, week or month is asked for at most
  half as much text as it is made from. Until now a day was asked for 5,000 tokens and a week or month for 20,000,
  even when there was less text than that. Replies that were not shorter than their source were thrown away. After the
  second one the period had no summary, or, in stores that count days in UTC, a full copy of its source, which stays
  until the period changes or is rebuilt. Days from 10,000 tokens and weeks and months from 40,000 are asked for the
  same length as before. A shorter length that you set yourself (`LCM_ROLLUP_DAILY_TARGET_TOKENS`,
  `LCM_ROLLUP_AGGREGATE_MAX_TOKENS`) stays, a longer one stops at half of the source. A period without a summary is
  tried again by a later pass that builds summaries, usually at least an hour after its last try (#3778).
- Fix: A compaction no longer waits for a rollup build that LCM-X starts by itself where Hermes allows one compression
  call at a time (`auxiliary.compression.max_concurrency: 1`) (#3811). Such profiles, also those with existing rollups, no longer get
  new day, week and month rollups by themselves. Ready rollups stay readable, and `lcm_recent` answers for other days
  from the summaries. `/lcm rollups` says so. To get automatic rollups back, set the value to 2 or more if the model
  can serve two requests at once, or remove the line. There, `/lcm rollups rebuild` warns first and builds with `apply`.
  Build missing days first there, then the week and the month: no later pass does it.
- Fix: In a store that counts in your own days, a plain date in a search across several stores means the same hours in all of them: those of your own time zone (#3692). Before, a store with other settings refused the date or searched other hours.
- New: In a store that counts in your own days, the agent's instructions have one more sentence: for a question about a day
  or a stretch of time, call `lcm_recent` first (#3280).
- Fix: a finished month or week can have too many active days to show beside its stored text, at the default limit a
  month with ten or more. `lcm_recent` then answers with that text alone, and now it also names the three newest
  messages that no summary holds yet, counts all of them and gives calls to load the rest from up to four sessions.
  Before, it didn't say that anything was missing.

### Storing

- Fix: a message sent into the chat with `hermes send` while a turn runs is stored while the session goes on. Hermes joins it with the
  neighbouring reply or tool call when it loads the chat for the next turn, and LCM-X took the joined row for one it had stored; a compaction
  before the next restart made the loss permanent. The message ids now show that a part is new, and only that part is stored (#2116);
  with `LCM_HOST_MESSAGE_UID=off` nothing changes.
  Where `LCM_IGNORE_MESSAGE_PATTERNS` is set, a restart stores the joined message once more, so the sent text is there twice. A message sent
  after a compaction and before your next message can be stored twice too. Two messages sent in a row with no reply or tool call beside
  them are still stored only at the next restart, as before. Also in v0.34.3.
- Fix: a tool call and its result are no longer stored a second time when the chat shows the result in another form than the store. That
  happened after a stopped or crashed turn, once Hermes had built the agent anew: with an older, large result that a compaction had
  replaced by a pointer to a file, and with a stopped tool whose result Hermes shows as `[Orphan recovery: …]`. Hermes keeps the
  message's id in both cases, and LCM-X now uses it. The copies could also keep later compactions from putting a stored summary to use (#3073).
- Fix: a message with a picture or sound was stored a second time when Hermes gave it back as text. It is now stored once,
  and background summaries that cover it are used instead of thrown away. A picture or sound whose path Hermes does not write into the message (a picture from an
  editor over ACP or from a terminal chat on a gateway's agent, a sound through the API) is stored as before (#2989, #3907).
- Fix: messages that quote one of LCM-X's own file marks are told apart again. LCM-X read such a
  message as the file itself, so different messages with the same quote counted as one, and after a restart or a session
  split some of them could leave the chat without a summary; the stored rows were never deleted. Only a mark that stands
  alone is read as its file now (#2989, #3907).
- Fixed: while the summary model did not answer, LCM-X only shortened the list, with one of your messages behind its
  own summary in the same row. After a restart, or a pause that made Hermes start a new engine, that row was stored as
  if you had written it, one more after every such cut (#1286). When the summaries were long (above 100,000 characters
  or from 25,000 tokens on, more in a window above 250,000 tokens), the row was also moved to a file, and the agent saw
  a reference where its summaries had stood until a compaction worked again. LCM-X now knows the row when each message
  behind its summary is stored already, word for word under its own id; blanks that Hermes cut off the end of a message
  make no difference. The request that LCM-X puts in front of its summary no longer hides the summary either, if that
  request is one stored message that a summary covers. In every other case the row is stored as before: with a message
  that was edited, with `LCM_HOST_MESSAGE_UID=off`, and with Hermes' setting `compression.in_place: false`, where the
  message belongs to the session before.
- Fix: with Hermes' message timestamps on (`gateway.message_timestamps`), LCM stored its own summary block as a user
  message, and the next compaction summarized that block as if the person had written it. It also stored each new
  message twice, once with its send time and once without. The block now stays LCM's own, and a message is one row with
  its time or without it. A time that a person typed or quoted stays part of the message. Rows and summaries that were
  already stored this way are not repaired (#3774).
- Fix: once this version compacts a chat in its own unshared `<home>/lcm.db`, moving or copying Hermes' home folder
  no longer stores the chat's open messages a second time on the first turn (#3925). Reaching the same home directory
  through a link or alias works immediately too. Chats compacted only by an earlier version behave as before until
  their next compaction here, and two distinct homes sharing one database still refuse each other's proofs.
- Fix: three edge shapes of a message delivered during a turn (`hermes send`) no longer drop the delivery or store
  the surrounding exchange again (#3927): a reply beside the delivery that quotes `CONTEXT SUMMARY`, a later delivery
  arriving after deliveries on both sides of a stored reply before the user writes again, and a stamped delivery
  directly before a plain reply on a host that keeps message timestamps. Known limitation (unchanged from `main`,
  lossless): when deliveries land on both sides of a stored reply before the first ingest, that initial joined row
  still stores the middle reply text alongside the two deliveries; later deliveries on the same row then store only
  the new text.
- Fix: after an update, LCM-X now stores the instruction Hermes joins to the file reference for a long paste when the
  previous turn failed. Before, it could mistake the reference and the new words together for the original paste.
  With `gateway.message_timestamps` on, that can still happen.

### Commands, install and tests

- Changed: the real-host CI checks now also run on Hermes 1.1.0. Hermes 1.0.3 stays the oldest supported Hermes.
- New: Type `/lcm status`, `/lcm map` or `/lcm doctor` right after the install; no setting is needed any more. They
  change nothing themselves. In a chat app, also in a group, status and doctor give a short form without folders, chat keys or
  other chats, and doctor leaves out SQLite's check of the file and the full check of the word index, because chats
  would wait for them; Hermes' terminal and desktop app show the full one. All other `/lcm` commands stay locked until `LCM_ENABLE_SLASH_COMMAND=1`, which works as before.
  `LCM_ENABLE_SLASH_COMMAND=0` takes `/lcm` away. `/lcm doctor` now also answers in a chat whose agent Hermes has not
  started yet (#3928).
- Fix: The doctor no longer calls a healthy word index broken because another chat stored a message while it was
  counting. That holds for `/lcm doctor`, the agent's `lcm_doctor` and the daily check in the background, which kept its
  false finding in the store until its next good check (#3941).
- New: Windows installer `scripts/install.ps1` (PowerShell 7.2+), a workalike of `install.sh`: the same preflight, refusals, canonical-profile rules, activation and migration output, and host step (with the Hermes CLI on `PATH`: `plugins enable hermes-lcm-x`, then the local-embeddings companion pinned to the checkout's commit). The Hermes home is resolved the way Hermes does (`HERMES_HOME`, else `%LOCALAPPDATA%\hermes`), links use symbolic links with directory-junction fallback, nothing is deleted, and the printed commands use PowerShell syntax. The parity tests run both installers against a logging `hermes` stub and never reach a real Hermes CLI.
- Fix: in Hermes' terminal and desktop app, `/lcm doctor` and `/lcm status` now say how to unlock the other `/lcm`
  commands when their advice names a locked one.
- Test: after a restart, compaction keeps working when replies come back without a time and their message ids are
  missing or switched off. The test includes large tool results that quote a file mark (#1674, #3761).

### Behind a setting, not finished

These changes do nothing unless you set the setting they name. They are not finished, and the release page does not present them as finished features.

- Fix: Background preparation spends less on summaries that are never used (#1145, off by default).
  When a chat's prepared summaries are refused or passed over twice in a row, only one at a time is prepared
  for it until a compaction uses one. `lcm_status` counts this as `brake_trips`, and the log says when it starts and ends.
- Fix: At most 64 chats wait for background preparation (#1145, off by default). When more end a turn while the
  worker is busy, the one that has waited longest is dropped, and its next turn queues it again; `lcm_status`
  counts it as `jobs_dropped`.
- New: `LCM_RECALL_GUIDANCE=look` (YAML `lcm.recall_guidance: look`; the default stays `v1`) adds one paragraph to LCM-X's section of
  the system prompt that tells the agent when to search the store before it writes something. On a made-up chat of about 3,600
  messages, right answers rose from 91 to 121 of 160. It costs about 350 tokens in each prompt, and the agent searches more often
  when nothing is needed: in 8 instead of 1 of 114 such answers there, in 80 instead of 38 of 262 on another chat (Refs #1188).
- Fix: longer excerpts in `lcm_recall` do not push memories out of the block LCM-X can add without being asked
  (`LCM_PROACTIVE_RECALL_ENABLED`, off by default). That block has a fixed budget, so a message found only by its words
  is shown there with the word search's own short piece, as before. Otherwise fewer memories would fit in Russian,
  Chinese and Japanese (#2224).
- Fix: with background summaries on, a message or summary that only quotes LCM-X's own file mark (`[Externalized …]`) made
  every compaction throw the prepared summaries away and make new ones while you waited. They are now used where the
  stored message has the same text (#3191).
- Changed: with background leaf and merge preparation and a depth target, a compaction that used prepared summaries no longer
  waits for the model once the prompt is low enough. It stays above the depth target then. A summary merge that is due waits
  for the background, unless the summaries have grown to twice their budget. The background now also prepares deeper merges
  and keeps up to eight. Without one of the three settings nothing changes (#3439).
- Fixed: a summary that the background had finished while a compaction ran was thrown away, although it was paid for. It
  is now kept and used by the next compaction if it still fits. `/lcm status` and the log count what was kept late and
  what was dropped (#3439).
- Changed: with background preparation on, a restart no longer loses the summaries that are ready. They lie in a small file
  beside the database, are checked at the next start, and what no longer fits is prepared again (#3439).
- Changed: with merge preparation and a depth target, background preparation starts as soon as one whole leaf lies above
  the target, if that is earlier than before. A chat far below its threshold leaves half of the background calls to
  chats that are in use (#3439).
- Fix: a turn in another chat, or the end of another chat's agent, no longer ends the preparation of a chat. It goes on
  where it stopped (#3439).
- Changed: with background preparation, merge preparation and a depth target, a typed `/compress` without a topic uses
  the summaries that are ready, also below the threshold. Below the usual low line it asks the model only if they cover
  less than its one call would, and below the threshold for at most one merge, once the summaries take more than twice
  their target. So more small summaries can stay in the prompt than before (#3439).
- Fix: with background summaries on, a summary that covered more than about 12 large tool results in a row knew only the
  tool, the size and the file name of the oldest ones. It now reads the start and the end of each, in all chats we
  played with up to 100 of them at the default size; such a summary covers fewer messages instead. With very small chunks
  or many calls in one message some can still be missing (#3997).
- Fix: with background summaries on, a tool result that arrived only after your next message could make the next
  compaction throw every prepared summary away, and you waited. They now usually end elsewhere and are used (#3997).
- Fix: a message sent into a chat with `hermes send`, or a question that got no answer, no longer makes most of the
  summaries prepared in the background useless. Hermes joins such a message with the one beside it, LCM-X stores them one by
  one, and the compaction refused every prepared summary over that place and wrote it again while you waited. It now accepts
  a joined message when all its parts are stored word for word and summarised. A prepared piece also ends in front of
  such messages where it can. Without Hermes' message ids (`LCM_HOST_MESSAGE_UID=off`) only the place where a piece ends
  changes. After `/undo` prepared summaries are still refused.

## v0.34.2 (long chats: a compaction no longer reads the whole chat again and again)

A patch release on `release/v0.34.0`. One fix; no setting, default, table or column changes. It needs Hermes 1.0.3 or newer, as v0.34.1 does; the rollback target is v0.34.1.

- Fix: a compaction no longer reads the whole stored chat again for each stored-away tool output in the list. In a chat with tens of thousands
  of stored messages these reads could take minutes before the first summary and use up the compaction's time limit, so that the list stayed
  long. `LCM_IGNORE_MESSAGE_PATTERNS` drops the same messages as before; with it set,
  some of these reads remain, for the tool outputs a pattern matches (#3800, for #3799).

## v0.34.1 (ONNX Runtime's usage reports are switched off)

A patch release on `release/v0.34.0`. One change for users; no setting, default, table or column changes otherwise. It needs Hermes 1.0.3 or newer, as v0.34.0 does; the rollback target is v0.34.0.

- Privacy: LCM-X switches off the usage reports that ONNX Runtime 1.29.0 and newer, the library behind the default local
  embeddings, sends to Microsoft. They hold computer details and an install id; we found no message text in the ones we
  read. If another plugin loads that library first, the log says so. `ORT_DISABLE_TELEMETRY=0` keeps the reports (#3769).
- Changed: the real-host CI checks now also run on Hermes 1.0.8. Hermes 1.0.3 stays the oldest supported Hermes.

## v0.34.0 (a capped forced recovery no longer returns an empty list; cover notes and a retention preview, opt-in or read-only)

A minor release, cut from main on `release/v0.34.0`. No existing setting's default changed: cover notes are off by default and the retention preview is read-only. It needs Hermes 1.0.3 or newer, as v0.33.2 does; the rollback target is v0.33.2.

- Changed: the real-host CI checks now also run on Hermes 1.0.7. Hermes 1.0.3 stays the oldest supported Hermes.
- Fix: With an assembly cap set (`LCM_MAX_ASSEMBLY_TOKENS` or
  `LCM_RESERVE_TOKENS_FLOOR` above 0; both are off by default), forced overflow
  recovery recognizes a preserved objective carried over from an earlier
  assembly. It reports a recovery shortfall when assembly loses the newest user
  turn, including when its over-budget note fits, unless the same pass's leaf
  has just summarized it (#3745). Estimated host overhead can consume at most
  half the assembly cap during forced recovery (#3072).
- New: Opt into cover notes with `LCM_COVER_NOTES_ENABLED` (off by default).
  When a large backlog of stored messages has already left the chat, a note records
  the count and dates so compaction can reach the visible chat sooner. Daily
  rollups omit the covered stretch. If the host sends a covered message again,
  it leaves the prompt and remains available through `lcm_expand` and `lcm_grep`.
- New: Read-only row-level retention analysis for `lcm.db`: `/lcm doctor retention archive` previews
  which closed-session raw message rows are already covered by leaf summaries — only sessions that are closed,
  summarized into the DAG, fully below the published frontier, aged past `LCM_RETENTION_ARCHIVE_DAYS`,
  unpinned, unasserted, not sidecar lanes, and not bound by any live engine — and prints a per-table
  footprint of the database (dbstat page bytes when available) plus the size of the externalized
  payload store, so operators can see where growth lives before choosing a policy. Nothing is deleted
  or modified; no row-level apply command ships in this build (there is no supported store reset:
  `/lcm rotate` is a read-only preview and its apply is refused, #1141), because deliberate raw-row
  deletion changes what recall and resume see and needs the archive-readback doctrine settled first.

## v0.33.2 (LCM-X's SQLite audit hook scoped to its own stores)

A patch release on v0.33.1, on `release/v0.33.1`. No default or schema changes. It needs Hermes 1.0.3 or newer, as v0.33.1 does; the rollback target is v0.33.1.

- Fix: Scope the SQLite audit hook to LCM-X's own store files. It keeps its registry off the `sqlite3` module, and each updated copy removes its check when it releases its last store locks (#3723).

## v0.33.1 (days in your own time zone, dated older summaries and day rollups from first-level summaries, each behind a setting; a cloud restore fix)

A patch release on v0.33.0, cut from main on `release/v0.33.1`. No default changes: the three new settings are off by default. It needs Hermes 1.0.3 or newer, as v0.33.0 does; the rollback target is v0.33.0.

- New: Opt-in `LCM_LOCAL_DAYS` makes the rollups and `lcm_recent` use the days, weeks and months of `LCM_SUMMARY_TIME_ZONE`; a change of zone rebuilds the rollups, and `lcm_recent` answers from summaries until then. It also enables local date bounds in `lcm_grep` and `lcm_recall`.
- Fix: Cloud restore now asks Hermes for its home folder when checking restore targets (#3398).
- New: Opt-in `LCM_ROLLUP_FROM_FIRST_LEVEL` builds day rollups (UTC days, or local days with `LCM_LOCAL_DAYS` on) from dated first-level summaries, weeks from their days, and months from whole weeks and edge days, with fresh periods taking priority over retries and retry waits growing to 24 hours while inputs stay unchanged.
- New: With `LCM_LOCAL_DAYS` on, a plain date given to `lcm_grep` or `lcm_recall`, such as `2026-11-25`, means that day in `LCM_SUMMARY_TIME_ZONE`; with it off, a plain date is refused as before, and an ISO 8601 time needs a zone offset or `Z` (#3689).
- New: Set `LCM_SUMMARY_COVERAGE_LINE_LEGACY=true` to show a dated `Covers:` line for summaries that lack one when LCM-X assembles the prompt. The line uses the summary's stored source messages and the configured time zone. The feature defaults to off.

## v0.33.0 (Hermes 1.0.3 or newer, a store guarded per profile, and rollups for big sessions)

A minor release on v0.32.1, cut from main on `release/v0.33.0`. It needs Hermes 1.0.3 or newer. Changed defaults: paged rollup reads, and a store stamped for another profile is refused; the rollback target is v0.32.1.

- Fix: LCM-X refuses a database stamped for a different Hermes profile when opened outside the active profile's
  default store path. Set `LCM_ALLOW_SHARED_DATABASE=true` to share a store deliberately. Check inherited
  `LCM_DATABASE_PATH` settings on gateways that serve multiple profiles (#1340).
  LCM-X stamps a store only in its profile's home (`<home>/lcm.db`). A store that has only ever been at a custom path stays
  unstamped: LCM-X logs a warning when it opens an existing one and does not refuse other profiles. A store stamped in a
  profile's home keeps that stamp when it is opened from a custom path: other profiles are refused, and so is that profile
  after a rename. Then move the store into the renamed profile's home and point `LCM_DATABASE_PATH` there or unset it, or set
  `LCM_ALLOW_SHARED_DATABASE=true`. Move a store only with every process that uses it stopped, together with every file
  whose name starts with the store's file name (its `-wal`, `-shm` and `.records` files), each renamed with the same ending
  (`a.db-wal` becomes `lcm.db-wal`). Saved tool results stay in the opening profile's `lcm-large-outputs` folder, or in the folder
  that `LCM_LARGE_OUTPUT_EXTERNALIZATION_PATH` names, so a store moved into another profile's folder needs its results
  copied to where the new profile looks. Tools that open copies of a store under another profile's name set
  `LCM_ALLOW_SHARED_DATABASE=true`.
- Fix: A saved content file notes whether the content was a list or an object, so background summaries read it in the same form as a turn does (#1409).
- Changed: the real-host CI checks now also run on Hermes 1.0.5, and the pinned upstream main moved to a December 2026 commit. Hermes 1.0.3 stays the oldest supported Hermes.
- New: Opt-in exact recall retries capped full-text search for identifiers and quoted phrases even when semantic search finds results. An expired retry preserves the semantic results.
- Fix: The profile `config.yaml` reader now caches the parsed document per file identity (path plus device, inode, size, mtime_ns, ctime_ns, pinned to the parser that produced it), so one plugin registration parses the file once instead of eleven times (~1.0 s saved per process start-up, #3515). The file is re-statted on every call, so a rewritten or deleted file is read again; a same-size rewrite within one file-system timestamp tick can still return the earlier document.
- Fix: a summary that is written during a turn now sees the start and the end of large tool results that are saved outside the chat, newest first and up to a limit, as background preparation already does. The same holds for pre-compaction extraction and the level 3 repair command. A small piece (up to 4,000 tokens by default) stays as it was. If a saved file is missing, the note about it stays in place as before. A try that follows a failed one, and a larger first try that the previews would take over its budget, go without them, as before (#3516).
- Fix: one read of the store's files inside a Hermes process no longer lets another program delete the log in use (#3534).
  SQLite's locks belong to the whole process, and any direct open and close of `lcm.db` or `lcm.db-shm` in it drops them:
  an export or a full clone of a profile, or a script that copies the files. The next other program that closed the store
  then deleted its log, and the store was damaged. While an agent has the store open, LCM-X now holds the two long-lived
  locks itself as well, where no other code can drop them (Linux and macOS, where the file system allows it). Restart every
  Hermes process after the update: one that still runs an older LCM-X has no such protection. When somebody puts a backup
  over `lcm.db` while Hermes runs, the next opening lets go of the old store's locks, so the backup opens as it did before. A direct read during a write
  or a search can still do harm, and a short moment remains while the last agent on a store closes. So the rules in the
  operator guide stay. Restore a backup only with every Hermes process stopped: a backup put over the store while Hermes
  runs can still be damaged once another program opens it. A second copy of LCM-X loaded into the same process can still lift its held locks (#3668).
- Changed: LCM-X now requires Hermes 1.0.3 or newer. On an older Hermes, stay on LCM-X v0.32.x.
- Fix: on Hermes v1.0.0 and later, LCM-X again recognises a compaction summary the host wrote when it predicts which user rows the host merges, so a row LCM-X generates right after such a summary is hidden from the transcript view instead of shown (#3587).
- Changed: on a Codex (`openai-codex`) sign-in, LCM-X now budgets compaction against the context window Hermes reports for the model instead of capping it from its own copy of an old table (which clamped, for example, a 500,000-token `gpt-5.6-sol` window to 272,000), and `lcm_status` and `/lcm status` no longer show the `effective_context_length_cap` and `effective_context_length_reason` fields (#3596).
- Fix: The turn now checks the ends of saved tool-result files for the list or object flag, avoiding full reads for recognized structured results when building summary previews (#3599).
- Changed: In a turn, a saved list or object that is recognised from the end of its file gets no raw-text excerpt in the summary input, even when it does not decode back to its saved form. The preview room such an excerpt used goes to older saved text results of the same piece. The background worker still shows the excerpt, and the content stays stored and readable with `lcm_expand` (#3599).
- Fix: When a turn reads saved tool results for summary previews, it releases each decoded list or object as soon as it has checked for a preview. This reduces peak memory while preserving the summary input (#3599).
- Fix: Log failed rollup builds as warnings that name the period and error class.
- New: Paged reads for day, week and month rollup builds (`LCM_ROLLUP_PAGED_READ_ENABLED`) raise the work cap from 4,096 to 65,536 summaries per session.
- Fix: Speed up rollup builds and recent-memory lookups when they check many summaries for overlapping coverage.
- Fix: Recall keeps semantic hits when the full-text worker pool is busy and reports the outcome of each full-text attempt in its timing log.
- Fix: Park rollups when every summary route refuses the full input solely for size, without tripping the rollup circuit. Retry when the sources or the rollup's LCM-X summary settings change, or on an operator rebuild.
- New: `/lcm map` shows the last real prompt against the compaction trigger and the room left before it, and what the last threshold compaction this engine recorded did, which can come from an earlier session on the same engine (the summary prefix against its target and, when measured, Hermes' fixed load), with a short health scorecard; `/lcm map json` gives the same as JSON. It reads only what the engine already holds and changes nothing in the chats; on an engine that has not opened its store yet, it can create an empty one (#3662, #3671).
- New: Background rollup builds log model requests, estimated token usage, and elapsed time.
- New: Set `LCM_ROLLUP_BUILDS_PER_TURN` to build rollups after completed turns with a per-session allowance. The setting is off by default.
- New: Automatic rollup catch-up discovers closed days within `LCM_ROLLUP_LOOKBACK_DAYS` and builds eligible periods nearest first when `LCM_ROLLUP_BUILDS_PER_TURN` is above zero.
- Fix: Exact recall now says when busy workers prevented a full-text retry from starting.
- Changed: Day, week and month rollup builds use paged reads by default. That raises the work limit of a rollup read from 4,096 summaries to 65,536, so a session with more than 4,096 summaries no longer fails closed on that limit. A build still fails closed above 65,536 sources, or above 65,536 lineage roots, nodes or edges. Rollups that failed on the old limit, in a session within the new one, are retried by maintenance, which calls the summary model for them within maintenance's per-pass limit and the rollup spend guard. Set `LCM_ROLLUP_PAGED_READ_ENABLED=false` to restore the 4,096-row work limit. The evidence for this change comes from synthetic stores: no real session measured so far is large enough to reach the paged path.
- New: With `LCM_SUMMARY_CITATION_DATES=true`, a summary that covers more than one local day shows the day beside a cited message number where the line has no date such as `12-04` or `12/04`, for example `(#12 on 12-04)`. Citations between backticks or in fenced code blocks stay as written. Off by default; it needs the coverage line, input stamps and prompt version 4 or 5.
- Changed: Give real message labels a fresh code on every stamped leaf summary call.
- New: Configure which recorded sender platforms qualify for sender tags with `LCM_SUMMARY_SENDER_PLATFORMS`.
- Fix: Preserve raw coverage-shaped lines when a leaf is stored whole with coverage enabled.
- New: Opt-in summary input stamps, source coverage lines and an IANA display time zone (UTC by default). New versions v4 and v5 record rules as dated events, and v5 adds the sender metadata tags `USER(SENDER RECORDED)` and `USER(NO SENDER)` with stamps, terse wording and a rule's stated or implied end. With v4 or v5, rollups use the merge contract and level-3 repair uses v1 prompts.

## v0.32.1 (long chats get shorter again, no doubled messages, and a safer store)

A patch release on v0.32.0, cut from main on `release/v0.32.1`. No schema change and no changed default; the rollback target is v0.32.0.

- Fix: On SQLite versions with the WAL-reset fault (before 3.51.3, other than 3.44.6 to 3.44.x and 3.50.7 to 3.50.x, which have SQLite's own fix), the plugin now copies its write-ahead log into the database only while it holds the write lock, so a commit at the same moment can no longer damage the store. Restart every Hermes process on the machine after the update, because one process without the fix can still cause the damage. Fixed SQLite versions work as before. Refs #1085.
- Fix: Background summaries now see the text of messages with pictures and the start and end of large tool results.
- Fix: a chat no longer stops compacting after you write a short text such as "continue" twice (#1555). It happened when
  LCM-X had kept the earlier copy in view after its summary: the next passes paid for a summary and then refused it with
  "source coverage is not contiguous", in some chats for good. A chat that is stuck this way compacts again after the
  update. If it holds very many messages that are already summarised, one step is left: `/lcm status` shows "compaction
  stuck", and `/lcm doctor repair stuck-window apply`, run once, frees the chat.
- Fix: Messages that Hermes sends again with an id LCM-X already knows, and with the same text, are no
  longer stored a second time. This happened after a broken-off turn, after a restart and in chats with
  a Hermes task list, and the copies then came up twice in search. LCM-X's own summary block is no
  longer stored as if the user had typed it. The check for known ids works with `LCM_HOST_MESSAGE_UID=shadow`, the default, not with `on` or `off`. Neither applies while `LCM_IGNORE_MESSAGE_PATTERNS` is set. If a finished compaction never reaches
  Hermes (the process ends first), old messages can stay out of the model's sight for longer than before,
  until the next summary is saved; they stay in the store.
- Fix: Large searches now return results when full-text search falls back to matching words, and report how many words were skipped.
- Fix: Level 3 repair makes one backup just before its first attempt to save repaired text, so a run that skips every group makes no copy.
- Changed: The missed depth-target log line ends with `figure=estimate`. `/lcm doctor` shows the estimate beside the provider's prompt count when available, and the `lcm_status` sweep block adds `provider_prompt_tokens_next_request`.
- Fix: With `LCM_HOST_MESSAGE_UID=on`, a screenshot result that Hermes sends back as its saved text under
  the same message id is recognized as the stored result. Prepared summaries can still use the stored row.
- Fix: compaction tries to take the next stored messages in when only messages without a stored row of their own would
  be left to summarise, for example messages that an earlier summary already covers (#3006). Before, it paid for a
  summary of them, usually refused it with "selected leaf chunk lacks raw store lineage", and did the same on the next
  turn. A chat in which every chosen message is already summarised can still stop there, and can still pay for a refused
  summary.
- Fix: LCM status and doctor now show how many stored messages, at most,
  compaction works through before the chat can get shorter. Use `/new` to start fresh
  while keeping the old chat searchable.
- Fix: Compaction can summarise more of the older messages that are still stored
  but no longer shown in the chat. Each larger block gets one attempt. If it brings
  no summary, that model gets the usual size for a day, or until Hermes restarts.
- Fix: with `LCM_EMBEDDING_PRIVACY_ENABLED=true` and `LCM_RERANK_ENABLED=true`, a single rerank candidate refused by the
  embedding privacy residual detector (for example two commit IDs on consecutive lines) no longer fails the whole
  `lcm_recall` call. No rerank request is sent to Voyage. The rerank stage keeps the incoming order and reports
  the status `skipped: privacy-withheld candidate (N of M)`. A refused query, a policy revision mismatch and the
  dispatch-time check still fail the call (#3122).
- Fix: Show when compaction gets stuck and how many tokens are waiting in `/lcm status` and `/lcm doctor`.
- Fix: parse unquoted YAML special floats (`.inf`, `-.inf`, `+.inf`, `.Inf`, `-.Inf`, `+.Inf`, `.INF`, `-.INF`, `+.INF`, `.nan`, `.NaN`, and `.NAN`) in the fallback YAML loader when neither PyYAML nor `ruamel.yaml` is installed (#3371).
- Changed: LCM-X now also recognises its summary block when the topics stand there only once. A later release will print them once; this one still prints both lines. It makes the step back from that release safe.
- Fix: A summary reply that writes its `Expand for details about:` line below the closing `</lcm-summary>` tag is accepted. Such replies were rejected, so a compaction could end without storing a summary (#3388).
- Fix: A quoted tag from the source no longer discards an otherwise valid summary that is missing its closing tag.
- Changed: Summary rejection logs give the exact fault without showing the reply text.
- Fix: when a compaction stops because the summary calls failed, its reason names the error, and says when it was a rate or quota limit. It no longer reads as if the model had written a bad summary.
- Fix: On Windows, more places of LCM-X now ask Hermes for its home folder (#3398): the command that `/lcm doctor` prints
  to switch on local embeddings, the check that keeps the Claude Code store out of that folder, the recorder, and one
  fallback of the diagnostics. Before, they looked in the folder that Linux and macOS use, unless `HERMES_HOME` was set.
  The printed command now works in PowerShell too, and in a gateway with several profiles it names the profile of the
  chat. Restoring from the cloud still has the gap. Thanks to @Alberto7131.
- Fix: The doctor shows the token count that actually triggers compaction.
- Fix: `lcm_status` shows the active settings and where each came from before a session starts, not only `No active session`.
- Fix: The compaction stop line names the refusal when a selected chunk produces no leaf.
- Fix: Stuck-window repair explains which refusals it can repair, and ownership warnings direct operators to the active chat.
- Fix: Prepared merges are now bounded across conversations in one process (#3405).
- Fix: Search by meaning now explains whether a session has no summaries or its summaries still need vectors.
- Fix: Search by meaning now works when embeddings are stored at a smaller width than the provider returns.
- Fix: Background leaf preparation's own spend guard is now a sliding-window rate limit. At `LCM_BACKGROUND_LEAF_PREP_MAX_CALLS` calls per window it holds preparation back instead of stopping it for `LCM_SUMMARY_SPEND_BACKOFF_SECONDS`: once the oldest call has left the window the next job can prepare again, if the other admission checks allow it (an idle session prepares nothing until its next turn). Each job it holds back counts as `held_by_spend_guard` in the `lcm_status` tool's `background_leaf_prep` block, with one INFO line per window. `LCM_BACKGROUND_LEAF_PREP_MAX_CALLS` is therefore a sustained rate: a worker that needs more than the limit keeps making up to that many calls per window (48 an hour per profile at the defaults), where each burst used to be followed by a 30-minute stop (about 16 an hour per profile). The foreground spend guard and the quota stop back off as before. (#3443)
- Fix: If a request is too large and summarization fails during a long turn, LCM-X can remove the oldest finished tool steps from the prompt to keep the turn going, while those steps stay stored and searchable.
- Fix: With a slow summary model (when one of the last eight calls took more than about one minute)
  a long chat no longer stops compacting when its older summaries need to be merged, and messages no
  longer leave the live context for that reason. Where one compaction has no time for both, the merge
  and the next summary now take turns.
- Fix: Compaction no longer counts an earlier summary as freed space when it shares a message with a user turn.
- Fix: `/compress` now compacts a chat that has no agent loaded, for example after an hour without a message or after a restart. Before, it compacted nothing and could take the summary block out of the chat.
- Fix: `/compress` in the CLI, TUI or Desktop no longer stores the chat's earlier replies a second time. It could happen when a message was sent with a space or line break at its end, and always with `compression.in_place: false`.
- Fix: Host-row recovery (`LCM_HOST_ROW_RECOVERY_ENABLED`, off by default) works again on Hermes 0.23.3 and newer. LCM-X now reads Hermes' sessions through the store handle that Hermes offers to plugins, so this and the catch-up for unfinished chats also keep working when Hermes removes the old one (#3520).
- Fix: `@folder:`, `@file:` and Hermes' file browser leave the store's files alone while LCM-X uses them (#3534). They
  opened `lcm.db` inside the running process, which then lost its file locks. With a second process writing to the same
  store, that could damage it. The store now goes on Hermes' list of open databases, and as soon as it is there, these
  three leave its files alone. One thing changes for you: from then until Hermes restarts, the file browser refuses to
  open, download or rename `lcm.db`, and to rename its folder. Use `/lcm backup` for a copy. Two things are still a
  danger: exporting or fully cloning a profile from a running Hermes, and a script or plugin that opens these files
  itself inside a Hermes process. The operator guide says what to do instead.
- Fix: LCM-X now tells you what to do when its store is damaged (#3536). Its tools and the `/lcm` commands name the file
  and a new page, [Recover a damaged store](docs/operations/recover-damaged-store.md), also when the store no longer
  opens. Before, they failed with SQLite's bare error, and the doctor could list "issues: none" under the damage. The page
  brought back 4,416 of 4,455 messages in our eight damaged test stores. If only a search index is damaged, the doctor says
  that the repair command is enough.
- Fix: With `LCM_ADAPTIVE_RETRIEVAL_ENABLED=true` (off by default), a `lcm_retrieve` search through `lcm_recent` could return no sources once the day's summary was ready. Such a search now answers with the single summaries, as it does while no day, week or month summary exists. They can be opened with `lcm_expand`. Direct `lcm_recent` calls are unchanged (#3544).
- Fix: a chat compacts again when the text behind its summary is stored behind the messages that follow it. LCM-X
  tied the first message of the chat to that late stored message, and every compaction ended without a summary
  (#3548; @Alberto7131 sent a fix for the same fault in #3549). With `LCM_HOST_MESSAGE_UID=shadow`, the default, some of these chats still stop compacting; `/new` helps there.
- Fix: With Hermes 0.23.6 and newer, a message that Hermes joins behind its own
  task list is stored again. It was missing when a turn broke off after a
  compaction with an open task list and you wrote again.
- Fix: The full output of a long command or code run is stored again. Since Hermes v0.23.4 the note about a saved output
  shows its start and its end, and LCM-X kept only that note. In gateway chats this also stored messages a second time
  after every restart. Refs #3560.
- Changed: The stored row of such an output is now a reference to its full text, as for other large results. So the
  default `lcm_grep` search no longer finds the words that the note showed; with `content_scope="both"` it finds the
  words of the output, also those in its middle, within the first 512,000 bytes of each stored file. Refs #3560.
- Bench: bench/fmp no longer stops a run when a Codex account's weekly window passes 95% (the --quota-stop option is gone), and the C1 compaction-probe throttle no longer pauses at 85% or stops when it cannot read the counter. A run still stops when the provider reports a usage limit (#3584).
- Changed: explicit `openai-codex/<model>` auxiliary overrides select the registered Hermes Codex provider instead of inheriting the task's default endpoint. `custom:openai-codex/<model>` normalizes to the same built-in provider; other canonical model namespaces remain unchanged. A setting that already used this prefix now needs a working Codex sign-in in Hermes.
- Changed: The operator guide says that a closed day becomes eligible for its daily summary once a check proves that summaries cover all of its messages, or 24 hours after the day ends (the check covers at most 2,000 messages per session, so a larger day always waits the 24 hours), and that until a ready daily summary can answer for a closed day, `lcm_recent` answers from the day's stored summaries within the same length limit.

## v0.32.0 (recall within a time window, a day-by-day `lcm_recent`, dates from a message's own time, and cloud embeddings that set themselves up)

main's next minor release, on v0.31.4. It includes every fix of v0.31.1 to v0.31.4, plus v0.31.5's summary-head fix (#3427).

- New: `lcm_recall` accepts inclusive `time_from` and `time_to` bounds, honoured by keyword, chunk and summary
  retrieval (#3292).
- New: `/lcm doctor dedupe mark` backfills a content hash and copy marker per stored row and deletes nothing (#3264);
  `LCM_RECALL_HIDE_COPIES=all` (default `off`) groups marked copies in `lcm_recall` (#3281).
- Changed: with a cloud embedding provider, a configured model and a key, a store registers and embeds itself in the
  background without `/lcm embed warmup` (#3303, refs #3270); a mismatched registration backs off and is reported (#3332).
- Fix: a store recreated after a remembered embedding setup registers again (#3411); automatic catch-up honours
  `Retry-After` across triggers (#3297); the manual backfill's review follow-ups (#3402).
- Fix: Ollama embeddings default to `http://127.0.0.1:11434` to avoid IPv6 connection delays on Windows (#2126, PR #2162 by @phatloi0010).
- Changed: `lcm_recent` combines ready daily rollups with summaries and handles for uncovered rows, reports verified
  empty days and coverage gaps (#3294), and never calls a day empty while its raw rows exist (#3346).
- New: temporal rollups build closed UTC periods in the background (#3298, #3334, #3343). A closed day's daily summary is
  built once the day is covered by summaries or 24 hours after it ends; until then `lcm_recent` answers from the
  day's leaf summaries, cut at the length limit and marked as truncated.
- Changed: date filters in `lcm_grep`, `lcm_recall` and `lcm_load_session` use a message's trusted host time (#3337);
  `LCM_EVENT_TIME_DATES=false` restores stored time (#3354). Summaries record their sources' event-time span (#3348).
- New: opt-in `LCM_SUMMARY_PROMPT_VERSION=3` keeps each name with its value in merged summaries (#3347).
- Fix: `lcm_status` reports a malformed catch-up record as null and a slow backlog estimate as unknown (#3378), and
  reports embedding catch-up (#3374); recall drops a needless "catching up" reason (#3377).
- Changed: the deprecation notice for `LCM_DEFERRED_MAINTENANCE_ENABLED` names v0.33.0 as its removal release (#3421).
- Schema change: three event-time columns on `summary_nodes` and a message-copy table. The rollback target is v0.31.4,
  reinstalled with `--force --ref <its commit>`, keeping the database.

Change notes folded at this release (verbatim; each change is in v0.32.0):

- New: Opt-in `LCM_RECALL_LATER_STATEMENTS` (default 0) places one later lexical match after each of up to five eligible message hits after final selection, with store-ID links and requested/searched/found/delivered/displaced/ms provenance. Children need an exact ref unseen by the caller in delta mode and a citable ref in reference-strict mode. They bypass the per-session limit; in a full window, the last plain hit moves to the undelivered tail, never a linked source, another child, or the FTS-anchored hit. Children hydrate around their own match with their own allowance, so expanded counts can exceed the expanded-hit limit; `response_char_cap` still applies. Read-only, deadline-bounded, and disabled for internal recall and session delivery.
- Fix: A message holding a lone UTF-16 surrogate no longer makes ingest fail.
  Each surrogate code point is stored as U+FFFD, the form the host itself uses,
  so the raw message, the host's rewritten copy and a row stored by an earlier
  version compare equal and are stored exactly once. When legacy tool-call JSON
  decodes an escaped high/low surrogate pair to one astral character, the row is
  stored once more on its first replay after upgrade. Colliding dictionary keys
  get a deterministic suffix and keep every value.
- Fix: the ingest ledger's fallback for a packed run of ordinals searched windows at a cost that grew with the
  cube of the run's width (minutes on a 25,000-row session). Each search is now bounded to windows of at most 256
  labels; past that the lineage is re-spaced once at the normal step where space permits. Packing can form again
  after many inserts at one spot and is handled the same bounded way. Applying a re-spacing uses set-based
  statements (135 instead of 40,021 for 20,010 labels) (#2840).
- Fix: a session switch on the same engine while a compaction pass waits for its summary no longer makes the
  new session skip rows. The pass now notices the switch at each of its exits, drops its stale result, returns the
  caller's own list unchanged, and flags the session the engine now serves to reconcile its ingest cursor at its
  next ingest, which repairs a cursor the old pass moved. That repairs the cursor only: a condensed summary node
  the old pass wrote under the new session can remain, and is tracked in #2865. (#2851)
- Fix: active-context tool-pair repair keeps original tool results adjacent to their calls when an
  API-only assistant row sits inside the group. The API-only row follows the tool results (#2854).
- Fix: a compaction pass that publishes no summary and does no other real work now returns the caller's list
  unchanged, so the host has nothing to commit. That removes one cause of a full prompt-cache rewrite on the next
  turn; the effect on the provider's cache is measured separately, not by this change's tests. Two changes: an
  assistant row with empty content that carries API-side content is kept (it was dropped on every exit that
  made no leaf), and a pass with no leaf keeps the head the host replayed when the store has nothing newer to
  show (it was re-rendered when a new user row had entered the recent tail) (#2854).
- Fix: a kept row now mirrors the host row in both directions: a field the host removed is removed, and an
  API-only assistant row survives when the host changes its empty content between "" and None (#2855).
- Perf: looking up an externalized tool result by its call id now reads a small index of the payload
  folder; an unchanged folder costs file stats only, where every lookup used to parse every file (#2856).
- Fix: #2863 long-turn compaction recovery is inactive on Hermes hosts without post-tool turn re-anchoring. Update Hermes to enable it.
- Fix: on a small context window, compaction now keeps making progress inside one long tool turn for the reported
  shape (long hex tool results): LCM reports progress to the host when a pass changes the list and makes it smaller,
  and clears the host's wait-for-usage flags on every main-path response, also when the provider omits usage, so the
  host's post-tool check runs again. Clearing the wait does not re-arm the host's per-turn compaction budget: the host
  re-arms it only on a positive prompt count below the threshold, after a committed pass that reported progress, so a
  usage-less response does not restore the three attempts. Responses the engine classifies by thread as auxiliary do
  not clear the foreground's flags. A pass that lands just under the trigger can re-arm that budget, as the host's own
  compressor does (#2904). For turns of prose tool output the results were mixed, measured on a modelled host: one
  shape (4,000-character steps) went from 7 to 10 requests over 64K, and the others improved (#2879). Tool results too
  large for the window can arrive as pointers that name the tool and its size; the model reads the original with
  `lcm_expand`. Installs without a tokenizer now size long hex payloads at 2 characters per token instead of 4: runs of
  at least 65 hex characters that contain both a digit and an a-f letter, in ASCII text only; the tokenizer path is
  unchanged (#2863, #2872).
- Fix: the survival-fit notice now names every range of stored rows still out of view after the fit, not only the range
  this fit dropped, so a second fit in a row no longer leaves the first fit's rows with no pointer.
  - A row with a visible byte-equal copy (role, content, tool calls and call id) in the returned list, or under a
    summary that list shows, is not named, except rows this fit dropped.
  - The rows a fit drops are always named. A rotation's carried parent rows (its half-open carry ranges, read with one
    indexed query per range) are named under the parent's session id on every fit while they are out of view.
  - Each range gives `session_id`, `after_store_id`, its own `limit` (the range's width, at most 200) and where to
    stop, for `lcm_load_session` with `next_cursor`. A row marked `content_truncated` is read whole with
    `lcm_expand(store_id)`, following `next_content_offset` while `has_more` is set.
  - The newest 8 ranges are named, and older ones are counted in one clause that points to lcm_grep.
  - The notice holds no character JSON escapes. It stays within 300 tokens by the plugin's own counter: the oldest named
    ranges fold into the counted clause, and a single range whose session id alone passes the cap gets the counted
    notice with no call.
  - Trade-off: every named range carries its explicit session id, so a longer id makes the notice longer than the
    previous single-range notice and moves the fit's budget edge by about a quarter token per id character. Inside that
    window the newest user row is shown mark-only, the same cliff the previous notice has at its own edge. This affects
    the view only: no stored row is lost.
  - The cut rule is unchanged, but the longer notice counts toward the fit's budget. At the budget's edge a fit can
    drop one more turn, or take the emergency path that drops the summary prefix while keeping those rows in the list.
  - The builder is `survival_fit_notice` in survival_fit.py.
  - On a host whose list has no leading system row the notice is not placed, as before (#2896). (#2877)
- Fix: The plugin's git identity probe for `/lcm status` and `/lcm doctor` in a source checkout now runs git with the `GIT_OPTIONAL_LOCKS=0` environment variable, so a probe stopped at its one-second timeout no longer leaves an empty `index.lock` that makes the next git write in that checkout fail (#2884). The reported commit, branch, dirty flag and remote are unchanged, including on git older than 2.15, which ignores the variable.
- Fix: on a Hermes gateway restart, full-session replay can match a tool result whose name is missing on either side (#2886).
  The result’s unique owning call supplies the missing name for comparison without changing stored rows.
- Fix: the tool-pair repair keeps every real tool result of a multi-call assistant row, in call order: a result
  that arrives before an earlier call's result, or after a call with no result, is no longer replaced by a stub (#2894).
- Fix: a user row carried behind the summary head no longer leaves the list uncounted. When a compaction pass
  summarised only rows the list does not carry, the assembly wrapped the incoming carrier (the summary with that
  row behind it) inside the new one, so the head held two summaries; a survival-fit cut of that head then took
  the row for generated text and dropped it without counting or naming it. The assembly now carries only the
  real row behind the new summary, which keeps its single proven host uid and its stored-row mapping, and the
  survival fit splits a nested carrier down to its real row so the row is counted and named if it is cut (#2895).
  Assembly budgets the recovered row before selecting the summary and is byte-identical to main off the carrier path.
- Fix: leaf selection charges a glued summary carrier (a host list with no leading system row) at the row the
  summariser reads, not at its full size, so a carrier-led leaf no longer shrinks as the summary area grows, and leaf
  selection no longer stalls on the glued carrier (#2901). Survival fits with no pointer can still occur on such lists
  through throughput (#2896).
- Fix: Finished temporal rollups can now wait for ingest to release the SQLite write lock within the existing busy timeout and then publish as ready (#2976).
- Tests: Verify that shutdown preserves the visible session-end tail after a SQLite write lock defers ingestion.
- Fix: When Hermes refuses a compaction before session end, LCM-X restores the replay state for the conversation Hermes kept, preventing its summary head from being stored as a new user message.
- Fix: After Hermes refuses a compaction, LCM-X can reuse saved summaries for merged assistant replies, including replies separated by tool results. If marking the refusal fails, LCM-X retries it in the same session.
- Fix: After Hermes refuses a compaction, LCM-X can reuse the saved leaves for adjacent plain-text assistant replies that it had merged into one. A clean shutdown attempts the deferred rollback and prevents a duplicate summary head on restart when the rollback succeeds. A busy store can leave the rollback pending, and a crash can still leave a duplicate summary head on restart.
- Fix: Include the recall copy-filter receipt only when it fits alongside the delivered hits and event times.
- Fix: Report the store ID and storage time used to rank each marked-copy hit.
- Fix: `lcm_recent` fallback reports the full window count and truncation flag when they fit
  alongside its sections. When there is room for a note, it explains how to open shortened
  sections with `lcm_expand`.
- Fix: `lcm_grep` reports failed full-text summary searches via `summary_search_error` and retains message hits through any-term retries.
- Fix: Replaying a host view with already stored sidecar messages skips the SQLite write lock for sidecar recovery. Refs #3307.
- Fix: A delayed FTS integrity scan no longer creates the `metadata` table.
  When its database file or `metadata` table is missing, because the path now
  leads to a new database, it leaves that database to its initializer.
  Otherwise it records its claim again and scans; a pass publishes only if
  that claim is still there when the scan ends.
- Fix: overlapping managed compaction returns the caller's message list unchanged while the active pass
  finishes. The host sees a temporary cooldown, and turn telemetry skips a busy store lock.
- Changed: a live row's replay identity is now computed once and remembered while the row reads no stored,
  on-disk or DAG state (no summary, projection, pruned, out-of-band, persisted-output or externalized marker
  in its content or tool calls). Every identity equals the one computed before; the memo is dropped when the
  config, session, conversation or Hermes home changes and is bounded to 65,536 entries and 32 MB. An
  ordinary turn now recomputes identities only for its new rows; no timing claim. Stored rows are not
  remembered yet. `scripts/identity_row_classes.py` counts which memo class a list of messages falls in
  (counts only).
- Changed: a stored row's replay identity is now remembered under the same conditions as a live row's: no
  summary, projection, pruned, out-of-band, persisted-output, externalized or ingest-payload marker in its
  content or in any string of its tool calls, dict keys included. Every identity equals the one computed
  before. The key holds the row's identity inputs by value, so a content update, a delete and re-insert or a
  tool-call rewrite computes afresh. A compaction pass now computes each such stored identity about once,
  where it used to compute it many times; no timing claim.
- New: Add a quick compaction scorecard for foreground passes, prepared-leaf decisions, and stored-row integrity.
- For a day that already has content, `lcm_recent` counts a row as a replay of
  that day when its trusted host time falls in the day and it was stored at
  least five minutes (300 seconds) after the day ended. A replay stored less
  than five minutes into the next day is listed only on its stored day if the
  event day already has content. A live row seen before midnight and stored
  at least five minutes after midnight (a long turn) is listed on both days.
  Days whose replay check reaches the deadline retain the content found and
  report uncertain coverage.
- Changed: Tests only, no behaviour change: the release line's regression tests for a compaction caller refused while another pass runs, UID-mode restamps, cold replays of a repeated turn (with the known residual #2962 as strict expected failures) and the name-only cold bind with UID recognition on.
- Fix: Compare all scheduled reliability rounds with the latest published baseline, fail on new regressions, and track them in one issue. Release respins can dispatch the same workflow with an explicit baseline run.
- Fix: Make rollup drain tests independent of the weekday (tests only).
- Fix: Ingest no longer stores the summary head as a new user message when Hermes stamps a same-length compaction rewrite.
- Fix: Select release suites through the embedding-provider and bundled Hermes skill rows. The suite selector prints copy-ready skip lines and supports `--notes` for those lines alone.
- Tests: the shared test setup points `HOME` at a per-test folder as well as `HERMES_HOME`, so a fallback to the home inside a test never reaches the runner's own home. FastEmbed now works out its default cache folder when a provider is built rather than when the module loads; the folder itself is unchanged.
- New: A test-impact map (`bench/specs/test-impact-map.md` and `.json`) names, for each mechanism, the code paths and the suites that measure it. `scripts/release/suite_impact.py <base> <head>` prints which suites to run and which to skip, with a reason for each. A path that no row covers runs every mapped suite.
- Fix: the cost estimate for `voyage-context-4`, the default Voyage chunk model, uses its listed price ($0.12 per million tokens) instead of the $0.18 fallback for unknown models.

## v0.31.5 (more summary-head stall shapes compact again)
A patch release on v0.31.4.
- Two more summary-head shapes of the #3248 stall pass its skip, so a session stalled in one of them compacts
  again (Refs #3360; #3423). Known issues that stay: heads with the host's uid matching off or unavailable (#3360), and
  a head led by an objective whose proof is not exactly one plain stored row (#3437).
- A pass that publishes no leaf after a skipped summary head returns the cleaned replay, not the host's raw list
  (Refs #3382; #3423).

## v0.31.4 (the plugin manifest lists every hook)

A patch release on v0.31.3 that changes no code: one line of `plugin.yaml`, so that the Hermes plugin catalog can list
the v0.31.x line.

- Fix: plugin.yaml declares the `post_api_request` hook that the turn-start defer gate registers, so the manifest lists
  every hook the plugin can register. Hermes reads `provides_hooks` only in its catalog code, so nothing changes at run
  time (Refs #3407; #3408).

## v0.31.3 (a session stalled after a re-bind compacts again)

A patch release on v0.31.2 with one fix, on the default compaction path.

- Fix: a session whose view starts with a one-row summary head that the store verifies but cannot trace to raw rows no
  longer stops compacting for good after a re-bind. A pass refused with `selected leaf chunk lacks raw store lineage`
  steps past such a head, only when its stored bytes verify, its sources belong to this conversation (or to the session
  before its bind) and lie behind the compaction frontier, and its binding is durable; it builds its leaf from the rows
  behind it. Nothing stored changes, and each step is logged at INFO (Refs #3248; #3355).

## v0.31.2 (no summary of rows still in view, and cloud providers embed message chunks by themselves)

A patch release on v0.31.1. The #1162 change is on the default prompt-assembly path. Automatic chunk embedding changes
only installs whose cloud embedding provider has both a summary and a chunk profile registered. The merge-preparation
changes act only with background preparation on, which stays off by default.

- Fix: a compaction pass no longer adds a summary whose source rows are all still in view; such a summary covered nothing
  the prompt was missing, so the prompt grew. It is left out while every source is visible (Refs #1162; #3233).
- Changed: with a cloud embedding provider that has a summary and a chunk profile registered, message chunks are embedded
  automatically and catch up in bounded passes after session bind, leaf publication and turn completion
  (`LCM_EMBEDDING_AUTO_CATCHUP_ENABLED=false` restores manual chunk indexing). An install without a registered chunk
  profile does not change until the one-step setup registers one (Refs #2898, #2724; #3257).
- Fix: Voyage chunk requests respect the 32,000-token document limit, and a request rejected with HTTP 400 is retried in
  smaller pieces so the other chunks are still embedded (Refs #3232; #3235).
- New: manual Voyage chunk backfill can fill requests fuller with `LCM_EMBEDDING_REQUEST_FILL` (default 0, off), with a
  fall-back to default batches after a rate limit (Refs #3029; #3243).
- New: with background preparation on, summary merges can be prepared between turns and published without a foreground
  model call, behind `LCM_BACKGROUND_MERGE_PREP_ENABLED` (off by default); with it on, a pass publishes its prepared
  leaves, then its prepared merges, before it chooses its order (Refs #3239, #3240; #3245, #3246, #3247).
- Changed: a refused prepared leaf logs counts-only detail on its unmapped host rows (Refs #3241; #3244).
- Fix: when an all-terms keyword search (`lcm_grep`, full text) finds nothing, its any-term retry now also runs for a
  question with prose in parentheses (#3261), and ranks by relevance unless the caller asked for an order (Refs #3265;
  #3266).
- Fix: with `LCM_HOST_MESSAGE_UID=on`, an empty compression child keeps the parent rows its UID prefix skips, so later
  compaction can still reach them. This applies to children created from this release on; rows of older children stay
  stored in the parent session (Refs #3299; #3301).
- Fix: an empty compression child never rewrites another conversation's carry proof (Refs #3325; #3326).
- Fix: a forced pass keeps the summary head and the original user turn when the host's carrier is a known head copy
  (Refs #3309; #3311), and a carrier is kept unless its original and its head are both represented (Refs #3328; #3329).

## v0.31.1 (no stall after a large escape, skipped rows covered before compaction moves on, a reset for a stuck window, and prepared leaves that match more often)

A patch release on v0.31.0. The #2819 fix, the #1250 skipped-rows fix and the refusal record behind the stuck-window
reset are on the default compaction path; the reset itself runs only when a user asks for it. The other changes affect
only background leaf preparation, which stays off by default (`LCM_BACKGROUND_LEAF_PREP_ENABLED`).

- Fix: compaction no longer stops after a pass escapes more retained rows than its memo keeps (256). Past the cap, the memo
  keeps every escaped row whose host copy is still in view, so later passes can map those rows again. This stops new
  stalls; a window that an older build already left stuck stays stuck until the user resets it (see the stuck-window
  reset below) (#2819, #3209).
- New: a user can preview and reset a compaction window stuck on missing raw store lineage
  (`/lcm doctor repair stuck-window`, then `/lcm doctor repair stuck-window apply`). The reset keeps the fresh tail and
  leaves the stored originals searchable. It fails closed when it cannot prove a copy matches its original; another
  process on the same store sees an armed reset only after it reopens the store (Refs #3211, #3217, #3220; #3213).
- Fix: a gateway compaction pass covers a session's skipped provisional rows with a summary, or proves they are excluded,
  before its frontier passes them. With `ignore_message_patterns` set, or with `LCM_IDENTITY_ANCHOR=0`, the earlier
  behaviour stays (Refs #1250, #3219; #3216).
- Fix: with background leaf preparation enabled, LCM-X summarises a range in the foreground whenever its prepared leaf would
  remove a message the prepared summary did not read (Refs #3191, #3194).
- Changed: prepared-leaf host-unit split logs now identify the candidate boundary and explain the refusal using store IDs,
  roles, and counts (#3199).
- Fix: prepared leaves can promote across hidden rows or oversized stored units while respecting the host prefix, fresh
  tail, and coverage checks (#3201).
- Fix: the check that keeps a prepared leaf's tool calls and results together is exact; a prepared summary is no longer
  refused because a tool result is repeated later or a later call reuses an earlier call id. One refusal remains, for an
  orphaned result whose id two later calls reuse before either is answered (#3212).
- Changed: the compaction flow page (`docs/architecture/compaction-flow.md`) now shows how background leaf preparation works,
  how a prepared leaf is checked before it is published, and what each refusal reason and log line means (Refs #1674, #3221).
- Changed: the compaction flow page gives the order of the preparation probe's checks, and the skill's configuration
  reference no longer says cloud privacy filtering is on by default; cloud providers receive unfiltered copies by default
  (`privacy:off`) (Refs #3221, #1674; #3228).

## v0.31.0 (deeper compaction toward a target, and background leaf preparation that keeps out of the way)

Both new behaviours are off by default: `LCM_DEPTH_TARGET_RATIO` defaults to 0 (no depth target) and
`LCM_BACKGROUND_LEAF_PREP_ENABLED` defaults to false. With both unset, compaction behaves as on v0.30.4 plus the fixes below, and of the new code only three things apply: the default-on #2924 deadline yield (an automatic pre-API pass whose ingest uses up the foreground budget reports `deadline_yield` and takes the ordinary no-leaf exit, on a Hermes that tags pre-API compression dispatches); the host idle cap, which keeps the foreground hard bound below the profile's `compression.context_timeout_seconds` (no effect at default settings); and the walk fields: every pass that ingests logs `walk=` and `reruns=`.

- Fix: the same compaction fixes as v0.30.5. Compaction publishes again for a session whose early rows were stored under
  its session id and that later bound to its gateway conversation, and the moved rows are not stored a second time. This
  includes the `session_owned_by_other_window` reason, which `/lcm status` shows as `last_compression_failure_reason` and `/lcm doctor` explains in plain words on its `compaction:` line, and the read-only
  `two_window_replay_copies` doctor count (#1250, ported by #3131). #1250 is fixed only in part and stays open; see the v0.31.0 release notes.
- New: `LCM_DEPTH_TARGET_RATIO` lets an automatic compaction pass keep going until the prompt is down to that share of the
  model window, instead of stopping just under the trigger. `LCM_SUMMARY_PREFIX_TARGET_RATIO` sets the summary budget as a
  share of the window when the tokens setting is unset (#2838).
- Fix: depth-target passes leave room for proactive recall. They stop once a committed summary already meets the target,
  and they treat a target equal to the trigger as off. If the fallback path fails after the publication lock, they return
  through the replay-safe recovery path (#2848, #2842).
- New: with a depth target set, a pass can continue toward it after its first stored leaf or condensed node, within a
  bounded catch-up budget. Explicit foreground settings of 60 s soft and 120 s hard count as defaults (#2878).
- Fix: an automatic pre-API pass whose ingest uses up the foreground budget reports `deadline_yield` and takes the ordinary
  no-leaf exit, so no summary call starts. Ingest stays committed. Every pass that ingests logs `walk=` and `reruns=` on its
  `LCM compaction stop:` line. The yield needs a Hermes that tags pre-API compression dispatches (upstream from 63f68522); on
  older hosts behaviour equals the base (#2924).
- New: when a depth target is set below the default low water, background leaf preparation aims at the target itself. The
  fresh tail stays protected.
- Fix: background preparation can summarise a stored preserved objective or task list inside a leaf. The foreground takes
  over if the prepared coverage differs from what the host shows.
- Changed: background leaf preparation yields to active turns and to foreground compaction. It pauses across the profile
  for the configured spend backoff after a quota or billing refusal. It logs each call's token estimate, duration and
  outcome (#787).
- Changed: in a compaction pass that has prepared leaves ready, the leaves now publish before the summary prefix is
  condensed. Publishing a prepared leaf makes no model call, so it is admitted by the step deadline only. Passes with
  preparation off, or with decision extraction on, keep the previous order (#787, by #3187).
- No schema change. The rollback target is v0.30.4.

## v0.30.4 (a user message kept in the prompt and in the store after compaction)

- Fix: a message the host carried only in a hidden `api_content` field is now stored once, as a recall-only row
  (#3087, by #3089).
- Fix: after a compaction pass that makes no progress, LCM-X hands the host back its own user rows unchanged (#3087,
  by #3094).
- Fix, the v0.30.3 hotfix carried on this line: a same-length compaction pass no longer makes the next ingest store
  the summary head again (#3041).
- Fix: a new user message that repeats an earlier one word for word stays in the prompt and in recall (#3061, by #3086).
- Fix: the recall tools skip a proven copy of the summary head (#3047), and the head-copy check costs less (#3062, by #3086).
- Fix: the stub-only exit keeps the host's rows and replaces only the stubbed tool outputs (#3067).
- Fix: after the host refuses a compaction pass, the next pass drops a replayed row only when every row it absorbed is
  covered by a summary (#3052).
- New: `/lcm status` and the doctor warn about SQLite's WAL-reset bug (#3058, by #3085) and show compaction passes that
  free nothing (#3081, by #3084).
- New setting, off by default: `LCM_TURN_START_DEFER_CEILING` (#3084).
- Durable sensitive-pattern redaction (`LCM_SENSITIVE_PATTERNS_ENABLED`) is unsupported: not maintained; do not enable
  (#3096).
- No schema change. The known issues, including #3081's fix moving to v0.30.5, are in the v0.30.4 release notes.

## v0.30.3 (2026-11-25)

Released from its own branch, a hotfix on v0.30.2; v0.30.4 carries its fix, rebuilt for this line.

- Fix: a same-length compaction pass (a stub-first exit, or a pass whose only leaf covers hidden rows) no longer
  makes the next ingest store LCM-X's own summary head again as an extra user row. For that pass LCM-X records, in
  memory only, exact digests of the user rows it emitted (summary, carrier and objective); the next ingest trusts a
  row that matches its digest byte for byte, whatever its timestamp. This holds with `LCM_HOST_MESSAGE_UID` unset
  (the default) or `on`; with `off`, a host whose save stamps the emitted head with a new uid can still get the head
  stored again, as on v0.30.2 (#3060).
- Fix: a summary-head copy already stored stays in the store unchanged, but is left out of prompt assembly and out
  of compaction input. A stored user row counts as LCM-X's own head only when every summary part verifies byte for
  byte against this session's summary nodes, it carries the existing `generated_unproven` relation, and any carrier
  remainder binds to exactly one earlier occurrence outside what the head's summaries cover. No setting change, no
  schema change and no new store write. Recall can still return a stored copy (planned for v0.30.4). The transcript
  repair planned for v0.30.3 (#3022) moved to the next train.
- Fix (rc2): a new user message that repeats an earlier one word for word, saved in the same row as a summary head,
  stays in the prompt. The first release candidate matched it to any earlier row with the same text (#3061, #3063).
- Known issues: a compaction pass that makes no progress can drop a user message from the prompt (it stays in the
  store), and a message the host puts only in a user row's `api_content` is not stored, as on v0.30.2 (#3087,
  planned for v0.30.4). The head-copy check can cost a coverage walk on every turn for a carrier whose message matches an
  earlier one (#3062; v0.30.4 reduces the cost, and a cache for the rest is planned). With `LCM_HOST_MESSAGE_UID=on`, a stub-first exit can return a
  summary together with the raw rows it covers, as on v0.30.2 (#3048, planned for v0.31.0). Passes in a row can free
  no host rows while compaction walks stored rows the host no longer shows (#3081: v0.30.4 is planned to show it in
  `/lcm status` and the doctor, and the fix is planned for v0.30.5, a patch release after v0.30.4). Durable
  sensitive-pattern redaction (`LCM_SENSITIVE_PATTERNS_ENABLED`) is unsupported: not maintained; do not enable (#3096).
  The release notes list the rest.
- Two crash-path fault cells still show their v0.30.2 behaviour, with no fix release set: a crash after a compaction
  rotation over ACP on upstream Hermes can store one user turn twice (#2507), and a crash during an upgrade from
  v0.27.0 keeps a composite row beside its replayed parts (#1506).

## v0.30.2 (the merged-reply loss fix)

- Fix: on both reproduced routes, an assistant reply that calls tools, at the start of a turn whose two user
  messages Hermes merged, is no longer counted as stored without being stored (#3019; main port #3020). Unmatched
  tool call and result rows in the changed part of the list before the resume point are looked up by call id in the
  session's stored rows and its verified lineage, even when the audit finds no missing row; rows not found are stored
  when they pass the id, ignore and tool-group checks. When the lookup stops early, an eligible row can keep its
  credit through a matching key (its kind and ids) retained from the same session's previous completed ingest, each
  key once, and the other eligible rows are stored. Rows lost before this release are not restored; a transcript-based repair is planned
  for v0.30.3 (#3022). Residual shapes: #3023.

## v0.30.1 (nothing lost, part 2; turn recovery is opt-in)

- Changed (rc3): one docstring in `ingest_pem_scan.py` names a private-key header line in words instead of
  spelling it out, so the plugin install scanner in Hermes's test builds (plugin-guard v13 and v14) no longer rates
  the plugin as dangerous and blocks its install. No code change (#2734).
- Changed (rc2): the #2042 and #2624 recovery paths, and the #2042 check at a session's first ingest, are off by
  default (`LCM_HOST_ROW_RECOVERY_ENABLED`, default `false`). rc1's checks found, on two-engine shapes, a duplicate
  of recovered rows (#2624) and a lost task-list user turn (#2042, #2418). With the default, these paths behave as
  in v0.30.0. Planned fixes: v0.30.2.
- Fix (opt-in): on Hermes v0.23.1, a Desktop session whose turn failed or was stopped before its reply finished, and that
  never got a later completed turn or a session end, no longer leaves its rows out of LCM-X (#2042). At a later
  session start on the same profile, a background job stores such a session from the host's own transcript when its
  last row is the host's failed-turn notice, it is 10 minutes to 7 days old, and LCM-X holds none of its rows.
  Forward only: only failures after the profile's first catch-up job are stored; failures before it, including those
  after the upgrade while the setting is off, are not (#2652). A first turn stopped during a tool round is #2653. Off
  by default; `LCM_HOST_ROW_RECOVERY_ENABLED=true` turns it on. Named limits: `docs/exactly-once-ingest.md`.
- Changed (only with `LCM_HOST_ROW_RECOVERY_ENABLED=true`): an engine that binds on an empty store after another
  writer stored the session's rows (the #2042 catch-up path) now reconciles them as a restart does, so the task-list case of the pasted scaffold-shaped user
  turn loss (#2110, #2418) also reaches it, including a host composite that carries the user's question. Planned
  fix: v0.30.2.
- Fix: Link the reply copies a cold restart stores again after an edit-resend (`possible_replay_of`), so they are visible instead of silent; the durable ledger moving the cursor up from 0 no longer turns the #2305 linking off. Nothing is stored or skipped differently. The turn-local pairing of those replies is tracked for v0.30.2 (#2479, PR #2529; #2537).
- Fix: After an upgrade from v0.29.2, the first replay no longer stores a tool call and its result a second time when v0.29.2 had stored the result as a bare saved-output marker in the host's temp results directory (including a file with CRLF line endings), or with a data URI in its preview replaced by a payload placeholder (#2558). For such rows the upgraded store keeps the marker v0.29.2 stored, not the saved file's body, as it already did for the plain case (#2521). The upgrade replay and the session-end compare now use one rule for a bare marker: the same row only when the host's marker text is byte-identical once placeholders are restored and redaction is applied on both sides, with no recovery from the saved file. The fix applies with sensitive-pattern redaction on or off.
- Fix (opt-in): on Hermes v0.21.6 to v0.23.1 with rotating compaction, a turn interrupted by a kill or restart no longer loses
  the rows the host kept in the abandoned compaction child (#2624). At the next start of that conversation a
  background worker reads that child with the host's own reader and stores the rows the store lacks, only when the
  child's durable compaction proof covers everything before them. Those turns do not return to the model's view
  (#2626). Off by default; `LCM_HOST_ROW_RECOVERY_ENABLED=true` turns it on. With it on, a recovered row can be stored
  twice while another engine is still bound to that child (planned fix: v0.30.2). Named limits:
  `docs/exactly-once-ingest.md` M10.
- Changed: After an upgrade from v0.29.2, a tool call whose saved result (in Hermes's spillover folder) has a data-URI preview and whose call id occurs twice can be stored once more at the second replay; v0.30.0 stores the same copy at the first replay. Nothing is lost (#2558).
- Fix: Enforce the 64,000-character cap on the whole snippets recall response,
  including the envelope, provenance and optional markers, with windows off or on,
  skipped reads and extras. Cut an oversized no-hit envelope's query echo to its
  first 4,096 characters and report `query_truncated`; drop full hits from the
  end in rank order with `response_cap_truncated`. Responses that already fit
  and stored rows are unchanged (PR #2620).
- Fix: Use the default integer argument value when conversion overflows,
  including non-finite per-call recall limits (PR #2620).
- Changed: the identity-anchor presence check returns before any read when it has nothing to check, which shortens
  the write-lock hold on ingest (on the bench, the probe's median hold fell from 433 to 392 ms). This is one step of
  #2293; the rest of it is not in this release (#2293, PR #2644).
- Changed: tests only. Three tests that failed on real host builds in the v0.30.0-rc6 host-suite run are fixed, and a
  test guard fails any test that changes an `LCM_REAL_*` variable (#2636, #2637, #2638, PR #2660).
- Store: the schema version stays 5; one new setting, `LCM_HOST_ROW_RECOVERY_ENABLED` (default `false`), which turns
  on both recovery paths above and the #2042 check at a session's first ingest. Rollback target: v0.30.0.

## v0.30.0 (nothing lost)

- Fix: At default settings, when the payload of a saved tool result cannot be written (the payload folder cannot be created, or the file write fails), the saved-output marker is now stored as the host sent it, as in v0.29.2. A session that ends while another is active (or while the store is busy) no longer loses the rows after it, usually the final reply, and a helper agent no longer stores the result again on each model call (#2599).
- Fix: With sensitive-pattern redaction on, a session that ends while another is active no longer loses the rows after a saved tool result from Hermes's spillover folder whose preview contains redacted text, usually the final reply (#2603). The saved-output marker is stored as the host sent it, as in v0.29.2. For those rows LCM-X keeps that marker, not the saved file's full text: v0.30.0-rc1 to rc5 kept the text and could lose the final reply, and v0.29.2 never kept it (#2604 tracks bringing the recovery back). A replay without stamps on assistant and tool rows can then store that replay again, as v0.29.2 does (#2604).
- Changed: when full-text search runs out of its share of the time budget and the semantic searches return nothing, `lcm_recall` runs full-text search once more inside the request's deadline instead of returning no evidence. Such a response carries `provenance.fts_rerun` (#265).
- Changed: `lcm_grep` with its default scope also searches the current session's delegated child sessions, recall treats those children as part of the current session when it ranks, and a hit from a child carries `parent_session_id` and `lineage` (#1931).
- Fix: summary rows are read by column name. On a store whose summary table has an older column order, summary timestamps and expand hints are now read correctly, which can change the order of summary hits (#635).
- Fix: a tool result that Hermes saved to a file is recognised as the row already stored when Hermes sends its
  marker again. A session that ends while another is active no longer loses the rows after such a result, and a
  delegated child's live session no longer stores the result again on each model call (#2539). This holds with
  payload externalization on, the default; with it turned off the compare is unchanged (#2547).
- Fix: after an upgrade from v0.29.2, replaying a conversation that holds a saved-output marker (a tool result
  too large for the conversation, which Hermes saved to a file) no longer stores the tool call and its result a
  second time while the saved file still exists (#2521). At default settings two known cases still store it
  once more; they are listed as #2558 under Known issues in the release notes.
- Fix: the opt-in recorder could hang at interpreter exit when a checkpoint came due during the exit drain (#2512).
- Fix: a delegated child (sub-agent) that is interrupted before it finishes no longer loses its whole transcript
  (#2482). Before, its rows were stored only when its turn ended, at its session end or before its own compaction,
  so a host restart, kill or exit while it ran left it with no rows in LCM-X. Its rows are now stored each time the
  host hands over its list: once at the start of each turn and before every model call. Rows a child stores this way
  are not stored again when it finishes. Known issue (v0.30.0): a child's rows after its last completed store are lost
  if the process ends first: while its tools run (that round's tool-call row and finished results stay only in the
  host), or while a store waits more than 5 s on a busy database at shutdown, which logs a warning (#2483).
- Changed: Bench instruments enforce earlier user parts and consume-once `composite_of` credit, report credited surplus store ids, and document the rule; instrument and docs only, with no user-facing product change.
- Changed: v0.30.0's named limits now also cover these shapes, each pinned where it reproduces engine-direct (a
  strict-xfail test, or a passing test of today's behaviour where §5 says so). Loss: #2259, a fresh byte-identical tool step and the user row after it, skipped after
  a cold start. #2191, half of a re-stamped tool pair stored without its partner. #2253, a busy session-end tail
  missing after a gateway stop until resume. #2042, Desktop-source sessions with no rows, cause unknown. Surplus:
  #2118, a re-formed summary carrier stored after a restart. #2488, a todo snapshot merged with the next prompt
  after a resume. #2134, a hidden-only or recovery pass, then a host commit, then a restart, not reproduced. #2197's duplicate shape.
  #2490, a carried turn after a failed predecessor lookup. #2431 item 4, a retained prompt shown with a
  leading space. #2436, a cursor-0 tool-pair replay on a store with blank conversation ids. #2491, a compression
  child's reply after a host insert before its carried tail.
  See `docs/exactly-once-ingest.md` §5.
- Fix: Carry-range maintenance keeps a compaction's occurrence snapshot bound to its proof, so an equal-content retry with a changed timestamp or message id is still stored after a restart.
- Fix: Make possible replay copies of a recovered user turn visible after a restart, while preserving new same-text requests.
- Fix: when the identity-anchor pre-match or its stamp backfill fails on an ingest whose host view changed before the resume point (for example a row inserted before the last one), the ingest now rolls back and classifies again once, instead of falling back to the ordered prefix that stored a shifted row a second time (#1815, shapes 1 and 2). A fault that persists on the retry falls back as before, and no row is lost. A busy retry is still available after this one.
- Fix: after a held fit-only rotation (no commit proof for the child), a cold re-send into the child stored its predecessors' rows again with nothing marking them. Each copy is now linked `possible_replay_of` to its earlier row across the recorded rotation chain, so the duplicate is visible (#2029; the store growth itself stays open). The linker takes the session's own rows first and never links into a non-ancestor session or another conversation. Cost: that re-send now reads the chain's rows under the ingest lock. In a bench of a 32-hop chain with a 2,000-row re-send, the lock is held 272 ms (p90) and 279 ms (p99), against 183 ms and 184 ms before. Total ingest time is 1.58× v0.29.2-rc1's at p50 (292 ms against 185 ms) and 1.57× at p90. Ordinary per-turn ingest is unchanged.
- Fix: a delegated child no longer loses a new row when its compression boundary is missing (a failed pre-compaction store, a failed boundary record, or a concurrent store) and a later row repeats the last stored row (#2071). The stored-tail anchor now resumes only when every row in front of it is stored in the child's lineage or is one of the last compaction's own outputs. Rows in front that are neither are stored with the rows after the anchor, with a warning that says how many there were. A head that the host rewrote outside LCM's compaction is therefore stored once, so no row behind it is skipped. The record of compaction outputs lives in the process: after a restart, a delegated child's compacted head is stored once. A new row whose content and role equal an older stored row's still cannot be told apart from it.
- Changed: Known limit (#2116, v0.30.x): if a reply reaches LCM-X without its host timestamp and the host replaces it below LCM-X's saved position (an edit-resend in a long session), the replacement is not stored while the session runs. A restart stores it, together with copies of the rest of the session's unstamped replies (#2479). Replies that carry their host timestamp, as Hermes sends them unless a session has no database or a transcript write failed, are stored.
- Fix: after a restart, when the resume point falls between a stored tool call and its stored result, the re-sent result is no longer stored a second time (#2163). It is skipped only when the stored copy of that call is followed directly by an identical stored result that no earlier row accounts for, and the stamps agree. A result without that evidence is stored as before, so a host that reuses tool-call ids cannot lose a new result. Adds a strict-xfail pin for the known #2172 limit (a new call and result that repeat a pair compacted out of the view).
- New: Add the loopback D5 clone-run platform, isolated gateway driver, and copied-session routing normalization.
- New: Add D5 clone-run source pins, a deterministic loopback provider, and a macOS egress sandbox with a positive control.
- New: Add deterministic D5 clone workload plans, retained SQLite captures, and read-only snapshot preflight checks.
- New: Add public-clean release-kit evidence records for host traces, lifecycle rows, stored row order, configuration differences, and previous-GA doctor warnings.
- Changed: the Phase C lossless scorer matches a split assistant answer stored as any number of fragments within its
  turn, instead of at most 8, so a long answer stored whole in many rows no longer fails the bar with no row lost
  (#2214).
- New: opt-in event recorder (#2243). LCM_RECORDER_ENABLED defaults to false; enabling it writes what the host asks of LCM-X to local files under LCM_RECORDER_DIR (default $HERMES_HOME/lcm-recorder/) for offline replay against another build, capped by LCM_RECORDER_MAX_BYTES (default 20 GiB). Restart the host to change these settings. Needs Python 3.12 or newer; on Python 3.11 the flag logs one warning and installs nothing.
- Fix: With ignore patterns configured, a busy session end followed by an undo and resend now keeps the earlier message pending and reports it at exit, as v0.29.x warned, instead of dropping it silently. Storing it is planned for v0.30.x. (#2247)
- Fix: a stored copy that an earlier linker in the same ingest already marked as a possible replay no longer gets a second `possible_replay_of` link from the cursor-0 replay scan.
- Fix: when a restart re-sends rows that are already stored (a cursor-0 "persisted ambiguous delta" batch), each repeated row is stored as before but now carries a `possible_replay_of` link to the oldest unused earlier row of the same conversation, so the duplicate is marked rather than silent (#2305). Matching uses exact content, then content with reasoning blocks removed; different host stamps never link. Each storing ingest also logs one content-free `LCM ingest route:` line, and the reasoning-block remover now runs in linear time with unchanged output.
- Fix: Link stored host re-stamps of carried rows to their prior occurrences after compaction, including session rotation, without skipping storage.
- Fix: Link a re-stamped carried turn, and a prompt that inherited its stamp, when the rotation child stored the first copy or the original lives in the predecessor session.
- Fix: Link a post-compression prompt re-stored at its own stamp when its first copy inherited a re-stamped turn's stamp.
- Fix: a rotation child's re-stamped carried rows that share a replay identity but differ in content are each linked to their own original, never crossed (#2390).
- Changed: the exactly-once design doc names a known limit, pinned by a strict xfail: after a delegated child's stored-tail anchor is rejected, a later restart can store its kept rows again. That is surplus, never a loss (#2439).
- Changed: Known limit (#2474): on a home where ignore patterns are or were configured (none are set by default), after a busy session end, if the session's last view holds one of LCM's own placeholders for an ignored message and the host undoes and resends a message, the earlier copy of that message can be lost. The session end logs that a retry is pending, but the later drop is not counted or reported. v0.29.x lost it on the same trigger too, but warned at session end that final messages might be missing. A fix is planned for v0.30.x.
- Changed: tests only. Two #2466 presence-shape tests now check their wall-time ratios only in the nightly latency cell, as their 150 ms bar already was, so a loaded CI runner no longer fails the required suite on timing (#2480).
- Fix: A replayed copy whose content is only reasoning blocks is now linked to its earlier stored copy when the
  bytes match exactly, so no extra copy from #588's unstamped restart shape is stored without a link.
- Changed: Known limit, not a regression (#588): on a host that sends no message timestamps, a session that already
  holds a later exact copy of some of its rows stores its replayed history once more on each restart. Each extra copy
  is linked as a possible replay of an earlier stored copy, and
  nothing is lost. The fix is planned for v0.30.x.
- Fix: When the host changes its list before the ingest cursor and the audit also misses a row below the cursor, moved tool-call rows and their results are now stored (#2455). This holds within a presence window of 10,000 stored rows, 15 million bytes of stored text (including tool-call text) and 10,000 stored tool-call entries, across the session, its verified compression ancestors and its recorded rotation predecessors (all three limits must hold), and only for the standard tool-call format (each stored call entry an object with a text id and text arguments). These keep main's positional result, each a named limit under #2467 with a strict-xfail test: a moved tool row on a turn where the audit misses no row (`tests/test_2466_presence_round5_gate.py`); a scope holding any other tool-call format (`tests/test_2466_presence_tool_shape.py`); a call whose arguments LCM-X externalizes at ingest (an inline data URI with 256 or more base64 characters, a run of 4,096 or more base64-alphabet characters, or a line-wrapped base64 block), which reads as a reused id (`test_dangling_call_with_a_base64_argument_then_its_result_below_the_cursor`); and a session whose history, counting its compression chain and recorded predecessors, is larger than the window (10,000 rows, 15 MB of stored text or 10,000 tool-call entries), which gets main's result for class A (`test_2455_past_presence_window_moved_call_is_stored_named_limit`). Tool ids match exactly, including non-ASCII ids; an id stored anywhere in that scope counts as stored; a new call is stored only with the results the view shows for it, and a new result only with its call; a reused id (#2172) keeps main's result. The window is sized in SQL before any row loads and the audit loads no payload file, so its added wait under the write lock stays within 150 ms at each limit (measured on a 14-core machine at load below 7). The limit is logged at INFO once per session per process. A replaced reply (#2116) is not covered here; its fix is planned for v0.30.x (#2467). If a presence read fails, ancestry cannot be verified with state.db present, or a rotation predecessor write failed in this process, the audit keeps its own finds, leaves the other rows as replays and logs a warning.
- Known limit (#2463): where the ancestry only looks complete (no state.db, or a state.db missing the child or parent row) and a predecessor record was never written in an earlier process (including a write that failed there), missing ancestry can still cause carried rows to be stored again.
- Changed: the reliability bar B1 now finds each `continue` row's reply by its host occurrence (lineage, role, content, tool fields and host timestamp), not by the next row in store order. A lossless session-end head reconcile that stores earlier rows after durable ones no longer fails B1, while a missing, duplicated or surplus reply still does. Where host evidence is unavailable, B1 keeps the old store-order check for that lineage and records why in `continue_fallbacks`.
- Fix: when the host shows a user's next prompt on the stamp of the prompt that was in flight at a compaction, LCM stores that send twice; the later copy now carries one `possible_replay_of` link to the earlier one, which leaves the earlier copy free for other replay links (no row is skipped or changed).
- Changed: changelog entries now go in changelog.d/ fragments, folded into this file at each release cut, so concurrent PRs no longer conflict on CHANGELOG.md.
- Changed: the Claude Code unit 0.1.0 release notes now describe hook stalls without depending on one gate run's figures: a few seconds at moderate as well as heavy load, the 5-second bound, the figures of two full gate runs (#2350), and a pointer to the result card for this release's own run. This replaces the earlier "under heavy load" wording.
- Changed: the Claude Code unit 0.1.0 release notes now state the hook timing the release gate measured (slowest 8,341 ms, in the spool write; #2350), the `PreCompact` delay bound and measured range, and the gate's actual evidence (a driven 32-turn session instead of a 24-hour lane; install records on macOS and Linux).
- Changed: the Claude Code unit 0.1.0 release notes scope the `PreCompact` timing to the drain (up to about 1.1 seconds in the gate runs on earlier candidates), note that the hook's pointer-file write can stall for a few seconds, and point to the result card for this release's own run.
- Changed: the Claude Code unit 0.1.0 release notes give the time after which Claude Code stopped hooks (5.5 to 11.5 seconds) only for the three gate runs they name, and leave this release's own run to the result card.
- Changed: the Claude Code unit 0.1.0 release notes now state the `PreCompact` limits (a 10-second drain inside Claude Code's 15-second hook limit), the Claude Code version they were tested on, the gate's evidence as nine sessions plus a capture rerun, hook figures from three full gate runs (#2350), including the hooks Claude Code stopped at their time limit, and wording checked against the code (search modes, the venv path that follows `LCMX_CC_HOME`, the local GC audit field, the hidden temporary file).
- Changed: Stored host todo composites record ordered composite_of provenance when their whole-row decomposition is unique, without changing ingest or replay decisions.
- Changed: Gate-kit compaction attempts age pasted notes with plain turns, retry missing real compactions, support raised compaction targets, and report TUI compression status.
- Fix: Count carried tails once across every in-place compaction in the bench gate-kit audit, skip carriers while matching, preserve genuine resends, label compression results from LCM logs, and retry confirmed no-ops with bounded filler turns; no product change.
- Fix: Cap host-dependent reliability bars at INCONCLUSIVE when host state evidence is unreadable, preserving failures.
- Fix: Any failed read of the host state.db, not only the sessions read, now marks host evidence unreadable, so host-dependent reliability bars cannot pass on host rows the scorer never read.
- Fix: Recognise Hermes assistant folds anchored to stored parts and unstamped todo snapshots already
  held in the same session as replays, including cursor-zero persisted batches. Preserve original
  stored bytes and stamped user snapshots; ambiguous and over-budget shapes remain new.
  Require stamped-prompt evidence before treating an unstamped todo block as scaffold. Preserve
  later in-place changes of replayed host objects and proven rewinds when optional reads fail.
- Fix: Session lineage adoption no longer gives a row that already has a replay link a second one.
- New: opt-in `recall_extra_entries` (`LCM_RECALL_EXTRA_ENTRIES`, default `0`) is a cap (clamped to 25); a call appends at most min(cap, floor(L/2)) compact 300-character extras from ranks L+1.. in snippets hits delivery, where L is the call's delivered limit (`limit` clamped to 25): at cap 25, L=20 → 10 extras and L=25 → 12. Duplicates are skipped without refill. Extras are not counted in `total_results`; the candidate pool and rerank window are still sized from L. Extras carry exactly `kind`, `store_id`, `session_id`, `event_time`, `window`, and `extra=true`; full hits and existing envelope fields stay unchanged. Deadline or read failures report `extra_entries_skipped` (`deadline` or `read_error`); internal recall, answer-ready and session delivery ignore the setting.
- New: opt-in `recall_snippet_window_hits` (`LCM_RECALL_SNIPPET_WINDOW_HITS`, default `0`) gives the first N message-excerpt recall hits from chunk (vector) or keyword search windows of up to 2,400 characters, centred on the matched chunk, else the keyword match, else the query match, with window metadata; shorter messages come back whole. Proactive recall ignores the setting; ranking, selection and `detail="answer_ready"` and `delivery_unit="session"` delivery are unchanged. Larger windows can fit fewer hits under `response_char_cap`, reported as `response_cap_truncated`; skipped window reads preserve original snippets and report `snippet_window_skipped` (`deadline` or `read_error`).
- Fix: Link exact todo snapshot replays after session-end flushes without suppressing new snapshots.
- Changed: tests only. New row-level regressions for fixes that shipped after v0.29.0, each failing on v0.29.0 and passing on v0.30.0: a replay committed between a pending session-end tail's match and its append is stored once (#1440); a locked count or tail read before the session-end append no longer drops the final messages (#1805); forced-overflow recovery rows re-sent after a failed proof publication and exit write, and a restart, are never stored again without a relation (#534). The #2205 regression now checks the stored rows before the progress mark.
- Changed: tests only. The #2070, #2422 and #2110/#2418 known-limit strict xfails now accept only main's exact observed failure; a fixed result shows as a loud XPASS, and any other result fails the test. A new strict xfail pins #2440's loss (a delegated child's row compacted away after a non-busy pre-compaction store failure), with a passing control. The exactly-once design doc names that pin and #503's, drops #606 from P1's fix list (it closes with P2), and says class D "P1 tables" and class E "P1 digest" have no P1 regressions because §5 defers them.
- Changed: tests only. The remaining v0.30.0 named-limit strict xfails (#7, #1286, #849, #1519, #1563, #1837, #1428, #1525, #2172, #2377, #588, #2203 and #2247) now compare whole stored lists, never counts. They accept only main's exact observed rows; a fixed result shows as a loud XPASS, and any other result fails the test. Each file's comparison helper has self-tests. One #7 pin now names a wider loss: an unstamped view that replaces stored rows at the same length is taken as a positional replay, and none of its rows is stored.
- Changed: Known limit, not a loss (#2070): a delegated child of a session excluded by `LCM_IGNORE_SESSION_PATTERNS` (or the stateless patterns) that rotated by compression is still stored on two of its three routes. No message is lost; the exclusion is not fully honoured. The fix moves to v0.30.x. The exactly-once design doc's gate now names every P1 and G child's regression: a child that is itself a named limit is met by its strict pin, and the cold-tail and #2163 regressions are named by test.
- Changed: Known limits, messages that may not be saved (each planned to be fixed in v0.30.x):
  - #1525: if the host sends a shortened conversation by itself (for example an undo followed by a compression request that compacts nothing) and then new messages, those new messages can be taken as already saved and are not stored. Which hosts do this is not established. Hermes' repair of a broken message sequence (it runs before model requests and on session restore, only when messages no longer alternate) shortens the list the same way: if the repaired list is saved on its own before the next message arrives, that next user message is not saved. No real session has shown this yet.
  - #2124: after a restart and a compaction, on a host that sends only new messages, a message whose text appears more than once in the session can be saved fewer times than it was sent. Hosts that send full history, as Hermes does, are not affected.
  - #2172: after a cold restart, a new tool call and its result that exactly repeat an earlier pair already compacted out of view can be taken as a replay and not saved. Only hosts that reuse tool-call ids are affected.
  - #7: when the host merges or replaces a message before LCM-X's saved position, a new message without a timestamp can be dropped. In the widest case, a view without timestamps that replaces every saved message at the same length saves none of them.
  - #2116: when a host message that reached LCM-X without its host timestamp is replaced below LCM-X's saved position, the replacement is treated as a replay and is not saved while the session is running.
  - #1428: when only a message's id changes, behind a merged system block that did not change, the replacement can be lost once the session's saved proof has been used.
  - #1519: a new message with the same text as an earlier one, arriving on a timestamp LCM-X recorded for that earlier one, is not saved once the original view has gone.
  - #1563: an in-place edit of an earlier message, sent inside a shorter view of the conversation, is never saved. This was already the case in v0.27.0.
  - #1837: in cold mode, a retried tool result whose only change is a new message id is dropped.
  - #2377: after a restart, a new tool call and result identical to an earlier saved pair can be taken as a replay and not saved. When the restart follows a saved rewrite of the earlier result, the earlier call can also be saved again next to the rewritten result.
  - #2110 and #2418: a user message that begins with text the host itself uses as scaffolding (a preserved-objective or task-list prefix, or a quoted summary), for example because it was pasted, can be skipped in a session not yet compacted, under an older proof version, or after a stale proof is retired. The task-list prefix can be skipped in every proof state.
  - #2422: in a delegated sub-agent session with many identical user messages, one occurrence may not be saved.
  - #2440: in a delegated sub-agent session, if saving fails just before the host compacts (for a reason other than a busy database), the compacted messages are lost. Their summary is saved and is their only record. A busy database skips the compaction instead.
  - #1037: after a cold restart, a new message with the same text in the same second as an earlier one, but under a new platform id, is taken as that earlier message and not saved.
  - #2419: a running session that receives a view starting with a tool call, which does not extend the previous view, saves nothing from it. No host is known to send such a view.
  - #2452: LCM-X's check of the conversation before its saved position does not examine tool messages. A tool call and result replaced before that position are lost, and a pair inserted there saves the result without its call. Since #2466 these tool messages can be saved, but only when the same save also finds a missed text message before that position, the calls use the standard tool-call format, their ids are not reused, and the session's history is within 10,000 messages, 15 MB of text and 10,000 tool-call entries. Otherwise, or if the check cannot finish, the earlier behaviour holds.
  - After a session end that hits a busy database with no later save, two or more messages whose host timestamps conflict with saved copies can be lost, as in v0.29.2.
  - #1838 and #2206: after a busy session end, an undone-and-resent message is kept pending, counted and reported at exit rather than saved; only a host resume of that session recovers it. On a host that exits without a clean shutdown (the Hermes gateway until its upstream fix; #2253, planned for v0.30.0), the pending save is never retried, and only the warning logged when it was queued names the session.
- Changed: Known limits, extra copies with nothing marking them (no message is lost; each planned to be fixed in v0.30.x):
  - #2468: when a tool call was not saved at its turn, a later save that brings the full history (typically after a restart or a rebind) saves the call once and its tool result a second time.
  - #2461: when the host points an existing session at a new routing key (for example a CLI handoff, or a /resume from another room), the session's next turn can save its whole history again under the new key.
  - #2463: after a compression hands a session to a child, the parent's carried messages can be saved again under the child in two cases. In the first, LCM-X cannot verify the chain, and the host then inserts a message before the saved position, so the parent's last prompt and reply are saved again. In the second, the chain only looks complete (no state.db, or one missing the child or parent row) and an earlier process never wrote the predecessor record.
  - #2374: after a save fault that persists past its retry, the last message can be saved a second time.
  - #2440: in a delegated sub-agent session, after a failed save just before compaction, the compacted head can be saved once more.
  - #503: after a repeated user message goes through two recovery fits and the host restarts, that user message can be saved once more.
  - #1961: a running session can save a duplicate after the host merges LCM-X's summary into a user message.
  - #1674: after a restart, replayed messages without a timestamp can be saved again.
  - #2203: a view without timestamps rewritten after a cold retry, or by a resumed session, can be saved again.
  - #849: after a restart before the reply, the unanswered prompt and the next one can be saved as one combined message next to the next prompt's own copy.
- Fix: the `lcm_memory` schema advertises the 256-character limit on `name` and each `aliases` entry that the tool already enforces, so a model sees the limit before calling (#1944 follow-up).
- New: opt-in `recall_adjacent_reply` / `LCM_RECALL_ADJACENT_REPLY=true` places next-turn replies after the best raw recall hit and top-three question hits, within the existing hit limit and caps. Default-off, read-only, deadline-bounded; internal recall and session delivery retain their behavior.
- New: opt-in `recall_summary_event_time` / `LCM_RECALL_SUMMARY_EVENT_TIME=true` (or `lcm.recall_summary_event_time: true` in `config.yaml`; the environment wins) gives model-called `lcm_recall` summary hits and session-delivery summary leads `event_time_start` and `event_time_end`: the earliest and latest host `observed_at` over all their source messages, walked through condensed nodes. LCM's write times are never used, and the fields are omitted when no source has a host time; a span over a carried stamp also carries `time_uncertain: "carried"`. With it on, a non-strict `answer_ready` summary no longer takes a message's `event_time`. A failed or late read sets `provenance.summary_event_time_unavailable`. The default (`false`), internal recall and benchmark callers keep their existing output.
- Fix: compaction no longer leaves its per-pass message-to-store-id map in engine state after the pass. A later ingest could match a reused memory address against that stale map and store a carried "message ignored" placeholder as a real row (an extra row, nothing lost; v0.30.0 "0 silent surplus") (#2344).
- Fix: `/lcm doctor clean apply`, `/lcm doctor repair apply`, the backup flush and the doctor FTS integrity checks take the store write lock, so a command that lands during a multi-row ingest waits for it to commit instead of rolling back or half-committing its rows (#2345).
- Fix: the session-end raw-flush warning reports `unflushed=unknown` while the ingest cursor awaits reconciliation, and the count is described as a cursor-based estimate, not a durability count (#1364).
- Fix: opt-in pre-compaction extraction installs its absolute deadline as the host stream deadline, so a slowly streaming extraction call stops at that deadline, as summary calls already do (#1149).
- Fix: on hosts that advertise no model-only display key, a stale `model_only` marker is cleared from generated rows in a mixed user group, so merged human text stays visible (#1436).
- New: opt-in `recall_delivery_order="time"` / `LCM_RECALL_DELIVERY_ORDER=time` delivers the same selected `lcm_recall` hits oldest to newest by host observation time, with untimed hits and summaries last. The default `score`, session delivery, and internal recall retain their existing order.
- New: per-engine session decision and first-store/skipped INFO logs identify bind and bypass rules without message or pattern text (#2042).

- Removed: cache-friendly follow-on condensation and transcript GC (#1246); their keys remain parsed and ignored with one warning per process when enabled, and legacy GC placeholders remain readable.

- New: `scripts/lcm_x_mcp.py` (`lcm-x mcp`), a read-only stdio MCP server for Claude Code over one Hermes store. It serves `lcm_recall`, `lcm_grep`, `lcm_expand`, `lcm_load_session` and `lcm_describe` with their production schemas and outputs, opens the store read-only per call and never writes it; results carry `store_uuid` and degraded-mode flags. Hermes stores are unchanged: the reader derives `store_uuid` from the store file's identity (`store_uuid_source: derived`) unless a writer has stamped one. (#1192)
- Ingest records shadow ledger bindings, stamp observations and view vectors in its own transaction; `LCM_INGEST_LEDGER=off` disables this without changing stored rows (#2055).
- Fix: a delegated child's compaction no longer drops rows it could not store first. When the store fails because the database is locked or busy, that compaction pass is skipped (status `noop`, warning `compaction skipped: input not stored`) and the next pass stores the full view first (#2306). Known limit: if the store fails for another reason, such as a disk or I/O error, the compaction still runs as before. The rows it drops from that child's view are lost, and a warning names the child session (`compression boundary not recorded: input not stored`). Planned fix: v0.30.x (#2440).
- Fix: successful delegated-child resumes and store-only turns log at DEBUG without false fallback counts or skipped-ingest warnings; storage is unchanged (#2074).
- Deprecated: `LCM_DEFERRED_MAINTENANCE_ENABLED` still works (off by default). Enabling it now adds one deprecation warning in `/lcm status`, `lcm_status` and the `lcm_doctor` configuration check; it is removed in v0.31.0 (#1246). `LCM_DEFERRED_MAINTENANCE_MAX_PASSES` only applies while it is on.

## v0.29.2 (compaction, shutdown and restart fixes)

- **A contiguity stop at the scan limit no longer repeats on every pass:** compaction retries once on the part of the chunk before the blocking row, ending on a tool-group boundary; the rows after it stay in the host's context for the existing escape, and a retry that would take a claim from a row it cut is refused. The stop is logged once per conversation (#1998, PR #2032).
- **An over-window exit fit keeps its headroom:** it first cuts whole oldest turns down to the exit budget, so a successful cut keeps that budget's headroom (text the token count leaves out, such as reasoning, can still use it up); when no whole-turn cut is deep enough, it behaves as before (#2039, PR #2050).
- **Shutdown waits for a running compaction** for up to `LCM_SHUTDOWN_COMPACTION_WAIT_S` (default 10 s, new) and never closes the databases under it; a pass that sees the shutdown stops before its next write and returns the host's messages, and a pass that starts after it writes nothing (#2101, PR #2104).
- **A repeated tool call is stored on a host that reuses tool-call IDs** when the host still shows the earlier pair; the case where that pair was compacted out stays open for v0.30.x. On such hosts, after a restart whose stored copy of the earlier pair is older than the recent stored window, a tool step can be stored twice, or stored in place of a new one so the new step is missing. This is a regression against v0.29.1, which stores it correctly, and so far it has been reached only with an injected restart point (#2197, planned for v0.30.x) (#2172, PR #2185).
- **A profile's storage opens on first real use,** so another profile's gateway that only loads the plugin no longer opens or holds this profile's store (#2152, PR #2178).
- **The bundled skill opens with `skill_view`:** the plugin registers its `SKILL.md` file instead of the folder (#571, #2131, PR #729).
- **CI** runs on pushes and pull requests to `release/v*.x` maintenance branches (#2171, PR #2190).
- **Store:** the schema version stays 5; one new setting, `LCM_SHUTDOWN_COMPACTION_WAIT_S`. Rollback target: v0.29.1.

## v0.29.1 (compaction fixes)

- **Compaction gets past an unresolved retained row.** When the stored history before a row the host still holds could not be cut, compaction now summarises the blocked rows from the stored copy and moves on; the host's copy stays in context (duplicated, never lost). It also works in the protected recent turns and behind a backlog larger than one leaf. The escape records hashes for up to 256 rows per session in the existing session metadata, and each escape pass logs one WARNING (row IDs, role and kind only) plus an `escaped=` field on the compaction stop line (#1162, #1880, PR #2003).
- **The 10-minute pause after a no-progress pass holds again.** The running engine waits the full 600 s, as v0.28.1 did; a restarted engine still reads the saved record, whose fingerprint now tracks only this session (#1880, PR #2002).
- **Summaries read a leaf's rows in store order after a host reorder**, with each tool call before its results; leaf coverage and stored rows are unchanged (#2007, #2011, PR #2012).
- **A re-stamped tool turn after a cold restart is stored:** a pair whose known timestamps differ from the stored pair is no longer matched as a retry (#1967, PR #1969).
- **Doctor:** local recall reads ready, preparing or unavailable; model faults and coverage read errors are separate; a stalled catch-up is reported as a problem; an exhausted model preparation retries from existing background triggers with bounded backoff (#1959, PR #1976).
- **Install payload:** documentation links fall back to `main` for an unknown version; the payload README omits links to pages missing from its source commit; link checks resolve from the linking page (#1960, PR #1977, PR #1985).
- **Testing:** pinned-host fixtures load each host's real profile helpers and the catalog-scanner test expects each host's verdict (#1968, #1975, PR #1972, PR #1979); reliability re-score inputs are kept and undecidable cells refused (#1987, PR #1988, PR #1991); benchmark producers and the D1 local-recall arm are fixed (#1959, #1971, PR #1965, PR #1973, PR #1974, PR #1980, PR #1981); patch releases run the gauntlet rows their diff selects (#1995, PR #2008, PR #2009).
- **rc2:** after a compaction's session rotation, the new session also reads the escape records of its verified compression parents; in rc1, compaction could stop making progress after a rotation (#2027, PR #2028). Compress-trace goldens pin the host message-ID probe (PR #2028); the reliability matrix pins `pyasn1` on 0.21.x hosts (PR #2023).
- **Store:** the schema version stays 5; no new settings. Rollback target: v0.29.0.

## v0.29.0 (agentic memory)

- **Local semantic recall is on by default.** On-device embeddings (fastembed with `BAAI/bge-small-en-v1.5`) are used out of the box; nothing leaves the machine. The dependency comes from the companion plugin `hermes-lcm-x-local-embeddings`, which `scripts/install.sh` offers. Until the companion, the model and the index are ready, recall answers from full-text search and reports `degraded=true` with the reason. The model fetch and the one-time catch-up run in the background; a recall can start preparation that may download the model, but queries never wait for it. `lcm_doctor` shows model readiness separately from index coverage. Opt out with `LCM_EMBEDDINGS_ENABLED=false` (#1186, PR #1956).
- **Local embeddings install as a companion plugin.** fastembed ships in the separate companion `hermes-lcm-x-local-embeddings`, installed by the host with its own consent prompt. LCM-X itself still has no Python dependencies, so declining or failing that install never disables memory. The installer targets the right profile when `HERMES_PROFILE` is set or `HERMES_HOME` points at a profile directory, and refuses a conflicting pair before changing anything (#1186, PR #1940).
- **Small hosts adapt instead of timing out.** With local embeddings on by default and at most 2 effective CPUs (affinity, cgroup quota and host capacity checked), recall answers from full-text search right away and reports `degraded=true` with reason `cpu_limited`. Set `LCM_EMBEDDINGS_ENABLED=true` to use semantic recall on a small host; setting only `LCM_EMBEDDING_PROVIDER=fastembed` does not bypass this limit. Background catch-up still runs (#1186, #1586, PR #1938).
- **Embedding prefixes are rollback-safe.** Prefixed vectors use their own task names (`summary+prefix`, `chunk+prefix`), which v0.28.1 ignores, so a rollback no longer mixes prefixed and unprefixed vectors. Stores without a prefix are unchanged (#1942, PR #1945).
- **Entity memory groundwork** (off by default, not exposed yet): internal links from stored facts' subjects to the right person per sender, with reversible corrections. No tool, turn-path or schema change (#1862, PR #1926).
- **Scanner-clean install payload:** each release tag also publishes a runtime-only copy of the plugin (its import closure plus `plugin.yaml`, `LICENSE` and the bundled skill) as a new commit under `plugin/` on the `dist` branch, with a manifest attached to the release, for hosts whose plugin scanner refuses the full repository. The v0.28.1 payload is published; a catalog update to it is proposed upstream (#1946, PR #1958).
- **Summaries ending with a doubled closer are kept.** Some small summary models end an otherwise valid summary with `</lcm-summary>` twice. LCM-X sliced off only one, so the second became the last line and the summary was discarded as `check=closing_hint` (logged as `reason=no_content`), leaving the backlog uncompacted until a retry happened to succeed. A run of identical `</lcm-summary>` closers at the very end now counts as one and is logged as `tolerated repeated_closer`. The closer carries no nonce; the nonce opener, body minimum and closing-hint checks are unchanged (#1948).
- **Testing:** D4 recall-health replacements bind the instrument and record the compared provenance fields; the B4 check accepts witnessed drained coverage and rejects ambiguous tail matches; Phase A uses an isolated Hermes home and tells a preparing local model from a prepared one (#1900, #1941, PR #1947, PR #1950, PR #1952, PR #1954).
- **Testing:** host-suite dependency and capability fixtures no longer fail for reasons unrelated to the product (#1539, PR #1951).
- **Testing:** every config copy form, including a reset to omitted, is tested for cloud consent against recorded HTTP calls with sockets refused; the QA bridge and LongMemEval producers must certify full LOCAL coverage before scoring (PR #1956).
- **Testing:** companion decline, noninteractive and profile-targeting installs, affinity and cgroup CPU detection, and prefixed-vector rollback are covered by pinned-host and compatibility tests (PR #1938, PR #1940, PR #1945).

- Feature: default-off, read-only `lcm_memory lookup/list` with cited multi-session mentions, labelled times and compatible assertion facts; existing default schemas and recall/context bytes stay unchanged. (Refs #1862)

- **Sender label on gateway messages.** For gateway turns (Telegram, Discord and similar), LCM-X records the sender's platform user ID, for example `telegram:12345`, on the stored user message. It is an unverified label: it is not used for access control and does not change any stored or delivered text. CLI turns record nothing. Older rows are not filled in. Turn it off with `LCM_SENDER_CAPTURE=0` (#995, PR #1875).
- **Compaction pause survives restarts.** When an ordinary compaction pass finishes and changes nothing, LCM-X now records that in the session's metadata (`compaction_no_progress:v1:…`), so a restarted engine also waits the fixed 10 minutes before retrying. Forced, overflow, recovery and survival-ceiling compactions never wait (#1880, PR #1888).
- **One INFO log line per session end.** `LCM attribution phase=session_end …` gives the end reason, row and cursor counts and step timings. It never includes message content. The timings overlap; do not add them up (#1880, PR #1906).
- **Host:** Hermes 0.21.3 or newer is still required (0.21.5 or newer recommended), with Python 3.11 or newer. CI now also runs against the latest upstream Hermes as an advisory check only; that does not make upstream Hermes a supported host (#1919, PR #1921).
- **Store:** the schema version stays 5. Two empty columns are added to the messages table (`sender_id`, `sender_source`). v0.28.1 ignores them, and rows it writes leave them empty (PR #1875).
- **Optional entity tables:** only when you set `LCM_ENTITIES_ENABLED=1`. The first start with it on creates six tables (`lcm_entities`, `lcm_entity_aliases`, `lcm_entity_keys`, `lcm_memory_notes`, `lcm_memory_events`, `lcm_memory_host_file_revisions`), three indexes and two triggers that keep the event log append-only, and turns on the `lcm_memory` lookup/list tool. Turning the setting off keeps the tables. v0.28.1 leaves them untouched (#1862, PR #1915).
- **Chunk embedding triggers:** whenever local embeddings are on (the default from rc2). On the first chunk-store open after upgrade, LCM-X adds three triggers to the existing chunk tables (no new tables) and clears its coverage records once, so the next catch-up does a one-time rescan. After a rollback to v0.28.1 the triggers stay in the database and SQLite keeps running them (#1748, PR #1758, PR #1843).
- **Deprecated settings:** `LCM_CACHE_FRIENDLY_CONDENSATION_ENABLED` and `LCM_LARGE_OUTPUT_TRANSCRIPT_GC_ENABLED` still work (off by default) and still warn in `/lcm status`, `lcm_status` and `lcm_doctor`. The v0.28.1 notes said they would be removed in v0.29.0; removal now happens in v0.30.0, and the warning text says so (#1246, PR #1932).
- **Matches deep in long messages:** recall now returns up to its full 25 matches when the match sits deep in a long message, each with an exact quote; before, only the first 8 came back. This covers CJK and emoji text and the fallback search path. Ranking and response limits are unchanged (#1678, #1685, PR #1679, PR #1703).
- **Duplicate hits counted once:** exact stored copies of a message (same session, role, tool call, content and recorded time) count once against recall and grep limits. The best-ranked copy is shown; the others are listed in `duplicate_store_ids`. Copies with no recorded time, or different times, stay separate. Stored rows, raw reads and `lcm_expand` are unchanged (#1681, PR #1683).
- **Identifiers and broad searches:** a search for an identifier such as `VALUE_S1586_SHARD000007_0000` matches the exact identifier first and broadens only when nothing matches. Broad searches on large stores, and session and vector loading, do less work. Result order and limits are unchanged; no general speed guarantee is claimed (#1749, PR #1745, PR #1750, PR #1757).
- **Media captions are searchable:** newly stored media placeholders keep a short text preview of the caption. Media bytes are not stored in the preview, and older rows are not filled in (#1702, #1718, PR #1710, PR #1720).
- **Retried tool turns:** when a turn is retried after its tool output was pruned, each new message and tool call/result is stored once, both while running and after a restart. Some cold-restart retry shapes are still open (see **Known issues**) (#1540, PR #1830).
- **Compaction records are written atomically:** compaction saves its record of which messages it covered in a single database write, so a crash can no longer leave a half-written record that later drops or duplicates a message (#1451, PR #1882).
- **Re-sent messages after a restart:** a user message re-sent in the same position with the same text and a later timestamp is now stored instead of dropped. If the host only re-timestamps a message and nothing else tells it apart from a real resend, it may still be stored twice (#1511, #1328, PR #1780, PR #1810).
- **Failed reads retry:** if a database read fails at session start or during an identity check, the next turn retries instead of skipping messages or storing them twice. Before, an edited earlier message could be skipped for good (#1317, #1353, PR #1803, PR #1807).
- **Re-examined messages follow your rules:** when LCM-X re-examines earlier messages, they go through your ignore patterns and large-output rules again, and only those messages are re-checked (#1628, #1822, PR #1816, PR #1874).
- **Stopped turns are saved right away:** a turn you stop after the assistant or a tool has produced output is saved immediately instead of on the next turn. A turn stopped before any reply, or right after a reset, is still saved on the next turn (#1623, PR #1806).
- **Two connections, one session:** binding and finishing a session no longer overwrite another connection's live state, and empty-session cleanup no longer removes an engine running in the same process (#634, #753, PR #730, PR #762).
- **Simultaneous opens:** two engines or a maintenance worker opening the same store at once no longer fail with "index already exists" or "trigger already exists" errors (#1744, #1771, PR #1747, PR #1778).
- **Less redundant work:** below the compaction threshold, LCM-X no longer asks the host to rebuild its prompt only to swap large tool outputs for stubs; the swap waits for the next real compaction. Redaction, quarantine and ignore cleanups still apply immediately (#1880, PR #1887). The restart-proof pause is described above.
- **Store-wedge inspector:** a new read-only operator tool, `scripts/store_wedge_inspect.py`, reads a stopped copy of a store and reports why compaction is stuck, or `unknown` when it cannot tell. It never repairs anything. Steps are in `docs/operations/store-wedge-inspect.md`, and the doctor's compaction-progress warning links there (#1598, #1162, PR #1737, PR #1752, PR #1786).
- **Duplicate-check diagnostics:** the message-ID observer (shadow mode) also counts conflicts that differ only in whitespace. Matching and stored data are unchanged (#1787, PR #1808).
- **Uncertain times are flagged:** when a message's stored time may not be when it was said (for example after an edit or a resend), recall and the evidence tools (`lcm_evidence_pack`, `lcm_compile_evidence`, `lcm_compute`, `lcm_retrieve`) mark it `time_uncertain: carried`, list rows left out at a date cutoff, and do not compute exact date answers from them. Stored times are unchanged (#1507, #1779, PR #1776, PR #1794).
- **Dates read the same way everywhere:** month names and mixed formats such as `2024/05-03` are read the same for every row. When a quote mixes dates from different events, LCM-X marks the day unknown instead of guessing, so some answers that used to carry a date no longer do. If the store cannot be read, automatic evidence compilation falls back with reason `store_unavailable` instead of an error. Automatic compilation itself stays off by default (`LCM_PREANSWER_EVIDENCE_ENABLED`) (#1801, #1811, #1851, PR #1804, PR #1826, PR #1858).
- **config.yaml without PyYAML:** when PyYAML is missing (as on current upstream Hermes), LCM-X prefers `ruamel.yaml`, and its last-resort parser now keeps quoted strings and simple lists. `lcm.model_thresholds` values must be numbers: write `model: 0.35`, not a quoted number (#1916, PR #1918).
- **Local (on-device) embeddings:** setup, model choice and opt-out are in `docs/embeddings-setup.md`. The model now loads in the background, one copy per process, and recall uses full-text search until it is ready (#1110, #1103, PR #1639).
- **Embedding catch-up on large stores:** background catch-up no longer rescans already-embedded messages on every pass, and stays correct when messages arrive mid-run, when the chunking policy changes, or after a rollback. `/lcm status` reports failures per database and shows in-flight work separately. Exact semantic recall over large chunk stores loads only the selected chunks. Local embeddings are on by default in rc2; the large-store recall comparison against v0.28.1 remains open and blocks GA if it shows a slowdown (#1586, PR #1746, PR #1758, PR #1802, PR #1821, PR #1843, PR #1860, PR #1873, PR #1893, PR #1903).
- **Session-pack recall** (`LCM_RECALL_DELIVERY_UNIT=session`; default `hits`): delivers the messages around each ranked session in source order, keeping tool calls with their results, and now retries fitting groups it skipped for space (#1188, #1828, PR #1695, PR #1868).
- **Entity memory, read-only** (`LCM_ENTITIES_ENABLED=1`): the `lcm_memory` tool's `lookup` and `list` return cited mentions of a person or thing across sessions, with labelled times. Facts from assertions also need `LCM_ASSERTIONS_ENABLED`. Merge, split, undo and forget are not exposed yet (#1862, PR #1865, PR #1915, PR #1920).
- **Embedding prefixes** (Ollama and OpenAI-compatible providers): add a separate text prefix to queries and to documents, for models that expect one, with `LCM_EMBEDDING_QUERY_PREFIX` / `LCM_EMBEDDING_DOCUMENT_PREFIX` or `lcm.embedding_query_prefix` / `lcm.embedding_document_prefix` in config.yaml (quote values to keep spaces; the environment variable wins). A prefix changes the vector identity, so restart Hermes before a warmup or backfill. (#1118, PR #1911).
- **Real-host CI:** an advisory upstream-Hermes cell and config checks without PyYAML; changed tests must actually run (`tests-ran`), and merge-group CI covers previously unselected tests (#1919, PR #1921, PR #1783, PR #1784, PR #1791, PR #1793).
- **Message-loss reliability checker:** false failures fixed. These are checker fixes, not new product results. The survival-fit deficits once reported on the oldest pinned host came from a scoring gap; with the corrected scorer both runs on that host pass (#1799, #1879, PR #1800, PR #1870, PR #1892).
- **Regression tests with every fix:** each recall, loader and date fix above ships with tests that pin payload, ordering and fallback behaviour. A steady-retry change made during this cycle (PR #1637) was reverted before release because it could drop sibling tool results; a regression test now guards that case (#1636, PR #1884). The selected-batch chunk loader gains score-tolerance and archived-exclusion regressions (#1901, PR #1927).
- **Upgrade and rollback tests:** the sender columns and the optional entity tables are tested against pinned older releases up to v0.28.1, and compatibility fixtures now use SQLite-safe backups that include WAL data (#1909, PR #1913, PR #1792, PR #1768).
- **Flaky tests made deterministic:** timing-sensitive tests now use explicit barriers, drains and logical clocks, and passing tests no longer keep their temporary stores (#1923, #1905, PR #1925, PR #1930, PR #1690, PR #1717, PR #1835, PR #1856).
- **Measurement tools:** new probes for local embedding catch-up (speed, CPU, recall while catching up, integrity); the Frontier Measurement Protocol harness gains strict verdict parsing, paired run checks and speaker-label and session-date variants; release-gate comparison rules (D1/D4/D8) and the calibrated Track S rule get producers, scorers and bounded retries (#1586, #1189, #1824, PR #1751, PR #1849, PR #1866, PR #1861).
- **Public results:** the results page, README highlights and plugin description now come from one sourced dataset with drift checks, each new scoreboard row is its own file, and the pending check rejects duplicate row IDs and supersession cycles (#1885, #1895, PR #1928, PR #1857, PR #1886).

- Documentation: disclose preserved duplicate replay copies and host-mirrored user messages after ACP crash recovery; both copies are kept rather than risk losing a genuine message. (PR #1775)
- Testing: gate the degraded child-publication reliability cell on missing content only; extra rows and repeated user tags remain disclosed. (#1797, #1900, PR #1929)

## v0.28.1 (session continuity and profile settings)

- Deferred: the pending-predecessor capture for #1508 shipped in the rc1 and rc2 prereleases (PR #1610, PR #1627) and is removed. With the identity anchor off it lost a turn's reply when a trailing user run repeated an earlier message (#1632), and stored duplicates after the agent was recreated in the same process (#1633). v0.28.1 keeps v0.28.0 behaviour on that path; the crash-only #1508 fix moves to v0.29.0. The rc1-only #1625 goes with the removed code. (PR #1634)
- Fix: CLI `/new` from an initially ignored or stateless session binds the next unfiltered session, so its later turns are stored. Existing foreground sessions stay protected. (#1438, PR #1605)
- Fix: middle-window replay accepts the stored literal placeholder as well as its proven alias. An already stored tool window is not copied again, and fresh results are preserved. (#1437, PR #1604)
- Fix: warm compaction proof keeps the newest two tool results literal. A retried call and placeholder result are stored as fresh occurrences. The older-result sibling remains open in #1540. (#1529, PR #1541)
- Fix: the doctor checks database integrity on a fresh connection. Healthy FTS indexes no longer trigger false corruption or restore advice after summary writes; real corruption still fails. (#1578, PR #1596)
- Change: when an out-of-range `LCM_CONTEXT_THRESHOLD` already has its own doctor warning and the runtime threshold equals the configured value, the doctor no longer repeats the generic threshold warnings. (PR #1601)
- Fix: revalidate short-turn chunk coverage after rollback and re-upgrade. Coverage bounds and resumable gap scans prevent stale revision markers from hiding missing vectors. Raw rows, FTS and the SQL schema are unchanged. This ships the promised derived-index follow-up as a patch-scope exception. (#1536, PR #1548)
- Fix: routed profiles on a multiplexed gateway read their own LCM settings and provider keys. Background jobs, including the assertion worker, keep the scheduling profile. The containment root stays process-wide. (PR #1614, #1603, #1611)
- Diagnostics: empty leaf input names a missing stored source or a contiguity cut instead of reporting an unresolved retained occurrence without a blocking row. The stop line adds `empty_input=no_source,rows:N` or `empty_input=contiguity`. This does not recover wedged sessions. (#1162, PR #1599)
- Tests: document the CLI reset-time bind contract and exercise `/new`, including initially filtered sessions, in real-host CI. The earlier CI-only omission remains classified separately. (#1306, #1439, #1453, PR #1619)
- Release rules: define D2 inconclusive handling, the reference-agent integrity window, parallel QA and transport resume, and the narrow injected-crash duplicate exception. No product behaviour changes. (#1554, PR #1617)

## v0.28.0 (repeated compaction, slow summarisers)

- Fix: during a forced overflow recovery, a host that overwrites LCM-X's recovery row in place with the current user turn no longer gets that turn stored a second time. LCM-X recognises the exact recovery object it emitted and the stamp it observed on it, and records the match through the existing alternate-stamp relation, so later replays, rotations, trims and cold restarts keep one copy. Matches are limited to one conversation, and every uncertain case stores the turn. No new setting and no schema change. (#1505)

- Fix: the `conversational` chunk policy (and the conversational half of `heads`) now embeds every non-empty user and assistant turn; before, turns under 40 tokens got no vector, and short turns often carry the fact a later question asks about. On LoCoMo (1,540 questions, shared OmniMemEval protocol) local embeddings scored 0.710 with the minimum and 0.791 without it, against 0.751 with embeddings off. Stores chunked before this change are filled in by the automatic chunk pass (new messages first, then the missing turns newest first), and `/lcm status` marks the chunk backlog `(gap-fill)` until it is done. Tool rows and the `full` policy are unchanged; no new setting. (#1197)

- Fix: carry an accepted compaction prefix through the same ingest without auditing it against the stale cached list; outside that prefix, an unstamped stored copy needs a recorded canonical host-UID binding before a changed-prefix audit can consume it, preserving fresh repeated turns after proof loss. (#1403)
- Fix: retry a busy session-end raw-message flush at later lifecycle boundaries and for up to five seconds at shutdown or process exit, preserving the ended session and replay order. Session-end raw-flush warnings carry `unflushed=N` without message content: at session end N is the pending count before the attempt (a busy-lock skip that queued a retry says `retry pending at the next session start or shutdown`), and the warning after the shutdown retry gives the rows still unflushed. (#1160)

- Fix: a survival fit now says LCM could not summarise only when the pass's summary chain failed; every other fit says older messages left live context to keep the conversation within the model's context window. So a primary summary error followed by a usable fallback no longer gives the summary-failed warning. An exhausted chain still records its error for the pass. Doctor survival-fit history includes the last cause without changing the top-level status; the `lcm_doctor` tool returns the record as top-level `survival_fit` (or null), outside `checks`. A retained-occurrence stop names its blocking row; status counts consecutive over-threshold zero-leaf selections and doctor warns after three. Such a stop no longer counts as pressure relief. When a capped assembly (`LCM_MAX_ASSEMBLY_TOKENS` or `LCM_RESERVE_TOKENS_FLOOR`) would drop the newest visible reply before it is summarised, it now keeps that reply in store order where it can do so without growing the input, even if the reply takes the view over the cap (Hermes re-adds it anyway). The host therefore no longer reinserts it out of order. When no placement passes its checks, the base output is returned and `reply_keep=residual` is logged. (#1162)
- Fix: a repeat hung summary retry, including forced overflow, keeps its circuit open at turn end; a first hang after a stored leaf or condensation in the same sweep still gets the one turn-end retry. The first hung summary route without a usable alternative holds compaction until foreground turn end, then permits one ordinary retry. A repeat hang retains the 600 s holds; hosts without turn-end notifications retain the backstop. A hang waived because a fallback route was usable also counts as the conversation's first hang, so a later sole-route hang before a leaf is stored takes the 600 s path. On a first hang, `lcm_status` shows no no-progress hold; the 600 s backstop applies to the sweep hold. No new setting. (#1369, #1096)
- Fix: preserve equal-text retry occurrences with a new known timestamp or host uid, including the retry's tool-call rows. (#1179)
- Fix: generated-only Hermes merge groups stay model-only, while groups that absorb a real user prompt stay visible after assembly and survival fitting, including exception recovery. Native summary carriers, `/steer` rows, and non-plain-text rows retain their separate display handling. (#1370)
- Fix: CLI `/new` rebinds a finalized foreground engine through Hermes' reset-time session callback, so subsequent turns and compression use the new session; an empty-history `/new`, which skips the end, rebinds only a binding that has stored nothing. Agent-construction binds remain no-ops; unsupported detachment keeps background-review fork compression disabled. (#1306)
- Fix: Hermes salvage-placeholder identities no longer prove tool-segment replay, borrow canonical non-string outputs, or hide newest-two results during full replay; fresh same-id calls and literal placeholder results are preserved, with duplicates preferred when salvage is ambiguous. (#1385)
- Fix: preserve a fresh repeated user message with a distinct timestamp after recompression, replay, or rotation loses the commit proof. (#1328)
- Config: `LCM_STUB_FIRST_EXIT_TARGET_RATIO` (default `0`, env only) lowers the stub-first exit's target to min(threshold - `LCM_LEAF_CHUNK_TOKENS`, 0.95 x threshold, int(ratio x threshold)); stub cuts that stay over it take the leaf path as before. With a large window the built-in target leaves a long live list (712,500 tokens at a 750,000-token threshold); `0.2` exits only at 150,000 or under. `0` keeps today's target; a negative value, a value over `1` or a non-number keeps it with a config warning. `lcm_status` `last_stub_first_exit` and the `LCM compaction stop:` line show the applied target, and `lcm_status` `config` shows the ratio. Unset, compaction is unchanged. (#1193, #671)
- Fix: foreground session end stops scheduling and drops this engine's queued embedding passes without waiting; every live-session rebind re-arms it. Shutdown waits up to 2 s for an active pass, including one left running at session end. Process exit stops embedding maintenance at the next provider batch boundary and waits up to 10 s for that batch to publish; unsent work resumes on the next pass. (#1330)
- Fix: proven hidden re-ingest copies no longer consume leaf input or count as hidden backlog. Exclusion requires an earlier owned byte-equal twin that an existing summary or the same leaf covers, tool-call identity or canonical host-uid evidence, and a non-lossy identity. Host-uid evidence never excludes a user row. Unless `LCM_HOST_MESSAGE_UID=off`, a row with its own host-uid binding is not excluded as a copy. The uid evidence is read only while `LCM_HOST_MESSAGE_UID` is not `off`; on hosts that send no `message_uid`, only tool-call ids count as evidence. A repeated tool group (a call and its results) is excluded whole or kept whole. The publication transaction rechecks each copy's bytes, ownership and twin coverage. Stored rows, ingest behavior and the schema are unchanged. (#1124, #1154)
- Fix: compaction stop lines with `reason=error` include a single-token `failure=` cause, including
  `publication_invariant_conflict` and `exception:<Type>`. The doctor's context pressure uses the larger of
  the provider's prompt count and the latest host-gate observation, matching the gate. (#1180, #1175)
- Fix: an empty optional array argument now behaves like an omitted one, so models that fill optional arrays with `[]` keep their tools: `lcm_grep` no longer rejects `externalized_refs: []` under the default `content_scope=history` (with `externalized` or `both` it searches the auto-discovered payloads instead of none), and `lcm_query_state` `kinds: []`, `lcm_expand_query` `session_ids: []` and `lcm_recall` `seen_refs: []` without `detail='answer_ready'` are no longer errors. With `detail='answer_ready'`, `seen_refs: []` still starts the documented delta cursor. No schema change. (#1194)
- Fix: `/lcm rotate apply` is refused on Hermes because it reloads its own transcript after a restart; use `/compress here N` to summarise everything except the most recent N messages. Leaf chunks without durable source lineage are refused before extraction or summarization, avoiding paid retries while preserving the active transcript; repeat passes warn once per conversation and frontier. A session already stuck this way keeps its full context but still makes no compaction progress; starting a new session clears it (#1184). (#1141)
- Fix: when chunk vectors carry a stale embedding identity, `lcm_doctor` now advises `/lcm embed backfill --corpus chunks --apply --confirm-raw-text` (or `--corpus both --apply --confirm-raw-text` when summaries are stale too) for cloud providers. Repeat the backfill apply only while `remaining` is above 0 and each run lowers it. Stop on `status: partial`, `status: error`, or `status: failed`, or if `remaining` stops falling, and inspect the warnings, errors, and detail output. The summary-only command is unchanged; its advice gains only the repeat guidance. (#896)
- Diagnostic: a compaction whose pre-leaf phase (from `compress()` entry to the first leaf call, or the stop before one) runs past the hard bound logs one WARNING, `LCM pre-leaf phase ran past the hard bound`, with the total, the timed sweep steps, the untimed spans (before the leaf loop, ingest and reconcile, pre-leaf condensation, extraction), the engine's lock waits, the unaccounted seconds, and the count and seconds of its own SQL statements that took 1 s or more with the first 40 characters of the slowest one's SQL template (no parameters, no content). The statement timing is installed only for that phase. (#1127)

- Fix: when the foreground budget cuts a summary call after it ran for at least 90% of its window (the smaller of the summary timeout and the hard foreground budget minus its reserves), that route's circuit opens immediately with class `hung`, so the next compaction can use a fallback route; a cut earlier in the window still leaves the circuit closed. At a non-default `LCM_SUMMARY_TIMEOUT_MS` below the hard foreground budget, a call the budget cuts just short of that timeout opens the circuit at once, while a call that runs out its own timeout counts as only one of the two failures needed. (#1137)
- Fix: deadline-guarded vector reads retain the pooled store's matrix caches, so repeated KNN calls reuse unchanged matrices. (#1206)
- Fix: non-sweep admission uses the working leaf size, and oversized indivisible leaves retry with the existing 8,000-token input clip. Leaf target defaults remain fixed at 2,000 tokens; ratio-only settings pinned by equal MIN and MAX warn, and the min-only reset warning names `LCM_LEAF_TARGET_MAX_TOKENS`. (#1134, #1132, #1138)
- Fix: a stub-first exit (#671) that the host adopts now writes the durable commit proof for the list it returns, so a cold rebind (gateway restart, resume) no longer stores the summary head as a new raw row and then stops every compaction on "leaf would end before an unresolved retained occurrence". The exit no longer gives a carrier head (summary plus the first user row) a second copy of the summary prefix. On the upgrade restart, a store that already holds a proof left stale this way reconciles as a store with no proof does, for the LCM-emitted head only. A store that an earlier cold bind already wedged is not repaired. (#1116, #671)
- Fix: a tool row that Hermes's anti-growth salvage rewrote to `[Old tool output cleared to save context space]` is the stored tool row with the same `tool_call_id` (same tool name, or a nameless WebUI row on either side) when that id holds exactly one output the salvage could have cleared (over 200 characters), not a new message. The next ingest therefore no longer stores the placeholder and copies of the assistant caller rows behind it. The store keeps the full output and the host keeps its placeholder. An id reused for two different outputs, or whose first row is the placeholder text itself, stays new content as before. A placeholder that takes a stored row's identity is never the tool anchor of a replay proof and never proves a replayed tool segment (#1385), so a genuine new call that reuses an id and returns that text is stored. Accepted tradeoff: a salvaged pair replayed after a new row, outside the stretch the store already proves, cannot be told apart from such a call, so it is stored (a possible duplicate) rather than dropped. A placeholder copy that an older release stored is read as that same row, so a host list maps onto such a store as before. Copies already stored are not removed: a store they already stalled still needs a separate repair. (#773)

- Feature: background leaf preparation summarises the next leaf after a turn and promotes it at the threshold only while the stored rows and summary route still match. `LCM_BACKGROUND_LEAF_PREP_ENABLED` enables slice 1; it is off by default. Its own spend guard allows at most `LCM_BACKGROUND_LEAF_PREP_MAX_CALLS` summariser calls (default `8`) per `LCM_BACKGROUND_LEAF_PREP_WINDOW_S` seconds (default `600`), and `lcm_status` includes `background_leaf_prep` counters while it is on. (#787)

- Fix: pre-compaction extraction leaves the next summary call its estimated time and skips extraction when less than one second remains, so extraction cannot use the entire foreground budget. (#1122)

- Fix: the Codex long-context and Spark presets recommend a 24,000-token leaf chunk and drop the unimplemented low-water field; `/lcm preset show` displays each preset's recorded metrics, or says none are recorded. (#1126)

- Fix: a summary with the correct nonce opener and a valid expand hint is accepted without a closing tag when its body passes the remaining contract checks and contains no tag-like tokens or reasoning headers. (#1163)

- Fix: store and summary-DAG writes wait for a competing writer instead of failing immediately after a DDL rollback; an FTS structural check retries a schema-change error once before deciding to rebuild. Opening a current assertion store runs no DDL; creating missing assertion objects or replacing an outdated source guard runs in one `BEGIN IMMEDIATE` transaction. (#1159, #1112, #1396)

- Performance: ingest host-UID lookups use the existing store index, empty-session checks stop at the first row, evidence scans avoid a whole-corpus window, retention queries filter by session earlier, and occurrence-time backfills use one transaction. Query results are unchanged. (#1161, #643, #574)

- Performance: reconciliation streams legacy replay-snapshot prefix hashes once per call and skips unused proof namespaces, reducing repeated work without changing replay eligibility. (#1090)

- Fix: standalone summary, recall and generated-context rows are model-only on hosts that support display metadata, so display history shows each human turn once; carriers containing human text remain visible. Previously persisted display rows are not rewritten. (#1201)

- Fix: a pooled vector store stays open until its active query releases it, even when another query evicts its pool entry. (PR #1255)

- Diagnostics: an unparseable boolean, integer or float value for an `LCM_*` setting read by the uniform config field loader, which was previously accepted silently, now adds a `config_source_warnings` entry. `/lcm status`, `lcm_status` and the `lcm_doctor` configuration check show it. The value used is the same fallback as before. Settings read outside that loader, such as `LCM_ABSOLUTE_THRESHOLD_TOKENS`, still fall back without a warning. (PR #1261)

- Fix: standalone plugin configuration wrappers load this plugin's configuration module even when the package is unregistered or evicted, without importing a foreign top-level module. (PR #1261)

- Diagnostics: out-of-range `LCM_CONTEXT_THRESHOLD`, `LCM_SURVIVAL_RESERVE`, `LCM_LEAF_CHUNK_TOKENS` and `LCM_SUMMARY_TIMEOUT_MS`, unknown `LCM_EMBEDDING_PROVIDER`, `LCM_PREANSWER_EVIDENCE_MODE` and `LCM_EMBEDDING_STORAGE_DTYPE` choices, and input previously dropped silently from `LCM_EMPTY_LIFECYCLE_GC_MAX_AGE_HOURS`, `LCM_RECALL_ARM_WEIGHTS` and `LCM_MODEL_THRESHOLDS` now appear in status and doctor configuration warnings; parsed values remain unchanged. (PR #1267)

- Fix: bypassed child compression preserves the parent's compaction status, stop reason and commit proof, and each child keeps its own fallback compressor through lifecycle cleanup. (#1157, #1291)

- Fix: survival fitting keeps the newest user request whole when marking cannot reach the survival budget and the current list already fits the hard cap (the model window less host overhead); the host's recovery attempt after a rejected request (#608) still marks it as before. (#1281)

- Fix: a child fallback compressor that finishes after the child's session ends is discarded instead of published or bound to the parent's session. (#1476)

- Fix: when Hermes rotates a session for compression and persists the next user turn with the stamp of the turn it replaced, a later replay of that turn at its own stamp now matches the stored occurrence when recorded provenance proves the relationship, instead of being stored again. Uncertain cases keep a duplicate instead of dropping a turn, and turns stored before this release keep the duplicate. (#1501)

### Deprecated

- `LCM_CACHE_FRIENDLY_CONDENSATION_ENABLED` and `LCM_LARGE_OUTPUT_TRANSCRIPT_GC_ENABLED` are deprecated in v0.28.0 and will be removed in v0.29.0 (#1246). Enabling either adds one `config_source_warnings` entry shown by `/lcm status`, `lcm_status` and the `lcm_doctor` configuration check; behavior is unchanged until removal.

## v0.27.0 (summary quality)

- Fix: survival fit can mark short stored tool rows when head projections cannot fit, and the default summary-prefix bound preserves the user objective for survival fitting. (#1220, #1221; rc6)
- Fix: the default summary-prefix sweep target is one leaf budget, capped at a quarter of the compaction threshold, so small windows no longer fill their threshold with summaries. Explicit targets are unchanged. In the deterministic 32K-window replay, compactions fall from 360 in rc3 to 78 (rc2: 116). (rc4)
- Change: the default leaf chunk is now 24,000 tokens (v0.26.2: 20,000; managed profiles and the v0.27.0 release candidates: 8,000) and the leaf summary cap 2,000 (was 12,000). A normal leaf's summary target stays 2,000 tokens, as before (an 8,000-token chunk gave 2,000). An oversized source, such as a forced-overflow leaf, now also gets 2,000 instead of up to 12,000; on slow routes those longer summaries ran past the call timeout. After a context-length refusal, the leaf rescue's last attempt shrinks the leaf to 8,000 tokens (24,000 → 18,000 → 8,000), so a small-context summariser still gets a summary. One compaction now frees about 3.75 times more context, which ends the per-message compaction loop in long sessions on slow summary routes. On the slow-route replay (3 seeds × 2 runs per arm), compactions per 100 messages after the first threshold crossing went from 87 to 20, the mean wait per message from 52 s to 10 s, summary-call failures from 124 to 0, survival-fit row drops from 47 to 0, and facts kept at the late checkpoint from .68 to .85. Explicit `LCM_LEAF_CHUNK_TOKENS` and `LCM_LEAF_TARGET_MAX_TOKENS` settings keep their values. A forced compaction below the threshold now needs 24,000 tokens of raw backlog outside the fresh tail before it writes a leaf, and `LCM_LEAF_TARGET_MIN_TOKENS` above 2,000 now also needs `LCM_LEAF_TARGET_MAX_TOKENS`. (#1123)
- Change: the default timeout for one summary call is now 120 s (was 60 s), the same as the host's own compression default. On slow summary routes, 40–55 s calls were timing out at 60 s; two timeouts used up the foreground budget, held automatic compaction for 600 s and made survival fits drop rows. `LCM_SUMMARY_TIMEOUT_MS` and `auxiliary.compression.timeout` still override it. (#1119)
- Fix: a tool output that is stubbed at first sight in the turn that crosses the threshold is no longer counted as host overhead when the summary prefix is bounded, so the conversation keeps its survival-fit and prefix budgets and the stub-first exit still applies. (#1107)
- Fix: the automatic chunk-embedding pass takes new messages first, then older history newest first, so turning on local embeddings for an existing store covers recent messages before old history; `/lcm status` counts the chunk backlog over at most 2,000 messages and shows `N+` beyond that. (#1108)
- Fix: a summary call that outlives its configured timeout and is cut at the foreground budget's deadline is a budget cut, not a route failure, so it no longer opens the summary circuit. (#1099)
- Change (defaults): large-output externalization, active-replay stubbing and temporal rollups now default to `true`, matching the managed profiles that already run them. Opt out with `LCM_LARGE_OUTPUT_EXTERNALIZATION_ENABLED=false`, `LCM_LARGE_OUTPUT_ACTIVE_REPLAY_STUBBING_ENABLED=false` and `LCM_TEMPORAL_ROLLUPS_ENABLED=false`. Thresholds and feature behavior are unchanged: the first-sight stub threshold stays 10,000 tokens, the value managed profiles run. The inline floor now scales with the context window (#1055), so a long user message in a large window reaches the model whole. (#1013 parts B and C)
- Change: FastEmbed uses 2 model threads and honors `FASTEMBED_CACHE_PATH` for a shared model cache; read-only caches must be pre-seeded before use.
- Fix: with the local FastEmbed provider, the background embedding pass registers the embedding profile itself, so enabling the keys is enough; it never downloads a model, and cloud providers still require `/lcm embed warmup` (#1063).
- Change (behavior): the product defaults now match the configuration the managed deployment runs on every profile: `LCM_CONTEXT_THRESHOLD` `0.35` → `0.75`, `LCM_FRESH_TAIL_COUNT` `32` → `24`, `LCM_FRESH_TAIL_MAX_TOKENS` `0` → `24000`, `LCM_LEAF_CHUNK_TOKENS` `20000` → `24000` (the managed value was `8000`; see the leaf-chunk entry above), and `LCM_THRESHOLD_FULL_SWEEP_ENABLED` `false` → `true`. A later trigger keeps more raw history live; the survival fit, not a low trigger, protects against overflow. A threshold inherited from Hermes `compression.threshold` is now raised to at least the LCM default, so a bare Hermes install (which seeds `0.50`) compacts at `0.75`; `/lcm status` shows the source `config_yaml:compression.threshold(floored)` with a config warning, and an inherited value above the default is used as is. `LCM_CONTEXT_THRESHOLD` and `lcm.context_threshold` are not floored and are the way to go lower. Embeddings stay off. To restore the old values set `LCM_CONTEXT_THRESHOLD=0.35`, `LCM_FRESH_TAIL_COUNT=32`, `LCM_FRESH_TAIL_MAX_TOKENS=0`, `LCM_LEAF_CHUNK_TOKENS=20000` and `LCM_THRESHOLD_FULL_SWEEP_ENABLED=false`. `LCM_FRESH_TAIL_COUNT=0` now means no fresh tail whatever `LCM_FRESH_TAIL_MAX_TOKENS` is (before, a positive cap kept the newest message). The fresh-tail token cap now measures each row as the active context replays it, so a quarantined assistant row counts as its short placeholder rather than its raw text, and a compaction that only drops ignored rows outside the tail now writes a durable commit proof bound to each returned row's host identity (its platform message id, else its timestamp), so a cold rebind no longer stores the returned turn a second time; a turn with the same text but another id or timestamp is still stored, a row with neither is stored again rather than risk losing it, and no proof survives a rolled-back publication. (#1013)
- Change: under defaults, `lcm_query_state` and `lcm_retrieve` are no longer advertised on either host path until `LCM_ASSERTIONS_ENABLED` / `LCM_ADAPTIVE_RETRIEVAL_ENABLED` is on. Omitting their unchanged schemas saves 5,534 serialized JSON bytes per request (about 1,384 tokens by the 4-characters/token estimate); cached calls keep their existing disabled responses, and the manifest still declares all 15 tools. (#1013, part 2)
- Change: with embeddings on, new leaf summaries (and, with fastembed or a loopback Ollama endpoint, new message chunks) are embedded by a bounded background pass after each published leaf summary and on session bind, under the backfill lease; `/lcm status` shows the unembedded backlog per corpus and the last pass. Cloud chunk embedding stays operator-initiated. No new setting; embeddings-off behaviour is unchanged. (#1014)
- Change: `lcm_recall` message hits carry `event_time` (ISO 8601 UTC) and `event_time_source` when the host recorded when the message happened; hits without a recorded time omit both, a read skipped at the recall deadline or failed sets the response-level `event_time_unavailable` marker instead, the fields give way before any hit under the response cap (reason `response_cap`), and ranking, delivered hits and hit text are unchanged. (#995)
- Change: the system-prompt and in-context LCM notes now name `lcm_recall` first for facts from earlier sessions, and say that `lcm_grep` searches this session by default. Every agent sees this prompt change. (#998)
- Change: with embeddings on, `lcm_recall` moves the full-text arm's best match into the ranked window when fusion would have pushed it out, displacing at most one session; the hit keeps its own score. `detail='answer_ready'` delivery still applies its citation and per-session rules, and `provenance.fts_anchor.delivered` reports the outcome. `LCM_RECALL_FTS_ANCHOR=false` turns it off; embeddings-off output is unchanged, and it is not used by proactive recall. (#950)
- Bench: Track S's Codex-native arm gives each run its own isolated home, so parallel runs cannot mask a credential refresh. (#951)
- Fix: a survival projection is recognised on a cold resume even when its tool-call arguments already quote survival marks, and a projection that installs shorter stored tool calls now carries its mark. (#959)
- Fix: the doctor's attempt-only guidance and the operator guide state the v0.27.0 plugin-only rollback floor for projected or unknown-projection stores, and the doctor shows that floor for a damaged counter record that carries projection evidence. (#966)
- Bench: Track S no longer scores a reader reply cut off at the completion cap as lost facts; the batch is retried once and otherwise reported INCOMPLETE. (#974)
- Fix: under an assembly cap, a newer request the host merged onto the carried objective survives on its own when the whole row does not fit; a sanitized tail copy of the objective is no longer emitted twice; the objective scan no longer re-verifies parts inside a verified summary run. (#958)
- Change: summaries now see the middle of long messages using a shared input budget with a legacy retention floor; measured middle-fact retention rose from 0/72 to 42/72. (#611)
- Fix: a clipped long message no longer becomes a verbatim level-3 leaf with the default or fleet input budgets. (#899)
- Bench: Track S decision scoring uses per-file digest admission, durable revocation, and complete paired metrics while retaining separate prefix timing. (#946, #948)
- Fix: a leaf whose summariser input was clipped is summarised, never stored verbatim. (#947)
- Fix: hidden-only compaction keeps the host list unchanged when neither rows nor tokens shrink, while publishing the leaves and draining once per foreground turn. (#904)
- Fix: skip a leaf that only repeats the preserved objective; keep the in-turn hold and release it at foreground turn end, avoiding the wasted summary and host growth refusal. (#922)
- Fix: on Hermes, the LCM note now reaches the model as a plugin system-prompt section, only in sessions LCM manages, and it names only the enabled tools (#900).
- Fix: bound the summary prefix by default when the context window is known, retaining the newest summaries without removing DAG nodes, and condense the heaviest eligible depth first. (#930)
- Fix: `LCM_SQLITE_MMAP_SIZE` configures SQLite mapped reads in bytes (default unchanged at 268435456); use `0` on SD-card hosts, and `/lcm doctor` reports the effective value. (#903)
- Fix: a second context assembly in the same user turn keeps the preserved objective verbatim instead of dropping the sole user request. (#921)
- Fix: `/lcm` refuses every subcommand when the session and engine profiles are known and differ, refuses unproven writes when a profile is unknown, preserves same-profile cold starts, and names the opened store when a profile is unknown. (#852)
- Fix: withhold the LCM note from active auxiliary and rotated bypass sessions. (#953)
- Fix: reset session gate observations, rank the oldest condensation group, and reserve tool-result stubs and proactive recall when bounding summaries, including inactive explicit caps. (#954)
- Fix: a routine threshold sweep condenses the shallowest eligible depth again, skipping a group the summariser cannot shrink (at most 512 tokens, or within the L3 bound); the heaviest depth applies only when the rendered summary frontier exceeds a quarter of the survival ceiling, survival fit is off with a known window, or no group can shrink, so older summaries keep their detail. (#977)
- Fix: after a survival fit with projected rows or an unknown projection count, the doctor advises a plugin-only rollback to v0.27.0 or later; older targets require stopping Hermes and moving the database aside to avoid cold-resume duplicates. (#919)
- Fix: a summary carrier that a survival fit re-forms around a kept user row is no longer stored again as a new row after a Hermes in-place compression boundary, including when the host stamps the carrier or rewrites the current user row at turn end. The fit records the carrier as LCM's emission, and the identity anchor recognises it only when its remainder is exactly that stored row; anything else is still stored. A cold restart after a non-published fit can still store that carrier once. (#1000)
- Change: `lcm_recall`'s full-text arm ranks over a porter-stemmed copy of message content once a background backfill has completed it, and over the existing index until then. `lcm_grep`, `lcm_expand_query`, summary search and the LIKE paths keep exact and prefix matching. On the LongMemEval-M retrieval set (500 questions, 470 scored), R@10 rises from .847 to .873 (paired, p = .0009). Cost: about 22% more database size, about 0.2 ms per message write, and about 72 ms more at the median on the full-text arm. Doctor and status report the stem index (`ready`, `backfilling <indexed>/<messages>`, or `absent`), and `/lcm doctor repair apply` re-creates it. No new config key, and `SCHEMA_VERSION` stays 5. (#1021, #1035)
- Fix: `lcm_grep` honors the FTS5 operators its schema advertises: uppercase `OR` and `NOT` between terms, and a `term*` prefix (`AND` and `NEAR` are read as words). Malformed operator forms are normalized; a query SQLite still rejects is retried once in the old neutralized form, so a syntax error never errors and never falls back to the LIKE scan; a full-text search with no hits and two or more terms retries once as an any-term query and reports `retried: "any_term"`; and the `lcm_grep` and `lcm_recall` descriptions state the real contract. (#1015)
- Fix: in the normal assembly path, the budget now reserves the stubs the final sanitizer adds for tool calls without results. A tail turn with unanswered calls therefore no longer pushes the preserved user objective out of the active context. If the last-resort objective strip still fires, a WARNING logs the token overage, without content. (#1048)
- Fix: user and assistant text is externalized only above the larger of 25,000 tokens and a tenth of the session's context window, or above the matching character bound (the larger of 100,000 and four times that token figure), so long-window sessions keep long messages inline. With an unknown window, the v0.26.2 floor applies unchanged. Tool output and media keep the configured threshold. (#1055)
- Fix: a summariser content-filter rejection (HTTP 400 `contentFilter`) of one leaf chunk is no longer counted as a route failure, so it no longer opens the summary route's circuit. That chunk gets the deterministic level-3 leaf and its rows stay in the store. The survival fit reserves the largest host overhead seen for the conversation, so the host's turn-start preflight no longer fails a request that fits. (#1012)
- Fix: the LIKE fallback search fetches its candidate window in one query instead of re-scoring the whole match set for every page; on a 767K-message CJK store the old path took 146 s. Results and their order are unchanged. (#1047)
- Bench: before scoring B1 and B2, the reliability scorer resolves externalized rows with the product's own reader, and it counts a failed resolution as a loss, so the reliability gate can judge configurations that run with externalization on. (#1056)
- Fix: `/lcm backup` and `/lcm rotate apply` name the externalized-payload directory, with its file count and size, to copy with a snapshot that is moved to another host; the SQLite snapshot does not contain those payloads. (#1075)
- Fix: proactive recall dates a memory by the host's event time when the host recorded it, marks LCM's write time as `stored` when available, and shows `[unknown time]` when neither timestamp is usable, instead of presenting the write time as the event date. (#1008)
- Change: the not-active marker (#622) moves from the Hermes home root to `plugin-data/hermes-lcm-x/` (old root files are still reported and cleaned for this release); the optional `fastembed` dependency is bounded to `>=0.8.0,<1.0`; and the plugin no longer falls back to writing the host's private hook table when `register_hook` is missing. (#1080)
- Change: `/lcm doctor` reports the linked SQLite version and whether it has SQLite's WAL-reset bug, and LCM-X logs one warning per process on an affected SQLite (3.7.0–3.51.2 without the 3.50.7/3.44.6 backports); upgrading Python/SQLite to 3.51.3 or newer removes the risk. No behaviour change. (#1084)

## v0.26.2 (user/assistant text externalization floor)

- Fix: user, assistant and other non-tool message text is externalized only above 100,000 characters or about 25,000
  estimated tokens, whichever comes first (so dense scripts such as CJK are covered), whatever the configured
  threshold. Above it, the stub carries a short head-and-tail preview, built from bounded scans of the text's two
  ends, and the `lcm_expand(externalized_ref=…)` read hint, and stays within the existing 512-character placeholder
  bound, so v0.26.1 can still read it. Tool output and media payloads are unchanged. Existing placeholder rows are not
  rewritten, and each is readable with `lcm_expand`. (#1016, #1020)
- Fix (rc2): the preview redacts the plugin's existing sensitive-text patterns in each scan window before slicing,
  whatever the redaction setting. Its tail scan keeps up to 8,192 characters of context before its window and drops a
  credential run that its start cuts, so a credential cut off from its label or PEM BEGIN line does not reach the
  preview (known limits: #1034). The preview writes
  `quarantined_assistant_output` as `quarantined-assistant-output`, so a cold restart no longer appends the session's
  history again. (#1016, #1031)

## v0.26.1 (delegated-child compaction fix)

- Fix: a delegated child (a `delegate_task` subagent) whose engine is a fresh copy of the parent's now keeps the
  host's resolved model and context window, including later model updates, so it compacts at the normal threshold
  instead of growing until the provider rejects the request. An engine already bound to the foreground session
  still ignores a child's model update. (#937, #938)
- Fix: the host-fallback compressor and its model sync use the active model or the configured summary model and
  never send `"unknown"` to a provider. With neither resolved, LCM-X logs
  `reason=host_fallback_unresolved_model` once and uses the existing deterministic tail fallback. (#937, #938)

## v0.26.0 (host message identity)

- Feature: host message identity in shadow mode. On a host that stamps `message_uid`, LCM records which stored row each
  uid belongs to in a droppable `host_uid_bindings` side table and counts agreement with its existing identity matching;
  `/lcm doctor` reports the `host_uid_*` counts. Ingest, replay and emission decisions are unchanged, and hosts without
  the uid feature see no new key. New setting `LCM_HOST_MESSAGE_UID=off|shadow|on` (default `shadow`; `on` is reserved and behaves
  as `shadow`). No schema version change. (#643)
- Change: LCM's emit path keeps the host's uid on rows it reshapes (adjacent-assistant merges, ignored-message
  placeholders, over-cap tool stubs, the cached replay prefix), and rows LCM generates carry a deterministic engine uid
  when the host declares `message_uid` persistence-only. Provider-visible bytes are unchanged. (#643)
- Fix: deleting messages also deletes their host-uid bindings, and the lineage key is namespaced by Hermes home. (#836)
- Fix: a forced-overflow recovery note, echoed alone or merged onto the previous user turn by the host, binds back to
  the recovery emission when the proof covers it, instead of being stored as a user turn. (#534, partial)
- Fix: after a crash on rotation, a held composite user row whose parts the host also keeps is no longer stored twice;
  older re-sequenced rows are readmitted only as one whole composite LCM recorded. (#821)
- Fix: an older unstamped stored row can serve as a composite constituent only inside its donor's run of back-to-back
  user rows (within 256 store ids), so a new turn is not consumed by an older identical row. (#851)
- Fix: on a host that rotates sessions, a branch of a session that ended by compression no longer treats that
  session as its ancestor, so its copied rows are stored as its own instead of matched to the parent's. (#891)
- Fix: one privacy-refused document no longer stops a cloud embedding backfill; refused documents are withheld and never sent,
  and an apply run that withheld documents and had no failure reports `partial` with a `privacy_withheld` count. (#759)
- Fix: stored vectors with an older privacy revision no longer make `lcm_recall` raise; recall answers from full text,
  for every `include`, marked degraded with an `embedding_identity_stale:` reason, and `lcm_doctor` warns with the
  remedy (`/lcm embed warmup`, then `/lcm embed backfill --apply`). An invalid privacy policy still raises. (#387, #882)
- Fix: `lcm_doctor` also checks the chunk identity once the store holds chunk vectors that recall can use, and
  `stale_tasks` names each stale corpus; a summaries-only `lcm_recall` falls back to full text when the summary
  identity goes stale during the scan. (#888)
- Perf: the payload lookup index uses set buckets, globs once per digest per scope, and shares one listing between the
  stub-first trial and its final assembly. (#827)
- Perf: when NumPy is available, float32 chunk vectors load straight into the search matrix instead of through Python
  floats; NumPy stays optional. Both chunk loaders reject a malformed stored value instead of decoding it. (#834)
- Docs: `docs/identity-ledger.md` records, for each of the 460 identity rules, what happens once a host uid decides
  identity, which rules are dead, and the entry conditions for `on` mode. (#643)
- Bench: an upstream host with message uids joins reliability CI with the P8 controls required (#866); the flush audit
  (B9) on in-process and acp-process transports (#859); the #534 recovery restart cell; B2 composite pairing through the
  host's merge record (#823); per-question `lcm_recall` health and FTS relevance ranking in the recall harnesses (#817);
  the Phase C scorer's multiset-v2 split rule (#710); the rollback-reader tests run in CI and cover `v0.25.1` (#841).

## v0.25.1 - 2026-10-05 (recall: natural-language queries with embeddings off)

- Fix: with embeddings off (the default), `lcm_recall` on a natural-language question returned only rows containing
  every word, newest first, so it mostly surfaced large tool outputs or nothing. The full-text arm now ORs the
  question's content words and ranks by relevance. `lcm_grep` and explicit full-text queries are unchanged. (#864, #870)
- Fix: the OR query keeps quoted phrases that contain stop words, routes emoji-only questions, centres answer-ready
  windows on a phrase matched across separators, folds case duplicates, and treats NOT/NEAR as literal words. (#873, #874)

## v0.25.0 - 2026-10-04 (long sessions: drain speed + correctness)

- Fix: a host refusal after a compaction stored leaves holds automatic compaction until turn end, with a
  600 s backstop; refusals without a stored leaf keep the existing hold. (#597)
- Change: hidden-backlog checks report `hidden_rows` as a count, a bounded count (`N+`), or `unknown` in
  sweep status and compaction logs; a capped empty scan warns once per conversation. (#597)
- Bench: the drain rotation scorer excludes the session-transition call from phase 2, so D1 measures
  only post-rotation compactions; clean-exit cells are unchanged. (#597)
- Removed native recovery (`LCM_NATIVE_RECOVERY`), which was off by default and off on every managed profile; the key is ignored if set (#777, #509). Stores written while it was on keep their adoption proofs and snapshot digests, which LCM still reads.
- Fix: the objective anchor no longer picks LCM's own summary row. When the reverse scan for the latest user
  request reaches a verified LCM summary row before any real user row, it returns no objective anchor, so a long tool
  run across several compactions no longer re-renders a summary as the preserved objective. The host-carrier half
  stays open (#576). (#84)
- Fix: assembly and condensation see every summary depth in deep sessions. The depths came from a node query capped
  at 1,000 rows, depth 0 first, so from about 760 leaves the oldest condensed levels dropped out of the model's
  context. No stored row was lost. (#750)
- Perf: replay assembly lists the large-output payload directory once per assembly instead of once per aged-tier
  stub; a miss falls back to the original glob. (#808)
- Change: a routine exit fit (`reason=exit_fit:`) logs "LCM survival fit applied" at INFO; every other survival-fit
  line stays WARNING and the text is unchanged. (#735)
- Fix: a SQLite lock on the frontier read right after a committed threshold-sweep condensation reports the completed
  pass count in the fail-open telemetry instead of 0. (#24)
- Docs: `compression.target_ratio` belongs to the host's built-in compressor; LCM-X does not read it. (#605)
- Bench: drain and hidden-backlog cells (#801); gate exemptions limited to each open target's declared bars (#813)
  and, where declared, to one host (#822); the managed-profile runtime joins the nightly matrix; the B2 scorer pairs a
  held user composite with the parts the host stored apart (#804); an explicit `--embeddings on|off` LongMemEval arm
  (#811).

## v0.24.9 - 2026-10-01 (drain: one foreground time budget, stub-first exit, exit fit, scan allowance)

- Fix: with semantic embeddings enabled and the provider package missing or misconfigured, `lcm_doctor` and
  `/lcm doctor` report an `embedding_provider_health` warning (provider, model, reason, fix); it also warns when
  embeddings are off but the store still holds an active embedding profile. The probe is offline. (#672, contributor PR #673)
- Fix: with embeddings enabled and the provider unavailable, plugin load logs one WARNING with the fix;
  `requirements-semantic.txt` names the dependency and `docs/embeddings-setup.md` covers recovery after a host update.
  Load logging with embeddings off is unchanged. (#674, contributor PR #675)
- Fix: when a cancelled compaction had committed a leaf through the fresh-tail pressure yield, the host's retry adopts
  it before the summary-route stop applies, so the retry returns the shorter list with no summariser call. (#695)
- Fix: exit-fit follow-ups: a host-native result and an automatic call that turns into forced overflow recovery take
  no exit cap; a survival-fit record whose fits never shortened the list gets log guidance instead of rollback advice;
  the uncovered-row count reads unknown when dropped rows have no store id. (#715)
- Fix: on the foreground leaf and condensation paths, a source of at most 2 x `l3_truncate_tokens` (counted on the
  serialized text) whose first non-empty summary is not shorter is stored whole as a level 3 node: the route gets no
  circuit event (#628), one INFO line replaces the rejection WARNING, and no further route or level 2 call runs.
  Larger sources, empty results and callers without the small-source flag are unchanged. (#722)
- Fix: an automatic compaction whose input reached the threshold first tries its free cuts (#671): the summary
  prefix, the externalized placeholders and the aged-tier stubs, assembled without a model call. When the list is at
  or under min(threshold - leaf chunk, 0.95 x threshold) by the survival fit's host measure, it is returned with no
  leaf, no condensation and no summariser call; the rows no leaf summarised stay stored and are recorded as backlog.
  The stop reason `stub_first_exit` is a partial stop in `lcm_status` (`last_stub_first_exit`), the doctor and the
  `LCM compaction stop:` line (tokens before and after, the target, the backlog rows left). Recovery attempts, forced
  overflow and calls below the threshold never take it; when the cuts miss the target the compaction runs as before.
- Change: active-replay tool-result stubbing has two tiers (#671). A new tool result is stubbed at ingest from
  10,000 tokens (`LCM_LARGE_OUTPUT_ACTIVE_REPLAY_STUB_THRESHOLD_TOKENS`, code default was 25,000), and at a
  compaction a tool result outside the fresh tail is stubbed from 2,000 tokens (new
  `LCM_LARGE_OUTPUT_ACTIVE_REPLAY_STUB_AGED_THRESHOLD_TOKENS`, `0` = the first-sight value). Both still need the
  two opt-in flags; the stub text is unchanged; results answering `lcm_describe` / `lcm_expand` stay whole (#587).
- Fix: the 10-minute sweep hold after a sweep spent its budget before the first leaf (#608) holds only the
  conversation it was armed for, and a session reset or a profile re-bind clears it. Both holds and the 60 s boundary
  cooldown read the monotonic clock, so a wall clock set back or forward neither extends nor ends them (`lcm_status`
  still shows a wall-clock `until`). While the #608 hold is active and the request is at or over the survival ceiling,
  an automatic compaction runs no sweep and no summariser call: it returns the list through the survival fit (status
  `noop`, reason `held`); a manual `/compress`, forced overflow and the host's recovery attempt are unchanged. A stored
  survival-fit count that is not a number no longer makes every later count write fail: the record restarts at 1 with
  `count_lost: true`. The `LCM compaction #` line prints the host's token figure (`host_tokens=`) when the host passed
  one. (#618)
- Fix: the #608 sweep hold is published through the host's transient-block interface like the #651 hold:
  `_automatic_compression_blocked` blocks while it holds this conversation (not for a recovery attempt, forced overflow,
  the survival ceiling, a pending cleanup-only pass or a bypassed session) and `_compression_block_reason` returns
  `cooldown:lcm_sweep_budget`. The host's forced preflight after a recovery attempt does not consult this gate, so that
  path is not changed by this fix. (#625)
- Fix: with the sweep off, the `LCM compaction stop:` line names a time stop (`time_budget_exhausted`,
  `soft_target_reached`) instead of `compacted`; pre-compaction extraction (`LCM_EXTRACTION_ENABLED`) gets at most the
  time left to the foreground hard bound on every foreground path, not the full summary timeout; and while every
  summary route is refused (#628), a leaf or condensation source within `LCM_L3_TRUNCATE_TOKENS`, which is stored whole
  with no call, is no longer stopped. (#605)
- Fix: level 3 repair continues after a group's SQLite error, rechecks sources during commit, records legacy-node
  provenance and schedules rollups; overlapping condensations retain reservations, and the read-only tool scan
  pages up to 50 fragments and ancestors from the foreground session. (#698)
- Bench: process-transport cells count a routine exit fit once (the in-process cells' normalization), and the
  reliability bar B8 also fails on a non-exit `LCM survival fit could not shorten the list` line. (#714)
- Fix: a store-complete leaf counts its extended scan allowance from the first open tool group's call row, so
  rows an earlier summary covers no longer use it up and the group's results reach a summary; when a full page
  holds only rows the leaf excludes (covered, ignored, passive, system), the scan reads up to four pages before
  it stops, so a session that resumes above a long covered run compacts again instead of no-oping. (#621)
- Fix: an automatic threshold compaction now fits its result below 95% of the host threshold (an exit fit), so the next
  API call does not compact again. The exit fit drops only whole older turns between the summary prefix and the fresh
  tail (never the summary prefix, a fresh-tail row or part of the newest turn); when no such cut reaches 95% the list
  stays as it is (an INFO `LCM exit fit skipped` line), and a list over the survival budget gets today's fit and its
  user warning. A routine exit fit shows the user no warning; its log line names how many dropped rows no summary covers
  yet. A list the fit cannot shorten now logs a WARNING and shows in `/lcm doctor`. (#668, #599)
- Fix: forced overflow recovery now counts the plain stub the final pass adds for every tool result it does not keep,
  before it keeps the tool call, so the assembled request stays inside the cap; when a call's externalized-output stub
  does not fit, the call keeps a plain stub instead of being dropped; a failed rotation-lineage write is logged at
  WARNING (both session ids, the error class) and rotation continues. (#697)
- Docs: the release gauntlet spec requires at least one committed compaction in the Phase C soak (else the soak is
  inconclusive), states the Phase C lossless multiset bar as the scorer checks it, and defines the differential rule's
  row identity (tool calls included; one fixture session); the AGENTS.md summary carries the "no worse than the base" guard. (#705)
- Fix: a threshold sweep has one time budget counted from `compress()` entry, not from after ingest (#605). Its
  progress call (a condensation pass when the summary frontier is over its target, #653, else the first leaf) is
  tried while at least 15 s of usable time is left: the hard bound (`LCM_FOREGROUND_HARD_SECONDS`, 120) less a
  finalize reserve (5-20 s, the p90 of recent finalize steps), so a stale estimate cannot starve a compaction. After
  a stored leaf or condensed node, a call starts only if its route's recent duration (p90 of the last 8 calls, 15 s
  floor, 30 s cold) says it ends, with the reserve, by the hard bound and by the new soft target
  (`LCM_FOREGROUND_SOFT_SECONDS`, default 60, `0` = off); the pre-leaf condensation no longer takes half the passes
  and half the time. Each call's timeout is at most the usable time left. The stop reason `soft_target_reached` is a
  partial stop in `lcm_status`. One INFO line per compaction, `LCM compaction stop:`, gives the reason,
  leaves, the progress call kind, elapsed seconds, the seconds before, during and after the calls, and the backlog
  left. A step already running (a store step, assembly, the fit, the host's stream read between
  two chunks) is not interrupted, so a compaction can still end past the hard bound; the stop line measures it.
- Fix: the same budget now covers a compaction with the sweep off, a manual `/compress`, a forced overflow recovery
  and a host recovery attempt, and the condensation passes after their leaf (#605). A manual `/compress` and a forced
  overflow recovery use the hard bound only. A time stop writes no level 3 node: with no leaf, a forced overflow
  recovery assembles to its cap with no call; the others keep their rows and hold the threshold answer as after a
  sweep budget stop. A leaf or condensation source within `LCM_L3_TRUNCATE_TOKENS` (512) is written whole as a
  level 3 node with no summariser call; rollups and the level 3 repair still call the model. (#605)
- Fix: with the full sweep off, a leaf is sized to at most max(`LCM_LEAF_CHUNK_TOKENS`, `LCM_DYNAMIC_LEAF_CHUNK_MAX`)
  of input, and to at most 40% of a known window of 50k tokens or more, so its call fits the time budget; the rest
  stays for later compactions. A single message or tool group larger than that is still kept whole, as before. A
  forced overflow recovery still takes the whole candidate. (#605)
- Fix: a threshold sweep whose raw prefix empties re-reads the owned hidden backlog before it reports the prefix
  drained, and takes the next hidden-only leaf while one remains, inside the same time and pass budget. (#597)
- Fix: on a host that offers `aux_stream_deadline`, each sweep summariser call runs under the earlier of the host's
  deadline and the budget's (#605). A timeout is a budget cut only when the budget bound the call (its timeout was the
  time left, below the configured one) or the host deadline fired: it ends the chain without counting against the
  route's circuit. A configured-timeout hit stays an ordinary route failure and the fallback route runs. A
  foreground compaction takes one spend-guard slot, at its first call; rollups count every call on their own guard,
  so maintenance cannot use up the foreground's. (#605)
- Fix: a Hermes process in which LCM-X did not become active (a slow load or another context engine in the slot) keeps its own
  record file, so overlapping processes no longer overwrite each other's notice; `lcm_doctor` and `/lcm doctor` report
  a live one as an `inactive_process` warning with the fix to apply; after a slot conflict the already-registered
  `post_llm_call` hook no longer writes `lcm.db` in that process. (#696)
- Docs: the release gauntlet spec (`bench/specs/RELEASE-READINESS-V1.md`) now states the rules the releases since
  v0.23.2 ran under: the differential rule for Phase B shapes and Phase C conflicts the previous GA also shows, the
  Phase B hands-on lane, recall-probe scoring (`exact` / `recoverable` / `LOSS`; only LOSS fails), provider failures
  the engine handles as designed, and receipts published as GA release assets. (#427)
- Docs: the embedding-dependency recovery note is linked from the README, the operator guide and the bundled skill, and two doctor messages say that a hand-installed dependency (not every optional dependency) can be dropped by a Hermes update. (#702)
- Fix (rc2): `/lcm doctor` now runs the `embedding_provider_health` check; in v0.24.9-rc1 only the `lcm_doctor` tool ran it, while the docs and the check's own fix text pointed users to `/lcm doctor`. (#734)
- Fix (rc2): with the full threshold sweep off (the default), an automatic compaction forms a leaf even when the backlog outside the fresh tail is under `leaf_chunk_tokens`, and an automatic exit fit drops only older turns a summary covers; before, the exit fit could drop uncovered turns at every compaction. (#738)
- Fix (rc3): after a stub-first exit, the next turn keeps the tool-output stubs the agent already holds, so a cleanup-only pass never returns a larger list and no tool output is stored twice. (#772)
- Fix (rc4): after the host refuses a compaction, or a pass stores nothing and shortens nothing (as after a failed
  summary publication; the 10-minute no-progress hold, #651),
  an automatic compaction at or over the survival ceiling summarises again, as in v0.24.8. In v0.24.9-rc3 it only fitted
  the list: a rotation session could stop compacting, and an in-place hidden-backlog drain waited up to 10 minutes
  (#802). Only the #608 sweep hold still makes that pass fit-only. (#541)

## v0.24.8 - 2026-09-30 (repairs: level 3 fragment repair, tool-output stubs that name the read-back call, rollup stop, no silent fallback on a slow load)

- Fix: a summary route that cannot serve its model (HTTP 400/404 whose message names the model as unknown, not
  found, not existing or not supported) opens its circuit on the first failure instead of the second, so level 2 is not
  attempted, and logs one WARNING per episode that names the provider and model the host used (`route_info`, on
  hosts that take it), says whether LCM-X sent a model, and names the fix (`auxiliary.compression.provider` +
  `auxiliary.compression.model` in the profile's `config.yaml`, or a consistent `model.provider` / `model.default`
  pair). Repeats log at DEBUG; a success ends the episode. Other failures keep the threshold and cooldown. `lcm_status`
  gains `summary_route` (`state`, `seconds_left`, `last_error_class`, `provider`, `model`). Rollups get their own
  config-error episode under their own breaker keys (#669); the live key is still the configured model, not the
  effective route. (#682)
- Fix: a host retry after a cancelled but committed compaction adopts the committed summary (#457) while every
  summary route is refused: on the first pass the adoption runs before the summary-route stop (#628), since it needs no
  summary route. With nothing to adopt the stop applies as before, and no new leaf is written while the circuit is
  open. (#640)
- Fix: a host recovery call (`compress(..., bypass_cooldown=True)`, #608) after a preflight that saw a
  compaction-boundary cooldown runs the summariser: it also clears the cooldown's cleanup-only handoff, so a list at
  or over the threshold and under the survival ceiling is summarised instead of only sanitised and fitted. An ordinary
  automatic call during the cooldown is still cleanup-only, and forced overflow is unchanged. The native-recovery
  handoff is kept (native recovery owns a below-threshold list). (#684)
- Feature: every new leaf and condensed summary node records its escalation level (1, 2 or 3) and the model that
  produced it, in a new `summary_node_provenance` table written in the node's own transaction. `lcm_describe` shows
  both; `lcm_status` counts nodes by level (`unrecorded` for older and imported nodes, which are not backfilled). No
  schema version change and no new `summary_nodes` column, so a plugin rollback still opens the store. Refs #441
- Feature: `LCM_SUMMARY_PROMPT_VERSION` (default `1`, unchanged prompts) opts in to summariser prompt v2: six fixed
  headings, focus directives in the trusted policy with only the tagged topic in the transcript message, and a 3x
  output ceiling. Refs #646
- Fix: a temporal rollup whose summary comes back as a level 3 truncation is not stored; the rollup stays pending for
  its next build and one warning is logged (a level 3 result that is the whole source is still stored). Rollup
  maintenance starts no build while the summary route is refused, and rollups record circuit results under their own
  breaker keys, so a rollup burst can neither open nor close the live compaction route's circuit. (#669)
- Docs (#685): the operator guide and the skill reference now say that since #652 a leaf whose level 1 and level 2 results are rejected is not stored while the survival fit can rescue the request; level 3 is still written when the cut is the whole source, in a forced overflow recovery, with the survival fit off or when the model window is unknown.
- Fix: a tool-output stub names the tool and says how to read the original, for example
  `[Externalized tool output: tool=read_file; tool_call_id=…; chars=N; bytes=N; read it with
  lcm_expand(externalized_ref="R"); ref=R]`. `ref=` stays the last field and the stub stays one line of at most 512
  characters, so v0.24.7 still reads it after a rollback; stored old stubs keep their text. The payload records the
  tool name; the LCM system note says how to read any tool-output stub. A ref written before a compression-boundary
  rotation resolves in `lcm_expand` and `lcm_describe` through the recorded rotation lineage (up to 32 sessions back);
  payload files are not rewritten, and a ref from an unrelated session still does not resolve. (#680)
- Fix: forced overflow recovery keeps the newest tool call when a user row precedes it and its result is over the
  recovery cap. The call is answered by the tool-pair stub, or by the result's #680 stub when it was externalized, as
  the shape without a user row already was; the recovered context stays within the cap and the stub is not stored.
  Capped assembly outside forced recovery is unchanged. (#636)
- Fix: a slow plugin load no longer leaves Hermes silently without LCM-X. When Hermes 0.21.5+ ignores
  `register_context_engine()` because the load overran `plugins.load_timeout_seconds`, `register()` logs one ERROR
  with the load time and the setting, and does not print "LCM plugin loaded — … active"; another engine in the slot
  gets a WARNING. The affected process leaves `lcm-x-not-active.json` in the Hermes home, and `lcm_status` and
  `/lcm doctor` in other processes report it while that process runs. The active line now carries the load time.
  The store open no longer waits for the write lock in steady state: a due FTS deep check whose claim cannot get
  the lock within 50 ms is skipped for that open (a later open runs it), the `ingested_at` NULL backfill scan runs
  once per store behind a migration marker, and with temporal rollups on the rollup marker and range normalization
  write only when needed. The lossless-claw importer writes `ingested_at` itself. (#622)
- Fix: when the host refuses a compaction of an LCM-bypassed session (an auxiliary side channel or a stateless
  session) as larger, the foreground session's automatic compaction is no longer held for up to 600 seconds; the
  same refusal on the foreground session still arms the no-progress hold. (#665)
- Doctor: `/lcm doctor repair level3` (and `lcm_doctor` with `action: repair_level3`) finds the level 3 truncation
  fragments that a refused summary route wrote before v0.24.6/v0.24.7, and every condensed node built on them, per
  session, with a check that each fragment's source rows are still stored. It is a read-only scan and changes
  nothing. `/lcm doctor repair level3 apply` (slash command only) takes a backup, then re-summarises each affected
  group in place from the stored raw rows, leaves first and each condensed node from its repaired children, one
  transaction per group; node ids, source links and raw rows are kept and the summary FTS index is updated in the same
  transaction. It refuses while no summary route is available, never writes a level 3 result, skips a group with any
  source row or child node missing, rolls a group back if it changed during the repair, and ends with a second scan. (#667)

## v0.24.7 - 2026-09-30 (P0 for long-running sessions: the survival fit keeps the summary, no in-turn thrash below the threshold, no level-3 fragments, a bounded summary prefix, steer rows stored)

- Config: the leaf summary target is configurable with `LCM_LEAF_TARGET_RATIO` (default 0.20),
  `LCM_LEAF_TARGET_MIN_TOKENS` (default 2000) and `LCM_LEAF_TARGET_MAX_TOKENS` (default 12000). With the defaults every
  target and `max_tokens` value is unchanged; an out-of-range value falls back to its default with a config warning.
  (#614)
- Fix: a mid-turn `/steer` that Hermes 0.21.2+ inserts as an unstamped user row before the steady-state ingest
  cursor is stored. The #436 prefix audit now also checks unstamped user rows against stored copies and moves the
  cursor back to one no stored copy explains; with host timestamps the displaced reply is not stored twice. The
  in-place shape of Hermes 0.21.1 and earlier and `LCM_IDENTITY_ANCHOR=0` are not covered. (#633)
- Fix: the summary envelope accepts three named formatting mistakes: `</summary>` in place of `</lcm-summary>`, one
  `<summary>` wrapper around the whole body, and one layer of quotes or emphasis on the closing hint (stored as the
  plain `Expand for details about:` line). The nonce opening tag, its uniqueness, the body minimum and a closing hint
  are still required. A discarded reply's warning names the failed check (`check=envelope|nonce_count|short_body|
  closing_hint`), and an accepted mistake logs one INFO line with its name. (#612)
- Fix: when a leaf or condensation gets only a level 3 truncation back and the compaction is not a forced overflow
  recovery with the survival fit able to run (on, and the model window known), no leaf or node is written; the
  compaction stops with `summary_result_rejected`, logs one warning and keeps the rows and nodes for a later compaction.
  A level 3 result that is the whole source (it fits the truncation budget) is still written. A sweep whose
  condensation before the leaves was rejected does not condense again after them in the same compaction. (#652)
- Fix: a threshold sweep whose summary prefix is over its target condenses it before the leaves, in at most half of
  the sweep's passes and time, so sweeps stopped by their budget no longer grow the prefix. Assembly renders the
  newest uncondensed summaries of each depth (oldest first), and a summary budget keeps the newest parts of a depth.
  At or below the target the sweep is unchanged. Every summariser attempt of a sweep (each route, each level) is
  bounded by the sweep's deadline, and one with less than 15 s left is not started. (#653)
- Fix: the survival fit keeps LCM's summary prefix and removes only whole oldest turns after it, choosing the cut by
  the final list's size, notice included. A carrier (the summary joined to the first user row) is split so the user
  row leaves with its reply, then re-formed as assembly forms it. The notice goes only into a real system row. When no
  whole-turn cut can hold the prefix, the v0.24.6 rule applies with one WARNING `LCM survival fit dropped the summary
  prefix (emergency: …)`, and the result is never larger than v0.24.6's. (#650)
- Fix (rc2): a Hermes update that brings in the new plugin package manager (`pm/`, after v2026.9.24) no longer disables
  `hermes-lcm-x`. The lint settings moved from `pyproject.toml` to `ruff.toml` and `pyproject.toml` is gone, so the
  checkout is not a uv workspace member; the stale root `uv.lock` is removed too. Before, the manager staged the
  lint-only `pyproject.toml` with a name and no version, `uv lock` failed and the plugin went into
  `plugins.disabled`. PR #632 diagnosed the same failure. (#631)
- Fix (rc2): below the host's compaction threshold the host count decides on every preflight branch: an automatic
  `compress()` after any preflight request is cleanup-only when the host's `current_tokens` is known and below the
  threshold, and an automatic call the #651 hold blocks is cleanup-only (the hold never blocks the survival ceiling).
  The one-shot flags clear on a session reset or rebind. Forced, `/compress` and provider-overflow calls are
  unchanged. (#677)
- Fix (rc2): the survival fit protects only DAG-verified summary rows as its prefix; a row quoting a summary header for a
  missing or foreign node is an ordinary row, so its turn leaves whole (the v0.24.6 rule). (#678)

## v0.24.6 - 2026-09-30 (#628, #627: a summary circuit that counts rejections apart from failures, and images priced per image)

- Fix: a summary result rejected for its content (empty, reasoning only, output contract violated, not shorter than
  its source) no longer counts as a failure of the summary route. Only a call that raises or times out counts toward
  the failure threshold (2); rejections open the route at their own threshold,
  `LCM_SUMMARY_CIRCUIT_BREAKER_REJECTION_THRESHOLD` (default 6). Every rejected result logs its reason. (#628)
- Fix: while every summary route is refused, a compaction that is not a forced overflow recovery stops before the
  next leaf or condensed node instead of writing level 3 truncations, when the survival fit can run (on, and the
  model window known); the rows stay for a later compaction, and a
  stop before the first leaf holds the threshold answer until a route is allowed again (at most 600 s). The
  compaction line counts the level 3 leaves it wrote. (#628)
- Fix: `/lcm doctor` and the operator guide no longer call a plugin-only rollback within 0.24.x supported after a
  survival fit that dropped turns without a projection. Every store with a survival fit gets the backup restore. A
  stored count that cannot be read is treated as a fit. (#620)
- Fix: a failed survival-fit counter write is logged at WARNING instead of DEBUG. (#618)
- Docs: the exception of the #600 fix counts rows that an earlier summary already covers toward the 8,000 owned rows.
  (#621)
- Tests: the #608 tests no longer depend on which token counter is importable. (#615)
- Fix: a message whose structured content holds an image counts the image at the host's per-image price (default
  1,500) instead of the characters of the encoded image, so one screenshot no longer counts as about 130,000 tokens
  and no longer forces a compaction or cuts the fresh tail. Image data inside plain text still counts as text. (#627)
- Docs: the rollback advice names its target 'a version older than v0.24.5' and the configured database file. (#620)

## v0.24.5 - 2026-09-29 (#581, #582, #594: summaries sourced from the store, and a survival fit)

- Fix: a leaf summary can cover stored rows the host no longer shows (rows the host compacted in place while native
  recovery was ON, older duplicate copies); the leaf input is a bounded, contiguous run of the conversation's stored
  rows. Sessions that ended every pass in `publication_invariant_conflict` publish again. (#581, #591)
- Fix: when a compaction cannot shrink the context under the model window, the oldest whole user turns are dropped from
  that turn's context until it fits or until nothing stored can leave. A fit that shortens the list but stays over
  budget logs a WARNING; when nothing stored can leave, the list reaches the host unchanged (a warning for that case:
  #599) (`LCM_SURVIVAL_FIT`, default on; nothing is deleted). (#582, #591)
- Fix: a compaction the host refused, or another agent's session end on the shared lifecycle row, no longer leaves the
  next compaction conflicting at frontier 0. (#594, #591)
- Fix (rc2): a store-complete leaf no longer ends on an assistant tool call when the owned-row scan stops at its
  2,000-row cap inside a tool group; the leaf ends before the call and the next leaf starts with it, so no summary
  covers a call without its result. (#600, #604)
- Fix (rc2): on a cold resume after a survival fit that projected the newest user row, the replies stored right
  after the source row are recognised as replays instead of being stored again. (#602, #604)
- Docs (rc2): the operator guide states the supported rollbacks (to v0.23.3 only with native recovery ON, keeping
  lcm.db; within 0.24.x a plugin reinstall alone only while no survival-fit projection was persisted, else stop
  Hermes, move the current lcm.db aside and restore the backup taken before the first v0.24.5 install with the
  plugin), and `/lcm doctor` scopes that advice to fits that projected a row (`projected_count`); rolling back
  to v0.23.3 also reverts the v0.24.0 config migration. (#601, #603, #604)
- Fix (rc2): a threshold sweep whose 120 s budget is spent stops instead of raising `TimeoutError` to the host (which some
  Hermes versions treat as a stall and reset the session): the input list comes back unchanged with status `noop` and
  stop reason `time_budget_exhausted`, and no summariser call starts with less than 15 s left. After a stop before the
  first leaf, one WARNING names the step timings and the threshold answer is no for 10 minutes while the request is
  below the survival ceiling (the window minus the survival reserve); overflow recovery is not held. A recovery
  attempt for a request the provider rejected comes back under the compaction threshold even when no leaf could be
  stored. (#608, #617)

## v0.24.4 - 2026-09-28 (#436: message identity anchored on the host timestamp)

- Fix: a message the host shows is matched to its stored copy by the host timestamp plus its full content, counted per
  occurrence, instead of by an ordered content prefix. Host re-issues (compaction generations, rotation handoff, ACP
  persist replace, restore) no longer re-store the tail, a merged row is absorbed only with an exact decomposition
  proof (new additive `message_relations` table; schema version unchanged), and a summary claims only sources in its
  input. `LCM_IDENTITY_ANCHOR=false` restores the v0.24.3 identity path; the #589 tool-call-id fixes
  stay active either way. (#436, #553, #561, #563, #572)
- Fix (rc2): a repeated user message the host merges into a failed turn is stored as its own occurrence; a row the
  host shows on its own is never a piece of a merged row, and a storage rebind clears the identity caches. (#436, #580)
- Fix (rc3): the reservation also covers a row the host shows under a key other than the one stored: a row saved before
  the host stamped it, and a row shown through a recorded alias timestamp. (#436, #583, #590)
- Fix (rc3): a provider tool-call id reused in a later turn no longer makes the context bypass drop that later turn's
  result, and no longer exempts an unrelated result from active-replay stubbing. (#586, #587, #589)

## v0.24.3 - 2026-09-28 (#559: a leaf chunk never splits a parallel tool-call group)

- Fix: a leaf chunk ends only at a tool-group boundary, so a compaction never summarizes an assistant row with parallel
  tool calls apart from one of its results; before, the host dropped the orphaned result and every later publication
  in that session failed with `publication_invariant_conflict` (a freeze, no rows lost). (#559, #560)
- Docs: `LCM_MODEL_THRESHOLDS` for profiles that mix a 200k-token primary route with a 1M-token backup; all four
  supported `lcm:` YAML keys. (#554, #558)

## v0.24.2 - 2026-09-26 (post-v0.24.1 fix train: committed-frontier resume, replay binding of superseded outputs, forced-overflow recovery, todo-span identity, merge-append alignment, Anthropic tool schemas)

- Fix: a retried compaction after a host cancel resumes from the committed frontier instead of re-summarizing the covered prefix; non-consumable rows are preserved in place. (#457)
- Fix: a gen-2 retry after an adopted compaction binds the replay of the superseded output as a replay; only proven emissions (DAG-verified summaries, an objective re-render of a stored own-session row, the exact LCM note) are skipped, never a tool-carrying head. (#524; rotation child #526)
- Fix: forced-overflow recovery never returns an empty or system-only transcript; an over-cap newest user turn is announced instead of dropped. (#91, #529)
- Fix: the replay identity cuts only the Hermes todo-annotation span, so a row merged behind the annotation is stored. (#516)
- Fix: prior-proof consumption declines malformed projections strictly and records a fresh proof on failure. (#514)
- Fix: a host merge-append behind the retained last user row aligns in both walks; the post-adoption re-store wedge is closed. (#535)
- Fix: a rotation restart before the last carried prompt is answered no longer re-stores the restored list into the empty child; the durable walk accepts the host's replacement of that row and stale carry ranges are voided on the cursor-0 fallback. (#519)
- Fix: `lcm_compile_evidence` no longer declares a top-level `allOf`, which Anthropic's API rejects; a request carrying
  the lcm-x tool list failed with HTTP 400 on Anthropic routes since v0.21.0-rc2 (400→200 measured on one route). (#550)
- Tests: the `LCM_TEST_HERMES_AGENT_ROOT` opt-in is isolated from later test modules. (#513)
- Docs: the README and operator guide say how a `--ref`-pinned install moves to a new commit
  (`hermes plugins install … --force --ref <sha>`); `hermes plugins update` re-pins catalog installs only. (#523)

## v0.24.1 - 2026-09-25 (#488: replay skips bound to proven emitted occurrences; #517 rollback-readable proof)

- Fix: replay reconciliation binds every skip to a proven emitted occurrence (#488; #510 emission
  descriptors and the pure projection, #515 the consumer switch). The compaction commit proof's
  descriptors are version 4 while the durable record keeps wire version 3 (#517; versions 2 and 3 are
  still read for exact cursor matching): every emitted summary or
  objective row carries a descriptor (span digest, suffix witness, role, same-prefix ordinal,
  multiplicity witness, and the `output_occurrence` index and length). A live row is skipped only where
  its projection binds an emitted occurrence; an unproven row keeps its full identity and is stored; a
  merged composite maps to its own stored row, or — only when the remainder is in the proof's own
  effective output — to the row Hermes merged behind the emitted one, and otherwise stays unmapped
  until it is stored. Under a version-2/3 proof (until a session's first version-4 compaction) the
  v0.24.0 replay rules stay in force, narrowed so an objective head with a merged row is stored whole.
  Malformed descriptors are declined (full identity for their row), never raised on.

- Docs: the migration verify step names `hermes plugins list` (bare `hermes plugins` opens the interactive
  toggle); `scripts/install.sh` prints the same command. (#481)
- Fix: the durable compaction-commit proof keeps the version-3 wire format so v0.24.0 reads it
  after a rollback and that conversation compacts again; emission descriptors ride along under
  `descriptor_version: 4`, and this reader relabels such a record to version 4. (#517)

## v0.24.0 - BREAKING: plugin renamed to hermes-lcm-x, engine to lcm-x (2026-09-25)

**BREAKING.** The plugin manifest is renamed `hermes-lcm` → `hermes-lcm-x` and the context engine
`lcm` → `lcm-x`, to give LCM-X a distinct identity for Hermes plugin-catalog admission. (#471)
Hermes matches `plugins.enabled` against the manifest name, not the install directory, so a
config that enables only `hermes-lcm` stops loading LCM-X after an in-place update.

Migration (run exactly one LCM copy; change the config while Hermes is stopped):

1. Stop Hermes, then update the code: `git pull --ff-only` in the existing clone (it may stay at
   `plugins/hermes-lcm`) or install a new checkout with `scripts/install.sh`.
2. Config: in `plugins.enabled`, replace `hermes-lcm` with `hermes-lcm-x`, and set
   `context.engine: lcm-x`. Keeping `hermes-lcm` listed is harmless only when `plugins/hermes-lcm`
   is this same checkout; with a separate older copy installed, both would load. LCM-X then
   logs `Another LCM generation is already loaded` and stays inert (it registers no engine,
   tools or ingestion hooks), so only one copy writes `lcm.db`. The legacy
   `context.engine: lcm` still selects LCM-X through an alias, with a once-per-process
   `DEPRECATED LCM-X config` warning, an `identity_migration` field in `lcm_status`, and an
   `identity_migration` `warn` check in `lcm_doctor`.
3. Start Hermes and verify `hermes plugins list` lists `hermes-lcm-x` and the log shows
   `LCM plugin loaded — lossless context management active`. Remove a separate old directory by
   hand later; keep it until then for rollback.
4. If the config is not updated, Hermes logs `Context engine 'lcm' not found — falling back to
   built-in compressor` and runs without LCM-X. The existing `lcm.db` is untouched, but turns
   handled while Hermes runs without LCM-X (built-in compressor) are not in `lcm.db` and their
   compacted content may not be recoverable; update the config before restarting Hermes after
   the update.
5. Managed fleets (PCS / managed-plugin payloads) stay pinned to v0.23.x until their config
   stages `hermes-lcm-x` in `plugins.enabled`; that staging is a separate fleet-migration
   change owned outside this repository.
6. `scripts/install.sh` now installs `plugins/hermes-lcm-x` and `skills/hermes-lcm-x`, reuses an
   existing `plugins/hermes-lcm` link to the same checkout (relative links included), and
   prints these steps when it finds a legacy install or config. It never edits `config.yaml`
   or deletes the old directory.

Hermes plugin-catalog admission (#471):

- `post_llm_call` is registered through `ctx.register_hook` (direct `PluginManager._hooks` append
  kept only for hosts without `register_hook`); `plugin.yaml` declares `provides_hooks`
  (`pre_llm_call`, `post_llm_call`, `subagent_start`, `subagent_stop`).
- `scripts/update.sh` is removed (catalog rule: no self-updater). Update a checkout with
  `git pull --ff-only` + `scripts/install.sh`; catalog installs use
  `hermes plugins update hermes-lcm-x`.
- Install-scanner `dangerous` hits neutralized without behavior change (PEM markers in planted
  bench fixtures built by concatenation, bench env captures without piping the `env` listing, one code
  comment reworded); `hermes plugins validate` reports `security scan — safe`. The README lists
  the remaining informational findings.
- `FINDINGS-VERDICTS-*.md` moved from the repository root to `docs/history/`.

- The `DEPRECATED LCM-X config` notice (log warning, `lcm_status.identity_migration`,
  `lcm_doctor`) now leads with stop Hermes, edit `config.yaml`, start Hermes again. When the
  legacy engine alias is active it also names the fallback: the alias is fixed when the plugin
  registers, so editing `context.engine` while Hermes runs makes new sessions fall back to the
  built-in compressor until restart. `identity_migration` gains a `steps` list (stop, the
  config edits, start); `change` is unchanged (config edits only). The README and operator-guide step-4 check now reads "`hermes-lcm-x` enabled, `hermes-lcm` not
  enabled" instead of "no separate `hermes-lcm`", matching the kept-for-rollback directory.
  (#477)

- Governance: the required `AI review exact-head` check, its workflow and its validator are
  retired (#474). Enforcement is strict exact-head CI (the six checks), required review-thread
  resolution and merge commits; AI review is recorded evidence under the `land-pr` review
  obligation, and `scripts/maintainer_gate.py` reports the required review lanes as a hint.

- Fix: Hermes compaction boundaries no longer reset the frontier or store duplicate rows (#483).
  Hermes commits a compaction by calling `on_session_end(sid, <compress input>)` before
  `on_session_start(..., boundary_reason="compression")`. LCM-X handled that call as a real
  session end: it re-stored the fresh tail and finalized the session, so the next summary
  publication failed contiguity (in-place compaction) or the rotation child skipped its first
  turns. compress() now records a commit proof. An end call with exactly that input is a commit:
  no re-ingest, but the session is still finalized with its own frontier. An in-place compression
  start rebinds it and keeps the frontier and cursor. A session rebinding after its own finalize
  resumes the frontier it finalized, never another session's. The first
  post-compaction ingest trusts the cursor only when the host list matches the proof, and
  otherwise remaps or reconciles. Without a transferred proof (native recovery, a failed proof, a
  real end), the in-place or rotation start reconciles the cursor instead of keeping it. A
  host-merged summary carrier is identified by its glued row (each summary part is verified
  against its DAG node). Cursor reconciliation treats unverified summary-shaped text as content
  (#486), and digest-less redactions never count as proof, including native recovery replay and
  the store matcher (it stops before such a row). The proof is bound to its session, conversation
  and Hermes home. A durable proof carries the cursor across restart/resume, including an empty
  rotation child (commit or native recovery proof), and moves to the child on rotation. Stores
  that already hold #483 duplicates are not detected or repaired by this release (#485).

Unchanged: `lcm.db` (name and location), the `lcm:` config block, `LCM_*` environment
variables, all `lcm_*` tool names, `/lcm`, the bundled skill name `hermes-lcm`, and the log line
`LCM plugin loaded — lossless context management active`.

_Folded from "Unreleased" at v0.24.1: the rc4 fix train and follow-ups that shipped in v0.24.0._

- Fix: Hermes ACP turns no longer store duplicate rows or hit `publication_invariant_conflict`
  when the host trims the prompt at turn end (#498). LCM watches the user rows it stored; when
  the host rewrites that same object by edge whitespace only, it records an identity override
  under `host_rewrite_identity:<store_id>` (protected like ingest, bound to a digest of the
  stored content, refused for lossy redactions; a failed capture retries and never blocks the
  ingest; the in-process override cache is FIFO-bounded and reloads on a miss). Stored content is never modified. Only position-bound matchers read an override or
  tolerate edge whitespace: the retained user anchor, head-anchored restart
  replay (row i vs incoming i, only for a list extending past the stored session, so a rewrite
  LCM never saw before a crash is covered too), the durable proof walk, and the in-order store-id
  mapper (either form, one-to-one). Full-replay and tail classification stay exact.
  The durable commit proof moves to version 3; version-2 (rc3) proofs are still honoured.

- Native recovery now compresses only history before LCM-X's protected fresh
  tail, carries that tail forward verbatim, and records adopted-output proof so
  host commits do not duplicate durable rows. (#482, #487)

- Native rejection logs one secret-free warning with its reason class (such as
  `prefix_too_short`, `suffix_changed`, or `native_aborted`), adoption logs one
  info line, and `last_compression_noop_reason` carries the rejection class.

- Native adoption proof records summary positions in the same effective-row
  space used by replay reconciliation. The first mismatch after the summary
  remains the delta start; unsafe skip landings are guarded by leaving the
  landing unconsumed. Re-issued byte-identical call-only rows remain the known
  pre-existing #500 case.

- Fix: proof-backed Hermes rotation children now carry authority only for the exact parent rows
  mapped from the adopted compaction output, without moving raw-row ownership. Publication SQL
  reads only the current session and those carried ranges, while ignored carried rows receive
  explicit exclusion proofs. Metadata-only sanitized results remain host no-ops, but a failed
  publication keeps its distinct replay-safe result so Hermes can perform its rotation heal. When
  there is no system message, LCM now emits a verified user-role summary plus the following
  historical string user row as the same `summary\n\nrow` carrier Hermes would build, preserving
  that row's proof, store-id and carry identity before rotation. The tail's only user row is the
  current prompt and is deliberately not folded, so that residual adjacency remains; list-content
  rows and system-message contexts are unchanged. Before this carrier fix, #498 alone produced
  640 stored rows, 468 duplicates, 7 publication conflicts and 19 sessions in the affected
  80-turn default rotation-plus-trailing cell. (#495)

## v0.23.3 - maintenance point release

- Session-end prefix matching extracted from `engine.py` into `prefix_matching.py` as a mixin;
  no behaviour change (verified AST-identical at review). (#155)
- FastEmbed warmup prefers the locally cached model before enabling downloads; explicit warmup
  stays the only path that may download a missing model. (#404, addresses #235 — contributed by
  @Tosko4)
- Teams scope backfill is linear (ascending rowid cursor through session, derived and rollup
  backfills). (#408, closes #386 — contributed by @Tosko4)
- Test: the atomic compaction-telemetry contention regression no longer depends on runner
  scheduling; production's 100 ms best-effort policy is unchanged. (#407, closes #328 —
  contributed by @Tosko4)
- Governance: the exact-head receipt gate preserves valid peer receipts when one pull request's
  gate fails cleanly, fails closed on a transient error during its final read, and requires a
  `dispatch_id` in receipt dispatches. (#362)
- Records: BASELINE-LEDGER rows for the v0.23.2 security/privacy train plus the #155 refactor
  row, "ledger entry only, no re-baseline" (#412); the F53 V1-M
  re-bank registration (#413) and its park record FINDING-F62 (#416); contributor credits and
  full v0.23.2 PR coverage (#396). Documentation names v0.23.2 as the latest stable release and
  carries the forward identity `hermes-lcm v0.23.3 (15 tools)`.

## v0.23.2 - security + lossless point release

- Lossless by default: durable sensitive-pattern redaction (`LCM_SENSITIVE_PATTERNS_ENABLED`,
  default off) is now fully independent of cloud-embedding privacy. Known cloud providers
  protect only the provider-bound copy, controlled by the new `LCM_EMBEDDING_PRIVACY_ENABLED`
  (unset = auto-on for cloud); `false` is an explicit opt-out bound to the `privacy:off`
  vector revision. Cloud embedding no longer requires durable redaction, and a disabled
  durable policy no longer blocks cloud dispatch. Changing the posture changes vector
  identity and requires a new `/lcm embed warmup`. (#374)
- `lcm_recall` no longer silently degrades to full-text on an embedding-privacy policy
  error; proactive recall counts them and `lcm_status` exposes `privacy_policy_errors`. (#370)
- Rerank payloads are protected under the embedding-privacy resolution: the rerank query and
  snippets are transformed before leaving the machine when privacy is ON. (#371)
- Releases containing product code are rc-first: `bench/specs/RELEASE-READINESS-V1.md` is
  the GA gate. (#373)
- SECURITY: fixed a private-key redaction ordering bypass that could leak PEM key material to
  cloud embedding providers (#365 → #366); the rc gauntlet then caught and closed a truncated-PEM
  leak (#383 → #384) and its over-block regression (#389 → #391) through successive adversarial
  review rounds. The cloud-embedding redaction is
  best-effort by design (durable store is lossless regardless); boundary of record: #394.
- Current-schema database clones now open read-only, so a Hermes per-agent host clone no
  longer fails against a concurrent WAL writer and silently falls back to the built-in lossy
  compressor (#364 — contributed by @Tosko4).
- Stable release identity: `0.23.2` across plugin manifest, README, and operator docs, with
  rc/GA expressed only in tags and notes filenames; non-tautological downgrade guard (#385 → #388).
- Release/benchmark integrity: rc-first gauntlet is the GA gate (#373) with live-battery and
  runner hardening (#382 #390); privacy-trio/instrument boundary rows reconciled into the
  baseline ledger (#368); FINDING-F61 attribution result registered (#381); exact-head review
  governance hardening (#349 #358).
- Contributors: external code this release: @Tosko4 (#364). Review signal:
  chatgpt-codex-connector, evaos-code-review-bot, CodeRabbit, CodeQL, plus independent
  cross-model adversarial reviews recorded on the PRs.

## v0.23.1 - 2026-08-23

Stable privacy-only release for hosted summary embeddings; runtime bytes unchanged from
`v0.23.1-rc1`, no schema change.

- Cloud summary-vector privacy: every supported cloud summary-vector dispatch fails closed
  unless sensitive-pattern handling is enabled, nonempty, recognized, current, and
  residual-clean; provider input uses pattern-only placeholders that reveal no raw value,
  length, bytes, or secret-derived digest. Durable messages, summaries, FTS rows, and
  payloads are unchanged. (#330)
- Vector identity includes `privacy:v1:<active-pattern-hash>`; policy drift requires a fresh
  warmup before cloud dispatch. Complete and truncated private-key blocks are conservatively
  replaced before transport. (#332 #333 #338)
- Immutable `v0.23.1-rc1` release preparation; dry-run/apply reports add aggregate selected,
  transformed, blocked, and policy-revision fields with no content or identifiers. (#339)
- Follow-ups tracked, off in the shipped config: #334 trajectory cloud privacy, #335
  prescreen identity composition, #336 rerank payload privacy, #337 remote Ollama locality.

## v0.23.0 - 2026-08-22

Stable promotion of the isolation-only rc2 candidate; runtime and schema behavior
byte-identical to `v0.23.0-rc2`. 17 adversarially reviewed PRs with RED/GREEN receipts; every
score-sensitive change carries an architect verdict (#252) and a `bench/BASELINE-LEDGER.md`
boundary row.

- Replay-proof hardening: occurrence-bounded, tool-identified replay proofs (#177); out-of-band
  block durability binds to unique row identity with ID-less rows failing closed (#203); the
  vetoed fork-guard is removed with its drop contract fenced (#259). Ambiguity resolves to
  visible duplication, never silent loss.
- Retrieval: a slow full-text arm can no longer starve semantic recall (#173); cross-session
  summary-DAG expansion with correct provenance (#183); per-session retrieval exclusion (#184);
  a crashed search arm discloses instead of reporting 'ok' (#273); configurable Voyage reranker
  (#172); bounded tool-extracted evidence provenance for expand-query (#196).
- Integrity state publishes only with proof valid at publish time: verified-pass clearing and a
  CAS-fenced background-scan publish (#261 #179 #168 #198).
- Compaction's auto-derived focus keeps the newest user request authoritative for over-cap
  host-composed turns (#297; P1 #90 fixed; summary-steering ledger row appended).
- Teams slice 1 (AccessContextV1) lands DORMANT — pure additive, nothing consumes it,
  single-user behavior unchanged; enablement stays pilot-gated (#286, #75/#83).
- Governance: the main ruleset is satisfiable again — phantom CodeQL contexts dropped,
  last-push-approval deadlock removed, `--admin` an exception not the path (#241).
  Release-validation storage isolation (#325); regression coverage salvaged from closed PRs
  (#254 #257); gpt-5.4 retirement note (#262).
- Contributors: upstream-carried work from @stephenschoettler (#168), @Tosko4 (#173),
  @masidigital (#177), @davidrobertson (#183), @TurgutKural (#203, #205-prep).

## v0.23.0-rc1 - 2026-08-21

The correctness batch: 17 product PRs, each adversarially reviewed with RED/GREEN receipts;
score-sensitive changes carry architect verdicts (#252) and boundary rows in
`bench/BASELINE-LEDGER.md`.

- Replay-proof/data-integrity: #177 (occurrence-bounded replay proofs + tool-name identity;
  one-time snapshot-digest re-persist on upgrade), #203 (OOB proofs bound to unique row
  identity; ID-less rows fail closed), #259 (fork-guard removed per architect veto; drop
  contract fenced).
- Retrieval: #173 (FTS cannot starve semantic recall; hardened preflight), #183
  (cross-session summary DAG expansion), #184 (session exclusion filters), #273 (crashed
  search discloses, never reports 'ok'), #172 (configurable Voyage reranker).
- Reliability/ops: #261 (FTS bootstrap race; integrity state publishes only with
  proof-at-publish-time), #179 (doctor payload-ref provenance), #168 (durable compaction
  totals in status), #198 (separate summary/expansion reasoning controls; warn-and-ignore
  config posture).
- Teams candidate (NOT enabled): #286 — AccessContextV1 contract package, pure additive.
- Tests/docs: #254 #257 (salvaged regression coverage), #262 (gpt-5.4 retirement note).
- #297 — P1 #90: recovered/compacted sessions keep the newest user request authoritative
  (auto-focus middle-elision + newest-backwards budget); summary-steering ledger row.
- Governance: #241 — the main ruleset is satisfiable again (phantom CodeQL contexts dropped,
  last-push-approval deadlock removed); --admin is an exception, not the path.

Known gaps are listed in `.github/release-notes/v0.23.0.md` (notably #90 under
investigation, #244/#288/#265/#260 accepted follow-ups, Teams slices 2-5 in v0.24.0).

## v0.22.0 - 2026-08-19

- Rename the project-facing documentation to **LCM-X — Lossless Context Memory
  eXtension** while preserving the compatibility identifiers `hermes-lcm`
  (plugin/skill/install path) and `lcm` (runtime engine).
- Point current install, CI, contribution, and tag links at
  `electricsheephq/lcm-x`; retain upstream links only as labeled provenance.
- Document the RC2 memory-evaluation evidence separately from the unmerged LCM
  Teams, RC2 reconciliation, and Codex/whitepaper candidates.

## v0.21.0-rc2 - 2026-08-05

### Changed

- #492 corrects the optional `tiktoken` trajectory-state chunking path to
  preserve UTF-8 character boundaries while keeping each decoded chunk within
  its token budget. If the budget cannot contain one complete Unicode
  character, the path fails explicitly instead of emitting replacement
  characters.

### Evaluation baseline included in RC2

- RC2 contains the deterministic LongMemEval retrieval harness, the committed
  500-question FastEmbed result, and the vendored judged-QA adapter described
  in [`benchmarks/METHODOLOGY.md`](benchmarks/METHODOLOGY.md). These evaluation
  surfaces landed before RC2; RC2 includes them rather than introducing all of
  them in the RC2-only delta.
- The full judged-QA result and recommended Voyage retrieval run remain pending.
  Retrieval metrics are configuration-specific evidence, not a release,
  runtime-safety, or customer-readiness claim.

## v0.21.0-rc1 - 2026-08-03

### Highlights

- Add the trajectory/experience-memory subsystem and the opt-in assertion,
  evidence, query-view, and adaptive-retrieval surfaces delivered by the
  consolidated wave-1 merge (#436).
- Keep the core SQLite schema at version 5. New feature stores use additive,
  named migrations in the same profile database, while disabled/default-off
  installs do not create optional assertion, query-view, or embedding tables.
- Improve large-store and startup behavior with bounded vector/metadata work,
  lock-contention retry during WAL conversion, and deferred temporal-rollup
  maintenance (#361, #440, #446, #447).

### Changed

- #436 adds the consolidated trajectory/experience-memory, retrieval,
  exact-evidence, citable-delivery, privacy, scale, and release-validation wave.
  Its committed benchmark results are directional evidence for the documented
  harness and corpus, not universal provider or workload guarantees.
- #361 retries WAL conversion when connection setup meets lock contention.
- #440 moves temporal-rollup maintenance off the session-start critical path;
  bounded background work is eventual and `lcm_recent` retains its fallback.
- #446 and #447 batch large fixture setup for embedding/vector metadata release
  coverage without changing runtime behavior.

### Upgrade notes

- Back up `lcm.db`, update the plugin checkout, restart Hermes, send one normal
  message, then verify `plugin_version: 0.21.0-rc1` and the expected database
  path with `lcm_status`. The core schema remains version 5.
- No manual core migration or embedding backfill is required from v0.20.0.
- Query/evidence tool schemas are exposed after upgrade, but assertion
  extraction, assertion storage, query-view storage, pre-answer evidence, and
  adaptive retrieval remain opt-in. Review provider/privacy boundaries before
  enabling model- or embedding-backed paths.

- Added nested-default-JSON-bounded, tool-extracted `lcm_expand_query` evidence provenance so successful and degraded answers retain synthesis-context identities, occurrences, paths, and excerpts while explicitly distinguishing locator coverage from unverified replay, semantic entailment, and caller authorization.

## v0.20.0 - 2026-07-23

Release focus: Lossless-Claw parity plus the merged cross-session recall and temporal retrieval stack.

- Completed the five selected Lossless-Claw parity behaviors: recoverable active-replay stubs for large externalized tool results; token-bounded fresh tails that preserve the newest message and complete tool-call/result groups; dry-run-first historical tool-output backfill with guarded rollback; bounded active-session externalized-payload search with strict ownership and recoverability checks; and bounded atomic threshold full sweeps with one final active-context publication. (#380, #381, #382, #413)
- Shipped the merged #413 recall and temporal surface: `lcm_recall`, `lcm_recent`, and `lcm_load_session`; semantic and hybrid retrieval over summaries and message chunks; temporal rollups with bounded fallback; optional proactive recall; and the corresponding benchmark and reproduction documentation.
- Release boundary: stock installs keep large-output externalization, active-replay stubbing, embeddings, temporal rollups, proactive recall, and threshold full sweeps disabled by default. Payload search requires explicit `content_scope`; historical backfill remains an operator-invoked, dry-run-first command. Committed benchmark results are directional evidence under their documented model and harness, not a universal provider-parity claim. This release does not include the later work tracked in #423, #434, or #436.

## v0.19.0 - 2026-07-07

Release focus: data-safety hardening, operator diagnostics, import tooling, benchmarking, and the WS5 engine decomposition.

- Hardened lossless storage and replay boundaries: GC tombstones preserve surrounding text, ingest failures surface in status/doctor, ignored-message drops are counted, persisted Hermes tool outputs and redacted durable retries replay losslessly, and auxiliary bypass/session fallback edge cases are covered. (#298, #308, #310, #312, #313)
- Strengthened storage and downgrade safety with serialized lifecycle/DAG writes, monotonic frontiers, path-contained externalized payloads, ReDoS-safe redaction, wrapped-base64 handling, a summary spend guard, and a schema-too-new open guard. (#300, #301, #302)
- Added operator and migration surfaces: read-only `lcm_inspect`, JSONL session export import, compression no-op status, compaction telemetry, benchmark-backed preset validation, and steady-state hot-path benchmarks. (#295, #303, #306, #307, #309, #320)
- Added CI-backed ruff linting and release/validation-friendly tooling updates, including follow-up JSONL import hardening and metadata JSON access through `MessageStore`. (#314, #315, #316)
- Began and documented the behaviour-preserving WS5 decomposition of the ~9k-line `engine.py`: stateful method clusters became `*Mixin` classes (`compaction.py`, `reconcile.py`, `aux_session.py`, `placeholder_ledger.py`) mixed back into `LCMEngine`, and pure/helper groups became plain modules (`engine_registry.py`, `codex_routing.py`, `sqlite_util.py`, `runtime_identity.py`, `message_analysis.py`). (#323, #324, #325, #326, #327, #328, #329, #330, #331, #332, #333, #334, #335, #336, #337, #338, #339)

## v0.18.1 - 2026-06-30

Release focus: compaction privacy, clone/hook integrity, doctor signal accuracy, and model-context safety.

- Excluded ignored backlog and stripped injected context before compaction, preventing ignored or synthetic context from entering LCM summaries. (#283, #282)
- Preserved Discord lane metadata, active LCM clone resolution, and context metadata through cloned engines and post hooks. (#292, #293, #289)
- Hardened runtime identity, raw tool call integrity refs, payload integrity checks, and doctor path/lifecycle diagnostics. (#281, #278, #279, #291, #273, #280)
- Updated Codex OAuth effective context window safety defaults. (#274, #276)
- Completed focus-topic demotion behavior and preserved raw session ownership across compression rollover. (#268, #269)
- Refreshed operator docs, community-health files, and release-validation guidance. (#272)

## v0.18.0 - 2026-06-18

Release focus: retrieval depth, durability, status provenance, and long-session correctness.

- Added recursive evidence support for `lcm_expand_query`, improving synthesized answers from expanded LCM context. (#266)
- Hardened externalized payload durability. (#265)
- Avoided duplicate ingest protection work on hot paths. (#262)
- Aggregated DAG status stats for cheaper health surfaces. (#264)
- Preserved source lineage after long sessions. (#263)
- Surfaced LCM config provenance in runtime status. (#261)
- Fixed per-turn ingest for WebUI sessions and batch timestamp deduplication. (#260)

## v0.17.0 - 2026-06-14

Release focus: automatic focus-topic derivation and lifecycle hygiene.

- Added auto-derived focus topics during compression.
- Added empty lifecycle-row garbage collection to prevent unbounded accumulation. (#256)
- Improved runtime context indicators.

## v0.16.x - 2026-06

Release focus: engine isolation, WAL durability, database-path clarity, and startup cost control.

- Isolated LCM engine state per agent. (#247)
- Preferred bound sessions on sibling chains when the host has zero DAG.
- Tuned compaction defaults and clarified context-threshold ownership. (#245)
- Clarified `LCM_DATABASE_PATH` override behavior. (#249)
- Hardened WAL durability and graceful-close checkpoints. (#237)
- Throttled startup FTS integrity checks to reduce launch time. (#236)

## Links

- Version tags: https://github.com/electricsheephq/lcm-x/tags
- Release workflow: [`.github/workflows/release.yml`](.github/workflows/release.yml)
- Validation expectations: [`CONTRIBUTING.md`](CONTRIBUTING.md)
