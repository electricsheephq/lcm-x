# The memory experiment, stage 1: the design's rule, copied from its final version of 2026-12-17

Unchanged except one word: a person's name is replaced by "the agent".

## What it can and cannot be
**It is a reconstruction, not a replay.** A repair can overwrite a summary without changing its date, a rollup that was rebuilt has lost its older form, and the system prompt and the agent's files of that day are not in the store. So the harness compares set-ups on the same reconstructed moment. It does not say how the agent answered that day.

**What a store cannot show (found by a probe on 17 December, 23:22 UTC, before any code):** whether a summary was repaired after T, and who owned it at T. Two histories that differ only in that end as the same store. A second probe (23:27 UTC) showed the same for the links between sessions: they carry no time.

**The principle for everything a store cannot show: take today's state, limited to what existed before T.** That can change which earlier text is in reach or how it is worded. It can never bring **content of the conversation** from after T: no message, no saved result, no summary made after T or from a source after T. That is what the proof must show. What the proof cannot show is a summary's wording: a repair after T writes it again, from the same sources, with the summary instructions of that later day. Each such place is named in the report as a limit; none stops a case. So:
- **A link between two sessions is kept if both had messages before T,** even if the link itself may be younger.
- **A summary's wording is today's.** A repair writes a summary again from its own sources, so it cannot bring knowledge from after T, but the wording at T may have been another, usually a worse one. The report says so; no moment is left out for it.
- **A summary belongs where its sources are.** Summaries move to the next session when a conversation goes on. In the rebuilt store they belong to the session of the case, as they did at T.

## Stage 1: the store as of T (no model)
**D1. A case** is one line in a private file: the turn T (the id of a person's message), the question or that message itself, the expected answer as a short text, the message that holds it (an id), optionally the stale answer, and the kind: old fact, changed fact, rule, action (the person's real message, after which the agent did the wrong thing), or no answer.

**D2. A new store is built, nothing is deleted.** Into an empty store of the current schema go, with their old ids: every message stored before T in the order of storing, every summary that was created before T and whose sources, down to the messages, were all stored before T, and the links between sessions that existed then. Messages are ordered by their place in the store. T is the point just before the person's message of the case; that message is added once, as the question.
- **Left empty:** rollups, vectors, notes and assertions, lifecycle state, ledgers, query views, trajectories. Their tools are switched off in every arm, so every arm searches by words. A table that the builder does not know and that holds rows stops the run.
- **Saved tool results:** a new folder with only the files that the kept messages name and whose recorded time of writing is before T. A case that needs a file that is missing is left out.
- **Indexes** are built new and checked against the content. The store is closed in a form that the product's read-only classes open, and those classes are what every later step uses. No session start, no maintenance: the old session is bound by hand.
- **Clocks:** every "now" that a tool or a ranking reads is T.

**D3. Proof, on generated stores.** One conversation with compactions, repairs and rotations runs twice: stopped at T, and to the end and then rebuilt as of T. Compared: every summary that can be reached, with its text and sources; the rendered prompt of every arm; the answers of each tool to a fixed set of calls. Marker words that exist only after T are put into the test conversation's messages, summaries and saved results; none may appear anywhere in the rebuilt store. For a summary that was repaired after T, the sources must be equal and the text may differ; the test names it as the known limit.
