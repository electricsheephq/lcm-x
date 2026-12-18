# The memory experiment: the design's rule, copied unchanged (stage 1 from its version of 2026-12-18, 01:16 UTC; the sections "Stage 2" and "Reading" added for stage 2)

## What it can and cannot be
**It is a reconstruction, not a replay.** A repair can overwrite a summary without changing its date, a rollup that was rebuilt has lost its older form, and the system prompt and the agent's files of that day are not in the store. So the harness compares set-ups on the same reconstructed moment. It does not say how Eva answered that day.

**What a store cannot show (found by a probe on 17 December, 23:22 UTC, before any code):** whether a summary was repaired after T, and who owned it at T. Two histories that differ only in that end as the same store. A second probe (23:27 UTC) showed the same for the links between sessions: they carry no time.

**The principle for everything a store cannot show: take today's state, limited to what existed before T.** That can change which earlier text is in reach or how it is worded. It can never bring **content of the conversation** from after T: no message, no saved result, no summary made after T or from a source after T. That is what the proof must show. What the proof cannot show is a summary's wording: a repair after T writes it again, from the same sources, with the summary instructions of that later day. Each such place is named in the report as a limit; none stops a case. So:
- **A link between two sessions is kept if both had messages before T,** even if the link itself may be younger.
- **A summary's wording is today's.** A repair writes a summary again from its own sources, so it cannot bring knowledge from after T, but the wording at T may have been another, usually a worse one. The report says so; no moment is left out for it.
- **A summary stays with its session unless a handover moved it.** Summaries move to the next session when a conversation is handed over. From the session that owns a summary today, the handover links are followed back to the session that had messages before T; that one owns it in the rebuilt store. The conversation's id only breaks a tie. (Changed on 2026-12-18, 00:37 UTC after two reviews: the first rule moved summaries that had never moved.)

## Stage 1: the store as of T (no model)
**D1. A case** is one line in a private file: the turn T (the id of a person's message), the question or that message itself, the expected answer as a short text, the message that holds it (an id), optionally the stale answer, and the kind: old fact, changed fact, rule, action (the person's real message, after which the agent did the wrong thing), or no answer.

**D2. A new store is built, nothing is deleted.** Into an empty store of the current schema go, with their old ids: every message stored before T in the order of storing, every summary that was created before T and whose sources, down to the messages, were all stored before T, and the links between sessions that existed then. **Place and time must agree** (added 2026-12-18, 00:37 UTC after the reviews; made simpler 2026-12-18, 01:16 UTC after their second read): a message counts as before T only if its place in the store and its time are both before T. A summary counts only if it was created and published before T (a summary can be prepared before T and published after it; the store records the publication for most), all its sources count, and no summary with a lower number is known to be later, by its own time or by a source. Rows that fail are left out and counted under this reason, and a case whose answer is among them is left out.
- **Imported rows are judged by the time of their import.** An import puts old messages at the end of the store with their old dates; that is no clock fault.
- **A clock that was set back after T leaves the moment out.** If a row that is not imported stands after the turn and carries a time before T, text written after T can carry a time before T, and the store cannot tell the two apart. Such a moment is not rebuilt; it is counted under its own reason. Nothing is cut back to make it fit. T is the point just before the person's message of the case; that message is added once, as the question.
- **Left empty:** rollups, vectors, notes and assertions, lifecycle state, ledgers, query views, trajectories. Their tools are switched off in every arm, so every arm searches by words. A table that the builder does not know and that holds rows stops the run.
- **Saved tool results:** a new folder with only the files that the kept messages name and whose recorded time of writing is before T. A case whose answer or whose own conversation needs a file that is missing is left out, wherever the file belongs.
- **Indexes** are built new and checked against the content. The store is closed in a form that the product's read-only classes open, and those classes are what every later step uses. No session start, no maintenance: the old session is bound by hand.
- **Clocks:** every "now" that a tool or a ranking reads is T. Stage 1 lists each place where the product reads a clock, the database's own included; stage 2, where the tools run, shows that each is set to T or switched off in every arm.

**D3. Proof, on generated stores.** One conversation with compactions, repairs and rotations runs twice: stopped at T, and to the end and then rebuilt as of T. Compared, at more than one T and for more than one shape of conversation (one handed over, one whose id goes on in a new session without a handover): every summary that can be reached, with all its stored fields and its sources; the links between messages; the saved results byte for byte; the answers of each tool to a fixed set of calls. The rendered prompt of every arm is compared in stage 2. Marker words that exist only after T are put into the test conversation's messages, summaries and saved results; none may appear anywhere in the rebuilt store. For a summary that was repaired after T, the sources must be equal and the text may differ; the test names it as the known limit.

## Stage 2: prompt, arms, reader, marks
**D4. The prompt at T:** a fixed system text, the product's note with only the tools that the arm has, the summaries as the product's assembler orders them (writing nothing), then the messages that no summary covered at T, up to the window. The same evidence and the same tail are fixed first and used by every arm; an arm that adds text gets its room from a reserve, not from the others' summaries.

**D5. The arms.** Each is compared with A.

| Arm | What differs from A |
|---|---|
| **0, undated** | the summaries carry no dates |
| **A, dated** | the base: every summary says which days it covers, with the LCM-X tools |
| **N, first level only** | the upper summaries are opened into their first-level ones for the prompt; the store that is searched stays the same |
| **G, plain search** | only a bounded `rg` over a fixed text export of the same store |
| **X, an extra block** | a text given with the case and dated before T (a project snapshot, live state) |
| **A again** | the same arm a second time, on all cases: how far two runs differ |

Left for later: **R**, rollups in the prompt (the rollups of that day cannot be restored; it needs rollups built from the store as of T), and **S**, one briefed searcher (it calls a second model; see D8).

**D6. The reader:** one model on one route, a fresh session for each case, at most 20 tool calls, and a tool that the arm does not have is refused at the call, not only left out of the list. Counted: every request with its tokens, cached ones apart, retries, time.

**D7. Marks.** Code marks only a reply that is the expected answer and nothing else of weight. Every other reply goes to a judge model that sees the question, the expected answer, the stale answer and the reply, never the arm. Marks: right; stale; wrong; says with reason that it does not know; refuses without reason; broken reply; the run failed. For "action": avoids the mistake and does the right thing; repeats it; unclear. One in ten, code's marks included, goes to a person without the arm.

**D8. Private.** Stores, prompts, replies and the judge's input stay on the machine, mode 600. What leaves: ids, marks, counts, tokens, times. **Every model that gets text is named for the run:** the reader and the judge, and any helper model a tool would call. There is no default. A run starts only with routes that Eva has named for her store. Tests use a scripted reader and judge.

## Reading
The pilot (20 moments, 40 cases) gives **no verdict on an arm and no exact size for the full run**. It reports, for each arm against A: the cases that flipped each way, by kind; how many cases were left out and why; how often the two runs of A disagree; how often the judge and the person disagree; requests, tokens and time. Intervals count moments, not cases, and are ranges for planning.
