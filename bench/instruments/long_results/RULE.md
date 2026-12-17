## Decisions
**D1. Inventory of the copy, by code:** tool results by form (in full, each kind of stub, the host's own note, "may be structured"), sizes, missing or mismatched files, and how many results were opened with `lcm_expand` at least once (by exact reference, with a successful answer). No count of repeated calls: the stored rows do not show when a stub replaced the result.

**D2. 60 cases are drawn** with a fixed seed: results over 12,000 characters whose file is there and which are not "may be structured", at most 6 from one session, without LCM-X's own tools, helper sessions and hidden copies. The person works through them in order, for at most one hour. The first five are timed and shown as a forecast.

**"May be structured"** (added 21:58 UTC, after a probe, before any data): the copy cannot always tell a structured result from a text that looks the same. A result counts as "may be structured" if its file carries the mark, or if its text is a JSON list of objects that all have a `type`, the form in which hosts store blocks. Every other text, other JSON included, is text. The inventory gives both numbers.

**D3. One fact for each case, marked before anything else is shown.** The view shows the person's request, the call with its arguments, the size, the last lines, and the full result to search in. The person copies the shortest passage that holds the decisive fact (at most 200 characters), or marks "no fact that matters" or "cannot say".

**D4. Where the fact still stands.** Code looks for the passage, with spaces and letter case evened out:

| Text | What it is |
|---|---|
| **S** | The stored summary that covers the call, if there is one |
| **B** | The agent's own words after this result and before the next tool result or message. Not counted if the fact already stood in the session before the call |
| **A** | Today's excerpt, 600 + 300 characters, by the product's function. It is what the writer could see, not proof that it did |
| **E** | Same length, other split: 200 + 700 |
| **L** | Longer: 400 + 1,600 |
| Side readings | 450 + 450; 800 + 3,200; 12,000 from the start |

S and B can say the same thing in other words. Where code does not find the passage there, the person sees that text and marks: says it, says it wrongly, does not say it.

**D5. Private:** the view, the passages and the texts stay on the machine, mode 600. Only ids, marks, counts and lengths leave; the output check of the exact-search rehearsal is used.

## How it is read, fixed before any data
All shares with their 95% interval (Wilson). Cases without a summary yet are counted apart.
1. **Survives:** S or B holds the fact, and the interval's lower end is at least 65% (40 of 50 does that). Then no work on stubs or excerpts.
2. **Often lost:** the upper end is at most 75% (31 of 50 does that). Anything between reads **OPEN**.
3. **A better excerpt:** E against A, and L against A, counted case by case, among ALL cases with a fact. Better if at least 10 points more and the exact paired test gives p below 0.025 for each of the two. Beside it: how many of the gains are cases that neither S nor B holds.

**What follows:** "often lost" and a better excerpt: I propose that excerpt for the summary writer's input, with its cost in tokens. Everything else: the numbers are reported and nothing is proposed. This test says nothing about the text of the stub; that has 512 characters and would need its own.
With fewer than 40 cases with a fact: NOT READABLE.

## Amendment 1 (2026-12-17, 22:38 UTC, after the script's review, before any run on a store copy)

The review showed that the reading could come out for a wrong reason. No limit and no number of the reading changes.

1. **Only results that a stored summary covers are drawn.** A result that no summary covers yet is still whole in the prompt or waits for one; it says nothing about what survives. How many long results are not covered is reported by the inventory. If a draw finds fewer than 40, the test is NOT READABLE.
2. **B, the agent's own words,** begin after the last result of the same answer of the agent and end before the next result of another answer or the next message of a person. An answer can call several tools at once, and the agent can speak only when all results are there.
3. **The passage must point to one fact.** It has at least 8 characters, and it stands at most three times in the full result; otherwise the script asks for a longer one ("7 failed", not "7"). In a text it counts only as whole words.
4. **A passage can have several lines.** The person ends it with an empty line, sees it again and confirms it. The last case can be corrected.
5. **S is every stored first-level summary that covers the result itself,** not only its call. One that holds the fact is enough.

## Amendment 2 (2026-12-17, 23:08 UTC, after the second review, before any run on a store copy)

1. **The passage must be news.** A passage that also stands in the arguments of the call or in the person's request is refused: "I searched for X" would otherwise count as if the result had survived. The person marks what only the result says, for example the place or the number beside X.
2. **A line that stands more than three times** cannot be the passage. The script says how often it stands and asks for a longer one, or for `:unknown`. How many cases end there for this reason is reported.

No limit and no number of the reading changes.

## Amendment 3 (2026-12-17, 23:24 UTC, after the third review, before any run on a store copy)

Three reviews found ways in which a passage found by code was not the fact kept: the words of a search, a negation, a request from some turns before. So code no longer decides this alone.

1. **The person confirms every find in S and B.** Where code finds the passage in a summary or in the agent's words, the person sees the sentence around it and marks: says it, says it wrongly, does not say it. Only "says it" counts. The excerpts A, E and L are cut from the result itself; there the find by code counts as before.
2. **News means new in the session.** A passage that stood anywhere in the session before the result, in a message or in the arguments of a call, is refused.

No limit and no number of the reading changes. The person's time grows by a short yes or no for each find.
