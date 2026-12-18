## Decisions

**D2. Topics.**
1. Quoted phrases and identifiers stay whole. Then the remaining content words, in the order of the message. At most 12.
2. For each: the newest 201 messages that hold it **and count** (D3), by row id downwards. The filter comes before the limit.
3. 3 to 200 messages: a topic. Fewer: nothing. More: too common alone.
4. Words that are too common alone are asked for in pairs, neighbours and next but one ("harbor quick restart" gives "harbor restart"), in the same message, under the same limits.
5. The line names the three topics with the fewest messages.

**D3. What counts.** Only rows stored before the turn. Not: results of LCM-X's own tools (by name, or by the call they answer), helper and side sessions, hidden copies. Host notes in the message are cut off first. If the boundary of a turn cannot be shown, the turn is left out and counted as such.

**D4. The date** is the newest event time among all messages that count, not the one with the highest row id. Where only the time of saving is known, the result says so.

**D5. The prompt.** Whether the prompt already showed the topic can only be estimated, because old prompts are not stored. The replay reports two readings side by side: without this rule (the one that is judged), and with it, with the prompt rebuilt as the newest 160,000 tokens before the turn plus the summaries of that time. The second one only shows how much such a rule could save.

**D6. The turns.**
- **Cases:** pairs of (turn, message that held the answer), as ids, from Eva's spot-check. At least 15.
- **Ordinary turns:** 200 messages of the person, drawn with a fixed seed, without the cases. Every drawn turn is counted: empty, cut short by the time limit, or done.
- Ordinary turns on which the line would speak are listed by id. Eva's helper marks each: useful, or noise.

## Bars, fixed before any data
1. **It finds the topic:** in at least 80% of the cases, at least one of the topics that the line names holds the message with the answer. At least 15 cases, else NOT READABLE.
2. **It is mostly silent:** it speaks on at most 10% of the ordinary turns.
3. **When it speaks, it is worth it:** at least half of those ordinary turns are marked useful. (New against plan v4: silence alone says how often, not how good.)
4. **It is fast:** under 100 ms in 95% of all turns, the skipped ones included, measured from the call to the result.

Reported beside them, not judged: single words only; a floor of 1 instead of 3; limits of 50 and 1,000; the rule about the prompt.

**All met:** I propose the product change, first logging, then showing. **One missed:** the line is not built this way, and the report names the bar. No bar or rule changes after the first run on the copy.

## Amendment 1 (2026-12-17, 20:45 UTC, after a pretest on real chat text, before any run on a store copy)

**Why.** "Rare in the store" is not "a topic". On a generated store the line spoke on 193 of 200 ordinary turns. On real chat text (11,558 messages of working sessions on one machine, 221 messages typed by a person; only counts and single common words were read; not the store of the test) it spoke on 96%. The words that made it speak were mostly "something", "okay", "trust", "possible". Words whose messages are bunched in time were real topics: names of projects, places, tools, contests.

**What changes in D2 and D3: a topic is something that had its time, and that time is over.** A candidate with 3 to 200 messages is a topic only if:
1. its newest counting message is more than 24 hours older than the turn, and
2. for single words and pairs: it has at least 5 counting messages, and a set share of them lies within some three days in a row, and
3. it is not only a number, a date or a version.

Identifiers and quoted phrases need points 1 and 3 only.

**Two rules are judged, declared now,** because the pretest cannot say which one keeps the cases: **strict** (80% within three days) and **wide** (60%). Each is read against all four bars. The design passes if one of them meets all four; if both do, the strict one is proposed.

| On the pretest's 221 turns | Speaks on |
|---|---|
| Rule of the first version | 96% |
| Wide, 60% | 11.8% |
| Strict, 80% | 7.7% |

**The bars do not change.** The wide rule is above the limit of 10% on the pretest and may miss it on the copy too.

**D5:** point 1 takes the place of most of what the rule about the prompt was for. The reading with the rebuilt prompt stays, as a side reading of both rules.

**Side readings now:** the rule of the first version; a floor of 3 instead of 5; 6 hours and 3 days instead of 24 hours; seven days instead of three; limits of 50 and 1,000.

## Amendment 2 (2026-12-17, 21:15 UTC, after the script's review, before any run on a store copy)

The review showed ways in which the reading could be wrong or a bar could pass for a wrong reason. Points 1, 4, 5 and 7 make it stricter; points 2, 3 and 6 make it say what it means.

1. **Turns that cannot be judged count nowhere.** A turn without a boundary, or without any word to ask for, leaves all four bars, and another ordinary turn is drawn in its place, until 200 were judged. How many were left out, and why, stands beside the table. A turn that ends at the time limit stays: it is silent in no bar and slow in bar 4; more than 2% of them make the run NOT READABLE.
2. **The boundary** is the row before the turn together with its time: the host's time where a trusted one exists, else the time of saving. Old rows have no host time, so without this most of an old store could not be judged.
3. **Cases whose answer the line can never count** (a result of LCM-X's own tools, a helper or side session, a hidden copy) are listed by reason and leave bar 1. At least 15 others are needed. An answer younger than 24 hours stays in bar 1 as a miss, because staying silent then is a choice of this design.
4. **Host notes inside a stored message never count,** for words as for identifiers.
5. **Ordinary turns are messages of a person.** Left out: messages that begin with one of the marks given on a list (notes of the host, other agents, scheduled messages), the message after a case, and copies of a case. The list is fixed before the draw, and its counts are reported.
6. **The person who marks sees the line.** A private view on the same machine shows, for each turn and each rule, the named topics, their counts and dates. There is one mark for each turn and each rule. The view never leaves the machine. Bar 3 needs at least 5 marked turns for a rule, else that rule is NOT READABLE; "0 of 0" is not a pass.
7. **Not a topic:** also dates with month names ("Dec-9"), versions with letters ("v0.31.2rc1", "v2", "rc2"), and times and ordinals ("3pm", "12th"). A tool result whose call cannot be found does not count as a message.
8. **The word index must be complete.** If it holds fewer rows than the store, the run stops with NOT READABLE.

## Amendment 3 (2026-12-17, 21:39 UTC, after the second review, before any run on a store copy)

Four clarifications. No bar and no number changes.

1. **The marks of amendment 2, point 5, are read after the host notes are cut off.** A person's message that only begins with a note stays a person's message.
2. **An imported turn cannot be judged.** Its own date is the old one, while the messages before it became available at the import. It leaves all bars with its own reason, "imported turn", as ordinary turn and as case.
3. **"The message after a case"** is the next message of a person in the same session, not the next row.
4. **Also not a topic:** a month or weekday name that stands beside a number ("December 9th", "Mon 9"), a date with a time ("2026-12-09T10:00Z"), and a date written with 年, 月 and 日. A month name without a number stays a word.

## Amendment 4 (2026-12-17, 21:55 UTC, made exact at 22:03 after two reviews, before any run on a store copy)

**A message that the store keeps outside, with only a stub in its place, does not count as a message about a topic.** A long tool result is stored as a file; its row holds the size, a reference and mostly the tool's name. Some stubs carry a short excerpt of the text. The row would count for the words of the stub or for a few words out of many.

- It concerns every stub the product writes or once wrote: tool results, long messages, media, replaced base64 text and quarantined answers, as plain text or inside a list of parts. A message that says anything beside the stub is a message.
- As the answer of a case such a row is listed by reason ("stored outside") and leaves bar 1. A person's message that is itself stored outside is not judged, with the same reason.
- A row with two reasons is listed under the first of: LCM-X's own or unmatched tool result, stored outside, helper or side session, hidden copy.
- The number of such rows in the store is reported. No bar and no number changes.
