# LCM-X roadmap

This page says what comes next and when. The [vision](VISION.md) says what we are building and why. What you can install today is on the [releases page](https://github.com/electricsheephq/lcm-x/releases): the release marked **Latest** is the current one.

- **A date means "no later than".** A release ships as soon as its checks pass, so it can come earlier.
- **No date beats a lost message.** A release that newly loses a stored message does not ship.
- **When a date moves,** we say so on the issues it concerns.

This version was written on 26 December 2026, and "today" below means that day. The table with the releases is that of 29 December.

<a id="the-order-roadmap-v6"></a>

## The order

| Release | What you get | No later than |
|---|---|---|
| **v0.34.2** | Compactions in long chats with many large tool outputs lose less time. | shipped 24 December |
| **v0.34.3** | With a Codex sign-in, LCM-X makes its summaries again. A message sent with `hermes send` while the agent works is stored. | 31 December; the test version is out |
| **v0.35.0** | The agent finds what was said, and fewer chats stop compacting. Details below. | 14 January 2027; three test versions are out |
| **v0.36.0** | Features that are still switched off become the default or leave the code. Older stores get what new stores get in v0.35.0. | no date yet; we name it here when v0.35.0 ships |
| **After that** | The list further down. | no dates |

Everything before v0.34.2 is on the [releases page](https://github.com/electricsheephq/lcm-x/releases).

## What v0.35.0 is about

**1. The agent finds what was said.** All numbers here come from made-up chats.

- **Big histories.** With 650,000 stored messages, `lcm_recall` needed 6.5 to 8 seconds in v0.34.2 and often had to stop early. Now it finishes in 1.6 to 2.9 seconds. On a busy computer it can still take 7 to 9 ([#2748](https://github.com/electricsheephq/lcm-x/issues/2748), [#3003](https://github.com/electricsheephq/lcm-x/issues/3003)).
- **Old facts, without search by meaning.** 418 of 475 facts from old chats stand among the first eight hits, before 109. Hits without a date now say when they were stored ([#3893](https://github.com/electricsheephq/lcm-x/issues/3893)).
- **The current chat.** `lcm_grep` often found only the question itself, not the message it asked for. That message now stands on the page in 23 to 30 of 30 cases, before in 0 to 2 ([#3894](https://github.com/electricsheephq/lcm-x/issues/3894)).
- **Tool outputs.** `lcm_grep` also looks into large outputs that LCM-X keeps as files ([#3661](https://github.com/electricsheephq/lcm-x/issues/3661)).
- **Days, in stores that v0.35.0 creates.** A day ends at midnight in the time zone Hermes uses, no longer in UTC, and its summary is written from what was said on that day ([#3280](https://github.com/electricsheephq/lcm-x/issues/3280), [#3666](https://github.com/electricsheephq/lcm-x/issues/3666)). In a made-up month, replies that told something of another day fell from 51 to 18 of 132. A store that exists already stays as it is until v0.36.0.

**2. Fewer chats get stuck. Some wait less for compactions, but long chats still wait.**

- **Not in this release: no waiting at all.** LCM-X can write its summaries in the background, before a compaction needs them. In our tests of whole chats most compactions still had to wait with the default sizes (191 of 200), so v0.35.0 ships with this switched off. We decide again for v0.36.0.
- **Fewer chats stop compacting:** after `/handoff` or `/resume` ([#1250](https://github.com/electricsheephq/lcm-x/issues/1250)), after `/undo` or a Stop ([#3802](https://github.com/electricsheephq/lcm-x/issues/3802)), when a large tool result is stored twice ([#3761](https://github.com/electricsheephq/lcm-x/issues/3761)), and when messages were stored late ([#1162](https://github.com/electricsheephq/lcm-x/issues/1162)): of 201 made-up chats of that last kind 10 are still stuck after 25 compactions, without the repair 16.
- **After `/branch`,** the agent keeps what was said before the branch ([#3809](https://github.com/electricsheephq/lcm-x/issues/3809)).

**3. What we release is on for everybody.** v0.35.0 announces no feature that you have to switch on. A setting stays only as a way back. The features that earlier releases shipped switched off are decided one by one: each becomes the default or comes out, most of them in v0.36.0. A removed setting that still stands in your configuration is ignored with one line in the log, and no stored data is deleted for it.

## Every open P0 issue

P0 means: a message can be missing from LCM-X, or a chat cannot go on. On 19 December 19 issues had this mark; today it is 7.

| What you would notice | Today | Until then | Planned |
|---|---|---|---|
| With a Codex sign-in, LCM-X makes almost no summaries ([#1068](https://github.com/electricsheephq/lcm-x/issues/1068)) | repaired in our tests ([#3826](https://github.com/electricsheephq/lcm-x/pull/3826)), not yet tried against OpenAI's real server | `hermes config set compression.codex_responses_native false`, then restart Hermes | v0.34.3 |
| A message sent with `hermes send` while the agent works is missing once the chat is compacted ([#2116](https://github.com/electricsheephq/lcm-x/issues/2116)) | the usual case is repaired ([#3803](https://github.com/electricsheephq/lcm-x/pull/3803)); two messages sent in a row still wait for a restart | don't send into a chat while its agent works | v0.34.3; the rest has no date |
| A chat stops compacting after Hermes ended in the middle of a compaction, or after it moved from one messenger to another ([#1250](https://github.com/electricsheephq/lcm-x/issues/1250)) | most parts are repaired on `main` | `/new`; the old messages stay searchable | most of it in v0.35.0; the move between two messengers and the other forms on the release page have no date |
| A compaction stops at every step and frees nothing ([#1162](https://github.com/electricsheephq/lcm-x/issues/1162)) | part of these chats go on with `main` | `/new` | part in v0.35.0, the rest has no date |
| A summary is refused again and again ([#1555](https://github.com/electricsheephq/lcm-x/issues/1555)) | the causes we found are repaired, the last one in v0.35.0 ([#3781](https://github.com/electricsheephq/lcm-x/pull/3781)) | `/new` | open until a reported store compacts again |
| A question you cut off with `/new`, or with Stop and then `/new`, is missing from the search ([#3805](https://github.com/electricsheephq/lcm-x/issues/3805)) | in short chats, and in long ones soon after a compaction; tool results can be missing in longer chats too. Hermes keeps it; `/resume` and one new message bring the question back | wait for the answer before `/new` | no date; a draft is parked ([#3819](https://github.com/electricsheephq/lcm-x/pull/3819)) |
| A message that comes from outside into a quiet chat is missing if `/new` follows ([#2853](https://github.com/electricsheephq/lcm-x/issues/2853)) | not repaired | write one more message in that chat first | no date; same draft |

## After v0.35.0

These have an order but no dates. Each gets its date when the release before it ships.

1. **Your older store gets the same.** Days in your own time zone and day summaries from that day, for stores from before v0.35.0, without a wrong or missing day on the way ([#3280](https://github.com/electricsheephq/lcm-x/issues/3280), [#3666](https://github.com/electricsheephq/lcm-x/issues/3666)).
2. **"What did we do yesterday?" in one step,** and across all your chats ([#3165](https://github.com/electricsheephq/lcm-x/issues/3165)).
3. **The agent knows when to look.** It searches its memory before it guesses, and stays quiet when nothing is needed ([#1188](https://github.com/electricsheephq/lcm-x/issues/1188)).
4. **Other languages.** Search by meaning understands English only, and the word search is best in English and Cyrillic script ([#3892](https://github.com/electricsheephq/lcm-x/issues/3892)).
5. **Tool calls.** An opened message shows which command was run ([#2519](https://github.com/electricsheephq/lcm-x/issues/2519)).
6. **A fact that changed** shows its newest value and says that it changed ([#1590](https://github.com/electricsheephq/lcm-x/issues/1590), [#1191](https://github.com/electricsheephq/lcm-x/issues/1191)).
7. **Forget on request.** You can remove one stored memory ([#1171](https://github.com/electricsheephq/lcm-x/issues/1171)).
8. **More harnesses.** LCM-X for Claude Code is out ([claude-code-v1.0.0](https://github.com/electricsheephq/lcm-x/releases/tag/claude-code-v1.0.0)) and has its own releases. Later Grok Build ([#2226](https://github.com/electricsheephq/lcm-x/issues/2226)), recall for Codex ([#2227](https://github.com/electricsheephq/lcm-x/issues/2227)) and one memory for several of them ([#2228](https://github.com/electricsheephq/lcm-x/issues/2228)).

How the memory features are made to work together, change by change and with the number that decides each: [docs/memory-roadmap.md](docs/memory-roadmap.md).

## How a release works

- **Patches** ship when they are ready. A fix for a stuck chat or a missing message does not wait for other work.
- **A minor** is cut from `main` when its test passes. It does not wait for a feature that has not passed.
- **A feature is released when it is on by default** ([vision](VISION.md)). Until it is good enough for that, it waits as a draft pull request.
- **Every Hermes release with product code** is a release candidate first. The candidate runs on the reference agent, a real agent with a long history, before the release ships. LCM-X for Claude Code has its own gate in the release specification.
- **A test runs when the code it measures has changed.** The release notes list every test that did not run, and why.
- **Known faults** are in the release notes, with who is affected and what helps until the fix.
- **Pull requests from contributors** ship in the first release after they merge.
- The full rules are in the [release specification](bench/specs/RELEASE-READINESS-V1.md).

## How we know it works

| Promise | What we measure |
|---|---|
| Nothing is lost | 0 messages missing in every test and on the reference agent; copies are counted too |
| A long chat goes on | a chat of 30 and more compactions always gets back under its window |
| The features work together | one test of all of them on a default install, in a real session: does the agent find and use what it stored? |
| A new default is better | a paired test before it turns on: the same questions with the setting on and off |
| No waiting | the time a turn waits for a compaction; the goal is 5 seconds or less for nine out of ten |
| The right evidence | the public memory benchmarks in the [README](README.md), read by current models; a release that changes what they measure may not score significantly worse than the one before (a paired test against the previous release, row D4 of the [release spec](bench/specs/RELEASE-READINESS-V1.md)) |

## Older plans

The page of 19 December 2026 is [kept at its last version](https://github.com/electricsheephq/lcm-x/blob/a23c99e03edb86895d07bf28436273f76fc3bcb4/ROADMAP.md), and so is [roadmap v6](https://github.com/electricsheephq/lcm-x/blob/ef8b2309c1cf0a13c0dc3f556d13b01a761ad037/ROADMAP.md) of November 2026. Documents that cite a row or a line of the roadmap mean roadmap v6.
