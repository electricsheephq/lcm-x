# LCM-X roadmap

This page says what comes next and when. The [vision](VISION.md) says what we are building and why. What you can install today is on the [releases page](https://github.com/electricsheephq/lcm-x/releases): the release marked **Latest** is the current one.

- **A date means "no later than".** A release ships as soon as its checks pass, so it can come earlier.
- **No date beats a lost message.** A release that newly loses a stored message does not ship.
- **When a date moves,** we say so on the issues it concerns.

This version was written on 31 December 2026 and last changed on 1 January 2027. It replaces the one of 19 December. All figures come from made-up chats, the replayed ones included.

<a id="the-order-roadmap-v6"></a>

## The order

| Release | What you get | No later than |
|---|---|---|
| **v0.34.3** | LCM-X writes its summaries also with a Codex sign-in. A message sent with `hermes send` while the agent works is stored in most cases. Summaries with certain words are no longer emptied by Hermes. | [shipped 30 December](https://github.com/electricsheephq/lcm-x/releases/tag/v0.34.3), the current release |
| **v0.35.0** | Long chats go on compacting in many more cases. Search finds more, and faster. Far fewer pictures are stored twice. In new stores a day is your own day. | **14 January 2027**; its third test version is [out](https://github.com/electricsheephq/lcm-x/releases/tag/v0.35.0-rc3) |
| **v0.36.0** | Much less waiting. In chat apps, a question cut off by `/new`, Stop or a crash is found again in nearly all cases. Summaries say from when things are. Yesterday across your chats. | **31 January 2027** |
| **v0.37.0** | Tags: the agent marks a message worth keeping, and finds it again by its mark ([#4008](https://github.com/electricsheephq/lcm-x/issues/4008)). | expected in the second half of February 2027 |
| **After that** | The list further down. | no dates |

A ready fix for a lost message or a stuck chat waits for none of these; it ships as a fix release.

## v0.35.0

Its [third test version](https://github.com/electricsheephq/lcm-x/releases/tag/v0.35.0-rc3) lists every change. Three checks are left before it is final: how long people wait and which facts stay with a real summary model, how well a model answers from the memory, and a run on a live agent.

The three time features that the last roadmap planned as defaults for v0.35.0 come in two steps:

| Feature | v0.35.0 | v0.36.0 |
|---|---|---|
| A day is your own day ([#3280](https://github.com/electricsheephq/lcm-x/issues/3280)) | in new stores | in every store ([#4050](https://github.com/electricsheephq/lcm-x/pull/4050)) |
| A day's text is written from that day ([#3666](https://github.com/electricsheephq/lcm-x/issues/3666)) | in new stores | the same, and each message counts for the day on which it was sent ([#3988](https://github.com/electricsheephq/lcm-x/pull/3988)) |
| Summaries say from when things are | still a setting | on by default, in new summaries ([#4094](https://github.com/electricsheephq/lcm-x/pull/4094)) |

Old summaries keep their text. An old "today" in one of them can still read like now ([#3663](https://github.com/electricsheephq/lcm-x/issues/3663)); there is no date for that.

## v0.36.0

Nearly all of it is on `main`.

**Less waiting at a compaction**

- LCM-X prepares summaries between your turns ([#4059](https://github.com/electricsheephq/lcm-x/pull/4059)) and, with hosted models, also while the agent answers ([#4085](https://github.com/electricsheephq/lcm-x/pull/4085)). In 146 replayed chats the waiting fell from 20.0 to 6.5 hours in all, for 20 percent more text to the summary model. It stays off by default if a summary model is local or its address is unknown, or if Hermes allows only one compression at a time.
- With long instructions and many tools, a chat is no longer shortened after nearly every message ([#4087](https://github.com/electricsheephq/lcm-x/pull/4087)): in one of our tests 14 times instead of 89 in 100 turns. People don't wait less in all in such chats yet ([#4098](https://github.com/electricsheephq/lcm-x/issues/4098)).

**Fewer messages missing**

- A question whose turn was cut by `/new`, Stop or a crash is found again when the next chat begins ([#4082](https://github.com/electricsheephq/lcm-x/pull/4082)). This works in chat apps. Four rare cases stay open ([#4092](https://github.com/electricsheephq/lcm-x/issues/4092)). In the terminal and in Hermes Desktop we can't do it, because Hermes doesn't tell us there which conversation a session belongs to (checked in the code of 1.0.8, 1.1.0 and 1.1.2).
- After a compaction that ran out of time, messages without a summary stay in view while they fit ([#4096](https://github.com/electricsheephq/lcm-x/pull/4096)).
- A tool call after `/undo` is stored even if its number was used before ([#4090](https://github.com/electricsheephq/lcm-x/pull/4090)). Not yet in very long chats, above about 10,000 stored messages or 15 MB, where the earlier call was stored without Hermes' message id, and in rare forms, for example after a second `/undo`; the conditions are on [#3965](https://github.com/electricsheephq/lcm-x/issues/3965).
- In a very large store, the first messages after a start no longer wait for a check that LCM-X makes of its own search index ([#4120](https://github.com/electricsheephq/lcm-x/pull/4120)).

**Days and dates**

- "What did we do yesterday?" also brings your other chats at the same computer, and in a messenger the earlier sessions of the same chat ([#3983](https://github.com/electricsheephq/lcm-x/pull/3983), [#3990](https://github.com/electricsheephq/lcm-x/pull/3990)).
- New summaries say the day of what they tell, unless they are only a copy of the words, for example of a very short piece ([#4094](https://github.com/electricsheephq/lcm-x/pull/4094)). Where there is room, a short line at the end says which messages the summary covers ([#4105](https://github.com/electricsheephq/lcm-x/pull/4105)). Both are the default; a prompt version that you have chosen yourself can go without the days.

**What goes out.** What we release is on for everybody, or it isn't in the product ([vision](VISION.md#principles)). So 26 features that were switched off leave with v0.36.0; the [memory page](docs/memory-roadmap.md) names them. A few switches stay, because they are your choice: a paid search service and filters for private text. A removed setting in your configuration is ignored, and no stored data is deleted for it.

**Before it ships:** the full test suite on every supported Hermes version (on 1 January `main` passed it on Hermes 1.1.2, too), the test of all memory features together, a test version, and a run on a live agent.

## Every open P0 issue

P0 means: a message can be lost, or a chat cannot go on. On 31 December, 7 issues are open with this mark; on 19 December it was 19. Some of the others were closed, and some were looked at again and now have a lower mark. An issue stays open until a final release has its repair.

| What you would notice | Issue | What helps today | Planned |
|---|---|---|---|
| A question is missing from the store after `/new`, Stop or a crash | [#3805](https://github.com/electricsheephq/lcm-x/issues/3805) | wait for the answer before `/new`; after Stop or a crash, write one more message in the same chat first | v0.36.0 |
| A message that comes from outside into a quiet chat (a job, a webhook) is missing if `/new` follows | [#2853](https://github.com/electricsheephq/lcm-x/issues/2853) | write one more message there before `/new` | no date yet |
| A message sent with `hermes send` while the agent works is missing | [#2116](https://github.com/electricsheephq/lcm-x/issues/2116) | v0.34.3 stores it in most cases; not if `/new` comes first, or if two come directly after each other | more cases with v0.35.0 |
| With a Codex sign-in, LCM-X makes almost no summaries | [#1068](https://github.com/electricsheephq/lcm-x/issues/1068) | v0.34.3; you don't have to set anything | repaired; tested only with a stand-in for OpenAI's server so far |
| A compaction is refused because a large tool result was stored twice | [#1250](https://github.com/electricsheephq/lcm-x/issues/1250) | the next compaction usually goes on; `/new` | v0.35.0 |
| Compaction stops at every step and frees nothing | [#1162](https://github.com/electricsheephq/lcm-x/issues/1162) | `/new` | v0.35.0 for most of these chats |
| A summary is refused again and again | [#1555](https://github.com/electricsheephq/lcm-x/issues/1555) | update; the causes we know are repaired since v0.32.1 | open until the people who reported it confirm |

Older reports whose update we promised: [#1674](https://github.com/electricsheephq/lcm-x/issues/1674) (old messages are stored again) and [#3006](https://github.com/electricsheephq/lcm-x/issues/3006) (a chat stops after an interrupted compaction) get theirs by 16 January 2027.

## After v0.36.0

Tags come first, with v0.37.0. The agent sets a tag on a message with a tool call, can take it back, and searches by it in all chats. The message itself is not touched. Tags that change what a summary says come later, after a test. Before it is built to the end, a count on made-up months has to show by the middle of February that tags bring back what a search alone doesn't.

Then in this order, without dates. Each gets its date when the release before it ships. How the memory features are made to work together, and the number that decides each, is on the [memory page](docs/memory-roadmap.md).

1. **The search brings the right message.** The goal is that the agent has what it needs, without you telling it to look. The first way we tried, evidence put in front of the agent before it answers, didn't work: for 80 messages that needed an older fact, the right one stood in the usual evidence 0 times. It is out ([#4089](https://github.com/electricsheephq/lcm-x/pull/4089)). Today's agent mostly looks by itself; where the answer was still wrong, the search hadn't brought the message. So the search comes first ([#1188](https://github.com/electricsheephq/lcm-x/issues/1188), [#950](https://github.com/electricsheephq/lcm-x/issues/950), [#1607](https://github.com/electricsheephq/lcm-x/issues/1607)).
2. **Fewer copies, fewer gaps.** A tool result without a name ([#2886](https://github.com/electricsheephq/lcm-x/issues/2886)), a question that the provider refuses ([#3823](https://github.com/electricsheephq/lcm-x/issues/3823)).
3. **Plans.** "What do I have on Thursday?" asks for what was agreed, not for what was said that day. Once the plan is out of view, the agent finds it too rarely.
4. **History by day, week, month and year, finished.** You choose the model that writes these texts and the size of each level, a very long day is written in parts, and a year level follows.
5. **Install and forget.** Every feature reports its state and repairs itself. A page shows you what your agent remembers ([#3662](https://github.com/electricsheephq/lcm-x/issues/3662)). Stored tool outputs are searchable like any other text ([#3271](https://github.com/electricsheephq/lcm-x/issues/3271)).
6. **Forget on request.** You can remove one stored memory ([#1171](https://github.com/electricsheephq/lcm-x/issues/1171)).
7. **LCM-X in Hermes' own memory slot** ([#2017](https://github.com/electricsheephq/lcm-x/issues/2017)). A small version, if a first measurement says that it helps.
8. **More programs.** LCM-X for Claude Code is out ([claude-code-v1.0.0](https://github.com/electricsheephq/lcm-x/releases/tag/claude-code-v1.0.0)) and has its own releases. Next are Grok Build ([#2226](https://github.com/electricsheephq/lcm-x/issues/2226)) and recall for Codex ([#2227](https://github.com/electricsheephq/lcm-x/issues/2227)), then one memory for several programs ([#2228](https://github.com/electricsheephq/lcm-x/issues/2228); the opt-in cloud copy comes first, [design](docs/cloud-capture-step1.md)).

**Changed since the last roadmap:**

- **A text for a day or a week after every turn** is no longer planned. These texts are built after compactions and in the background.
- **A mark on facts that have changed** isn't planned for now. It could have repaired at most 6 of 80 answers ([#1590](https://github.com/electricsheephq/lcm-x/issues/1590)).
- **The two drafts for stuck and interrupted compactions** ([#3665](https://github.com/electricsheephq/lcm-x/pull/3665), [#3532](https://github.com/electricsheephq/lcm-x/pull/3532)) are on hold. v0.35.0 frees many of these chats in other ways ([#3865](https://github.com/electricsheephq/lcm-x/pull/3865), [#3992](https://github.com/electricsheephq/lcm-x/pull/3992)). By 16 January we say on [#3006](https://github.com/electricsheephq/lcm-x/issues/3006) what is still needed.

## How a release works

- **Fixes** ship when they are ready. A fix for a lost message or a stuck chat does not wait for other work.
- **A minor** is cut from `main` when its checks pass. We aim for one about every two weeks.
- **A feature is released when it is on by default** ([vision](VISION.md)). Until it is good enough for that, it waits as a draft pull request. A switch may stay as the way back.
- **Every Hermes release with new product code** is a test version first, and that version runs on a live agent before the final one ships. LCM-X for Claude Code has its own rules in the release specification.
- **A test runs when the code it measures has changed.** The release notes list every test that did not run, and why.
- **Known faults** are in the release notes, with who is affected and what helps until the fix.
- **Pull requests from contributors** ship in the first release after they merge.
- The full rules are in the [release specification](bench/specs/RELEASE-READINESS-V1.md).

## How we know it works

| Promise | What we measure |
|---|---|
| Nothing is lost | 0 messages missing in every test and on the live agent; copies are counted too |
| A long chat goes on | a chat of 30 and more compactions always gets back under its window |
| The features work together | one test of all of them on a default install, on a real Hermes: do the agent's tools bring what was stored, with the right day? |
| A new default is better | a paired test before it turns on: the same questions with the setting on and off |
| No waiting | the time a turn waits for a compaction; the goal is 5 seconds or less for nine out of ten |
| The right evidence | the public memory benchmarks in the [README](README.md), read by current models; a release that changes what they measure may not score significantly worse than the one before (a paired test against the previous release, row D4 of the [release spec](bench/specs/RELEASE-READINESS-V1.md)) |

**What we can't say yet:** how many more questions about the past an agent answers right with LCM-X than with Hermes alone. The test we have is too small to prove a difference, and a larger one has no date.

## Older plans

The roadmap of [19 December 2026](https://github.com/electricsheephq/lcm-x/blob/08f992205dbeb3b9c6cef8db3905b1b03bf00e3b/ROADMAP.md) and roadmap v6 of [November 2026](https://github.com/electricsheephq/lcm-x/blob/ef8b2309c1cf0a13c0dc3f556d13b01a761ad037/ROADMAP.md) are kept at their last versions. Documents that cite a row or a line of the roadmap mean the version of their time.
