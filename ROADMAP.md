# LCM-X roadmap

This page says what comes next and when. The [vision](VISION.md) says what we are building and why. What you can install today is on the [releases page](https://github.com/electricsheephq/lcm-x/releases): the release marked **Latest** is the current one.

- **A date means "no later than".** A release ships as soon as its checks pass, so it can come earlier.
- **No date beats a lost message.** A release that newly loses a stored message does not ship.
- **When a date moves,** we say so on the issues it concerns.

This version was written on 19 December 2026, and every "Today" below is the state on that day. It replaces the roadmap of November. It gives fewer dates than the old one: where no change is built and in review, it says "no date yet" instead of a guess.

<a id="the-order-roadmap-v6"></a>

## The order

| Release | What you get | No later than |
|---|---|---|
| **v0.32.0** | Recall within a time window. `lcm_recent` day by day. Dates from a message's own time. Cloud embeddings that set themselves up and catch up. | shipped 14 December |
| **v0.32.1** | Fixes. Three ways in which a chat could stop compacting are gone. A long chat that fell behind catches up in fewer compactions. Messages are no longer stored twice when Hermes loads a chat anew. `/compress` works in every chat. Two ways in which a store could be damaged are closed. A request that is too large no longer ends the chat. | shipped 15 December |
| **v0.33.0** | Needs Hermes 1.0.3 or newer. Each profile's store is guarded against other profiles, and the store is harder to damage while Hermes runs. Day, week and month summaries (rollups) work in very long sessions. `/lcm map` shows what fills the model's context (the `/lcm` commands need `LCM_ENABLE_SLASH_COMMAND=true`). | shipped 18 December |
| **v0.33.1** | Three features that you can turn on: days in your own time zone, a dated line on older summaries, and day rollups written from that day's own summaries. Cloud restore finds the Hermes home the way Hermes does. | shipped 19 December |
| **Fix releases** | Fixes for long chats, one at a time, each as soon as it passes its tests. The order is under "What does not wait for it" below. | no dates |
| **v0.34.0** | Time features, ready to be on for everyone. A day in your own time zone, dates on summaries, and a day's rollup written from that day are settings today. v0.34.0 closes their known gaps. Each becomes the default only when its own test passes. | no date yet; we name its date here by 2027-01-08 |
| **After v0.34.0** | The list further down: rollups finished, recall that brings the evidence, less waiting, and more. | no dates |

## What v0.34.0 is about

v0.32.0 to v0.33.1 gave LCM-X a sense of time: recall within a time window, history by day, week and month, and dates on summaries. Most of it is still behind settings. v0.34.0 is about making these pieces work together and turning them on for everyone, one at a time, each after its own test.

**1. A day is your day.** By default LCM-X counts days in UTC, so for many users "yesterday" starts and ends at the wrong hour. In v0.33.1, `LCM_LOCAL_DAYS=true` makes a day a day in your own time zone in `lcm_recent`, in the rollups and in the search tools ([#3280](https://github.com/electricsheephq/lcm-x/issues/3280)). The zone is `LCM_SUMMARY_TIME_ZONE`, and it is UTC until you set it: turned on for everyone, local days still change nothing for a user who has set no zone. Open before it can be the default, with no change yet: `lcm_recent` lists only three messages of a busy day that has no summary yet ([#3688](https://github.com/electricsheephq/lcm-x/issues/3688)), and a search across several stores reads a plain date with each store's own settings ([#3692](https://github.com/electricsheephq/lcm-x/issues/3692)).

**2. Summaries say when they are from.** Without a date line, an old "today" at the top of the prompt can read like now ([#3663](https://github.com/electricsheephq/lcm-x/issues/3663)). Two settings add the line, and both are off by default: `LCM_SUMMARY_COVERAGE_LINE` for new summaries, since v0.33.0, and `LCM_SUMMARY_COVERAGE_LINE_LEGACY` for older ones, in v0.33.1. The second makes no model call and changes no stored summary. Open before it can be the default: after going back to v0.33.0 with the line on, the messages around such a summary can be stored a second time. Nothing is lost, but the way back has to be clean first.

**3. A day's rollup is written from that day.** Older day rollups were written from merged summaries that span several days ([#3666](https://github.com/electricsheephq/lcm-x/issues/3666)). In v0.33.1, `LCM_ROLLUP_FROM_FIRST_LEVEL=true` writes a day from the first summaries of that day, a week from its days and a month from its weeks. Open before it can be the default: whether answers get better is not shown yet, and a test with a real summary model decides; and on a store that already has rollups, a week waits until you rebuild its old days by hand (`/lcm rollups rebuild day <date>`, with `LCM_ENABLE_SLASH_COMMAND=true`). On the old path a rollup that keeps failing is tried again without end ([#3684](https://github.com/electricsheephq/lcm-x/issues/3684)); that has no change and no release yet.

**4. On for everyone, one at a time.** Each setting becomes the default in its own change, after a paired test with the setting on and off. A setting that does not pass stays a setting, and v0.34.0 ships without that change.

**Why it has no date yet.** On 19 December the only change merged for v0.34.0 is the cover note for a very large backlog ([#3081](https://github.com/electricsheephq/lcm-x/issues/3081)), off by default (`LCM_COVER_NOTES_ENABLED`). The design work for these features is taken up by a test that decides what comes after them: which memory set-up answers best (see "How we know it works"). We name its date on this page by 8 January 2027.

**What does not wait for it.** A fix for a stuck or oversized chat ships as a fix release as soon as it passes its tests. None has a date. The order:

1. **A recovery that can come back empty** ([#3072](https://github.com/electricsheephq/lcm-x/issues/3072), [#3719](https://github.com/electricsheephq/lcm-x/issues/3719)). With `LCM_RESERVE_TOKENS_FLOOR` or `LCM_MAX_ASSEMBLY_TOKENS` set, a recovery on a chat far over its window can return nothing, and the chat gets "Prompt is too long" until a later recovery succeeds. Being built; it ships in the next fix release.
2. **A stuck chat finds its way on** ([#3202](https://github.com/electricsheephq/lcm-x/issues/3202), [#3211](https://github.com/electricsheephq/lcm-x/issues/3211)). Built as a draft ([#3665](https://github.com/electricsheephq/lcm-x/pull/3665)). It frees the stuck test chats that we built from users' reports, but in a longer test a few other chats did worse than today, and we had decided beforehand that none may. It ships when none does.
3. **An interrupted compaction continues where it stopped** ([#3006](https://github.com/electricsheephq/lcm-x/issues/3006)). Built as a draft ([#3532](https://github.com/electricsheephq/lcm-x/pull/3532)). It waits for a check of three chat shapes.

Three things that earlier updates on the issues planned for the releases after v0.32.0 are in none of them, and are not promised for v0.34.0 either: items 2 and 3 above, and summaries prepared in the background by default (item 3 of "After v0.34.0").

## Every open P0 issue

P0 means: a message can be lost, or a chat cannot go on. On 19 December, 19 issues are open with this mark. Each row names its issues, what is true today and what is planned. "No release yet" means that no change for it is built and reviewed, so we name no release.

| What you would notice | Issues | Today (19 December) | Planned |
|---|---|---|---|
| A chat stops compacting after you write the same text twice | [#1555](https://github.com/electricsheephq/lcm-x/issues/1555) | the change for it shipped in v0.32.1 ([#3530](https://github.com/electricsheephq/lcm-x/pull/3530)); a new report of 18 December came from v0.31.2, which does not have it | nothing more; it stays open until a store that showed the refusal compacts on v0.32.1 or newer |
| A long chat stops compacting because messages that a summary already covers stand in the way | [#3211](https://github.com/electricsheephq/lcm-x/issues/3211) | since v0.32.1 `/lcm status` shows it from the first refused pass, and the reset says which cases it covers; the repair for the case in [#3202](https://github.com/electricsheephq/lcm-x/issues/3202) is a draft ([#3665](https://github.com/electricsheephq/lcm-x/pull/3665)): it frees all 21 stuck test chats, except on a store that holds an old second copy of some messages, but in a longer test with a slow summary model 3 of 54 and 6 of 54 chats did worse than today; until then `/lcm doctor repair stuck-window apply` (with `LCM_ENABLE_SLASH_COMMAND=true`), or `/new` | no release yet; a fix release when no test chat does worse |
| A chat that is already stuck on a summary of hidden messages cannot be repaired in place | [#1141](https://github.com/electricsheephq/lcm-x/issues/1141) | no change has shipped; the repair waits for the read side of the ingest ledger ([#2055](https://github.com/electricsheephq/lcm-x/issues/2055)), whose design refresh, planned for 8 January 2027, moves and has no new date yet; until then `/new` | no release yet |
| Compaction stops on every pass with "leaf would end before an unresolved retained occurrence" | [#1162](https://github.com/electricsheephq/lcm-x/issues/1162) | three changes for it shipped in v0.32.1 ([#3509](https://github.com/electricsheephq/lcm-x/pull/3509), [#3530](https://github.com/electricsheephq/lcm-x/pull/3530), [#3542](https://github.com/electricsheephq/lcm-x/pull/3542)); we ask whether it still happens on v0.32.1 or newer | nothing more; without a new report by 8 January 2027 we close it as done in v0.32.1 |
| A chat stops compacting after Hermes refused a compaction or one was interrupted | [#3006](https://github.com/electricsheephq/lcm-x/issues/3006) | one part shipped in v0.32.1: after a refused pass, compaction no longer pays for a summary that it usually cannot save, and takes in the next stored messages instead ([#3542](https://github.com/electricsheephq/lcm-x/pull/3542)); the change that continues from the saved summary by message id is a draft ([#3532](https://github.com/electricsheephq/lcm-x/pull/3532)) and waits for a check of three chat shapes | no release yet; next update on the issue by 16 January 2027 |
| A refused compaction is not undone when Hermes crashes, or when the store is busy at shutdown | [#3001](https://github.com/electricsheephq/lcm-x/issues/3001) | a clean shutdown is safe since v0.30.1; the two other cases have no change | no release yet; waits for the design page below |
| A forced compaction takes a tool call and its result out of view without a summary | [#2890](https://github.com/electricsheephq/lcm-x/issues/2890) | seen in tests only; both stay stored and searchable; a draft ([#2921](https://github.com/electricsheephq/lcm-x/pull/2921)) is parked | no release yet; waits for the design page below |
| A compaction returns a longer list than it got, and Hermes then salvages tool outputs or refuses the pass | [#2982](https://github.com/electricsheephq/lcm-x/issues/2982) | no change; the design comes first | no release yet; waits for the design page below |
| A long chat stays at its size for many compactions | [#3081](https://github.com/electricsheephq/lcm-x/issues/3081) | step one shipped in v0.32.1: a compaction summarises a larger block of stored messages at once, up to 80,000 tokens; step two, a cover note for a hidden backlog above 80,000 tokens (at the default leaf size, with a context window of 200,000 tokens or more), is built and merged, off by default (`LCM_COVER_NOTES_ENABLED`); until it ships, [`/compress` several times](https://github.com/electricsheephq/lcm-x/issues/3081#issuecomment-7671004764), or `/new` | v0.34.0 |
| A summary gets far more text than planned | [#2869](https://github.com/electricsheephq/lcm-x/issues/2869) | since v0.32.1 a pass over messages that only the store holds takes more at once on purpose, when the summary model is fast enough; a hard ceiling for the whole input is still open, with two drafts ([#2960](https://github.com/electricsheephq/lcm-x/pull/2960), [#3569](https://github.com/electricsheephq/lcm-x/pull/3569)) | no release yet |
| Two windows on one chat block each other | [#1250](https://github.com/electricsheephq/lcm-x/issues/1250) | on the reporter's store, a copy run on v0.31.4 and live use of v0.32.0 showed no refused pass and no older message left without a summary; the rule for taking over from an idle window is not written ([#3238](https://github.com/electricsheephq/lcm-x/issues/3238)) | we close it when one of the two reported chats compacts on that store with the same result; the take-over rule has no date |
| Old messages are stored again | [#1674](https://github.com/electricsheephq/lcm-x/issues/1674), [#2781](https://github.com/electricsheephq/lcm-x/issues/2781), [#2818](https://github.com/electricsheephq/lcm-x/issues/2818), [#2886](https://github.com/electricsheephq/lcm-x/issues/2886) | v0.32.1 stops new copies when Hermes gives its messages ids, at the default setting ([#3555](https://github.com/electricsheephq/lcm-x/pull/3555)); copies stored before stay, and a search can show them twice; still open: a message that Hermes adds a note to ([#3674](https://github.com/electricsheephq/lcm-x/issues/3674)) | [#2781](https://github.com/electricsheephq/lcm-x/issues/2781), [#2818](https://github.com/electricsheephq/lcm-x/issues/2818) and [#2886](https://github.com/electricsheephq/lcm-x/issues/2886) stay open until an affected store shows the result on v0.32.1 or newer; [#1674](https://github.com/electricsheephq/lcm-x/issues/1674) needs one change to how messages are recognised, its design is not finished, and it has no release yet; next update on it by 16 January 2027 |
| A compaction runs at the start of a turn although nothing has changed | [#1880](https://github.com/electricsheephq/lcm-x/issues/1880) | a pass that does no work returns the chat unchanged since v0.30.1; no change for the pass itself is written; preparing summaries in the background, which takes summary work out of the turn, is still off by default (`LCM_BACKGROUND_LEAF_PREP_ENABLED`) | no release yet |
| A compaction rewrites the prompt cache without making the prompt smaller | [#2854](https://github.com/electricsheephq/lcm-x/issues/2854) | what v0.30.1 shipped still holds; two parts are open with no change written: a pass that only trims, and compactions that are not timed for a cache that is already cold | no release yet |
| After a compaction, Hermes replaces LCM-X's summary at the end of the turn: it leaves the live chat, and the prompt cache breaks | [#3126](https://github.com/electricsheephq/lcm-x/issues/3126) | nothing stored is lost, and `lcm_grep` and `lcm_expand` still reach the summary; it waits on whether host message ids become the default, or on a change in Hermes; a draft ([#924](https://github.com/electricsheephq/lcm-x/pull/924)) is open | no release yet |
| One compaction step runs far past its time limit | [#2924](https://github.com/electricsheephq/lcm-x/issues/2924) | two changes shipped in v0.31.0 and a related one in v0.32.1 ([#3383](https://github.com/electricsheephq/lcm-x/pull/3383)); the reading on the reference agent that we promised is not posted yet; the change that yields after ingest is a draft ([#2928](https://github.com/electricsheephq/lcm-x/pull/2928)) | no release yet |

**The design page that four rows wait on.** [#2890](https://github.com/electricsheephq/lcm-x/issues/2890), [#2982](https://github.com/electricsheephq/lcm-x/issues/2982), [#3001](https://github.com/electricsheephq/lcm-x/issues/3001) and [#3006](https://github.com/electricsheephq/lcm-x/issues/3006) need one design: after a refused compaction, LCM-X falls back to the last state that Hermes really adopted ([#3054](https://github.com/electricsheephq/lcm-x/issues/3054)). Its date, 18 December, has passed, and it is not written. It gets no new date today. Its place is after the stuck-chat repair ([#3665](https://github.com/electricsheephq/lcm-x/pull/3665)) and the draft [#3532](https://github.com/electricsheephq/lcm-x/pull/3532) are settled, because they decide how much of [#3006](https://github.com/electricsheephq/lcm-x/issues/3006) is left for it. We say at each issue's next update (8 January 2027; 16 January for [#3006](https://github.com/electricsheephq/lcm-x/issues/3006)) whether it has a date then.

No longer in this table: [#1085](https://github.com/electricsheephq/lcm-x/issues/1085), [#2815](https://github.com/electricsheephq/lcm-x/issues/2815), [#2910](https://github.com/electricsheephq/lcm-x/issues/2910) and [#3466](https://github.com/electricsheephq/lcm-x/issues/3466) were closed between 14 and 18 December, with v0.32.0 and v0.32.1.

## After v0.34.0

These have an order but no dates. Each gets its date when the release before it ships.

1. **History by day, week, month and year, finished.** You choose the model that writes rollups and the size of each level. A day that is too large for one call is built in parts. Each level gets its own prompt. The reading tool returns a whole day's page. Then one rollup is built after each turn by default, and a year level follows. Each step starts behind a setting.
2. **Recall that brings the evidence.** The agent gets what it needs before it has to search ([#1188](https://github.com/electricsheephq/lcm-x/issues/1188), [#1607](https://github.com/electricsheephq/lcm-x/issues/1607)). A fact that changed shows its newest value and says that it changed ([#1590](https://github.com/electricsheephq/lcm-x/issues/1590), [#1191](https://github.com/electricsheephq/lcm-x/issues/1191)). Exact text hits are no longer outvoted by similar ones ([#950](https://github.com/electricsheephq/lcm-x/issues/950)), and a slow exact search gets a second try ([#2951](https://github.com/electricsheephq/lcm-x/issues/2951)). The memory test below decides which of these comes first.
3. **Less waiting.** Summaries are prepared in the background between your turns, on by default. It is built and still off. It becomes the default only after its own comparison runs pass and its open conditions are met ([#1409](https://github.com/electricsheephq/lcm-x/issues/1409)).
4. **Install and forget.** One step sets up search by meaning, and every feature that is on by default reports its state and repairs itself. `/lcm map` gets its second part ([#3662](https://github.com/electricsheephq/lcm-x/issues/3662)). Stored tool outputs are searchable like any other text ([#3271](https://github.com/electricsheephq/lcm-x/issues/3271)).
5. **Forget on request.** You can remove one stored memory ([#1171](https://github.com/electricsheephq/lcm-x/issues/1171)).
6. **More harnesses.** LCM-X for Claude Code is out ([claude-code-v1.0.0](https://github.com/electricsheephq/lcm-x/releases/tag/claude-code-v1.0.0)) and has its own releases. Next are Grok Build ([#2226](https://github.com/electricsheephq/lcm-x/issues/2226)) and recall for Codex ([#2227](https://github.com/electricsheephq/lcm-x/issues/2227)).
7. **One memory for several harnesses** ([#2228](https://github.com/electricsheephq/lcm-x/issues/2228)). The opt-in cloud copy of Claude Code sessions comes first ([design](docs/cloud-capture-step1.md)).

## How a release works

- **Patches** ship when they are ready. A fix for a lost message or a stuck chat does not wait for other work.
- **A minor** comes about every two weeks and has one theme. It does not wait for a feature that has not passed its test.
- **A new feature starts behind a setting, off.** It becomes the default in its own change, after its own test.
- **Every release with product code** is a release candidate first. The candidate runs on the reference agent, a real agent with a long history, for 24 hours or more before the release ships.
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
| The right evidence | the public memory benchmarks in the [README](README.md), read by current models; no release may be worse than the one before |

**The memory test that is running now.** It asks which memory set-up answers best. A tool rebuilds a store as it stood at an earlier moment, asks the same question under six memory set-ups, and has a judge mark each answer without knowing the set-up ([#3695](https://github.com/electricsheephq/lcm-x/pull/3695), [#3699](https://github.com/electricsheephq/lcm-x/pull/3699), [#3710](https://github.com/electricsheephq/lcm-x/pull/3710)). So far it has run on generated text only. Its first run on real conversations waits for one more change to the tool, and then for a yes from the reference agent's owner. Its results decide the order of the recall work above, and which set-ups become defaults.

## Older plans

Roadmap v6 (November 2026), with its detailed measures and the reasons for its order, is [kept at its last version](https://github.com/electricsheephq/lcm-x/blob/ef8b2309c1cf0a13c0dc3f556d13b01a761ad037/ROADMAP.md). Documents that cite a row or a line of the roadmap mean that version.
