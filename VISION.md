# LCM-X vision

**The memory layer agents think with. Nothing is lost by default.**

LCM-X keeps a lossless record of everything an agent sees and does. Today it runs the context window from that record and lets the agent recall the exact source. It is becoming the layer that derives active memory from the record, puts the right evidence in front of the model unasked, and serves any harness.

**The objective:** everything the agent has seen is kept, used correctly when it matters, at shipped defaults, in any harness, without the user noticing.

**The long horizon.** An agent that lives for months should wake up as itself and act on the right memories, across restarts, compactions, crashes, model swaps and long silences, inside the harness it really runs in. That is the question the [Bicentennial](https://github.com/electricsheephq/bicentennial) benchmark asks, and it is where the objective leads: continuity that outlives any one session, harness or machine. The project's reference agent proposed this framing on 2026-10-26.

It is built on Lossless Context Management (the [LCM paper](https://papers.voltropy.com/LCM) by Ehrlich & Blackman, Voltropy PBC, 2026):
- every message is kept in a durable store;
- older turns are folded into a summary DAG;
- the agent can always walk back from a summary or a memory to the exact source.

This page states what we are building and how we will know it works. The [roadmap](ROADMAP.md) says when; the old tracker, issue [#658](https://github.com/electricsheephq/lcm-x/issues/658), was closed on 2026-11-06.

## The promise

1. **Nothing is lost by default.**
   - Every message, tool result and subagent's work the agent sees is kept verbatim and never deleted unless a user or operator deletes it on purpose. Every summary and derived memory links back to the rows it came from.
   - **We are not there yet: LCM-X can still lose messages in everyday use.** To be safe: wait until the answer is there before you type `/new`. After a stopped question, a crash, or a message that came into a quiet chat from outside (`hermes send`, a scheduled job, a webhook), write one more message in the same chat and wait for the answer before you type `/new` or `/undo`. Don't use `hermes send` into a chat while its agent is working. The ways you can meet in everyday use:
     - a question you cut off with `/new`, with Stop or a crash and then `/new`, or with Stop and then `/undo` ([#3805](https://github.com/electricsheephq/lcm-x/issues/3805));
     - a question the model's provider refuses; writing on does not save it, so ask it again in other words;
     - a message sent with `hermes send` while the agent is working ([#2116](https://github.com/electricsheephq/lcm-x/issues/2116); partly repaired on the development version, where only `/new` before your next message still loses it);
     - a message sent into a quiet chat, or a scheduled job's or webhook's result copied into a chat (off by default): LCM-X gets it only with your next message there, and never if `/new` comes first ([#2853](https://github.com/electricsheephq/lcm-x/issues/2853)).

     Hermes keeps all of these in its own database. Rarer ways, such as a locked memory database at the moment Hermes exits, are in each release's Known issues from v0.34.2 on. This list goes when the repairs are out.
   - Storing each row exactly once is the goal, and we are not there yet either: some messages can still be stored a second time, for example a picture, the answer before a message from `hermes send`, or messages around a restart. No text is lost when that happens. From v0.34.2 on, each release's Known issues name the cases we know.
   - The promise covers everything the agent sees and does: subagent sessions ([#1931](https://github.com/electricsheephq/lcm-x/issues/1931)), retries, crashes and restarts ([#1837](https://github.com/electricsheephq/lcm-x/issues/1837), [#1838](https://github.com/electricsheephq/lcm-x/issues/1838), [#1451](https://github.com/electricsheephq/lcm-x/issues/1451)), and every harness LCM-X serves (from LCM-X for Claude Code).
   - Every release is gated on 0 lost rows. A known exception is a bug against this promise, not a limit of it: each one is tracked and listed in that release's Known issues.
   - **Nothing lost from view** is the second level: what is kept also stays within the model's reach. Rows dropped from the model's working set ([#2004](https://github.com/electricsheephq/lcm-x/issues/2004)) and compaction that never engages ([#1998](https://github.com/electricsheephq/lcm-x/issues/1998)) are bugs against it. So is a cap in assembly or in a recall tool that hides kept rows without telling the model that more exists ([#2883](https://github.com/electricsheephq/lcm-x/issues/2883), [#2885](https://github.com/electricsheephq/lcm-x/issues/2885)).
   - **Within reach** means the model can get the content back: a summary that links to its rows, a reference it can expand, or recall that finds it. It does not mean that the content is in the prompt, or that every row was matched exactly when it left the prompt.
   - The one rewrite is a cleanup (on by default from v0.27.0) that moves a large tool output into a file and leaves a reference the agent can expand.
   - Two opt-ins discard content by design: durable sensitive-pattern redaction (`LCM_SENSITIVE_PATTERNS_ENABLED`) and message ignore patterns (`LCM_IGNORE_MESSAGE_PATTERNS`).
   - Deleting on purpose: the operator's `/lcm doctor clean apply` (off by default, takes a backup first) and, once it ships, forgetting a memory on request ([#1171](https://github.com/electricsheephq/lcm-x/issues/1171)).
2. **The right evidence at the right moment.**
   - Recall finds what matters across months of history. Full-text search is built in today; local semantic search is built in and on by default since v0.29.0 (an exception to the quality rule below), and a built-in reranker follows once it passes its measurement, re-screened in facts that update (today reranking needs the Voyage cloud provider).
   - Next (with compaction you don't notice): evidence the agent needs is put in front of it before it answers, not only when it thinks to search.
   - The agent can always open the exact source behind what it was shown.
3. **Memory that grows.**
   - Next (facts that update): from the record, LCM-X will derive what an agent should know about its user and its work: facts, preferences, entities, events and their times.
   - Each derived memory links to the turns it came from. Derived memory is a view of the record, never a replacement for it.
4. **Long sessions keep working.**
   - The same record runs the context window: a session can run for weeks and the model stays inside its window. Today the user waits for compaction (p90 about 55 s); compaction you don't notice removes that wait.
   - Anything compacted can be recovered exactly.
   - **LCM-X never stops the agent.** A turn always completes: no LCM-X work may make a turn fail, hang or wait without bound. Compaction makes progress whenever the window needs it: a pass that runs and shrinks nothing, pass after pass, is a bug against this promise. A restart costs seconds at any history length.
   - Every release is gated on this as it is on 0 lost rows: the [release spec](bench/specs/RELEASE-READINESS-V1.md)'s live-session rows require a long, real-shaped session to start, compact and keep its prompt cache on the release candidate. A hotfix whose live-session producer has not merged or passed its dry run may ship with those rows unrun under a disclosed release-manager decision; this never covers a run that finished without a verdict, and the L1 checks always run. A known exception is tracked and listed in that release's Known issues, the same as a loss. An arrangement that applies to one release only is recorded in that release's row of the release spec and in its notes.
   - Planned: LCM-X reports its own health on every turn (how long it held the store, rows stored again, how the list changed, prompt-cache reads and writes), so a broken agent is found by its instruments and not by its user. It also names any degraded mode it is in: summaries replaced by truncation under the spend guard, rollups behind their periods, ingest errors absorbed to keep a turn alive, and caps that hid rows.
5. **One memory, any harness.**
   - LCM-X for Claude Code (out since [claude-code-v1.0.0](https://github.com/electricsheephq/lcm-x/releases/tag/claude-code-v1.0.0)): Claude Code sessions are kept in their own store and recalled over MCP. Grok Build follows, then a hosted store that recalls across harnesses, then Codex, OpenClaw and any MCP client.
   - Each event keeps a stable identity across hosts, so the record stays lossless when several harnesses share it.
6. **We measure it.** Claims about recall, continuity and speed come with a pinned commit, a configuration and a published number. From v0.29.0 our rows are read and judged by current frontier models; earlier rows name the judge they used.

## What LCM-X is

- **The memory layer that also runs the context window:** one lossless store behind context assembly, compaction, recall and derived memory.
- **A durable store** (SQLite) with:
  - a summary DAG;
  - externalized large outputs;
  - full-text search, with optional semantic search and cloud reranking today; local semantic search (built in and on by default since v0.29.0), a built-in reranker and source-linked derived memory (facts that update) next.
- **Agent tools** (`lcm_*`), **operator commands** (`/lcm`, the doctor), and, from LCM-X for Claude Code, a read-only endpoint so other harnesses can read the same memory, plus adapters that capture other harnesses into their own store.

## What LCM-X is not

- **Not a filing cabinet.** Keeping everything is the floor; the product is the right evidence at the moment of need.
- **Not a lossy fact store.** A derived memory never replaces the record it came from; every one links back to its source.
- **Not a fork of any host.** LCM-X integrates through each host's public contract: the Hermes plugin today, hooks and MCP for other hosts from LCM-X for Claude Code.

## Principles

- **Lossless before clever.** A change that can lose or duplicate a stored row does not ship, however much it improves anything else.
- **Degrade, never refuse.** When prepared or derived work does not fit exactly (a prepared summary whose range moved, an index that is still catching up), the product uses the part that fits and falls back for the rest. A feature that stops working to avoid a blemish in the prompt is a bug against "unnoticed". The store rule is unchanged: a change that can lose or duplicate a stored row does not ship.
- **Protect against what happens to people.** We protect against what happens to people, not against what could happen once. A guard earns its place when a user, or one of our own agents in daily use, has run into the trouble, or when ordinary use can be shown to reach it. A rarer case gets a sentence in the release's Known issues. Guards cost users too: a check that is too strict can stop a compaction that would have been fine. This never lowers the first promise: we always fix a way for ordinary use to lose a message.
- **Improve what we depend on.** When the limit between users and the objective sits in something LCM-X depends on (the storage engine, a host, the models we measure with), working on that dependency itself is in scope, not only working around it inside LCM-X.
- **Proven quality ships on, and only what is on ships.**
  - A feature is released when it is on by default. What is not good enough for that stays out of the release: it waits as a draft or it is removed. It is not shipped behind a switch. A switch may stay as the way back.
  - Features that earlier releases shipped switched off are decided the same way after v0.35.0: each becomes the default or comes out. No stored data is deleted for it.
  - Three kinds of settings stay a person's own choice: those that cost the user money (a paid provider), those that delete data, and those that leave private text out of the store on purpose.
  - A feature becomes the default when it passes one pre-declared, paired measurement on held-out questions, read by a frontier model.
  - The measurement must show a significant gain in evidence or answer quality.
  - Local semantic search is the exception so far: it has been on by default since v0.29.0 by a release decision, without the significant answer-quality gain this rule asks for (v0.29.0 claims none), and its measurement continues ([#950](https://github.com/electricsheephq/lcm-x/issues/950)). An exception like this lasts two minor releases at most: by then the feature has passed its measurement, or it is removed. For local semantic search the two minors count from v0.35.0 (v0.35 and v0.36).
  - It ships on even when it uses more tokens; we publish tokens per query beside every number, and every default can be turned off. Token cost is not a gate; losslessness and the user's wait are.
- **Built in, not bolted on.** The default install includes local semantic search, on by default since v0.29.0 (the exception noted above); a local reranker follows if it passes its measurement. Cloud providers are optional upgrades. The built-in models are the best we can run locally, chosen by measurement and checked again when better open models ship ([#1715](https://github.com/electricsheephq/lcm-x/issues/1715)).
- **Local first, offline capable.** The memory layer needs no cloud: one SQLite database, with a folder beside it for large externalized payloads, and local embeddings, built in from v0.29.0. With a local summariser model it runs fully offline. So agents on laptops today, and on-device agents and robots later (research), keep their whole memory on the device.
- **The user's wait is a product metric.** Compaction time and prompt-cache breaks count as much as summary quality.
- **Cost with no benefit is a defect.** Tokens spent for a better answer are a cost of quality, and are not a gate. A prompt-cache rewrite that changes nothing the user can see, work repeated on every turn in proportion to the length of the history, and rows stored a second time are waste, and waste on every turn is a bug. A compaction that does not shrink the prompt must change nothing that is sent.
- **Defaults target the best measured quality.** We choose, tune and gate defaults on the reference machine: an Apple M-series laptop (M3 or newer) with 16 GB of RAM. Smaller hosts are an option, not a priority. They adapt on their own, using shorter time budgets and lighter work and falling back to full-text search instead of making the user wait, and they never lower the default that everyone else gets. Robots and on-device agents are expected to carry more compute than the reference machine, not less.
- **Default configuration is the product.** The numbers we publish are for the configuration users actually run, beside our best configuration and labelled as such.
- **Frontier-first measurement.** Our own benchmark rows use current frontier models as readers and judges, and we publish the protocol and the reasons. Where a shared-reader board (every system run with the same reader and judge by someone other than the vendor) fixes its own models, we enter it on its terms.
- **Release in themes, by gate.** Each themed minor has a written exit criterion, and a feature ships in the first release after it passes its own gate. Patches only for defects that:
  - lose data or duplicate rows;
  - wedge or reset a session;
  - stop compaction from making progress;
  - rewrite the prompt cache turn after turn;
  - send an over-window request;
  - break security.

## Horizons

| Horizon | Goal | Done when |
|---|---|---|
| **H1 — compaction you don't notice** | Fast, correct compaction, prepared in the background and published at the threshold | Exit targets, not release gates (the release spec holds the gates): LCM-owned compaction time p90 ≤ 60 s and never above 120 s; visible wait p90 ≤ 5 s; no loss or duplicate rows across two consecutive minors |
| **H2 — memory that wins** | Built-in semantic search and reranking, agentic recall, sender and time provenance, and source-linked derived memory | LCM-X places first on the shared-reader boards it enters (long-horizon, agentic and in-host), with frontier-model rows published for the shipped default |
| **H3 — one memory, any harness** | A memory service with an MCP endpoint and adapters, so one record serves several harnesses | Hermes and a second harness share one memory through restarts with stable identities and no duplicate rows; then more adapters and portable export |
| **H4 — memory for agents in the world** | Research: events with time, place and modality, for agents and robots that act over days | One measured use before any schema commitment; the first step is an offline cold start on the reference machine that passes the recall and facts-kept bars |

## How we measure

- **Our frontier-model protocol.**
  - Answers are read by current frontier models, and two frontier judges from different families score the same blinded answers.
  - We publish prompts, question ids, configurations and harness commits.
  - Each table carries a same-reader full-context baseline where one fits.
  - Agentic rows (the reader drives LCM-X's tools) and single-retrieval rows are reported separately.
- **The objective scorecard.** From v0.29.1, each release reports one row against the objective, with six cells: kept in store, kept in view, used correctly, at shipped defaults, any harness, unnoticed.
   - Each cell is read from an existing gate where one exists, links its receipt and states its claim class. A cell with no gate, or no gate result, stays in the table, empty.
   - Kept in store: the lossless gates (0 lost and 0 duplicate rows). Used correctly: facts kept and the never-below-Hermes-built-in floor, per fact class ([#1595](https://github.com/electricsheephq/lcm-x/issues/1595)). At shipped defaults: the board targets, run with the default configuration ([#2018](https://github.com/electricsheephq/lcm-x/issues/2018)). Any harness: the cross-harness parity audit (from cloud step 2, one store with many harnesses). Unnoticed: compaction wait and tokens per turn, and from v0.30.2 the live-session rows of the release spec (a cold start on a large store, alone and with a busy thread; a shrink over eight passes; an unchanged prompt prefix across a pass that does not shrink). Kept in view has no gate yet, so its cell stays empty until one exists. Its measure will be the share of answers whose needed rows are stored but are neither in the prompt nor behind a pointer the model is shown; the gate is set once that measure has run.
- **Boards are targets, not gates.**
  - Future-facing boards come first: those that test long-lived, agentic and changing memory, such as Bicentennial, BEAM, HaluMem and MemoryArena. Older single-retrieval boards (LongMemEval, LoCoMo) stay as regression guards, not targets.
  - Bicentennial ([#1964](https://github.com/electricsheephq/lcm-x/issues/1964)), the long-horizon benchmark maintained alongside LCM-X, becomes a headline measure only after it validly scores LCM-X against Hermes built-in at shipped defaults. It runs under a firewall: LCM-X's developers use it as any outside developer does, on public packs, and never see its held-out seeds or keys.
- **Shared-reader boards.** We enter boards that run every system with the same models. Until local semantic recall becomes the default (v0.29.0), we enter the configuration we ship to the managed fleet, labelled as such; after that, the shipped default. We report where we place.
- **Compaction parity.** Facts kept, instruction continuity and compaction wall time against other compaction systems, on the same material, three seeds.
- **Lifecycle reliability.** Every release candidate runs a real-host gauntlet (install, upgrade, rollback, restart, rotation, long sessions). Only a candidate that passes the [release spec](bench/specs/RELEASE-READINESS-V1.md) becomes GA. v0.27.0 shipped with two disclosed exceptions; #1305 proposes a narrow spec clause for those two cases only.

See the [benchmark methodology](benchmarks/METHODOLOGY.md) and [benchmark vision and attribution](bench/VISION-AND-ATTRIBUTION.md).
