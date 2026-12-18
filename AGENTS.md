# LCM-X Repository Instructions

These instructions govern maintainers, contributor agents, and review bots working in
`electricsheephq/lcm-x`. LCM-X is the independent Lossless Context Memory eXtension for
Hermes. Upstream `stephenschoettler/hermes-lcm` is an evidence and attribution source, not
an authority for writes or automatic merges.

## Non-Negotiable Invariants

- Lossless means lossless. Do not delete, truncate, overwrite, or make durable user context
  unreachable during automatic maintenance, migration, reconciliation, compaction, cleanup,
  or recovery.
- Prefer degraded coverage, a safe no-op, explicit warnings, or a tracked repair over
  destructive recovery when continuity is uncertain.
- Preserve message identity, chronology, conversation/session ownership, summary provenance,
  source coverage, tool-call/result grouping, real user turns, and the active fresh tail.
- Preserve contributor authorship, upstream links, license attribution, and original commits.
- Never commit credentials, tokens, cookies, customer data, live Hermes configuration, or
  local authentication state.
- Do not change customer runtimes, publish a release, write upstream, or announce LCM-X as
  canonical unless the user explicitly authorizes that separate gate.
- The invariant catalogue, `docs/invariants.md` (I1-I14), names each invariant with its code,
  tests and proof status; specs and review packets cite invariant IDs.

## Canonical Work Graph

- Use a GitHub issue for accepted bugs, features, design changes, and concrete follow-ups.
- Keep one observable acceptance gate per issue and one issue per PR unless the issue explicitly
  approves a combined change.
- Link upstream reports and PRs as evidence while retaining contributor credit.
- Treat labels, CI, reviewer severity, and unmerged PR claims as evidence inputs—not proof by
  themselves.
- Give every verified review finding one terminal disposition: fixed now, accepted follow-up
  linked to an issue, accepted tradeoff/won't-fix, false/not-applicable, or escalated.

## Filing issues

Search open and closed issues and pull requests before filing. Use the bug form's
headings: What happened, What you expected, Steps to reproduce, Plugin version,
Hermes version, Where it happened, Operating system, Diagnostics, and Impact,
regression range, and data symptoms. Put short log excerpts, the relevant config,
and what you already ran under Diagnostics. Maintainers filing through the CLI pass
`--label bug,triage-pending` or `--label bug,triaged` after triage, plus
`--label agent-drafted` when an agent wrote the report. These labels do not grant
filing authority; show the draft and obtain the reporter's approval first.

File one issue per root cause. Before filing, look for an open issue with the same root cause (the
same mechanism on the same code path), and check the named-limits register (#3367). If one exists,
add the new trigger, its steps and its data symptoms to that issue as a new acceptance case instead
of filing another issue; the issue's one gate then covers every known trigger. If the match is a
register row whose issue is closed and the new report comes from a real session, that issue is
reopened first (see the triage delegation below). A review that finds several defects files one
issue per root cause, not one per finding. Triage folds a new issue into an open issue only when the
shared root cause is traced and the fold comment cites the shared code path: it copies to the open
issue, as new acceptance items, the trigger, the repro and every acceptance item and release line
the new issue still needs, and closes the new issue as a duplicate. The open issue takes the higher
priority of the two and keeps any `data-integrity` or `security` label the new issue had. Otherwise
it links the two issues and keeps the new one open. It never folds a P0 or P1 issue, which stays
open and links the other issue. A named limit (a loss or duplicate shape not seen in real sessions
that needs non-default settings or a rare path) is filed as its own issue and gets a row in the
named-limits register (#3367); for an item left to the code owner, the row waits until the code
owner clears publication. Its issue is then closed as a duplicate of the register, unless the triage
delegation's limits keep it open (for example a P0, a P1 or an issue listed in `ISSUES` in
`bench/instruments/reliability/cells.py`); the register lists those among the limits kept open.
Every row links an issue, and a real sighting reopens that issue.

## Bugs And Regressions

- Reproduce a bug on the exact current `main` SHA or identify the mandatory invariant it
  violates before implementation.
- Record the supported path, impact, failing proof, expected behavior, and affected SHA.
- Add the smallest regression that fails on the base and passes on the candidate.
- Judge a fix against the previous GA and its sibling input shapes, per `docs/process/fix-scope.md`.
  A change on the turn path (assembly, compaction, survival fit, ingest, the summary route,
  the host `compress` contract) carries the probe packet in
  `docs/process/turn-path-probe-packet.md`.
- Structural refactors follow `docs/process/refactor-window.md`: one move per `refactor-only`
  PR, characterization first, no behaviour change mixed with moves.
- Schema changes follow `docs/process/schema-changes.md`: no new DDL owners, the migration's
  format and oldest reader recorded, forward and rollback tests.
- Do not implement a `needs-repro` report merely because an upstream PR or issue claims a fix.
- Before assigning a priority, answer four questions from evidence: can a turn fail, hang or wait without bound; can compaction stop making progress; is the prompt cache rewritten on consecutive turns; is a stored row lost or duplicated. A yes to any of the first three is `P0` unless a measurement shows it cannot reach a user at default settings; the fourth follows the loss rules in this file. A `P0` is fixed before the release that would carry it, never scheduled after it, and never recorded as an optimization.
- Prioritize verified supported-path impact:
  - `P0`: active catastrophic data loss, disclosure, or unusable core path (a turn that cannot complete, compaction that cannot make progress, or a prompt cache rewritten turn after turn).
  - `P1`: severe integrity, security, crash, lockout, or release-blocking failure.
  - `P2`: significant bounded correctness or resource failure.
  - `P3`: limited bug, feature gap, or moderate maintainability/performance issue.
  - `P4`: documentation, tooling, portability, testing, or cosmetic work.

## Features And Design Changes

- Require an accepted feature/design issue before its PR becomes ready for review or can merge.
- The issue must state the problem, user/operator impact, proposed behavior, alternatives,
  acceptance criteria, non-goals, backward-compatible defaults, and documentation/config
  consequences.
- Identify the Hermes host contract involved: plugin API, `ContextEngine` behavior, lifecycle,
  profile/session identity, tool schema, config, model routing, or no host-contract change.
- Keep existing behavior as the default unless the accepted issue explicitly approves a
  breaking change and its migration path.
- Treat best-practice work as `P3`/`P4` unless current evidence proves a violated invariant.
- Do not add a dependency, schema, background service, persistence surface, or public contract
  when the existing path can satisfy the accepted behavior.

## Hermes Compatibility

- Test against the repository's supported Python versions and the Hermes `ContextEngine`
  import/contract exercised by CI.
- Keep profile and session state isolated; never infer one Hermes profile from another.
- When changing configuration, update the runtime loader, user documentation, bundled
  `skills/hermes-lcm/references/configuration.md`, examples, and regression tests together.
- When changing plugin tools or lifecycle behavior, update the bundled Hermes skill/reference
  material and test host-facing failure and fallback paths.
- State any minimum Hermes capability explicitly. Do not silently depend on an unreleased or
  unverified Hermes host behavior.

## Validation

Before publication, run the narrowest focused regression and the checks relevant to the changed
surface. GitHub Actions is authoritative for the full supported matrix.

Default repository checks:

```bash
pytest tests/test_lcm_core.py tests/test_lcm_engine*.py tests/test_packaging_install.py -q
pytest -q
bash -lc 'ulimit -n 1024 && python -m pytest tests/ -q'
ruff check .
python -m compileall -q .
python -m py_compile scripts/import_lossless_claw.py
bash -n scripts/install.sh
git diff --check
```

Run `actionlint` when workflows change. Record exact commands and results in the PR.

## Results and PR evidence

- A run that yields a citable number ends with a result card (`RESULT-MANIFEST.json`
  and `RESULT.md`), published to a durable store (a release asset or a private evidence
  store) before raw data is packed.
- Never cite machine-local paths (home directories, mounted volumes or session-note
  folders) in this repo, PRs, issues or releases.
- Every PR body has an `## Evidence` block sized to its class; screenshots only
  for visual changes; video is never required.
- Do not name private repositories in this repo, PRs, issues or releases.
- Closeouts state a claim class and what the result does not prove.

## Automation Boundary

- Treat AI and bot output as proposal and evidence by default.
- Deterministic tooling must re-fetch the live issue, PR head, checks, reviews, threads, and
  authorization immediately before an authorized write.
- Model output alone cannot close, label, assign, push, approve, or merge. The code owner's
  delegated release manager (Maintainer And Bot Roles) acts with maintainer authority for the
  actions that bullet lists, so its decisions there are not model output alone. The same holds
  for the triage agent's delegated actions.
- Automated repair is opt-in and limited to the exact accepted issue and current gate.
- AI review is recorded evidence, not enforcement. The `land-pr` review obligation is a
  maintainer discipline, not a protected check: it does not authenticate review artifacts, and a
  maintainer who records a false pointer can pass it (#474, #369). Public disclosure still requires an explicit
  maintainer decision. Classification alone does not elevate routine reversible issue metadata.
- Use `.agents/skills/triage-backlog/SKILL.md` read-only unless a maintainer explicitly
  authorizes one exact mutation; never use it for an automatic backlog sweep. The triage
  delegation's actions (Maintainer And Bot Roles) are separate from this skill.
- Invoking a skill never creates write authority. Routine reversible issue metadata needs one
  exact maintainer authorization and live read-back; public sensitive disclosure and terminal
  lifecycle actions retain the stronger owner and lifecycle gates in `triage-backlog`, which the
  release-manager and triage delegations satisfy for the actions they list.
- Preserve open executable upstream work as an active continuation. Do not silently turn it into
  an archive-only record, supersede it, or close it while its continuation state is ambiguous.

## Review And Merge

- Use `.agents/skills/land-pr/SKILL.md` when deciding readiness or landing a PR.
- Pin the PR base SHA and `headRefOid`; CI and review must cover that exact head or an
  explicitly bounded delta.
- Enforcement is exact-head CI (`workflow-lint`, `lint`, `bench-tests`, `tests-ran`,
  `test (3.11)` through `test (3.14)`, and `differential`), resolved threads, and merge commits only.
  Strict required-status checks are off; the merge queue (`MERGE`, `ALLGREEN`) tests the merged tree.
  Require green PR-head checks and zero unresolved threads, then enqueue the reviewed head; do not update the branch first.
- Review obligation (`land-pr`): every PR needs at least one independent review of the exact
  head. When the `scripts/maintainer_gate.py` risk hint reports review-provenance-policy or LCM
  memory-preservation risk, it needs an acceptance review and a distinct adversarial review from
  a different model than the author. At landing, after merge authority is established, post a
  merge receipt comment that lists only pointers and names the author and reviewer models; if a
  lane is unavailable, record `REVIEW_SKIPPED: <lane> — <reason>` and let the owner decide.
- Every review thread is resolved before merge. A bot thread is resolved only after a reply that
  records its disposition: fixed in `<sha>`, false with evidence, accepted tradeoff, or
  follow-up `<issue>`.
- Do not merge with failing/pending required checks, unresolved review threads, a changed
  head, missing issue acceptance, or unowned product/security decisions.
- Never push directly to `main`, bypass the ruleset, use auto-merge, or force-push/delete
  `main`. The ruleset transitions for #218, #462, #466, #469, and #470 are closed history. The
  owner's `pull_request` bypass is for a recorded emergency only, noted on the PR.
- Use merge commits for PRs so contributor and upstream commits remain intact. Do not squash
  or rebase-merge into `main`.
- Enqueue deterministically with the pinned head through the merge queue's `enqueuePullRequest`
  mutation (a dequeue after failed merge-group CI is a stop). Do not use `gh pr merge`: on a pull
  request whose merge state is UNSTABLE it requests auto-merge, which is forbidden here.

```bash
PR_ID=$(gh pr view <PR> --json id --jq .id)
gh api graphql -f query='mutation($id:ID!,$h:GitObjectID!){enqueuePullRequest(input:{pullRequestId:$id,expectedHeadOid:$h}){mergeQueueEntry{position state}}}' \
  -f id="$PR_ID" -f h=<HEAD_SHA>
```

- After merging, verify the merge commit, linked issue state, final `main` SHA, and required
  post-merge checks. Thank external contributors and preserve uncertain issue reports rather
  than closing them speculatively.
- Write `Fixes #N` or `Closes #N` only when this PR alone meets issue N's own acceptance and N is
  not a tracker (an issue that lists other issues as its work); otherwise write `Refs #N`. A PR into
  `main`, and each commit message it adds, writes `Refs #N` when issue N also needs its fix on a
  release line or in a GA that is not yet published; the release closeout closes it. GitHub acts on
  a closing keyword only when the PR merges into `main`, so a PR merged into a `release/*` branch
  does not close its issues on merge. The release manager closes them after the GA that ships the
  fix, with `.agents/skills/release-closeout/SKILL.md`.

## Maintainer And Bot Roles

- `@100yenadmin` is the code owner. CODEOWNERS does not satisfy review readiness by itself;
  protected exact-head CI and thread gates do, with the `land-pr` review obligation.
- Bots and agents may triage, reproduce, implement, test, review, and prepare merge evidence.
- Bots and agents may not bypass checks, review-thread resolution, the `land-pr` review
  obligation, issue acceptance, or a product/security owner decision.
- Maintainers own feature acceptance, priority, compatibility decisions, terminal dispositions,
  and releases.
- Release-manager delegation (recorded by the code owner on 2026-10-29; the code owner revokes
  or narrows it by editing this bullet; widening this bullet stays with the code owner). The code
  owner delegates maintainer authority to one
  release-manager agent that acts through the code owner's own account and decides from data.
  It covers: issue and feature acceptance, priority and compatibility decisions; triage metadata
  and milestones; public data-integrity disclosure; issue lifecycle (close as fixed once the issue's own
  acceptance is met, as duplicate, or as not planned with the reason; reopen); merges through the
  `land-pr` barrier; rc tags; and GA cuts after the release gate passes. For these actions its
  decision is the maintainer authorization and the human code-owner approval that this file,
  CONTRIBUTING.md, `land-pr` and `triage-backlog` require. Each action still re-fetches live state first,
  leaves an evidence comment, and reads back the result. It decides `REVIEW_SKIPPED` lanes; on a PR
  it authored it uses the fallback reviewer (a lane from a model other than the author's that meets
  the `land-pr` review obligation) instead of skipping. It does not cover bypassing checks or
  the ruleset, force-pushes, deleting `main` or a published tag or release, repository settings,
  private vulnerability handling, or public security disclosure; those stay with the code owner.
  Other bots and contributor agents stay proposal-only.
- Triage delegation (recorded by the code owner on 2026-12-05; the code owner revokes or narrows it
  by editing this bullet; widening this bullet stays with the code owner). As the one exception to
  the proposal-only rule above, the code owner delegates issue triage to one triage agent that acts
  through the code owner's own account. For the actions below, its decision is the maintainer
  authorization that this file, CONTRIBUTING.md and `triage-backlog` require. It covers type,
  priority and triage labels, and placement on existing milestones, for the issues it triages, and
  the comments and register rows those actions need. It may reopen an issue it closed, when that
  close proves wrong or a real session shows a named limit it folded; other reopens are the release
  manager's. It also covers four kinds of close:
  - a duplicate of an open issue with the same root cause, traced as the filing rule above requires,
    after copying to the open issue, as new acceptance items, its trigger, repro and every
    acceptance item and release line it still needs;
  - an issue whose own acceptance is met in a published GA release (not a release candidate) on
    every release line the issue names, and merged on `main` unless the issue records that `main` is
    not affected (an issue that names no line takes the lines of its milestone's release and of
    every release whose pull request cites it, and with neither it still needs the fix in a
    published GA);
  - as not planned, a P3 or P4 issue triaged at least 30 days ago with no comment, body edit, reopen
    or label change in the last 30 days;
  - a named limit, folded into the named-limits register (#3367) as a row and closed as a duplicate
    of #3367 once its row reads back.

  It does not close an issue that an open PR, an open issue (as a checklist item, dependency or
  blocker), a release-manager decision, a milestone description or the readiness rules keep open.

  It never closes a P0 or P1 issue or a tracker, for any reason. It never closes an issue listed in
  `ISSUES` in `bench/instruments/reliability/cells.py` on `main` or a release branch, because the
  reliability gate (G-REL-1) counts a failing cell as covered only while one of its target issues is
  open. It never closes an issue whose `P0`, `P1`, `data-integrity` or `security` label, or "Nothing
  lost" milestone, it removed; the release manager closes those, and each such removal leaves a
  comment that names the triage delegation. It never closes a `data-integrity` or `security` issue,
  an issue on a "Nothing lost" milestone, an outside reporter's issue, or an issue an outside
  reporter's issue was folded into, as not planned. It never creates milestones. It leaves to the
  code owner every issue under private vulnerability handling and every `security` issue the code
  owner has not cleared in a comment on the issue. A release-manager decision on an issue wins.
  Where it may not act on a public item, it comments with the evidence and the release manager acts;
  an item it leaves to the code owner goes to the code owner privately, with no public comment. Each
  action re-fetches live state first and reads back the result; each close leaves a comment with the
  reason, a pointer and what would reopen it, names the triage delegation and the kind of close, and
  for a `data-integrity` issue closed as fixed says what was checked.

## Releases are rc-first (RELEASE-READINESS-V1)

- Any release containing product code (outside `bench/`, docs, tests, and
  `.github/release-notes/`) MUST ship as a `vX.Y.Z-rcN` prerelease first and pass the live
  gauntlet in
  `bench/specs/RELEASE-READINESS-V1.md` — Phase A (all-tools matrix on a fresh isolated clone,
  both privacy postures, planted-secret battery), Phase B (multi-agent P0/P1 adversarial sweep
  of the full release diff, upgrade/migration dimension mandatory), Phase C (30+ turn live
  `hermes acp` soak), Phase D (release-over-release scorecard against the previous GA: recall
  flips, Track S facts kept, QA rows, latency) — before the GA tag. From v0.31.0 the spec's
  tiers select the rows each rc runs (the R tier, which from v0.30.2's first release candidate
  includes the live-session rows D9-D12, first required at that candidate, plus promoted rows,
  the release's own gate
  rows, and the full tier at its cadence); patch releases from v0.29.1 use the same tiers, except
  that before v0.31.0 there is no weekly M run, so a patch's unselected rows are not run and its
  release notes list them as not run; the minor releases v0.29.0 and v0.30.0 run all phases.
- The GA commit may differ from the passing rc tree by EXACTLY the release-notes addition
  (mechanically verified: `git diff rcN..GA --name-only` ⊆ `.github/release-notes/`); GA notes
  link the four phase receipts (A-D; under the tiers, those of the selected rows). A P0/P1 gauntlet finding means fix → new rc → re-run; the
  exceptions are a Phase B shape or a Phase C publication conflict that the previous GA also
  shows, with the candidate no worse than the base; and a Phase B duplicate-only shape reachable
  only under an injected crash or kill, meeting all five conditions in the spec's differential
  rule: only in-flight-turn rows duplicated, each at most twice, with both counts recorded;
  no amplification after a second crash during another in-flight turn and recovery in the same
  session; unambiguous message
  identity and complete tool-call/result groups, with no orphaned or doubled tool result in
  assembled context; every base row present, in order, in its session; and verification of
  these conditions by a reviewer from a different model than the classification's author,
  named in the Phase B receipt. The shape is disclosed at P2 with a tracked fix planned for
  the next patch release. If any condition fails, the normal P0/P1 rule applies and the rc
  respins. A duplicate on any path without an injected fault still respins. The spec records
  four exceptions: its v0.29.1-only D5 rc3-window decision, extended to rc4 (#1286's
  upgrade-time duplicate, probe P-S2; #1674's cold-bind re-store, probes P-S6 and P-S6R, and
  from amendment 5 its comparison with v0.29.0 on each bind's own inputs, shape S7); from
  v0.29.2 while #1674 is open, a cold-bind copy that the D5 clone run's bar 2 matches against
  the previous GA (KNOWN under #1674 and disclosed), and for v0.30.4 alone the same copy in
  the D9-D12 cells under the v0.30.4-only row's four conditions; and, for v0.30.0 only, the named
  duplicates #2558 and #2559 at their recorded shapes and counts, in the probe cells the smoke
  stage runs again, and #2547's helper-agent copy with payload externalization turned off; none
  is covered in the driven audit. From the 2026-11-11 amendment, and for v0.30.0 only, the
  third exception also covers the bounded extra after a payload write fault clears (#2599),
  the two replay shapes recorded as KNOWN because v0.29.2 has them (#2604 with redaction on,
  #2605 while payload files cannot be written), and the accepted trade on a store that rc1 to
  rc5 wrote with redaction on (#2604), each at its pinned counts. From the 2026-11-13
  amendment, and for v0.30.1 only, the third exception covers #2559 in its probe cells and
  #2547's copy with payload externalization off, at their recorded shapes and counts, #2604
  and #2605, and #2550's cold-restart copy (added the same day), at the counts v0.30.0 stores in the same
  probe cells, none in the driven audit;
  #2599's extra after a write fault clears may stay at v0.30.0's count in the same write-fault
  replay cells (KNOWN under #2605);
  #2558 (fixed in v0.30.1) and the trade on rc-written stores are not covered. For v0.31.2 alone, the v0.31.2-only row
  re-adopts the 2026-11-13 amendment with v0.31.1 as the base arm, at the counts v0.31.1 stores in the same
  probe cells; none in the driven audit. The fourth, for
  v0.30.4 only, is #3102's two companion-session shapes of a recovered block at their measured
  counts, as the v0.30.4-only row records them. No other
  duplicate is covered. Separately, and for v0.30.0
  alone, the upgrade/rollback roundtrip row's 0-duplicated-rows bar excludes one named case
  (#2552), as the spec records where it adopts that row. From v0.29.2
  the reference-agent canary is judged only by the spec's canary rule and never triggers this
  respin.
- A release's "only" row in the readiness spec's decision table, recorded before the GA tag
  under a named release decision, may take a row off the GA path. The row keeps its raw verdict
  and grants no PASS, and the release notes list every row taken off the GA path that way, with
  its raw verdict.
- Agents preparing a release produce the rc tag and receipts; the GA cut itself follows the
  maintainers-own-releases rule above, which the release-manager delegation meets.
- Every release page, patch or minor, rc or GA, carries full notes in the shape of
  `docs/process/release-notes.md`: a part for humans first, then the full record for AI agents and operators.
- LCM-X for Claude Code is its own release unit: annotated `claude-code-v<version>` tags on a
  `main` commit, with its own gate (the unit's audit gate on real sessions R1-R10, the growth check
  and the CLI smoke) and no rc tag. The rc-first rule and Phases A-D above govern Hermes `v*`
  releases only. The rules are in `bench/specs/RELEASE-READINESS-V1.md`, "Claude Code unit
  releases"; the steps are in `docs/process/claude-code-unit-release.md`.
