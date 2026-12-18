# Contributing to LCM-X

Thanks for contributing to LCM-X, Electric Sheep's independent Lossless Context Memory extension
for Hermes. The project preserves its MIT license, original commit authorship, and links to
`stephenschoettler/hermes-lcm` as upstream evidence and attribution.

Read [AGENTS.md](AGENTS.md) before opening work. It defines the lossless-data, Hermes
compatibility, validation, review, and merge invariants for contributors, maintainers, and bots.

LCM-X is the project name. From v0.24.0 (#471) the installed plugin and
directory are `hermes-lcm-x` and the runtime context engine is `lcm-x`; the
bundled skill keeps the name `hermes-lcm`. `hermes-lcm` / `lcm` are the legacy
v0.23.x identifiers, accepted only through the documented migration path.

## Workflow
### Start With An Accepted Issue

Use the GitHub issue forms in `electricsheephq/lcm-x`:

- bugs and regressions need current-`main` reproduction or a named mandatory-invariant
  violation, supported-path impact, and an affected commit SHA;
- features and design changes need maintainer acceptance before a PR becomes ready for review;
- concrete follow-ups need an issue instead of being buried in review comments.

Keep one independently reproducible problem per issue; a new trigger of a root cause that already
has an open issue goes on that issue (AGENTS.md, filing rule). Search open and closed issues and PRs
before filing, and retain upstream links and contributor credit. A label, bot assessment,
unmerged upstream PR, or reviewer severity is evidence—not proof.

### Reporting with your agent

- From the next release, ask your Hermes agent to "report a problem with LCM-X".
  It shows you the draft first and files nothing without your explicit yes.
- Use the [bug report form](https://github.com/electricsheephq/lcm-x/issues/new?template=bug_report.yml),
  including the plugin version and source from `hermes plugins list --json` and `hermes --version`.
- Report security problems privately; see [SECURITY.md](SECURITY.md).
- Problems in Hermes itself belong in [NousResearch/hermes-agent](https://github.com/NousResearch/hermes-agent/issues).

### Branch And Commit

Create a focused branch from current `main` in your clone of
`https://github.com/electricsheephq/lcm-x.git`. Common branch prefixes are `fix/`, `feat/`,
`docs/`, `test/`, and `chore/`.

Use focused commits with clear subjects such as `fix: ...`, `docs: ...`, or `test: ...`. Do not
mix unrelated cleanup, generated secrets, customer data, live Hermes configuration, or local
authentication state into a change.

- Please don't change version numbers or create tags. Add a changelog fragment under
  `changelog.d/` (see its README) instead of editing `CHANGELOG.md`; maintainers fold fragments into
  `CHANGELOG.md` when they cut a release.

### Pull Requests

Use `.github/PULL_REQUEST_TEMPLATE.md` and link the accepted issue. Record:

- exact base and head SHAs;
- scope, non-goals, root cause, invariant owner, and why the change is at the correct layer;
- Hermes host-contract and lossless-data impact;
- real-behavior evidence separately from tests and CI;
- focused and default validation with exact commands and results;
- release-note impact and preserved upstream attribution.

Bug regressions should fail on the recorded base and pass on the candidate. Features must retain
backward-compatible defaults unless their accepted issue approves a breaking change and migration.

### Validation

Run the narrowest focused regression first. GitHub Actions is authoritative for the full Python
matrix. The repository defaults are:

```bash
pytest tests/test_lcm_core.py tests/test_lcm_engine*.py tests/test_packaging_install.py -q
pytest -q
bash -lc 'ulimit -n 1024 && python -m pytest tests/ -q'
ruff check .
python -m compileall -q .
python -m py_compile scripts/import_lossless_claw.py
bash -n scripts/install.sh
git diff --check
git diff --cached --check
```

Workflow changes should also run:

```bash
actionlint
```

If your PR only touches a narrow surface area, include the focused command too. Example:

```bash
pytest tests/test_lcm_command.py -q
```

Packaging or install-flow changes should also verify the standalone user-plugin path:

```bash
export HERMES_HOME=/tmp/hermes-lcm-smoke
mkdir -p "$HERMES_HOME/plugins"
git clone https://github.com/electricsheephq/lcm-x "$HERMES_HOME/plugins/hermes-lcm-x"
# then enable `hermes-lcm-x` in plugins.enabled and set context.engine: lcm-x
hermes plugins list
```

Run `actionlint` when workflows change. If a check does not apply, leave it unchecked and explain
why in the PR.

### Review And Landing

Maintainers use the protected-main `.agents/skills/land-pr/SKILL.md`:

- enforcement is exact-head CI: all nine checks (including `bench-tests`, `tests-ran`, and `differential`) must pass on the pinned
  `headRefOid` with trusted workflow identities;
- AI review is recorded evidence, not enforcement: every PR needs at least one independent
  review of the exact head, and review-provenance-policy or LCM memory-preservation risk (the
  `scripts/maintainer_gate.py` hint) adds a distinct adversarial review from a different model
  than the author; at landing, after merge authority is established, a merge receipt comment
  lists pointers only and names the author and reviewer models, or `REVIEW_SKIPPED: <lane> —
  <reason>` for the owner to decide;
- every review thread is resolved before merge; a bot thread is resolved only after a reply
  that records its disposition;
- accepted issues, exact-head state, and product/security decisions are re-fetched before merge;
- enqueue the reviewed head through the merge queue's `enqueuePullRequest` mutation pinned to `expectedHeadOid: <head>` (the form in AGENTS.md) after checks pass and threads are resolved, never with `gh pr merge`, which requests auto-merge on a pull request whose merge state is UNSTABLE; never squash,
  rebase, direct-main push, auto-merge, or bypass outside a recorded owner emergency. Do not update the branch first; stop on dequeue.

After merging, maintainers verify the merge commit is current `main`, linked issue disposition,
and the required checks on the exact merge commit. Maintainers curate user-facing release notes;
commit lists or model output do not replace those notes.

Releases are rc-first: any release containing product code (anything outside `bench/`,
`docs/`, `tests/`, and `.github/release-notes/`) ships as a `vX.Y.Z-rcN` prerelease and must
pass the live gauntlet in `bench/specs/RELEASE-READINESS-V1.md` before the GA tag. The GA
commit may differ from the passing rc tree by exactly the added release-notes file.

## Automation Boundary

AI and bot output is proposal and evidence by default. Models may triage, reproduce, implement,
test, and review, but deterministic tooling must re-fetch live state before any authorized write.
Model output alone cannot close, label, assign, push, approve, or merge. Automated repair is
opt-in and limited to the exact accepted issue and current gate. AI reviews are recorded
evidence; they do not create write or merge authority. Public sensitive disclosure remains an explicit maintainer decision.

Use the read-only `.agents/skills/triage-backlog/SKILL.md` for one issue, pull request, or duplicate
cluster at a time. Invoking it does not authorize backlog sweeps or GitHub writes. Routine labels,
assignees, and milestones still need one exact maintainer authorization and live read-back;
public sensitive disclosure and close/reopen actions retain stronger owner and lifecycle gates.
The code owner's delegated release manager (AGENTS.md, Maintainer And Bot Roles) holds maintainer
authority and stands for the code-owner approval for the actions listed there. The triage agent
holds the narrower triage delegation listed there, and its decision is the maintainer
authorization for the labels, placements, comments, register rows, closes and reopens that
delegation lists; other bots and contributor agents stay proposal-only.
Open executable upstream work remains an active continuation instead of silently becoming an
archive-only or closed record.

## AI-assisted contributions

AI tools are welcome here. We ask that you:

- say in the issue or PR when an agent drafted it;
- review it yourself, and stay accountable for it, including answering review questions;
- open issues and PRs only when a person has decided to. Agents filing on their own are not welcome.

PRs that appear to be generated without a person involved (no linked issue, no test evidence)
may be closed with a link to this section.
