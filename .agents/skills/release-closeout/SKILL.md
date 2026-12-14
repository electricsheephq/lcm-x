---
name: release-closeout
description: Close out an electricsheephq/lcm-x release. Before the GA tag, write the GA notes in the shape of docs/process/release-notes.md, with the known issues and contributor thanks. After the GA is published, close the issues it fixes, move what stays open off the shipped milestone, and close the milestone. Use at every plugin GA tag (vX.Y.Z), patch or minor. At an rc tag, use only the comment step.
---

# Release closeout

Most LCM-X fixes merge into a `release/*` branch. GitHub acts on a closing keyword such as `Fixes #N` only when the
pull request merges into `main`. So these issues do not close on merge, and stay open after their fix ships unless
someone closes them. This closeout closes them after the release that ships the fix is published.

Without it, fixed issues stay open. On 2026-12-05, #3058 was still open, although its fix shipped in v0.30.4 on
2026-11-26. The v0.31.1 milestone, tagged 2026-12-03, still held four open issues that nobody had moved.

The release manager runs the closeout at every plugin GA (`vX.Y.Z`). The release is not done until step 5 passes. A
Claude Code unit release (`claude-code-v*`) has no release candidate and follows
`docs/process/claude-code-unit-release.md`. At one, find the fixes it ships by comparing its published asset with the
last published `claude-code-v*` release, and run step 2 for those issues only: the published unit release counts as
their GA for the Claude Code line only. Read back those closes, and post the counts on its candidate pull request.

Leave every issue and pull request under private vulnerability handling out of all the steps below, including closes
made under this skill: no rc comment, no link or Thanks entry in the notes, and no close, reopen or milestone move.
The code owner handles them. That covers any item tied to a security advisory, a SECURITY.md contact-request issue,
and any `security` issue the code owner has not cleared for public handling in a comment on the issue; if unsure, ask
the code owner. A `security` entry or a security reporter's name in the notes also needs the code owner.

## At an rc tag

On each issue whose fix this rc carries for the first time, comment: "In <rc tag> (PR #N). The release closeout checks
it after the GA that ships it." Close nothing.

The rc page takes the shape in `docs/process/release-notes.md` too. Check the notes file for it before the tag, and
the page once the rc is published: both parts in order, and the qualification marked pending. Correct the page where
it falls short.

## Before the GA tag: the GA notes

The GA commit may differ from the passing rc only by its release notes, so everything the notes need goes into the GA
notes pull request before the tag:

- The notes take the shape in `docs/process/release-notes.md`: a part for humans first (what got better and how it
  works, how to upgrade, a short list of known issues with the way out, notable fixes, contributors), then the full
  record for AI agents and operators. Every release gets full notes, patch or minor.
- Each user-visible fix links its issue and pull request.
- The known issues and the open P0s are listed and linked in the second part, with a link to the named-limits register
  (#3367).
- The **Contributors** section names, by GitHub handle, each outside contributor whose pull request is in the release and each
  outside reporter whose issue it fixes, unless they declined credit. A security reporter is credited only when they
  want credit, crediting them does not increase risk (SECURITY.md) and the code owner approves the name. Keep
  upstream credit and links, as AGENTS.md requires.

## After the GA is published

1. **List what shipped.**
   - The pull requests merged between the previous GA tag and this one on the release line: `git log --first-parent
     --format='%H %s' <previous GA>..<GA>`. A pull request merged into another pull request's branch is not on that
     list, so also read the `Merge pull request #N` subjects in `git log --merges --format='%s' <previous GA>..<GA>`.
   - The issues each one cites, from its body and commit messages (`Fixes`, `Closes` and `Refs`). Do not rely on
     `closingIssuesReferences`: it is empty for pull requests into `release/*`. For a cited issue closed as a
     duplicate, take the open issue it points to instead; for the named-limits register (#3367), take the row's own
     issue.
   - Every issue on the release's milestone, cited or not.
2. **Check every issue from step 1 against its own acceptance**, item by item. Use its "Done when" or acceptance list;
   a bug without one is checked against its repro and expected result, and every trigger added to it or folded into it
   is an acceptance item. A citation is a lead, not proof: an issue whose acceptance needs no shipped fix (an
   investigation, a report or a document) is checked against that acceptance only. For an issue that needs a shipped
   fix, the fix must be in a published GA release on every release line the issue names (a release candidate does not
   count), and merged on `main` unless the issue records that `main` is not affected. An issue that names no release
   line takes the lines of its milestone's release and of every release whose pull request cites it, and with neither
   it still needs the fix in a published GA; work that ships in no release (docs, bench or process) needs only `main`.
   If an issue from step 1 was already closed as completed (for example by a `Closes` keyword on a `main` merge) but
   does not pass this check, reopen it first. An issue closed as a duplicate stays closed, because its fix is tracked
   on the issue it points to; so does an issue closed as not planned.
   - **Met on all of those lines:** close it as completed. The comment names the tag and the pull requests. For a
     data-integrity issue, it also says what was checked. Before closing an issue listed in `ISSUES` in
     `bench/instruments/reliability/cells.py`, look at the latest reliability results recorded for every release line
     it needs and for `main` (not a pull request run): if closing it would leave a failed bar of a cell it targets
     with no other open target that covers that bar on that host and transport, keep it open and say why, because the
     reliability gate (G-REL-1) counts a failed bar as covered only by an open target issue.
   - **Met, but missing on a line:** keep it open. Comment which lines still need it, for example "Shipped in <GA>;
     open for the port to `main`." Move it to the milestone of the next release that would carry the missing line.
   - **Partly met:** keep it open, and comment on what shipped and what remains. Never close a parent because a child
     is done.
   - **A named limit whose fix shipped:** mark its row in the register (#3367) fixed in <GA>.
3. **Empty the release milestone.** Move every issue and pull request still open on it to the next release or theme
   milestone, with a one-line reason, except issues under private vulnerability handling, which the code owner moves.
   Close the milestone once nothing open remains on it except items left to the code owner.
4. **Check the published notes.** If a known issue or a Contributors entry is missing, or the page does not have the
   shape in `docs/process/release-notes.md`, the tagged notes file cannot change. Edit only the GitHub release page,
   and carry the correction into the next release's notes. A rerun of the release workflow for that tag writes the
   tagged file's text back over the page, so after a rerun apply the correction again.
5. **Read back.**
   - Every issue closed in step 2 shows CLOSED with reason COMPLETED.
   - The milestone is closed and holds no open issue or pull request except items left to the code owner, and every
     moved item shows its new milestone.
   - The release page shows the notes.
   - Post the counts as a comment on the GA notes pull request: closed, kept open with a reason, and moved.

## Who closes what

- The release manager runs this closeout.
- The triage agent closes and reopens under its own delegation in AGENTS.md (Maintainer And Bot Roles). Its kinds of
  close and its limits are in that bullet.
- Every close leaves a comment with the reason, a pointer, and what would reopen it. Every close is read back.
