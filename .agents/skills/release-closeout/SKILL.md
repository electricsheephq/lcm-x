---
name: release-closeout
description: Close out an electricsheephq/lcm-x release. Before the GA tag, put the known issues and contributor thanks in the GA notes. After the GA is published, close the issues it fixes, move what stays open off the shipped milestone, and close the milestone. Use at every GA tag, patch or minor. At an rc tag, use only the comment step.
---

# Release closeout

Most LCM-X fixes merge into a `release/*` branch. GitHub acts on a closing keyword such as `Fixes #N` only when the pull
request merges into `main`. So these issues do not close on merge, and stay open after their fix ships unless someone
closes them. This closeout closes them after the release that ships the fix is published.

Without it, fixed issues stay open. On 2026-12-05, #3058 was still open, although its fix shipped in v0.30.4 on
2026-11-26. The v0.31.1 milestone, tagged 2026-12-03, still held four open issues that nobody had moved.

The release manager runs the closeout at every GA. The release is not done until step 5 passes.

Leave every issue and pull request under private vulnerability handling out of all the steps below, including closes
made under this skill: no rc comment, no link or Thanks entry in the notes, and no close, reopen or milestone move. The
code owner handles them.

## At an rc tag

On each issue whose fix the rc carries, comment: "In <rc tag> (PR #N). The release closeout checks it after the GA that
ships it." Close nothing.

## Before the GA tag: the GA notes

The GA commit may differ from the passing rc only by its release notes, so everything the notes need goes into the GA
notes pull request before the tag:

- Each user-visible fix links its issue and pull request.
- The known issues and the open P0s are listed and linked, except issues under private vulnerability handling (see
  above).
- A **Thanks** line names, by GitHub handle, each outside contributor whose pull request is in the release and each
  outside reporter whose issue it fixes. Keep upstream credit and links, as AGENTS.md requires.

## After the GA is published

1. **List what shipped.**
   - The pull requests merged between the previous GA tag and this one on the release line:
     `git log --first-parent --format='%H %s' <previous GA>..<GA>`. A pull request merged into another pull request's
     branch is not on that list, so also read the `Merge pull request #N` subjects in
     `git log --merges --format='%s' <previous GA>..<GA>`.
   - The issues each one cites, from its body and commit messages (`Fixes`, `Closes` and `Refs`). Do not rely on
     `closingIssuesReferences`: it is empty for pull requests into `release/*`.
   - Every issue on the release's milestone, cited or not.
2. **Check every issue from step 1 against its own acceptance**, item by item. Use its "Done when" or acceptance list.
   The fix must be in a published GA release on every release line the issue names (a release candidate does not
   count), and merged on `main` unless the issue records that `main` is not affected. If an issue from step 1 was already
   closed as completed (for example by a `Closes` keyword on a `main` merge) but does not pass this check, reopen it
   first. An issue closed as a duplicate stays closed, because its fix is tracked on the issue it points to; so does an
   issue closed as not planned.
   - **Met on all of those lines:** close it as completed. The comment names the tag and the pull requests. For a
     data-integrity issue, it also says what was checked.
   - **Met, but missing on a line:** keep it open. Comment which lines still need it, for example "Shipped in <GA>;
     open for the port to `main`." Move it to the milestone of the next release that would carry the missing line.
   - **Partly met:** keep it open, and comment on what shipped and what remains. Never close a parent because a child
     is done.
3. **Empty the release milestone.** Move every issue still open on it to the next release or theme milestone, with a
   one-line reason, except issues under private vulnerability handling, which the code owner moves. Then close the
   milestone.
4. **Check the published notes.** If a known issue or a Thanks entry is missing, the tagged notes file cannot change.
   Edit only the GitHub release page, and carry the correction into the next release's notes.
5. **Read back.**
   - Every issue closed in step 2 shows CLOSED with reason COMPLETED.
   - The milestone is closed.
   - The release page shows the notes.
   - Post the counts as a comment on the GA notes pull request: closed, kept open with a reason, and moved.

## Who closes what

- The release manager runs this closeout.
- The triage agent closes under its own delegation in AGENTS.md (Maintainer And Bot Roles), with that bullet's limits.
  It may close duplicates, quiet items that are not planned, named limits folded into the register, and issues a
  closeout missed whose fix is in a published GA. It never closes a P0 or P1 issue or a tracker, and
  never closes a `data-integrity` or `security` issue as not planned.
- Every close leaves a comment with the reason, a pointer, and what would reopen it. Every close is read back.
