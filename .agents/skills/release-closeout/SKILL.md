---
name: release-closeout
description: Close out an electricsheephq/lcm-x release once its GA tag is published. Close the issues it fixes, move what stays open off the shipped milestone, thank contributors in the release notes, and close the milestone. Use at every GA tag, patch or minor. At an rc tag, use only the comment step.
---

# Release closeout

Most LCM-X fixes merge into a `release/*` branch. GitHub closes an issue from `Fixes #N` only when the pull request
merges into the default branch, so these issues stay open after their fix ships unless someone closes them. This
closeout closes them when the release that ships the fix is published.

Without it, fixed issues stay open. On 2026-12-05, #3058 was still open, although its fix shipped in v0.30.4 on
2026-11-26. The v0.31.1 milestone, tagged 2026-12-03, still held four open issues that nobody had moved.

The release manager runs the closeout at every GA. The release is not done until step 5 passes.

## At an rc tag

On each issue whose fix the rc carries, comment: "In <rc tag> (PR #N). Closes at the GA that ships it."
Close nothing.

## At a GA tag

1. **List what shipped.**
   - The pull requests merged between the previous GA tag and this one on the release line:
     `git log --first-parent --format='%H %s' <previous GA>..<GA>`.
   - The issues each one cites: `gh pr view <N> --json closingIssuesReferences,body`, covering `Fixes`, `Closes`
     and `Refs`.
   - Every issue on the release's milestone.
2. **Check each cited issue against its own acceptance**, item by item. Use its "Done when" or acceptance list.
   - **Met in this GA on every line the issue names.** That means the release line, plus `main` when the issue names
     it or the next release is cut from `main`. Close it as completed. The comment names the tag and the pull
     requests. For a data-integrity issue, it also says what was checked.
   - **Met on the release line but not yet on `main`.** Keep it open. Comment "Shipped in <GA>; open for the port to
     `main`." Move it to the milestone of the next release cut from `main`.
   - **Partly met.** Keep it open, and comment on what shipped and what remains. Never close a parent because a
     child is done.
3. **Empty the release milestone.** Move every issue still open on it to the next release or theme milestone, with a
   one-line reason. Then close the milestone.
4. **Release notes** (`.github/release-notes/<tag>.md` and the GitHub release):
   - Each user-visible fix links its issue and pull request.
   - The known issues and open P0s are listed and linked.
   - A **Thanks** line names, by GitHub handle, each outside contributor whose pull request is in the release and
     each outside reporter whose issue it fixes. Keep upstream credit and links, as AGENTS.md requires.
5. **Read back.**
   - Every issue closed in step 2 shows CLOSED with reason COMPLETED.
   - The milestone is closed.
   - The release page shows the notes.
   - Record the counts in the release record: closed, kept open with a reason, and moved.

## Who closes what

- The release manager runs this closeout.
- The triage agent (AGENTS.md, Maintainer And Bot Roles) closes three kinds of issue:
  - duplicates;
  - quiet items that are not planned;
  - issues a closeout missed whose fix is already in a published release.
- Every close leaves a comment with the reason, a pointer, and what would reopen it. Every close is read back.
