# Contributing upstream to LCM-X

Governance lives in the checkout's `CONTRIBUTING.md`, `AGENTS.md`, and
`.github/PULL_REQUEST_TEMPLATE.md`; read them there. What follows is only what
changes *where you work* and *whether a PR can be reviewed at all*.

## Base on `upstream/main`, never on the Hermes catalog or the fork's own branch

The Hermes plugin catalog pins a fixed commit for `hermes-lcm-x` and that pin
lags the project by many releases. A catalog install also performs no skill
linking, so it yields the engine without the bundled skill docs. Neither is a
development target:

- branch off current `main` in a clone of `electricsheephq/lcm-x`;
- treat the fork's `dev` as a staging area, not a PR base;
- the project's own governance is the authority, not the catalog entry.

A long-idle fork drifts fast. Measure the gap before planning, rather than
assuming it:

```bash
git fetch upstream
git rev-list --count HEAD..upstream/main
git diff --name-only $(git merge-base HEAD upstream/main)..upstream/main | wc -l
```

Then compute the file overlap to choose merge vs. rebase:

```bash
comm -12 <(git diff --name-only upstream/main..HEAD | sort) \
         <(git diff --name-only $(git merge-base HEAD upstream/main)..upstream/main | sort)
```

When the local changes are mostly new files, cherry-pick them onto a branch from
`upstream/main`. A plain merge of a large upstream delta resolves conflicts
across hundreds of files for no benefit.

### Executing the rebase

Tag the current branch before rewriting anything, so the old tip stays reachable:

```bash
git tag -f backup/<branch>-before-rebase HEAD
git log --oneline upstream/main..HEAD      # the commits to carry
git checkout -b <feat|fix>/<topic>-upstream upstream/main
git cherry-pick <sha> <sha> ...            # oldest first
```

`CHANGELOG.md` is the recurring conflict: upstream rewrites the whole
`## Unreleased` section between releases, so every cherry-picked changelog hunk
collides. Resolve it in two moves rather than hand-merging the section — take
upstream's file whole, then re-add your own bullet in the current unreleased
block:

```bash
git checkout --ours CHANGELOG.md    # upstream's version wins
git add CHANGELOG.md
# then edit the vX.Y.Z block to re-insert your entry
GIT_EDITOR=true git cherry-pick --continue
```

A later cherry-pick that re-touches the same bullet conflicts again; taking
`--ours` each time is correct, since the bullet is already present in its final
form.

### Verifying the rewrite did not corrupt a file

Confirm a carried file is unchanged with a blob comparison, not `diff`:

```bash
git show backup/<branch>-before-rebase:path/to/file | md5sum
git show HEAD:path/to/file | md5sum
```

`diff` is the wrong tool here. With `core.autocrlf=true`, a CRLF working copy
against an LF blob reports *every line* as changed and reads as corruption when
the content is identical. Compare blobs, or `diff --strip-trailing-cr`. A plugin
shipped for multiple platforms should stay LF in the repo.

### Proving test failures are pre-existing

A local suite run on Windows will show failures that have nothing to do with the
change — tests that shell out to `bash` and run `install.sh` under MSYS fail on
the WSL-path warning. Establish a baseline instead of arguing about it:

```bash
git worktree add C:/path/to/scratch/<name>-baseline upstream/main
# run the same test file there; compare the failed/passed counts
```

Pass the worktree path as a native forward-slash path (`C:/Users/...`). An MSYS
`/c/Users/...` argument is not translated, and git creates a literal `C:/c/Users`
directory that then looks like a missing worktree. Remove it when done
(`git worktree remove --force <path>`) so it does not linger.

Equal failure counts on the clean `upstream/main` worktree and on the branch prove
the failures are environmental. Report them that way in the PR: state the
platform, give the counts, and note that CI (Linux) is authoritative per
`CONTRIBUTING.md` — never claim a local suite passed when it did not.

## An accepted issue is a hard gate

Feature and design changes need maintainer acceptance **before** a PR is
reviewable, and the PR template requires the linked issue. Search open and closed
issues first; if none covers the change, file one and wait for acceptance. A
branch, a green test run, a bot label, or a reviewer severity is evidence, not
permission.

Bug fixes take a different path: reproduction on current `main` plus a named
mandatory-invariant violation, and the regression must fail on the recorded base
and pass on the candidate.

A cross-cutting plugin bug is worth filing from a config/branch review even when
the symptom is only "this setting did nothing". The strongest shape names the
exact call site, the correct accessor that exists but is not used, and the
inconsistency that proves it is a bug rather than a design choice — for example
config resolution reading `os.environ["HERMES_HOME"]` where
`get_hermes_home_override()` exists and is used elsewhere in the same plugin. A
second, independent effect of the same root cause strengthens the report: state
the observable evidence (which home `lcm_status` names, which database file
grows) rather than the symptom.

## Landing mechanics that constrain how you commit

- **Merge commits only** — no squash, no rebase, no direct push to `main`. Shape
  the branch so its commit series is what should be kept.
- Enforcement is **exact-head CI**: the required checks must pass on the pinned
  head SHA, so any push after a review invalidates it.
- Releases are **rc-first** for anything outside `bench/`, `docs/`, `tests/`, and
  `.github/release-notes/`.
- Use a `fix/`, `feat/`, `docs/`, `test/`, or `chore/` branch prefix.

## Validation

`CONTRIBUTING.md` carries the authoritative command list. Two things bite:

- `bash -n scripts/install.sh` is in the default set, so a shell-syntax break
  fails even a change that only touches the Windows installer.
- Packaging and install-flow changes must also exercise the standalone
  user-plugin smoke path: clone into `$HERMES_HOME/plugins/hermes-lcm-x`, enable
  it, and confirm with `hermes plugins list`.

## Attribution

The project preserves original commit authorship and its links to the upstream
Hermes-LCM. Retain upstream links and contributor credit in anything you propose.
