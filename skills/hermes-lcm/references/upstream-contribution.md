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

## An accepted issue is a hard gate

Feature and design changes need maintainer acceptance **before** a PR is
reviewable, and the PR template requires the linked issue. Search open and closed
issues first; if none covers the change, file one and wait for acceptance. A
branch, a green test run, a bot label, or a reviewer severity is evidence, not
permission.

Bug fixes take a different path: reproduction on current `main` plus a named
mandatory-invariant violation, and the regression must fail on the recorded base
and pass on the candidate.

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
