# Release notes

Every LCM-X release page, patch or minor, rc or GA, carries full notes. People read the top of the page to decide
whether to upgrade, and agents and operators need the complete record, so a page has two parts in this order: one for
humans, then one for AI agents and operators. The Hermes v1.0.0 release page is the model for the first part. A page
never sends its readers to a later release for its notes.

The release manager writes the notes in the GA notes pull request, as `.agents/skills/release-closeout/SKILL.md`
describes. The GA commit adds only the tagged notes file, `.github/release-notes/<tag>.md`.

## For humans

Plain words, for someone deciding whether to upgrade:

1. A title that says what the release is about, the release date, and the size of the release since the previous
   minor: commits, merged pull requests and files changed. Say when the figures include fixes that patches already
   shipped.
2. Two or three sentences on what changes for the people who use LCM-X.
3. **Highlights:** what got better, each said as an outcome, with one to three sentences on how it works and how to use
   it or turn it on. Name the setting and its default.
4. **Before you upgrade:** backups and schema changes; anything that sends data or spends money at the first restart,
   and how to preview it; changed defaults and how to keep the old behaviour; how to update; how to roll back.
5. A must-know safety step, when there is one, named by the actions a user takes.
6. **Known issues:** at most about five, each with what the user sees, its issue and the way out. Every known issue,
   with its details, is in the second part.
7. **Notable bug fixes:** what no longer goes wrong, in a user's words.
8. **Contributors:** every outside contributor whose pull request is in the release and every outside reporter whose
   issue it fixes, by GitHub handle, unless they declined credit; then the maintainers and testers. A security
   reporter is credited only when they want credit and crediting them does not increase risk (SECURITY.md), and only
   once the code owner approves the name. Items under private vulnerability handling stay out of the notes.

Lead with what got better. Warnings belong under Before you upgrade, the safety step and Known issues, never above
Highlights. Internal names, gate rows and decision numbers belong in the second part.

## For AI agents and operators

After a horizontal rule and a `# For AI agents and operators` heading comes the full record: every change with its
settings and pull requests; every known issue with how to recognise it and work around it; the upgrade, schema and
rollback details; and the qualification under `bench/specs/RELEASE-READINESS-V1.md`. A GA page gives its receipts and
any rows taken off the GA path. An rc page lists the rows planned for that rc, each marked pending until its receipt
exists. The page ends with a **Full Changelog** compare link.

## Skeleton

```markdown
# LCM-X vX.Y.Z: <what this release is about, in a few plain words>

**Release date:** <Month D, YYYY>
**Since vPREV:** <N> commits · <N> merged pull requests · <N> files changed.

> <Two or three sentences: what changes for the people who use LCM-X.>

# For humans

## ✨ Highlights

- **<What got better.>** <How it works, and how to use it or turn it on.> ([#PR](link))

## ⚠️ Before you upgrade

- <Backup, data sent or money spent at the first restart, changed defaults, updating, rolling back.>

## 🧭 Known issues

- **<What the user sees.>** ([#N](link)) <The way out.>

## 🐛 Notable bug fixes

- <What no longer goes wrong.> ([#PR](link))

## 👥 Contributors

- **@<handle>** <what they did> ([#PR](link)).

---

# For AI agents and operators

<The full record.>

**Full Changelog**: [vPREV...vX.Y.Z](https://github.com/electricsheephq/lcm-x/compare/vPREV...vX.Y.Z)
```

Write the Contributors section before the GA tag exists, from every pull request in
`git log <previous GA tag>..<passing rc tag> --merges` (for a page without an rc, end the range at the commit to be
tagged). A branch name is not authorship: `grep -v 'from electricsheephq/'` finds the pull requests from forks, but a
pull request from an `electricsheephq/` branch can carry an outside contributor's work. Check each pull request's
author, the authors of its commits and the credit it gives. Take outside reporters from the issues that every pull
request in the range fixes, not only the outside ones. Build that issue list before the notes are written.
