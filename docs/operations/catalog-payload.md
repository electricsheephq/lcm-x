# Catalog payload

Catalog installs use a generated runtime payload under `plugin/` on the append-only
`dist` branch. Source checkouts and `scripts/install.sh` retain their existing layout.
The payload is the conservative AST import closure of root `__init__.py` plus the
reviewed assets in `release/payload-assets.txt`. Conditional and lazy imports count.
No development trees ship. Adding a runtime asset requires reviewing the allowlist.
`optional` before a name means that older tags may lack the file; any other missing file stops the build.

The **Publish catalog payload** workflow builds from a `v*` tag's resolved commit.
Manual dispatch accepts an existing source tag, including historical backfills. It
uses the workflow token with `contents: write`, creates the first dist commit without
a parent, and makes every subsequent commit a child of the current dist head.
Pushes are ordinary fast-forward pushes. A rejection stops publication; the release
manager must inspect the reported rule and change settings if appropriate. The
workflow never bypasses a ruleset or retries with force.
Publication runs queue without cancellation (GitHub's finite limit is 100 pending runs).

The builder renders `plugin/README.md` from the reviewed
`scripts/payload/README.md.tmpl`. It contains catalog install/enable commands and
absolute source-SHA-pinned links, and is hashed in the manifest like every asset.
Builder version 2 adds this README and the `tooling_dirty` manifest field.
In SHA mode, the builder omits template links absent from the source commit and
records their source paths in `readme_omitted_links` (empty when none are omitted).

Each dist commit contains `plugin/` and `payload-manifest.json`. The commit message
is `payload: <tag> <source-sha>`; the workflow prints the dist SHA and attaches the
same manifest to the existing GitHub release. The release must be published (not a draft) before any dist
build or push; the workflow polls every 10 seconds for at most 10 minutes. If it
times out, nothing is pushed; re-run with `workflow_dispatch` once the release is published.
Repeating a tag/source pair reuses its existing dist commit and re-attaches that commit's stored manifest,
even when dispatch tooling has changed. An upload failure can be retried this way.

## Verify provenance

Resolve the source tag to its commit and compare it to `source_sha` in the manifest.
Use the builder and allowlist at the manifest's `tooling_sha` (which may differ from
the source SHA for backfills), and verify `allowlist_sha256`. From that clean
checkout, build into a fresh output directory:

```sh
python scripts/build_plugin_payload.py --source <source-sha> --out <fresh-output> --manifest <rebuilt-manifest.json>
```

Compare the rebuilt manifest with both the release asset and the manifest at the
exact dist SHA. Compare every sorted path, SHA-256, byte count, total, file count,
builder version, tooling SHA and allowlist hash. Hash the dist `plugin/` files as well; a manifest alone does
not prove the dist tree matches. Builder limits mirror the host at
[`6f7a7991`, `plugin_guard.py:102-104`](https://github.com/NousResearch/hermes-agent/blob/6f7a7991bb069db07ae74a479823ce8310f8c7e0/tools/plugin_guard.py#L102):
400 files, 10 MiB total, and 1 MiB per file. Symlinks are rejected, including links
outside the source tree. Every allowlist entry must match a tracked file.
SHA mode refuses uncommitted changes in the tooling checkout, including untracked
files. For hand runs only, `--allow-dirty-tooling` permits these changes and records
`tooling_dirty: true` in the manifest; clean builds record `false`. Reproducible
provenance verification requires clean tooling. CI uses a fresh tooling checkout.
Checkout mode refuses staged or unstaged tracked changes. Untracked receipts are
ignored and never selected. The drift gate rescans payload Python for reviewed
file-relative and dynamic-import sites in `tests/fixtures/payload-reviewed-sites.json`;
new or removed sites require review of the committed baseline.
The payload link check reads text as UTF-8. Invalid encoding and NUL bytes in
text files fail with the file name, while binary assets are skipped.
Files with a suffix in `PAYLOAD_TEXT_SUFFIXES` must be valid text; all other files
are checked as text only if they decode as UTF-8 and contain no NUL bytes.

## Catalog pin and rollback

The catalog entry uses the source repository URL, the immutable **dist commit SHA**
as `sha`, and `subdir: plugin`. Its version describes the source release. Do not
use the source commit as the payload pin or send source-installer users to `dist`.
Rollback re-pins the catalog to a retained previous dist commit, with its matching
version and `subdir`. Never rewrite or remove dist history.
Find the installed dist commit with `hermes plugins list` (short pin), or the full
`revision` in `$HERMES_HOME/plugins/.install-metadata.json`.
The dependency companion needs neither SHA: its command names a fixed source commit
(`LOCAL_EMBEDDINGS_COMPANION_COMMIT` in `config.py`), the same in the payload's README
and in what `lcm_doctor` prints. `after-install.md` names no command: Hermes shows that file in a
frame, where a long line breaks and cannot be copied.

## Scanner and consent boundary

The scanner remains enabled. The committed medium-or-higher baseline in
`tests/fixtures/catalog-scanner-findings.json` is `python_subprocess` (medium) in
`inactive_record.py` and `runtime_identity.py`, one occurrence each. The real-host
cell checks this baseline with plugin-guard-v17 on Hermes 1.0.3, 1.0.5, 1.0.7, 1.0.8, 1.1.0, 1.1.2 and
the pinned upstream main. Added or removed medium-or-higher occurrences fail the real-host cell;
critical findings fail. Hermes 1.0.3 and later treat a read-only `/proc/self/cgroup`
or `/proc/self/mountinfo` read as benign (`hermes_cli/plugins_install_scan_context.py`
`is_own_proc_read`), so the CPU detector's proc discovery in `cpu_capacity.py` no
longer produces the two `proc_access` (high) findings, and the candidate scans SAFE.
Older hosts reported them and scanned CAUTION; no path literal is disguised to change
that verdict. On these hosts the historical 0.28.1 payload scans CAUTION: a docstring
in its `ingest_pem_scan.py` names a PEM header line, which the `embedded_private_key`
rule flags (high in a docstring); later payloads reword it.

The real-host cell uses isolated local Git transport and the ordinary catalog,
scanner, checkout, revision metadata and engine loader. It proves those mechanics
on the pinned hosts; it does not prove network distribution or publication.
Adding tools can require explicit catalog repin consent. The 0.28.1-to-candidate
unattended repin must raise `RepinConsentRequired` and preserve the installed
revision. A successful reviewed catalog install does not prove a consent-free
update; CAUTION may also require confirmation on other update paths.
