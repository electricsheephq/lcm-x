# Operator guide

This page holds the detailed install, activation, configuration, diagnostics,
and slash-command reference for LCM-X. The README stays focused on first-run
adoption; this file is the operator reference.

`LCM_NATIVE_RECOVERY`: removed in v0.25.0; ignored if set (`true` logs one WARNING each time the plugin loads)

## Requirements

- Hermes Agent with the pluggable context engine slot ([PR #7464](https://github.com/NousResearch/hermes-agent/pull/7464))
- Python 3.11+
- No required third-party runtime dependencies. `tiktoken` is used if available; otherwise LCM falls back to character-based token estimates. `/lcm status` and `/lcm doctor` show which one is active (`token_counter: tiktoken` or `token_counter: char_estimate`; `not_loaded` before anything has been counted in the process). `regex` is used if available to apply timeouts to message ignore patterns; if it is not installed, message-level regex filtering is disabled with a warning rather than running unbounded stdlib `re` matches.
- Images in structured message content (list parts of type `image`, `image_url` or `input_image`, and multimodal tool results) count at the host's per-image price (`agent.image_token_cost`, default 1,500 tokens), not by the characters of the encoded image. Image data inside plain text content counts as text.

## Install

Canonical install path: clone LCM-X into the plugin directory `hermes-lcm-x`.

```bash
git clone https://github.com/electricsheephq/lcm-x \
  "${HOME}/.hermes/plugins/hermes-lcm-x"
```

For a profile-specific install:

```bash
git clone https://github.com/electricsheephq/lcm-x \
  "${HOME}/.hermes/profiles/myprofile/plugins/hermes-lcm-x"
```

From an existing checkout, install a symlink:

```bash
./scripts/install.sh
# Optional profile-aware install:
HERMES_PROFILE=myprofile ./scripts/install.sh
```

The installer exposes both the plugin checkout and the bundled
`skills/hermes-lcm` package in the matching global/profile skill tree. It is
safe to run from a checkout already cloned into the canonical plugin path and
refuses a conflicting plugin or skill path before creating either link. When it
finds a pre-0.24 install (`plugins/hermes-lcm`, or a `config.yaml` that enables
`hermes-lcm` / selects `context.engine: lcm`) it prints the migration steps in
[Migrate from hermes-lcm](#migrate-from-hermes-lcm-v023x-and-earlier) and never
deletes the old directory. With Hermes available it enables core through the host,
which updates `config.yaml`, unless a separate older copy requires migration first.
It installs the optional local-embeddings companion through native host consent;
companion failure prints a retry and preserves successful core installation and
full-text recall. Context-engine selection remains manual. `HERMES_PROFILE` selects
the named profile; with a root-shaped home, unset or `default` explicitly selects the root, overriding sticky
profile selection. `HERMES_HOME` sets the install root, also used in printed commands.
A profile-shaped `HERMES_HOME=<root>/profiles/<name>` selects that profile; a conflicting `HERMES_PROFILE` is refused before links.
The installer accepts only canonical lowercase, unpadded ASCII profile names
(1–64 letters/digits, `_` or `-` after the first character). Use
`HERMES_PROFILE=default ./scripts/install.sh` for `Default` and
`HERMES_PROFILE=work ./scripts/install.sh` for padded `Work`; aliases are refused
before links or host calls and remain available through the native Hermes CLI.

## Activate

The plugin has two names:

- plugin manifest name: `hermes-lcm-x`
- runtime context engine name: `lcm-x`

Both must be configured:

```bash
hermes plugins enable hermes-lcm-x
hermes config set context.engine lcm-x
```

For a named profile, use `hermes -p <profile> …` in both commands.

If you edit Hermes' `config.yaml` by hand instead, add `- hermes-lcm-x` to the
`enabled:` list inside the `plugins:` block, and set `engine: lcm-x` inside the
`context:` block. Add a block or list only if the file has none: with the same
name twice, Hermes can't read the file and goes on with its last good settings,
or with its defaults if it has none.

Restart Hermes after changing plugin or context-engine config.

## Update

Stop Hermes first, every process that uses the profile: one that handles a turn while the files change
mixes old and new modules. Then check out the release that the
[releases page](https://github.com/electricsheephq/lcm-x/releases/latest) marks **Latest**, and start Hermes
again. `git pull` would follow `main`, the development line, and it fails in a clone that stands on a release.

If you cloned directly into the plugin directory:

```bash
cd "${HOME}/.hermes/plugins/hermes-lcm-x" && git fetch --tags && git checkout <tag>
```

For a profile-specific install:

```bash
cd "${HOME}/.hermes/profiles/myprofile/plugins/hermes-lcm-x" && git fetch --tags && git checkout <tag>
```

A clone from v0.23.x or earlier still lives at `plugins/hermes-lcm`. Stop
Hermes, update it in place (Hermes matches the manifest name, not the
directory), then make the config change in
[Migrate from hermes-lcm](#migrate-from-hermes-lcm-v023x-and-earlier) before
starting Hermes again:

```bash
cd "${HOME}/.hermes/plugins/hermes-lcm" && git fetch --tags && git checkout <tag>
# profile-specific:
cd "${HOME}/.hermes/profiles/myprofile/plugins/hermes-lcm" && git fetch --tags && git checkout <tag>
```

If you installed a symlink from a separate checkout, update that checkout and
rerun the installer (it is idempotent):

```bash
git -C /path/to/lcm-x fetch --tags && git -C /path/to/lcm-x checkout <tag> && /path/to/lcm-x/scripts/install.sh
```

A catalog install (`hermes plugins install hermes-lcm-x`) updates only through
the reviewed catalog pin: `hermes plugins update hermes-lcm-x`. LCM-X ships no
self-updater. An install pinned with `--ref <sha>` (outside the catalog) refuses
`hermes plugins update`; move it to the new reviewed commit with
`hermes plugins install https://github.com/electricsheephq/lcm-x --force --ref <40-character commit SHA>`
(the refusal prints that command).

Restart Hermes after updating — and restart every other long-running process
that imports Hermes or LCM-X, not only the gateway: for example a separately
launched web UI, dashboard, or custom runner. This applies after `hermes update`
as well as after an LCM-X update. A process that keeps running holds the old
modules in memory and mixes them with the new files on disk the next time it
imports one lazily. See
[Troubleshooting](#errors-in-one-process-after-hermes-update-or-an-lcm-x-update).

### While Hermes runs, leave the store's files alone

On macOS and Linux, SQLite's locks on a file belong to the whole process. When
any code in a Hermes process opens `lcm.db`, `lcm.db-wal` or `lcm.db-shm`
directly and closes it again, that process has lost its locks on this file, and
SQLite does not notice. If a second process writes to the same store, such as a
gateway next to Desktop, a terminal chat or a backfill, the store can be damaged
(#3534).

While an agent has the store open, LCM-X also holds the two long-lived ones of
these locks itself, in a way that such a read cannot take away (Linux and macOS).
Another program then no longer deletes the log that is in use, which is how a
store usually got damaged. The short locks of a write or a search that is just
running can still be lost, a short moment remains while the last agent on a
store closes, and a Hermes process with an older LCM-X has no protection at all.
So restart every Hermes process after an update, and keep to these rules:

- **Your own scripts and plugins:** do not open, copy, hash or zip these files in
  a process that has the store open. A separate program such as `cp` does not
  touch the locks, but its copy of a store in use can be incomplete.
- **A copy of the store:** `/lcm backup`. It also copies the `.records` file that
  some setups have beside the store. Without the `/lcm` commands, give SQLite's
  own program the full path, for example
  `sqlite3 -readonly ~/.hermes/lcm.db ".backup copy.db"`. Keep `-readonly`: without
  it, a wrong path makes an empty store and reports success. This command copies
  only `lcm.db`. If there is an `lcm.db.records` file beside it, stop Hermes first
  and copy that file with the same command too, as `copy.db.records`: the two
  belong to each other.
- **Maintenance from a second process,** for example a chunk backfill: first stop
  every Hermes process that uses the store, not only the gateway.
- **Restoring a backup:** only with every process that uses the store stopped:
  every Hermes process, and any SQLite tool such as `sqlite3` or a database
  browser. First move every file of the current store aside, that is every file
  whose name starts with `lcm.db` (its `-wal`, `-shm`, `.records` and
  `.records-journal` among them). Then put the backup's files in place, all of
  them under the store's names: `lcm.db`, and the `-wal` and `-shm` that belong
  to the backup if it has them (a copy taken with Hermes stopped does). A
  `/lcm backup` also writes a `.records` file named after the backup; it goes
  back as `lcm.db.records`, because the two belong to each other (see
  [records](records.md)). A backup put over the store while Hermes runs can be
  damaged as soon as another program opens it, for example a second Hermes
  process or a script. This also holds when a direct read in the running process
  has happened before: without LCM-X's own locks such a store could survive, with
  them it is damaged like any other restore under a running agent.
- **`@folder:`, `@file:` and the file browser:** from LCM-X v0.32.1 on, the
  store goes on Hermes' list of open databases when it opens. Once it is there,
  these three leave its files alone. If Hermes refuses the entry, the next
  opening tries again. Until Hermes restarts, the file browser refuses to open,
  download or rename them, and to rename their folder. Hermes compares the
  spelling of paths: on a Mac, write the folder with its real upper and lower
  case. Tested with Hermes v0.23.6, v1.0.2 and v1.0.3; LCM-X now requires
  Hermes 1.0.3 or newer. With an older LCM-X or Hermes, do not use these three
  on the Hermes folder.
- **Exporting a named profile, or cloning a profile with all its state:** Hermes
  copies the store's files without looking at that list. Do not do it from a
  running Hermes (`/export`, or the profile page of Desktop and the dashboard).
  Stop every Hermes process that uses the profile, then run
  `hermes profile export <name>` or
  `hermes profile create <new> --clone-from <name> --clone-all` in a terminal.
  Tested with the same three versions.
- **The store is already damaged:** see
  [Recover a damaged store](operations/recover-damaged-store.md).

### Rollback

Take a backup of the configured database file (by default `lcm.db`, with its
`-wal` and `-shm` companions) before every upgrade (`/lcm backup`, or a
quiescent copy as in [Upgrade to v0.23.1](#upgrade-to-v0231)). To roll back to
v0.23.3, reinstall v0.23.3 with `LCM_NATIVE_RECOVERY=true` and keep the
database file as it is,
never with native recovery off: v0.23.3 does not recognise the summary carrier
that v0.24.x puts in the host list, so with native recovery off its
compactions conflict on every attempt (with it on, v0.23.3 does not attempt a
publication), and restoring the pre-upgrade backup does not avoid that and
also drops rows stored since the backup. v0.23.3's native recovery needs a
Hermes build that installs the compression cancellation check
(`_compression_cancelled_check`); without it v0.23.3's native path returns the
list unchanged. The Hermes builds this rollback was tested on install it: 0.21.5
(`f97608f1`), 0.21.2 (`2d10969e`) and upstream main (`6f7a7991`, `2667c960`), all older
than the Hermes 1.0.3 that LCM-X now requires. Hermes 1.0.3 installs it too, but the
rollback has no recorded test there. Rolling back
to v0.23.3 (`hermes-lcm`) also reverts the v0.24.0 config migration before
Hermes restarts: `plugins.enabled` back to `hermes-lcm` and `context.engine:
lcm` (restore the `config.yaml` backup taken before the migration); otherwise
Hermes reports the engine as not found, runs the built-in compressor, and
those turns never reach the database file. A plugin-only rollback to v0.24.5
or later is supported only when survival fits have not projected rows and the
projection count is known. For a store whose survival fits projected rows, or
whose projection count is unknown, a plugin-only rollback needs v0.27.0 or later.
Check the `survival_fit` entry of `/lcm doctor` in Hermes' terminal or desktop
app (the short form in chats leaves the counts out): a positive or unknown `projected_count`,
or `count_lost`, requires that floor. This entry is history and does not change
the doctor's status. The `lcm_doctor` tool returns the record in its top-level
`survival_fit` field, or null when no fit is recorded; it is outside `checks`
and does not change `overall`. To roll such a store back to v0.24.5 through
v0.26.x, stop Hermes and move the configured database file (by default `lcm.db`,
with its `-wal` and `-shm` companions) aside and keep it. A
plugin-only rollback to a 0.24.x version older than v0.24.5 is supported only
for a store that no survival fit has touched. Two
checks establish that, and both must hold: `/lcm doctor` reports no
`survival_fit` entry, and the logs hold no `LCM survival fit applied` line for
that store. The doctor's entry alone can miss a fit, because the counter write
behind it can fail; the `LCM survival fit applied` line is logged before that
write, at WARNING, except that since v0.25.0 a routine exit fit
(`reason=exit_fit:`) logs it at INFO (#735), so search every level. The log check counts only when the logs cover the whole time since
the store's first v0.24.5 start and kept INFO records for every part of that
time that ran v0.25.0 or later: if log files were rotated away or are missing
for part of that time, or the logging level dropped INFO while v0.25.0 or later
ran, treat the check as not established. From v0.24.6 a
failed write also logs a WARNING that starts
`LCM survival-fit counter write failed`; v0.24.5 logs it at DEBUG. If you
cannot establish both checks, use the backup restore. Once a fit was applied,
with or without a projection, a plugin older than v0.24.5 cannot compact the stored rows
that the fit removed from the live context, and its compaction fails on every
pass (#620, #601). Stop Hermes (every process that uses the
profile) before you move or restore database files. Move the current database file (with its
`-wal` and `-shm` companions) aside and keep it: nothing is deleted, and its rows
are readable again once a version that can read them is installed (#601). Then
restore the database backup taken before the first v0.24.5 install (no earlier
version writes a projection, so that backup holds none) together with the
plugin, accepting that rows stored after that backup leave the LCM store: they
stay in the database file you moved aside, and the host session keeps only the
turns it still shows.

## Migrate from hermes-lcm (v0.23.x and earlier)

**BREAKING in v0.24.0** (#471): the plugin manifest is now `hermes-lcm-x` and
the context engine `lcm-x`. Hermes matches `plugins.enabled` against the
manifest name, not the install directory, so a config that enables only
`hermes-lcm` stops loading LCM-X after an update. Run exactly one LCM copy and
change the config while Hermes is stopped:

1. Stop Hermes (every process that uses this profile).
2. Update the code: `git fetch --tags && git checkout <tag>` in the existing clone
   (it may stay at `plugins/hermes-lcm`), or install a new checkout with
   `scripts/install.sh`.
3. Config: in `plugins.enabled`, replace `hermes-lcm` with `hermes-lcm-x`, and
   set `context.engine: lcm-x`.
   - With a separate older copy still installed (for example v0.23.x at
     `plugins/hermes-lcm` next to a new `plugins/hermes-lcm-x`), do not keep
     both names enabled: both copies would load. LCM-X detects that state, logs
     `Another LCM generation is already loaded`, and stays inert so only one
     copy writes `lcm.db`, but LCM-X itself is then not running.
   - Keeping `hermes-lcm` listed next to `hermes-lcm-x` is harmless only when
     `plugins/hermes-lcm` is this same checkout (an in-place clone, or the link
     `scripts/install.sh` reuses): one physical copy.
   - The legacy `context.engine: lcm` still selects LCM-X through an alias but
     logs a once-per-process `DEPRECATED LCM-X config` warning; `lcm_status`
     reports `identity_migration` and `lcm_doctor` reports an
     `identity_migration` `warn` check naming the exact change.
4. Start Hermes and verify: `hermes plugins list` shows `hermes-lcm-x` as enabled
   and `hermes-lcm` as not enabled (an old directory kept for rollback may
   still be listed), and the log shows
   `LCM plugin loaded — lossless context management active`.
5. Later, by hand: after verifying, remove a separate old directory and its
   `skills/hermes-lcm` link; keep it until then for rollback.

If the config is not updated, Hermes logs
`Context engine 'lcm' not found — falling back to built-in compressor` and runs
without LCM-X. The existing `lcm.db` is untouched, but turns handled while
Hermes runs without LCM-X (built-in compressor) are not in `lcm.db` and their
compacted content may not be recoverable. Therefore update the config before
restarting Hermes after the update.

Managed fleets (PCS / managed-plugin payloads) stay pinned to v0.23.x until
their config stages `hermes-lcm-x` in `plugins.enabled`. That staging is a
separate fleet-migration change owned outside this repository.

## Upgrade to v0.23.1

1. Resolve the effective database path from `LCM_DATABASE_PATH` or `lcm_status`.
   For an online backup, set `LCM_ENABLE_SLASH_COMMAND=true` in the old
   runtime's launch environment, restart that runtime so `/lcm` is registered,
   and then run `/lcm backup`. If Hermes or any other SQLite writer may still be
   running, this is the only supported online backup path.
2. Alternatively, stop Hermes and every other process that can write the
   database. After all writers are fully stopped, copy the configured database
   plus its matching `-wal` and `-shm` companions together as one quiescent
   snapshot. For the default path those companions are `lcm.db-wal` and
   `lcm.db-shm`; a custom database path uses the same suffixes. Do not copy these
   files separately while a writer is live.
3. Check out exact stable
   `v0.23.1@81d8d41197dddc4c09b57097f4955ebae32366a9`, update the
   plugin link if needed, and restart Hermes. Verify the SHA rather than trusting
   the tag name alone.
4. Send one normal message, then confirm `lcm_status` reports plugin version
   `0.23.1`, the exact loaded path/commit, and the expected database path.
   Verify the embedding provider, model, dimension, and privacy revision from
   `/lcm embed warmup` or an equivalent embedding-profile receipt; `lcm_status`
   alone does not expose that identity.
5. For a migration-shape audit, query that database with
   `SELECT value FROM metadata WHERE key = 'schema_version';`; the expected
   result is `5`.

No manual core migration or data import is required for the upgrade itself.
Existing v0.20-v0.23 databases remain on core schema version 5. Existing cloud
vectors from a pre-v0.23.1, revisionless identity are intentionally ineligible:
confirm the embedding-privacy setting (off by default, with experimental
filtering enabled by explicit `true`) and any active pattern catalog, run
`/lcm embed warmup`, and verify its reported
provider/model/dimension/privacy identity. Dry-run the selected corpus and
record its initial `remaining` count. The default page limit is 200, so allow no
more than `ceil(initial_remaining / 200)` apply pages plus one final dry-run
confirmation. Require `remaining` to decrease after every successful page and
stop immediately on an error or no progress; finish only when the final result
reports `remaining: 0`. Summary pages use `/lcm embed backfill --apply`.
Chunk pages use the same apply command with `--corpus chunks` and
`--confirm-raw-text`; `--corpus both --apply` likewise requires
`--confirm-raw-text` on every apply command. Until every selected corpus
finishes, semantic coverage is degraded and FTS remains the fallback.
Assertion, query-view, trajectory, and embedding families remain
additive/default-off and create derived state only when their workflows are
invoked. Temporal rollups are on by default from v0.27.0: the first session
bind creates the rollup tables and schedules background maintenance; set
`LCM_TEMPORAL_ROLLUPS_ENABLED=false` to opt out. If you later enable one of those stores, keep the pre-upgrade cold set
as the downgrade path rather than mixing old code with newly created sidecars.

Cloud embeddings are a separate operator decision. Known cloud providers
receive unfiltered copies by default under the `privacy:off` vector revision.
Set `LCM_EMBEDDING_PRIVACY_ENABLED=true` to opt in to the experimental filter.
When it is enabled, configure at least one recognized name in
`LCM_SENSITIVE_PATTERNS`. `LCM_SENSITIVE_PATTERNS_ENABLED` controls irreversible
durable redaction separately. Run `/lcm embed backfill` without `--apply` first.
Manual cloud chunk backfill requires `--confirm-raw-text`. Enable embeddings,
set the cloud provider, model and key, then restart Hermes. OpenAI-compatible
providers also need `LCM_EMBEDDING_BASE_URL`. From v0.32.0, on session bind the
worker registers the profiles and embeds eligible history using that key. On a
store with no registered profile, to review the estimate before any history is
sent, set `LCM_EMBEDDING_AUTO_CATCHUP_ENABLED=false` before that restart, run
`/lcm embed warmup` (it sends one probe word per model and registers the
profiles), then run `/lcm embed backfill --corpus both` without `--apply`.
With that setting, pending summaries are still embedded one batch per session
bind or new summary, also on a store whose summary profile is already current,
and chunks are sent only by a manual apply. Restart after a model change; with
that setting off, also run `/lcm embed warmup`. A change to
`LCM_EMBEDDING_STORE_DIM` alone needs `/lcm embed warmup`.

When temporal rollups are enabled, a bounded background pass can run at session
bind, after a new leaf summary is published, or when `lcm_recent` requests a
missing rollup. A busy or full maintenance queue defers work to a later pass.

## Verify

Run:

```bash
hermes plugins list
```

Expected signals:

- plugin list includes `hermes-lcm-x`
- selected context engine is `lcm-x`
- tool list includes 13 default schemas: `lcm_grep`, `lcm_recall`,
  `lcm_compute`, `lcm_compile_evidence`,
  `lcm_evidence_pack`, `lcm_recent`, `lcm_load_session`,
  `lcm_describe`, `lcm_expand`, `lcm_expand_query`, `lcm_status`, `lcm_inspect`,
  and `lcm_doctor`
- `lcm_query_state` and `lcm_retrieve` appear only with their backing flags on;
  `lcm_memory` appears only with `LCM_ENTITIES_ENABLED=1`;
  `LCM_DISABLED_TOOLS` can hide any of these tools
- ordinary skill discovery includes `hermes-lcm`; plugin-qualified explicit
  loading is `hermes-lcm-x:hermes-lcm` on hosts that support plugin skills

On the `main` line, output with all three opt-in flags enabled is:

```text
Plugins (1):
  ✓ hermes-lcm-x v0.30.0 (16 tools)

Provider Plugins:
  Context Engine: lcm-x
```

Older `v0.23.x` stable tags report `hermes-lcm v0.23.x (15 tools)` and
engine `lcm`. Version text alone is not release proof; verify the loaded commit
and tag. A `main` checkout reports the version in its `plugin.yaml`, which can be older than
the latest release.

### Going back to an earlier release

The current stable release is the one marked **Latest** on the
[releases page](https://github.com/electricsheephq/lcm-x/releases/latest). The notes of each
release name the release to go back to and what changes on the way. Take a SQLite-safe backup
first, reinstall the earlier release (`--force --ref <its commit>`) and keep the database as it is:
restoring the backup instead drops the rows stored since. Compare ordered raw messages and summary
provenance through upgrade, rollback and re-upgrade.

- **If `scripts/install.sh` linked the plugin to a checkout,** Hermes refuses to replace it. Run
  `git checkout <tag>` in that checkout instead.
- **Restart every process** that runs Hermes or LCM-X afterwards, as after an
  [update](#errors-in-one-process-after-hermes-update-or-an-lcm-x-update).
- **A release before v0.27.0** may need the database moved aside, see [Rollback](#rollback).

These points apply when you go back past the release they name. The notes of the releases in between
can add more:

- **v0.33.0.** It changes no tables or columns; keep the database. v0.32.1 ignores the profile stamp, so the guard
  against a store stamped for another profile is off again. It treats rollups that v0.33.0 set aside as out of date
  and builds them again: in a session with more than 4,096 summaries those fail on its old limit, and rollups that
  every summary route refused for their size can trip its rollup stop, as before (#3634).
- **v0.32.1.** The store's format is the same as in v0.32.0; keep the database. On an SQLite that needs the damage guard (older than 3.51.3, other than 3.44.6 to 3.44.x and 3.50.7 to 3.50.x, which have SQLite's own fix) the guard is gone again after going back (#1085). A reply in a chat that is not the current one, whose
  long command output v0.32.1 stored in full, is stored only with that chat's next message (#3602); nothing stored
  is lost.
- **v0.32.0.** It changes the store's schema. v0.31.5 and v0.31.4 run on the changed store; keep the database. If
  v0.32.0 registered cloud embeddings on its own, the older release goes on sending message text to that
  provider until you set `LCM_EMBEDDING_AUTO_CATCHUP_ENABLED=false`; the v0.32.0 notes say what else stays.
- **v0.31.1.** After a rollback to v0.31.0 a compaction stall that v0.31.1 ended can form again; nothing is
  lost ([#2819](https://github.com/electricsheephq/lcm-x/issues/2819)).
- **v0.31.0.** After a rollback to v0.30.4, a chat window under the old session id can store a copy of
  already moved rows at each restart; nothing is lost
  ([#3136](https://github.com/electricsheephq/lcm-x/issues/3136)).
- **v0.30.4.** It and later releases store recall-only rows for user messages that reach LCM-X only as a
  sidecar ([#3089](https://github.com/electricsheephq/lcm-x/pull/3089)), in a companion
  session whose id starts with `lcm-sidecar:`. An earlier release keeps them as an ordinary
  stored session: before any cleanup there, check that no ignore or stateless session pattern you set
  matches that id, and take the backup first. With proactive recall or pre-answer evidence turned on
  there (both off by default), its rows can also come back as recall hits in a prompt.
- **v0.30.0.** A rollback to v0.29.2 loses no rows; a tool result Hermes saved to a file is stored once more,
  with its tool call, at the first v0.29.2 replay, and the copy does not grow
  ([#2552](https://github.com/electricsheephq/lcm-x/issues/2552)).
- **v0.29.1.** v0.29.0 does not read the compaction escape record that v0.29.1 and later keep in the existing
  session metadata.
- **v0.29.0.** After a rollback to v0.28.1, the three chunk embedding triggers stay in
  the database and SQLite keeps running them; prefixed vectors use their own task names
  (`summary+prefix`, `chunk+prefix`), which v0.28.1 ignores (#1942); and v0.28.1
  ignores the `sender_id` and `sender_source` columns: values v0.29.0 stored stay in place, and rows
  v0.28.1 writes leave them empty.
- **v0.28.1.** Chunk gap-fill bookkeeping is additive metadata, not a SQL schema migration. v0.28.0 ignores the new
  coverage and scan records; re-upgrade revalidates short-turn coverage (#1536, #1548).
  Raw rows and FTS remain available during rollback.

**Embedding prefixes and rollback (#1942).** After warming up on the updated build,
prefixed identities are isolated from v0.28.1: old recall and incremental maintenance
cannot select or write into them. During rollback, recall uses an available unprefixed
corpus or full text. If you need semantic coverage on v0.28.1, run `/lcm embed warmup`
and `/lcm embed backfill --apply` there to build its separate unprefixed corpus.
After re-upgrade, restore your prefix settings, restart Hermes, and run warmup and
backfill again (for chunks, add `--corpus chunks --confirm-raw-text` and your policy).

Prefix testers upgrading from v0.29.0-rc1 must run those steps before another rollback.
Warmup archives and retires the old revision-only profiles and backfill re-embeds
their sources under the new identities; possibly mixed rc1 vectors are never reused.
Retirement changes only profile metadata; historical derived vector rows, raw messages
and the summary DAG remain untouched. Prefix-unset installations keep their identities.

For source checkouts, `lcm_status`, `/lcm status`, `lcm_inspect`,
`lcm_doctor`, and `/lcm doctor` also report the loaded plugin path and
best-effort git identity:
`plugin_git_commit`, `plugin_git_branch`, and `plugin_git_dirty`.

The product-owned recall policy is distributed through the bundled
`hermes-lcm` skill. It is deliberately not injected through the host's
`pre_llm_call` user-context seam because current Hermes persists that context
as user `api_content` and replays it on later turns. Bounded pre-answer
evidence may still use the hook when explicitly enabled, but the hook never
prepends the policy. The canonical file and digest source is
`skills/hermes-lcm/references/recall-policy.md`.

## Troubleshooting

### Unloading LCM-X in a running Hermes process

When Hermes exposes `PluginContext.on_unload`, LCM-X drains background workers
and pooled vector stores owned by that registration and releases all physical
SQLite handles held by the registered prototype and its per-agent clones within
the shared `LCM_SHUTDOWN_COMPACTION_WAIT_S` budget. An idle `lcm.db` can be
moved or removed after unload, including on Windows. If an engine operation is
still running when the unload deadline expires, its handles are released as
soon as the last active lease on that engine exits.

Plugin unload releases physical handles rather than calling permanent
`LCMEngine.shutdown()`: surviving cached agent clones keep their logical
session binding, cursor, compaction refusal state, and store helper identities,
reopen the existing database transiently under a reference-counted storage
lease for any late host call (without recreating a deleted database or
re-entering a different profile), and release all SQLite and vector handles
again when idle. New cloning from the unloaded prototype is refused. When no
live registration remains in a loaded module, idle maintenance worker threads
and exit hooks are stopped so repeated fresh-import reloads do not leak
threads or clones. If the host lacks `on_unload` or rejects registration, stop
Hermes to release the files.

While the last registration for a profile is disabled, a cached clone can
still store messages and recall them by text. New messages may not appear
in semantic search yet: queued embedding work can be dropped at unload,
and background embeddings and rollups pause. After you re-enable LCM-X
for that profile, the next session start schedules catch-up for enabled
embeddings and rollups, including on surviving clones. Pre-compaction
assertion extraction is different: a compaction that ran while disabled
does not trigger retroactive extraction when you re-enable the plugin.

### SQLite connection and descriptor counts

Storage opens lazily on first real use. Once bound, an engine holds three core
connections: `MessageStore`, `SummaryDAG` and `LifecycleStateStore`.
`clone_for_agent()` creates independent runtime engines; each clone that opens
storage gets its own connections. An unused registered prototype need not open any.
See [`engine.py`](../engine.py) (`_ensure_storage`, `_bind_storage`, `clone_for_agent`)
and [`sqlite_session.py`](../sqlite_session.py) (`open_connection`), which opens
the handles for the core stores.

Enabled assertion and entity stores each add a connection; query views and
adaptive retrieval share one `QueryViewStore`. Vector stores, tool reads,
integrity scans, stem backfill and embedding passes can add connections.
Rollup maintenance opens a private DAG and rollup stores; a slow summarizer can
keep them open past the maintenance budget. Pending session-end tails can retain
engines or detached stores until drained or process exit. Shutdown also leaves
connections open if compaction is still running, with an explicit warning.

Count per process with `lsof -nP -p "$PID"`, using the configured database path
from `lcm_status`. Separate numeric FD rows whose NAME is exactly that database
from `-wal`, `-shm`, memory-map (`mem`) and deleted-file rows. A descriptor total
is not a SQLite connection count: platform and SQLite state affect the ratio.
Compare repeated samples with the same live agents and maintenance activity.
Rising counts or deleted descriptors merit investigation; a flat total alone
neither proves a leak nor proves every retained engine is necessary. Other
processes, including dashboards, must be counted separately.

### `Could not apply live compression config` once per session

On Hermes Desktop or the TUI, this warning comes from Hermes' live compression
sync calling `_coerce_threshold_tokens_cap`, a method only its built-in compressor
has. See upstream Hermes [#103410](https://github.com/NousResearch/hermes-agent/issues/103410)
and the fix in [#103411](https://github.com/NousResearch/hermes-agent/pull/103411).

LCM-X resolves its compaction threshold from its own configuration, not this live
sync. Recall and compaction are unaffected by the missing method; the warning is
harmless until the upstream fix ships. Live changes to Hermes' `compression.*`
settings do not update LCM-X's threshold.

### Session-end warning says `final messages may be absent` or `retry pending`

The WARNING `LCM session-end rows not stored` (or a cold-tail `retry pending` WARNING with `reason=` and `view_rows=`) means rows may be missing, or their storage could not be verified; `view_rows` is the view size, not the missing-row count (#2543); for a dropped warm tail, it is the tail's row count. In particular, `unverified_stale_end` and `prefix_mismatch_bypass_lineage` can fire when every row is already stored (#2747, #2543); the fallback skips this WARNING for a session it can show is excluded from storage by design. A missing WARNING does not prove the rows are stored: #2543 lists the known cases where an end stores or queues nothing without one. The reasons are:

| Reason | Meaning |
|---|---|
| `prefix_mismatch_bypass_lineage` | An off-current bypass-lineage end of a session with a normal conversation bypassed storage; it fires even when a stored prefix covers the view, because this route compares content, not the rows' stamps. |
| `bypass_lineage_end` | A same-id bypass-lineage end has rows past its bypass prefix. |
| `off_current_suffix_append_failed` | A suffix append at a plain off-current or bypass-lineage end failed unqueued; the exception is re-raised (#2738). |
| `off_current_suffix_append_interrupted` | A suffix append at a plain off-current or bypass-lineage end was interrupted; the interrupt propagates. |
| `unverified_stale_end` | The off-current fallback refused an end because it could not verify storage of its rows. |
| `off_current_fallback_interrupted` | The off-current fallback was interrupted; the interrupt propagates. |
| `foreground_ingest_interrupted` | The foreground end's raw-message ingest was interrupted with rows potentially unflushed. |
| `foreground_ingest_busy_unqueued` | The foreground ingest was busy, this end queued no tail, and no pending tail covers its potentially unflushed rows. |
| `foreground_flush_interrupted` | The foreground flush was interrupted before ingest finished, with rows potentially unflushed. |
| `foreground_flush_locked` | SQLite locked the foreground flush before ingest finished, with rows potentially unflushed and no new tail queued. |
| `cold_tail_prefix_mismatch` | A queued cold tail's view does not match the stored prefix; retry remains pending. |
| `cold_tail_scan_capped` | A queued cold tail's bounded comparison scan reached its cap; retry remains pending. |
| `cold_tail_conflicting_stamp_unplaced` | A queued cold tail has a conflicting timestamp that could not be placed; retry remains pending. |
| `pending_tail_dropped_at_shutdown` | A tail remains pending after the engine's final shutdown retry. |
| `pending_tail_dropped_at_exit` | A tail remains pending after the normal interpreter-exit retry. |

The interrupted or SQLite-lock raw-flush warning includes `unflushed=N`: a cursor-based estimate
before the final ingest attempt, not a durability count, without message content. While the ingest
cursor awaits reconciliation (after a rebind, a lossy proof or a tail recovery), it reports
`unflushed=unknown`. The outer ingest/finalize warning includes
the same field only when ingest has not finished. The session-end SQLite busy timeout stays 50 ms.
When a lock skip keeps the rows in memory, the warning says `retry pending at the next session start
or end in this process, at engine shutdown, or at a normal interpreter exit (not os._exit)` and names
the session (`session=<id>`): the same process retries them at the next session start or session end,
and for up to 5 s at engine shutdown or a normal interpreter exit. If rows remain after that, a warning ending `after shutdown retry;
final messages may be absent from the plugin-local store unflushed=N` gives the rows still
unflushed. Resuming the same session and ingesting its full history also recovers the tail without
duplicates. An abrupt exit, a host that leaves through `os._exit` without calling the engine's shutdown (the
Hermes gateway until NousResearch/hermes-agent#87328; #2253), or another process holding the write
lock for the whole shutdown bound, can still leave the tail absent (#1160).

### `hermes plugins` shows `lcm-x (not found)` but LCM tools exist

If `plugins.enabled` contains `hermes-lcm-x`, `context.engine: lcm-x` is set, and
the runtime exposes LCM tools, LCM is loaded. The `lcm-x (not found)` line is a
Hermes host discovery/status mismatch, not an LCM storage or compaction failure.

### Startup log mentions `context-engine schemas` or `Path B fallback`

This is expected on every supported Hermes (1.0.3 and later): no host advertises
`context_engine_tool_handlers_receive_messages`, so LCM tools are served through
the context-engine schema/dispatch path (Path B), the live path rather than a
fallback. The plugin intentionally avoids standalone plugin-registry tool
registration (Path A) on such hosts because Path A would shadow Path B and lose
current-turn ingest.

Healthy signals are the same as above: selected context engine `lcm-x`, 13 default
`lcm_*` tools in the live tool list, and `lcm_status` / `lcm_inspect` / `lcm_doctor` responding
after one normal message initializes the session.

### `/lcm status` looks unbound after restart

After a fresh Hermes restart, `/lcm status` may show `session_id: (unbound)` or
`threshold_tokens: (uninitialized)`. Send one normal Hermes message first, then
run `lcm_status` or `/lcm status` again for live per-session fields.

### Errors in one process after `hermes update` or an LCM-X update

If one process fails after an update while others work, for example with
`ImportError: cannot import name ...`, `TypeError: ... got an unexpected keyword
argument ...`, or `Context engine '...' not found — falling back to built-in
compressor`, check how long that process has been running. A process started
before the update still holds the old Hermes or LCM-X modules in memory and
mixes them with the new files on disk. Restart that process (and the Hermes
gateway). This is separate from the
config case in the [migration section](#migrate-from-hermes-lcm-v023x-and-earlier), where `Context engine 'lcm' not found` means
`config.yaml` still names the old engine.

## Configuration

The [generated scalar environment reference](../skills/hermes-lcm/references/configuration.md#generated-scalar-environment-reference) lists every scalar registry key, type, declared default, diagnostic range/choice, and deprecation release. The tables below provide behavior and tuning guidance.

Most installs only need `plugins.enabled` and `context.engine: lcm-x`.

On a multiplexed Hermes gateway, routed profiles do not read the gateway's process
environment: put `LCM_*` settings and provider keys in each profile's `.env` or
configured secret source instead of exporting them. `LCM_HERMES_BASE_DIR`, the storage
containment root, is the exception: it always comes from the process environment.

Keep one store per profile at `<home>/lcm.db`. If a gateway passes down
`LCM_DATABASE_PATH`, verify that it points to the intended profile's store.
LCM-X stamps only stores in a profile's home. A store that has only ever been at
a custom path stays unstamped: LCM-X logs a warning when it opens an existing one
and does not refuse other profiles that open it. To stamp it, move it into its
profile's home and point `LCM_DATABASE_PATH` there or unset it; or set
`LCM_ALLOW_SHARED_DATABASE=true` for deliberate sharing. A store stamped in its
home keeps that stamp when it is opened from a custom path: other profiles are
refused, and so is that profile after a rename. Then move the store into the
renamed profile's home and point `LCM_DATABASE_PATH` there or unset it, or set
`LCM_ALLOW_SHARED_DATABASE=true`. Move a store only with every process that uses
it stopped, and move every file whose name starts with the store's file name
(its `-wal`, `-shm` and `.records` files among them), giving each the new name
with the same ending (`a.db-wal` becomes `lcm.db-wal`), as
[While Hermes runs, leave the store's files alone](#while-hermes-runs-leave-the-stores-files-alone)
describes.

Malformed boolean, integer, or float values in the uniform `LCM_*` field loader
keep the default and appear in `config_source_warnings` in `lcm_status` JSON, in
`/lcm status` in Hermes' terminal or desktop app, and in the `lcm_doctor` configuration check. For example,
`LCM_SURVIVAL_FIT=flase` keeps `true` and reports the key, a representation of the
raw value limited to 40 characters, and the value used. Empty or whitespace-only
values in that loader keep the default without a warning.
Range warnings (`LCM_CONTEXT_THRESHOLD`, `LCM_SURVIVAL_RESERVE`, `LCM_LEAF_CHUNK_TOKENS`, `LCM_SUMMARY_TIMEOUT_MS`), choice warnings (`LCM_EMBEDDING_PROVIDER`, `LCM_PREANSWER_EVIDENCE_MODE`, `LCM_EMBEDDING_STORAGE_DTYPE`, `LCM_SURVIVAL_FIT_NOTICE`), and dropped-input warnings (`LCM_EMPTY_LIFECYCLE_GC_MAX_AGE_HOURS`, `LCM_RECALL_ARM_WEIGHTS`, `LCM_MODEL_THRESHOLDS`) use the same channel without changing values or consumer fallbacks.
`LCM_DEFERRED_MAINTENANCE_ENABLED` adds one deprecation warning on the same
channel when enabled; it will be removed in v0.36.0. Its behavior is unchanged until
removal (#1246), and `LCM_DEFERRED_MAINTENANCE_MAX_PASSES` only applies while it
is on. The cache-friendly condensation and transcript GC keys were removed in
v0.30.0; they are parsed and ignored, with one logger warning per process when
each flag is true and no deprecation entry in `config_source_warnings`.

`compression.target_ratio` and the host's other built-in-compressor ratios belong
to the host's built-in compressor and are not read by LCM-X. How much one LCM-X
compaction summarises is set by `LCM_LEAF_CHUNK_TOKENS`, and how long it may take by
`LCM_FOREGROUND_SOFT_SECONDS` / `LCM_FOREGROUND_HARD_SECONDS`; the summary DAG depth
is `LCM_INCREMENTAL_MAX_DEPTH` (table below). The cover-note threshold follows the leaf chunk budget.

With `LCM_TURN_START_DEFER_CEILING` enabled, LCM-X checks the ceiling against the
live compaction trigger, including after Hermes or the LCM assembly cap lowers
it. The effective ceiling is the lower of the configured ceiling and any
assembly cap, where forced overflow takes over. LCM-X warns when the effective
ceiling is at or below the trigger (inert) or above an absolute or lowered
trigger (unanchored). Global and per-model ratio triggers below the effective
ceiling are quiet while they retain their window-derived value. Both warnings
include the token values and name the cap when it limits deferral. The first
deferral in each episode logs at INFO and subsequent deferrals log at DEBUG.
An episode runs from its first deferral until a foreground gate check that does not defer,
the turn's final response, the turn end, a foreground pass or a session reset.
`/lcm status` shows the configured ceiling as a share and in tokens beside the
trigger, plus `turn_start_deferred_checks`, the number of gate checks deferred
since the last session bind or reset (a side-channel session's bind resets it
too).

Useful environment variables:

| Variable | Default | Use |
|----------|---------|-----|
| `LCM_CONTEXT_THRESHOLD` | `0.75` | Fraction of the context window that triggers LCM compaction; the survival fit (`LCM_SURVIVAL_FIT`) protects against overflow, so the trigger does not need to be low for safety |
| `LCM_TURN_START_DEFER_CEILING` | `0` | Opt-in fraction of the current model window. Below this ceiling, the automatic gate defers a pass after a tool-use response: the Hermes `post_api_request` hook arms that phase when its `finish_reason` is `tool_use` or `tool_calls`, and each response that reports usage clears it until the hook re-arms it, so a dropped hook uses the normal gate. Hermes skips that usage call for a response without usage (unless a compaction verdict is pending), so such a response does not clear the phase. Its `post_api_request` hook still runs: a `tool_use` or `tool_calls` reason keeps the phase armed, any other reason for the host's current turn clears it and ends the deferral episode, and if no hook observation for the host's current turn reaches LCM-X (the hook was dropped, carried no session or turn id, or named another turn), the phase the previous tool response armed stays. Starting a foreground compaction pass clears that phase until the next tool-use response. So if a foreground pass at or above the ceiling, or on forced overflow, leaves the prompt above the trigger, the host's next pre-API check in the same turn can start another pass, as with the setting off. The host's progress latch and attempt cap bound it; that pass logs no deferral line and does not move `turn_start_deferred_checks`. Turn starts, forced overflow and pressure at or above the ceiling use the normal gates. |
| `LCM_ABSOLUTE_THRESHOLD_TOKENS` | `0` | If `> 0`, force compaction at this absolute prompt-token count instead of `context_length × LCM_CONTEXT_THRESHOLD`. Cross-model context-health setpoint (common coding default: `130000`) so large windows do not delay compaction and degrade recall. Also settable as `lcm.context_threshold_tokens` in config.yaml; the environment variable wins when it holds an integer (`0` turns the YAML value off); an empty or non-integer value falls back to the YAML key. |
| `LCM_MODEL_THRESHOLDS` | empty | Per-model threshold fractions, for example `"glm-5.3:0.115"`. Each key is matched as a substring of the active route's model name (the longest key wins) and takes priority over `LCM_CONTEXT_THRESHOLD`. Also settable as `lcm.model_thresholds` in config.yaml |
| `LCM_FRESH_TAIL_COUNT` | `24` | Recent messages protected from compaction |
| `LCM_FRESH_TAIL_MAX_TOKENS` | `24000` | Token cap for the protected fresh tail; while `LCM_FRESH_TAIL_COUNT` is nonzero it always retains the newest message and complete assistant/tool-result groups (`LCM_FRESH_TAIL_COUNT=0` keeps no fresh tail, whatever the cap). `0` removes the explicit cap (on a window of 50k tokens or more the engine then derives one at half the window) |
| `LCM_FRESH_TAIL_PRESSURE_YIELD_ENABLED` | `true` | Default-on: when compaction is deadlocked because the count-protected tail covers the whole over-threshold session (#441), the tail yields to a derived token bound so compaction can progress; `false` restores the strict count tail (rollback switch) |
| `LCM_FRESH_TAIL_PRESSURE_YIELD_MIN_OBSERVATIONS` | `3` | Consecutive tail-blocked compaction attempts under host-observed pressure before the yield engages; any attempt not blocked by the tail resets the count; `1` yields on first observation |
| `LCM_INCREMENTAL_MAX_DEPTH` | `3` | Max DAG condensation depth (`-1` = unlimited, `0` = leaf only); enables hierarchical summarization |
| `LCM_LEAF_CHUNK_TOKENS` | `24000` | Raw-backlog floor before leaf compaction; with dynamic chunking enabled, the base chunk target |
| `LCM_LEAF_TARGET_RATIO` | `0.20` | Leaf summary target as a share of the leaf's source tokens (`> 0` and `<= 1`); target = `min(MAX, max(MIN, int(source_tokens * RATIO)))` and the first summary call gets `max_tokens` = 2 × target (#614) |
| `LCM_LEAF_TARGET_MIN_TOKENS` | `2000` | Floor of the leaf summary target (`>= 1`) |
| `LCM_LEAF_TARGET_MAX_TOKENS` | `2000` | Cap of the leaf summary target (`>=` the floor); an out-of-range value of any of the three keys falls back to its default with a config warning |
| `LCM_DYNAMIC_LEAF_CHUNK_ENABLED` | `false` | Enable backlog-sized leaf chunk targets; when off, one leaf takes at most max(`LCM_LEAF_CHUNK_TOKENS`, `LCM_DYNAMIC_LEAF_CHUNK_MAX`) of the oldest non-tail raw backlog, capped at 40% of a known window |
| `LCM_DYNAMIC_LEAF_CHUNK_MAX` | `40000` | Upper bound for dynamic leaf chunk targets |
| `LCM_THRESHOLD_FULL_SWEEP_ENABLED` | `true` | At threshold, run one synchronous bounded sweep that drains chunked raw history before publishing one new active context; `false` compacts only until pressure falls below the trigger |
| `LCM_SUMMARY_PREFIX_TARGET_TOKENS` | `0` | Positive values override the ratio. When the tokens setting is not positive and the ratio is `0`, the sweep uses one leaf budget capped at a quarter of the compaction threshold. When the fixed part of the prompt (system prompt and tools, observed as the host's count minus the messages LCM-X counts) takes more than half of the threshold, and this budget and the fresh tail do not both fit into the rest, the cap is a quarter of the rest, and at least a twelfth of the threshold. If the fresh tail and two more turns do not fit beside that, the budget stays as it was. The largest fresh tail that a compaction met in the chat counts, and the largest size of a turn (fresh tail divided by the user messages in it) (#2854) |
| `LCM_SUMMARY_PREFIX_TARGET_RATIO` | `0` | Summary-frontier budget as a share of the model window, used when the tokens setting is not positive. Env only, valid from `0` up to but excluding `1` |
| `LCM_BACKGROUND_LEAF_PREP_ENABLED` | `false` | #787 slice 1: after each turn, summarise the oldest raw backlog above the frontier off-turn (never the fresh tail) once the host count passes P = threshold − 0.15 × window. With merge preparation and a depth target it starts as soon as one whole leaf lies above the target, if that is earlier; a chat that ends before its next compaction then has made up to 32 summaries that nobody used. While a chat is more than 15 % of the window below the threshold, it leaves half of the calls to the other chats of the same database, as long as one of them ended a turn in the last ten minutes. A stored preserved objective or task list can be included inside a leaf. If it would start the next leaf, preparation stops there. At the threshold crossing, publish matching prepared leaves with no model call. `/compress` without a topic uses the prepared summaries too, also below the threshold: with a depth target and merge preparation it goes down to that target without a call. Above L it is content once the chat is down to L. Below L it asks the model only if the ready summaries cover less than its one call would. With both preparations and a depth target such a `/compress` stores the merges that are ready. Below the threshold it asks for one, at most, and only if no ready leaf fitted and the summaries take more than twice their target, so more small summaries can stay in the prompt than before. An immediate answer comes first: over L, such a `/compress` is content once the ready summaries bring the chat down to L, and over the threshold once it is down to the target, although its calls would have gone lower (at 60 % of 200,000 tokens with one ready summary 98,524 tokens instead of 82,121 afterwards; at 90 % 63,505 instead of 23,746). `/compress <topic>` asks the model itself; prepared summaries that still fit afterwards wait for the next compaction without a topic. If the host view implies different coverage, the mismatch ends promotion and foreground compaction resumes. The default low water is L = threshold − max(2 × chunk, 0.1 × window). During automatic threshold sweeps, preparation aims at a positive depth target below L. Promotion uses the active depth target when set and L otherwise. What is prepared also lies in a small file per chat in `<database>.prepared` (readable by its owner only), so a restart doesn't lose it. At the next start each part is checked against its messages and the settings, and what no longer fits is dropped and prepared again. After a change of the model in Hermes (not in `LCM_SUMMARY_MODEL`), summaries that were prepared before are still used. The folder can be deleted at any time; deleting a session empties it. A version from before this folder doesn't know it, so after going back to one delete it by hand. Off on windows where P ≤ 0.30 × window or L ≤ 0, when `auxiliary.compression.max_concurrency` is 1, and while ignore-message patterns are set. `/lcm status` reports `background_leaf_prep` counters while on |
| `LCM_BACKGROUND_LEAF_PREP_MAX_CALLS` | `8` | The background preparation's own spend guard: summariser calls per window (it also waits while the foreground guard has fewer than 2 calls left, and uses its own `prep:` circuit keys). At the limit preparation holds back and starts no backoff (#3443): the held job waits and goes on once enough calls have left the window (the other admission checks still apply), also in a session that stays idle, until all is ready or its session goes on. A summary that failed, or found no call left for its next try, is begun once more. The `lcm_status` tool counts each job it holds back as `held_by_spend_guard` (under `background_leaf_prep`), and one INFO line per window says it is holding back. When a chat's prepared leaves are refused or passed over twice in a row, one leaf at a time is prepared for it until one is used (`brake_trips`) |
| `LCM_BACKGROUND_LEAF_PREP_WINDOW_S` | `600` | The window of that guard, in seconds |
| `LCM_BACKGROUND_MERGE_PREP_ENABLED` | `false` | With leaf preparation enabled, the worker prepares merges after the leaf step, even when the leaf level rule prepares no leaves. Merges use at most half the shared call window, a merge call needs more than half of the limit left and at least two calls, so a limit of 1 allows none. That changes with a depth target once the prepared leaves are enough for the next compaction: due merges then go before further leaves and may use every call left in the window. A last-resort merge result is retried only after the sources or summary route change. Turn ends plan merges only when they already enqueue a preparation job. With both switches on, a threshold sweep promotes prepared leaves and publishes matching prepared merges without a call. If the prefix started over the cap and remains over it, the sweep runs foreground merges first and reserves time for one leaf. Otherwise it writes foreground leaves first and merges with the remaining budget. With `LCM_DEPTH_TARGET_RATIO` set as well, an automatic compaction that used prepared leaves makes no model call once the prompt is at or below the low water L (or the depth target, if that is higher); a merge that is due then waits for the background until the summaries reach twice their budget; above that, a due merge is made in front (#3439). The merge counters appear in `/lcm status` when background leaf preparation is enabled |
| Background preparation diagnostics | | No new preparation call is admitted during a marked turn or while `compress()` is running. An admitted call keeps its normal timeout. Post-call, engine turn completion or session end clears the turn mark, with a one-hour fallback when the host omits completion. Each model attempt logs an INFO line with the conversation, leaf or group number, elapsed seconds and estimated token counts. `/lcm status` reports `prepared_merges` (results cached), `cached_merges` (available now), `published_merges` and `dropped_merges` under `background_leaf_prep`. A leaf or merge that is finished after a compaction has moved the chat on is kept if it still fits: a leaf that starts where the ready leaves end, a merge whose sources all still stand and went into no other merge. `late_leaf_kept`, `late_leaf_dropped`, `late_merge_kept` and `late_merge_dropped` count them, and an INFO line names the reason. At most 64 chats wait for preparation in one process; past that the one waiting longest is dropped (`jobs_dropped`), and its next turn queues it again |
| Background preparation quota stop | | A provider quota or billing refusal pauses prep across the profile for `LCM_SUMMARY_SPEND_BACKOFF_SECONDS` (default `1800`). The call logs `outcome=quota_stop` and one WARNING with the conversation ID, leaf or group number and backoff duration. |
| `LCM_FOREGROUND_SOFT_SECONDS` | `60` | Sweep soft target, counted from `compress()` entry: after the first stored leaf or condensed node, no summariser call starts unless its recent duration says it ends by then. A pass's first leaf is exempt, unless extraction is on (`0` = none; at most the hard bound) |
| `LCM_FOREGROUND_HARD_SECONDS` | `120` | Sweep hard bound, counted from `compress()` entry: no summariser call starts unless it is expected to end, with a finalize reserve, by then, and none gets a timeout past it (`0` or invalid = `120`) |
| `LCM_NEW_SESSION_RETAIN_DEPTH` | `2` | DAG depth retained after manual `/new` (`-1` all, `0` none); no Hermes from 1.0.3 on triggers this, so after `/new` all summaries stay |
| `LCM_IGNORE_SESSION_PATTERNS` | empty | Comma-separated session globs excluded from LCM storage |
| `LCM_STATELESS_SESSION_PATTERNS` | empty | Comma-separated session globs kept read-only |
| `LCM_IGNORE_MESSAGE_PATTERNS` | empty | Comma-separated regex patterns; matching message content (plain text, extracted text parts for structured/multimodal content, or normalized JSON fallback when no text parts exist) is excluded from LCM storage |
| `LCM_SENSITIVE_PATTERNS_ENABLED` | `false` | **Unsupported/experimental: not maintained; do not enable.** Opt in to durable deterministic redaction before LCM storage, FTS indexing, summarization, active replay, and externalized ingest payloads; it does not control cloud embedding privacy |
| `LCM_EMBEDDING_PRIVACY_ENABLED` | off (unset or `false`) | Experimental filter for provider-bound copies on known cloud embedding providers. Opt in with `true`. The default sends unfiltered input under the `privacy:off` vector revision. `LCM_EMBEDDING_PRIVACY_ENABLED` also governs the query and the candidate snippets that optional cloud rerank (`LCM_RERANK_ENABLED=true`, Voyage only, off by default) sends to Voyage. The privacy transform is off by default, so they are sent unfiltered unless it is `true`. |
| `LCM_SENSITIVE_PATTERNS` | `api_key,bearer_token,password_assignment,private_key` | Comma-separated named sensitive pattern catalog entries to apply when redaction is enabled |
| `LCM_HOST_ROW_RECOVERY_ENABLED` | `false` | Off by default because of two known issues: live-child recovery duplicates (#2624) and task-list user-row loss during catch-up reconciliation (#2042). `true` enables host-row recovery, recent unended failed-turn catch-up, and the ingest guard together; recovery uses background host reads and a strict durable proof. |
| `LCM_LARGE_OUTPUT_EXTERNALIZATION_ENABLED` | `true` | Store oversized ingest payloads, including tool results, media blocks, and generic raw content, in plugin-managed JSON files |
| `LCM_LARGE_OUTPUT_EXTERNALIZATION_THRESHOLD_CHARS` | `12000` | Externalization threshold for normalized payload text |
| `LCM_LARGE_OUTPUT_ACTIVE_REPLAY_STUBBING_ENABLED` | `true` | Replace token-heavy textual tool results with recoverable externalized refs in active replay; current-turn ingest is immediate and historical assembly respects the protected fresh tail; requires large-output externalization |
| `LCM_LARGE_OUTPUT_ACTIVE_REPLAY_STUB_THRESHOLD_TOKENS` | `10000` | First-sight threshold: a new tool result over this many tokens is stubbed at ingest |
| `LCM_LARGE_OUTPUT_ACTIVE_REPLAY_STUB_AGED_THRESHOLD_TOKENS` | `2000` | Aged tier: at a compaction, a tool result outside the fresh tail is stubbed from this many tokens (`0` = the first-sight threshold; never above it) |
| `LCM_STUB_FIRST_EXIT_TARGET_RATIO` | `0` | Lowers the stub-first exit's target (#671) to min(built-in, int(ratio x threshold)); `0` keeps the built-in min(threshold - min(`LCM_LEAF_CHUNK_TOKENS`, 24,000), 0.95 x threshold); `>= 0` and `<= 1`, else the built-in target with a config warning |
| `LCM_DEPTH_TARGET_RATIO` | `0` | Whole-prompt target as a share of the model window for automatic threshold sweeps. Env only, off at `0`, and active only below the compaction trigger. With both background preparations on, the sweep uses ready summaries toward the target without extending the foreground budget. Otherwise, with the foreground settings at their defaults, an active target enables bounded catch-up: once the pass has stored progress, it may keep admitting summary calls up to about 210 s from `compress()` entry, minus the finalization reserve (at least 20 s); an enabled Hermes idle limit caps that window, and turns catch-up off when it leaves less than the 120 s hard bound; forced, overflow and recovery passes are not lengthened. Known issue with catch-up: a pass can make more leaf calls, so each pass has more chances to meet [#2869](https://github.com/electricsheephq/lcm-x/issues/2869) (see the v0.31.0 release notes). |
| `LCM_LARGE_OUTPUT_TRANSCRIPT_GC_ENABLED` | `false` | Removed in v0.30.0; parsed and ignored (#1246). Setting it true logs one warning per process; summarized tool rows are no longer rewritten |
| `LCM_CRITICAL_BUDGET_PRESSURE_RATIO` | `0.0` | Disabled at `0.0`; when set, permits critical-pressure bypasses for bounded deferred catch-up only |
| `LCM_SURVIVAL_FIT` | `true` | When compaction cannot bring the returned list under the model window (a publication failure, a sweep deadline, a lock), drop the oldest whole user turns from live context until it fits; an oversized newest turn gets a bounded projection. After the provider has rejected a request, finished tool steps of the newest turn can leave it too, oldest first. They also leave from the second compaction of one turn on that stored no summary while the request is over the threshold, because Hermes allows a turn three compactions and can close the chat after that (#3448). Nothing is deleted: the rows stay stored and reachable with `lcm_grep` / `lcm_load_session`. Logs `LCM survival fit applied`, warns the user once, and `/lcm doctor` reports `survival_fit` |
| `LCM_SURVIVAL_FIT_NOTICE` | `chat` | Where the one-time warning about a survival fit goes. `chat` posts it into the conversation; `log` leaves it out of the chat, also in unattended runs. Either way every shortening fit is logged (`LCM survival fit applied`) and counted by `/lcm doctor`. An unsupported value warns and uses `chat` |
| `LCM_SURVIVAL_RESERVE` | `0.15` | Share of the model window the survival fit keeps free for the response and host overhead (the fit target is window x (1 - reserve), minus the observed host overhead) |
| `LCM_HOST_MESSAGE_UID` | `shadow` | `shadow`: on a host that sends `message_uid`, records the row each uid was bound to in the droppable `host_uid_bindings` table and counts agreement with the existing identity matching. It writes bindings and never skips a row on a uid alone. Right before messages are stored, one whose uid is already bound to a stored row that says literally the same (the forms the host itself makes of a text count as the same: its task list joined behind a message, its own rewrite of a prompt, and a large output that LCM-X or Hermes keeps in a file) is left out, a tool call and its results only together (#1674). LCM-X's own summary block, when it comes back as a user message under the id LCM-X gave it, is left out too. Neither applies while `LCM_IGNORE_MESSAGE_PATTERNS` is set, or while the store still holds replies to messages it ignored. The bindings are also read as evidence: store-complete copy exclusion (#1124), the NULL-stamp audit proof (#1403), the tail-rewind veto for a bound stored row, and tool-segment replay binding. In every mode, an incoming `message_uid` on a row vetoes the stamp-tail rewind. `/lcm doctor` reports `host_uid_*` counts. `off`: no capture, no table writes, no counts and no log line. Under `shadow` and `on`, canonical uid evidence can also exclude a proven hidden re-ingest copy of an assistant message from leaf summary input (the row stays stored and searchable); `off` disables that. `on` is opt-in in this release. It adds byte-proven UID replay recognition, maps live rows to their bound store rows first, removes node-covered live rows when a leaf publishes, excludes UID-proven copies from summariser input, and bounds the cold cursor search. With `on`, a tool result that comes back under the same message id with text equal to Hermes' saved form of the stored image result is kept once. When you edit an earlier message in Hermes' terminal interface, Hermes can give a new tool result the id of an older one. If the new result has exactly the same text, LCM-X keeps it once, as Hermes does. This match applies only to tool results. If Hermes sends back a user message with pictures and changed content under the same id, LCM-X stores it again, as before. Both modes record count-only alias UID-conflict diagnostics. `off` performs no UID/binding reads on this diagnostic path. One read is not gated: bindings stored by an earlier `shadow` run are still read as occurrence proof for NULL-stamp audit copies (#1403) after a switch to `off`. Unknown values behave as `shadow` and log one warning. Bindings are deleted with their messages, and lineage keys are namespaced by Hermes home, so one database shared by several homes keeps them apart |
| `LCM_SUMMARY_MODEL` | auxiliary | Override summarization model |
| `LCM_INGEST_LEDGER` | `shadow` | Foreground ingest records bindings, stamp observations and view vectors inside its transaction. On a cold or reconciled start, `shadow` also uses the ledger's occurrence-proven prefix as a cursor candidate. It can only move the cursor forward past rows proven stored or skipped by `LCM_IGNORE_MESSAGE_PATTERNS`, so it can change which incoming rows are stored. Ordinary isolated ledger failures fail open; busy errors still retry the ingest, and a lost owner transaction or savepoint error still rolls it back. `off` disables setup, ledger writes and the candidate, and restores the legacy cursor choice; unknown values mean `shadow` with one warning per process. Tail drain, delegated children and compaction do not write the ledger at P1b-2b. |
| `LCM_SUMMARY_FALLBACK_MODELS` | empty | Comma-separated summarization models tried after `LCM_SUMMARY_MODEL` or the auxiliary task default fails |
| `LCM_SUMMARY_CIRCUIT_BREAKER_FAILURE_THRESHOLD` | `2` | Consecutive failed summarization calls before a route is skipped temporarily |
| `LCM_SUMMARY_CIRCUIT_BREAKER_COOLDOWN_SECONDS` | `300` | Seconds to skip an open summary route before retrying it |
| `LCM_SUMMARY_CIRCUIT_BREAKER_REJECTION_THRESHOLD` | `6` | Consecutive rejected summary results (no usable text, or not shorter than the source) before a route is skipped temporarily; minimum 1 |
| `LCM_EXPANSION_MODEL` | summary model / auxiliary | Override `lcm_expand_query` synthesis model |
| `LCM_EXPANSION_CONTEXT_TOKENS` | `32000` | Context budget used by the auxiliary LLM for `lcm_expand_query` |
| `LCM_SUMMARY_TIMEOUT_MS` | `120000` | Timeout for one summarization call (inherits `auxiliary.compression.timeout` when that is set); the foreground time budget can cut a call shorter. While neither is set, a day rollup gets 300 seconds a call and a week or month rollup 600. For this, exactly 120 in the Hermes profile counts as not set, because older Hermes versions saved their default there. |
| `LCM_SUMMARY_PROMPT_VERSION` | `1` | Selects version `1`, `2`, `3`, `4`, or `5`. Unsupported values fall back to `1` with a config warning. See [Summary prompt version](#summary-prompt-version). |
| `LCM_SUMMARY_INPUT_STAMPS` | `false` | Add message IDs and times to leaf summary input and the current date and time to leaf and merge prompt policy. A tilde marks save times. Environment only. LCM-X ignores YAML entries for this setting and reports a warning in `/lcm status`. |
| `LCM_SUMMARY_SENDER_PLATFORMS` | `telegram,discord,whatsapp,whatsapp_cloud,slack,signal,mattermost,matrix,sms,dingtalk,feishu,wecom,weixin,bluebubbles,qqbot,yuanbao,desktop,local` | Version `5` sender allowlist with stamps. Empty or invalid values warn and keep the default. Including `*` allows every platform. |
| `LCM_SUMMARY_COVERAGE_LINE` | `false` | Prefix newly published leaf and condensed summaries with time and ID ranges computed from their stored source messages. Environment only. LCM-X ignores YAML entries for this setting and reports a warning in `/lcm status`. |
| `LCM_SUMMARY_COVERAGE_LINE_LEGACY` | `false` | Show a `Covers:` line in the assembled prompt for summaries that lack one, using their stored source messages. Environment only. LCM-X ignores YAML entries for this setting and reports a warning in `/lcm status`. |
| `LCM_SUMMARY_CITATION_DATES` | `false` | In a new summary that covers more than one local day, write the day beside a cited message number where the line shows no date. Needs `LCM_SUMMARY_COVERAGE_LINE=true`, `LCM_SUMMARY_INPUT_STAMPS=true` and prompt version `4` or `5`. Environment only. LCM-X ignores YAML entries for this setting and reports a warning in `/lcm status`. |
| `LCM_SUMMARY_TIME_ZONE` | `UTC` | IANA display time zone for stamps, the prompt date and coverage lines. Unknown or unavailable zones fall back to UTC with a config warning. Environment only. LCM-X ignores YAML entries for this setting and reports a warning in `/lcm status`. It is also the first source of a new store's own time zone, and with `LCM_LOCAL_DAYS=true` it sets the days of any store; a change of days rebuilds the rollups. See [Local days](#local-days). |
| `LCM_TEMPORAL_ROLLUPS_ENABLED` | `true` | Enable derived day/week/month summary rollups and their maintenance hooks |
| `LCM_ROLLUP_PAGED_READ_ENABLED` | `true` | Enables paged reads in day, week and month rollup builds. Pages hold 4,096 rows, plus one where needed to detect another page or overflow. The build fails above 65,536 scope or aggregate sources, lineage roots, nodes or edges. Set to `false` to use the 4,096-row work limit. Command inspection, recent retrieval and the maintenance existence check still read a rollup's sources in one statement. |
| `LCM_ROLLUP_DAILY_TARGET_TOKENS` | `5000` | Target size for daily rollup summarization; for a day built the older way, the prompt names at most half of the day's input (#3778) |
| `LCM_ROLLUP_DAILY_MAX_TOKENS` | `15000` | Hard token ceiling for a daily rollup |
| `LCM_ROLLUP_AGGREGATE_MAX_TOKENS` | `20000` | Hard token ceiling for weekly and monthly rollups; for a week or month built the older way, the prompt names at most half of the period's input (#3778) |
| `LCM_ROLLUP_BUILDS_PER_PASS` | `2` | Maximum rollups built by one automatic pass or `/lcm rollups rebuild` command |
| `LCM_ROLLUP_BUILDS_PER_TURN` | `0` | A positive value enables turn-end requests and sets the session's build-start allowance. Zero and negative values keep the default behavior. |
| `LCM_ROLLUP_FROM_FIRST_LEVEL` | by store | Unset or invalid: on for a store whose rollup tables this release made, off for every store that already had them. `true` or `false` wins on every store. See [Which stores build from first-level summaries](#first-level-stores). When on, build day rollups from dated first-level summaries, weeks from ready days, and months from ready whole weeks and edge days. Existing rows stay readable. To replace older rows for a month, rebuild its content days first, its whole weeks second, and the month last. Each `/lcm rollups rebuild` command takes one date, in the days of the store. |
| `LCM_LOCAL_DAYS` | by store | Unset or invalid: a store that Hermes opens empty and with rollups on counts in its own time zone, every other store in UTC days. `true`: the days of `LCM_SUMMARY_TIME_ZONE` on every store. `false`: UTC days on every store. See [Local days](#local-days). |
| `LCM_RECENT_OTHER_CHATS` | `true` | `lcm_recent` also brings the text of the other local chats at the computer, and of the earlier sessions of the same conversation elsewhere. `false`: nothing is added, it reads the running chat with its last finished session only. See [whose chats count](retrieval-tools.md#other-chats). |
| `LCM_COVER_NOTES_ENABLED` | `false` | If hidden stored messages exceed the threshold (80,000 tokens at defaults), write cover notes so compaction can reach the visible chat sooner. A note records the date range and message count. Each pass writes up to eight notes. |
| `LCM_ROLLUP_LOOKBACK_DAYS` | `90` | With per-turn builds on, bounds how far back automatic catch-up looks, measured from today's date in the store's days. Zero or negative removes the limit. |
| `LCM_EXPANSION_TIMEOUT_MS` | `120000` | Timeout for one `lcm_expand_query` synthesis call |
| `LCM_DATABASE_PATH` | auto | SQLite database path. Empty config resolves to `HERMES_HOME/lcm.db`; plugin installs or operators may set this env var to another profile-scoped path such as `${HOME}/.hermes/hermes-lcm.db`. |
| `LCM_ALLOW_SHARED_DATABASE` | false | Allow a profile to deliberately open a database outside its own default path, even if the store has another profile's stamp. |
| `LCM_SQLITE_MMAP_SIZE` | `268435456` | SQLite mapped-read size in bytes; `0` disables mapping. Invalid or negative values fall back with one WARNING per process. |
| `LCM_FTS_INTEGRITY_CHECK_INTERVAL_HOURS` | `24` | Minimum hours between startup FTS5 deep integrity-checks (O(index size)). `0` checks every startup (previous behavior); a negative value never checks on startup. Structural checks always run regardless. |
| `LCM_ENABLE_SLASH_COMMAND` | unset | Unset: `/lcm status`, `map`, `doctor` and `help` answer, in chat apps in a short form. `1` unlocks every `/lcm` command and the full answers for everybody who may type commands; `0` takes `/lcm` away |
| `LCM_SENDER_CAPTURE` | `true` | Profile-aware, non-field toggle; `0` disables pending sender associations. Nullable columns remain; no historical backfill. Stores an unverified gateway session principal without changing stored or delivered text |
| `LCM_EMBEDDINGS_ENABLED` | unset (local on) | Unset turns on local `fastembed` semantic recall; model warmup and index catch-up run in the background. `false` opts out without loading or downloading a model. Non-local providers need an explicit `true` |
| `LCM_RERANK_WINDOW_LIMIT` | `0` | Optional positive cap on the `lcm_recall` rerank delivery window; `0` keeps the historical window unchanged, while a bound can stabilize the delivery set at `k ≤ limit` |
| `LCM_RERANK_MARGIN` | `0.0` | Optional positive relevance-gap gate that holds the incoming rank-1 `lcm_recall` candidate unless the rerank challenger clears the margin |
| `LCM_EMBEDDING_PROVIDER` | empty (`fastembed`) | Embedding provider: `voyage`, `ollama`, `fastembed`, or `openai-compatible` (`openai`/`siliconflow` aliases resolve to that provider identity) |
| `LCM_EMBEDDING_MODEL` | empty | Provider model identifier. Configured cloud providers register it on session bind by default |
| `LCM_EMBEDDING_BASE_URL` | empty | Required API root for `openai-compatible`; `/embeddings` is appended after trailing-slash normalization |
| `LCM_EMBEDDING_API_KEY_ENV` | `LCM_EMBEDDING_API_KEY` | Name of the environment variable holding the OpenAI-compatible endpoint key; store the value in an operator secret manager, never in config/docs |
| `LCM_EMBEDDING_STORAGE_DTYPE` | `float32` | Vector storage dtype for newly-registered embedding profiles: `float32` (byte-identical legacy path) or `int8` (per-vector quantization plus a sign-bit prescreen, a distinct profile identity). See [Vector storage scale options (v3)](#vector-storage-scale-options-v3) |
| `LCM_EMBEDDING_STORE_DIM` | `0` | Optional Matryoshka truncation dimension for newly-registered profiles (`0` = full profile dim); truncated vectors are renormalized and are also a distinct profile identity |
| `LCM_EMBEDDING_BINARY_PRESCREEN` | `false` | Write the sign-bit prescreen for float32 identities too (int8 identities always write it), unlocking the full-corpus two-stage KNN; flipping it on an already-populated identity mints a new, distinct identity rather than mutating the existing one |
| `LCM_KNN_PRESCREEN_MULTIPLIER` | `4` | Stage-1 prescreen breadth for two-stage KNN: `M = multiplier × k` lowest-Hamming-distance survivors are exact-rescored |
| `LCM_RERANK_ENABLED` | `false` | Let `lcm_recall` ask Voyage to rerank its bounded fused candidate window. Ordinary rerank failures preserve the incoming RRF order. When the embedding privacy residual detector refuses a candidate snippet, no rerank request is sent to Voyage (query embedding may already have run). The rerank stage keeps the incoming order and reports `provenance.rerank` as `skipped: privacy-withheld candidate (N of M)` (N refused snippets in a window of M); any other embedding privacy-policy error (a refused query, a policy revision mismatch, a dispatch-time check) fails the `lcm_recall` call instead. `lcm_grep` is unaffected. `LCM_EMBEDDING_PRIVACY_ENABLED` also governs the query and the candidate snippets that optional cloud rerank (`LCM_RERANK_ENABLED=true`, Voyage only, off by default) sends to Voyage. The privacy transform is off by default, so they are sent unfiltered unless it is `true`. |
| `LCM_RERANK_MODEL` | `rerank-2.5-lite` | Voyage reranker model used by `lcm_recall`; set `rerank-2.5` for the quality-oriented model |
| `LCM_RECALL_EXACT_RERUN_ENABLED` | `false` | Lets the recall tool retry full-text search for identifier and quoted queries whose full-text time share expired, even when semantic search returned hits. The optional rerun uses at most half the time left in the request (`recall_query_timeout_s`, default 8 s). Per-turn proactive recall and the pre-answer evidence hook skip this optional rerun. Example: `LCM_RECALL_EXACT_RERUN_ENABLED=false`. |
| `LCM_RECALL_DELIVERY_ORDER` | `score` | Config field `recall_delivery_order`; `time` delivers the same selected hits oldest to newest by host observation time, then untimed hits and summaries in score order. Ties keep score order. Applies only to model-called hits delivery; session delivery and internal recall keep their existing order. Unknown values warn and use `score`. |
| `LCM_RECALL_HIDE_COPIES` | `off` | Config field `recall_hide_copies`. Set `all` to group marked copies after fusion in agent-called `lcm_recall` with default delivery. Use `/lcm doctor dedupe mark` to populate markers. Grouping does not refill an arm's candidate slots. Unknown values use `off`. See [retrieval tools](retrieval-tools.md#grouping-marked-copies). |
| `LCM_RECALL_GUIDANCE` | `v1` | `recall_guidance` (YAML `lcm.recall_guidance`; environment wins). `look` keeps the tool descriptions of `v1` and adds one paragraph to LCM-X's section of the system prompt that says when to search the store; see [when to look something up](retrieval-tools.md#when-to-look-something-up). `v2` adds guidance for questions spanning sessions and advertises `lcm_load_session` anchor parameters. With `detail="answer_ready"`, hits delivery reports `provenance.answer_ready.sessions_delivered` and `sessions_in_pool` (distinct sessions in the ranked pool plus delivered later-statement children). When fewer sessions were delivered than are in the pool, call again with `exclude_session_ids` set to the sessions already read. When a hit carries a `session_hint`, use it to read around that hit. Session delivery omits the hits-only provenance instruction. Values are stripped and lowercased; other values use `v1`. Internal recall is unchanged. See [retrieval tools](retrieval-tools.md). |
| `LCM_RECALL_MIN_SESSIONS` | `0` | Int `recall_min_sessions` (YAML `lcm.recall_min_sessions`; environment wins), clamped 0..10. Opt-in session breadth for model-called recall; per-call `min_sessions` overrides it in either guidance mode. See [retrieval tools](retrieval-tools.md). |
| `LCM_RECALL_SESSION_HINTS` | `false` | Bool `recall_session_hints` (YAML `lcm.recall_session_hints`; environment wins). Adds a callable `session_hint` to answer-ready hits and summary leads, using the anchor row's own session ID so it survives summary rollover. Independent of guidance version; internal recall is unchanged. See [retrieval tools](retrieval-tools.md). |
| `LCM_RECALL_SUMMARY_EVENT_TIME` | `false` | Config field `recall_summary_event_time` (also `lcm.recall_summary_event_time` in config.yaml; the environment wins). `true` gives model-called `lcm_recall` summary hits and session-delivery summary leads `event_time_start`/`event_time_end`: the earliest and latest host `observed_at` over all their source messages, never LCM's write time, omitted when no source has one. A late or failed read omits them for every summary and sets `provenance.summary_event_time_unavailable` (`deadline` or `read_error`). Internal recall keeps its existing output. |
| `LCM_EVENT_TIME_DATES` | `true` | Config field `event_time_dates`. On: the raw-message date filters of `lcm_grep`, `lcm_recall` and `lcm_load_session`, and `lcm_recent`'s by-day event-time checks (which day a message counts for, and the empty-day check), use a message's host time when it is on or after January 1, 2000 UTC and at most five minutes after storage, else its stored time; for its day, `lcm_recent` also asks that the message was stored at least five minutes after that day had ended ([the rule](retrieval-tools.md)); before verifying an empty day, `lcm_recent` also checks the family's recorded predecessor sessions; in this check a row's host time counts only if its conversation ID is the current one or blank. `false` returns all of these to stored time, and by-day coverage checks only the current conversation family. With the switch off, the opt-in summary event-time display (`LCM_RECALL_SUMMARY_EVENT_TIME`) still shows event times read from host observed times, while a time-bounded search uses stored time. So a summary can show a day that a search bounded to that day does not return. |
| `LCM_RECALL_ADJACENT_REPLY` | `false` | Bool config field `recall_adjacent_reply` (also `lcm.recall_adjacent_reply` in YAML; environment overrides YAML). In hits delivery, place the next stored same-session, same-conversation reply from the other role (user ↔ assistant, not older than its source) after the rank-1 raw message and any question among the top three. At most three single-row reads, under the recall deadline; tool/empty/subagent replies are skipped without walking further. Keeps the candidate pool and hit limit; existing citation, session-density and character caps still apply. Session delivery and internal recall skip it. Not a tool argument. |
| `LCM_RECALL_SNIPPET_WINDOW_HITS` | `0` | `recall_snippet_window_hits` (env `LCM_RECALL_SNIPPET_WINDOW_HITS`, YAML `lcm.recall_snippet_window_hits`) is off by default (`0`). Set N (clamped to 25) to give the first N selected message-excerpt hits in `detail="snippets"`, from chunk (vector) or keyword search, windows of up to 2,400 characters centred on the matched chunk, else the keyword match, else the query match; shorter messages come back whole. Each window carries `snippet_window` offsets, lengths and truncation metadata. Summary hits, adjacent replies and hits without hydrated content keep their existing snippets. Ranking and selection are unchanged. Larger snippets can mean fewer hits fit under `response_char_cap`; the response then sets `response_cap_truncated: true`. A skipped window read keeps the original snippets and reports `snippet_window_skipped` (`deadline` or `read_error`). Proactive recall ignores this setting. `answer_ready` and `delivery_unit="session"` are unchanged. Invalid values (including bools and negatives) warn and use `0`; environment overrides YAML. |
| `LCM_RECALL_LATER_STATEMENTS` | `0` | Integer `recall_later_statements` (YAML `lcm.recall_later_statements`; environment overrides YAML), clamped to 5; invalid/negative values warn and use 0. After final selection, place one later lexical match after each of the first N eligible message hits (chronological with time ordering), within scope and deadline, never after the call’s wall clock. Children need an exact ref unseen by the caller in delta mode and a citable ref in reference-strict mode. They bypass the per-session limit; a full window loses its last plain hit to the undelivered tail, never a linked source, another child, or the FTS-anchored hit. Children hydrate around their own match with their own allowance; expanded counts can exceed the expanded-hit limit. `response_char_cap` still applies. Read-only; source/child store-ID links and requested/searched/found/delivered/displaced/ms provenance, plus deadline/read errors. Internal recall and session delivery skip it. Default output and schemas stay unchanged. See [retrieval tools](retrieval-tools.md). |
| `LCM_RECALL_EXTRA_ENTRIES` | `0` | `recall_extra_entries` (env `LCM_RECALL_EXTRA_ENTRIES`, YAML `lcm.recall_extra_entries`; environment overrides YAML) is off by default (`0`). The value is a cap (clamped to 25); a call appends at most min(cap, floor(L/2)) extras from ranks L+1.. in snippets-only hits delivery, where L is the call's delivered limit (`limit` clamped to 25): at cap 25, L=20 → 10 extras and L=25 → 12. Extras are not counted in `total_results`; the candidate pool and rerank window are still sized from L. Each extra has exactly `kind`, `store_id`, `session_id`, `event_time`, `window` (up to 300 characters centred like snippet windows), and `extra=true`; `event_time` is the row's own host time, or null for summaries, missing rows and rows whose time was carried from a neighbour; summaries and missing rows use their own snippet. Duplicates of full hits (including `duplicate_store_ids`) or earlier extras are skipped without refill. Full hits and existing envelope fields stay unchanged; extras are dropped from the end to fit the response cap. A skipped read reports `extra_entries_skipped` (`deadline` or `read_error`). Response-cap truncation of full hits or exhausted ranking gives no extras or reason flag. Internal recall, `answer_ready` and session delivery ignore it. Invalid values warn and use `0`. |
| `LCM_RECALL_FTS_ANCHOR` | `true` | With two or more `lcm_recall` arms, keep the full-text arm's best match in the ranked window when fusion pushed it out (at most one session displaced; the hit keeps its own score). Reported under `provenance.fts_anchor` (`fired`, `position`, `delivered`). Embeddings-off output is unchanged; an `fts` weight of `0` turns it off; `false` restores the previous order. Managed (evaOS fleet) profiles can set it only after a provisioning release adds it to the environment allowlist. See [retrieval tools](retrieval-tools.md#fts-anchor-slot-lcm_recall_fts_anchor) |
| `LCM_EMBEDDING_BACKFILL_BATCH_SIZE` | `32` | Documents claimed per backfill batch (`/lcm embed backfill` and state/chunk backfill). Non-positive or non-integer values fall back to the default. The effective value also clamps to the provider request-item ceiling — the lower of `LCM_EMBEDDING_MAX_BATCH_ITEMS` (normalized like the provider: non-positive means 1) and 1000 — so the dry-run estimate always matches real request splits |
| `LCM_EMBEDDING_REQUEST_FILL` | `0` | Share of Voyage's request limits (0 to 1) to target with whole messages in a manual chunk backfill. At 0, use default batches. If a filled request is rate-limited, use default batches for its unpublished documents and the remaining selection |
| `LCM_EMBEDDING_AUTO_CATCHUP_ENABLED` | `true` | Register missing or changed cloud profiles and catch up in bounded background passes; with FastEmbed and its model loaded, a turn that stored new messages also starts a background pass for them (at default settings not on machines with two CPUs or fewer); the turn does not wait, so they can be found by meaning a moment later. When catch-up is inactive, registered summary profiles use single-pass maintenance and cloud chunks require manual backfill |
| `LCM_PROACTIVE_RECALL_ENABLED` | `false` | Opt in to proactive memory injection: at assembly, embed the newest user message and inject one budget-capped "relevant memories" block (needs `LCM_EMBEDDINGS_ENABLED`). Dates use the host's event time, or are marked `stored` when only LCM's write time is known. Default-off keeps assembly byte-identical |
| `LCM_PROACTIVE_RECALL_MIN_SCORE` | `0.01` | Relevance floor for an injected memory on the RRF/composite scale (a top-of-arm hit is ~0.016). Reranking changes candidate order only and does not replace this score with Voyage's incompatible `0..1` relevance score |
| `LCM_PROACTIVE_RECALL_BUDGET_TOKENS` | `500` | Hard token budget for the single injected block (1-3 items) |
| `LCM_PROACTIVE_RECALL_PROVIDER` | empty | Embedding-provider override for the injection query only (e.g. keep a local `fastembed` provider offline even when search uses `voyage`). Empty reuses the main provider. The override provider must have embedded the corpus for its arms to return hits |
| `LCM_DOCTOR_CLEAN_APPLY_ENABLED` | `false` | Permit destructive `/lcm doctor clean apply` in trusted operator contexts |
| `LCM_EMPTY_LIFECYCLE_GC_ENABLED` | `true` | Master toggle for automatic pruning of lifecycle rows for sessions that never ingested any messages or summary nodes |
| `LCM_EMPTY_LIFECYCLE_GC_THRESHOLD` | `200` | Number of lifecycle rows at which the GC pass fires (default 200 so fresh installs skip the work) |
| `LCM_EMPTY_LIFECYCLE_GC_MAX_AGE_HOURS` | `24` | Automatic GC only deletes empty lifecycle rows at least this old; set `0` only in trusted/test environments that intentionally want immediate empty-row pruning |

`lcm_status` reports a `proactive_recall` block with `injected`, `skipped`, `timeout`, and
`privacy_policy_errors`. A nonzero `privacy_policy_errors` is a deterministic configuration
fault, not load shedding: proactive injection is disabled until the embedding-privacy policy
is fixed, one WARNING is logged per engine instance, and `lcm_recall` raises rather than degrading to
full-text on the same fault (#370). A stale embedding identity instead returns degraded
full-text hits and does not increment this counter (#387).

### Summary prompt version

`LCM_SUMMARY_PROMPT_VERSION` (env only, default `1`) selects the summariser prompts for leaves, condensed nodes and
rollups. Version `1` is unchanged: the same prompts and the same output ceiling (2x the summary budget) as before.
Version `2` is opt-in: level 1 asks for six fixed headings and exact values, the focus directives move from the
untrusted topical data into the trusted policy (only the topic label stays in the transcript message, tagged
`<lcm-focus-topic>`), and the output ceiling rises to 3x the budget. The ceiling only applies on routes where the
host forwards `max_tokens`.

Version `3` is opt-in. It uses version `1` prompts and the 2x output ceiling. When summaries are merged into a
condensed node (depth 1 and deeper), and on the tighter retry of such a merge, it adds three rules: keep each name
with its value, keep differently named items separate and use the newer value for the same name, and omit only whole
pairs while listing their names on the closing line if space runs out. Leaves and rollups get version `1` prompts
unchanged: a rollup is summarised at depth 0, like a leaf, and does not get the rules. The merge prompt has been measured
only on synthetic conversations with a stand-in model; its tighter retry has not been measured.

Version `4` keeps the 2× output ceiling and records rules and requests as dated events with their stated scope,
end and source message IDs. Version `5` adds terse wording, sender-origin guidance and leaf instructions to state
a rule's end when the source states or implies one. The date audit reads only `YYYY-MM-DD` dates in a reply.
Its unsourced-date count excludes today and dates within one day of the node's time window.

For agents that read untrusted content, consider keeping prompt version `5` off.
Version `5` lowers the chance that a summary reports text from tools, files or other agents as a
person's instruction. It can still happen. Quoting label-like text and adding a per-call code to
real labels are safeguards. A replay found no measured gain from the code over the version `5` rules
alone. If the stamped text cannot be coded, the summariser gets the labels without the code.
A leaf stored whole has no per-call code.

Versions `4` and `5` warn when `LCM_SUMMARY_INPUT_STAMPS` is off because the summariser is missing the current date.
A leaf that fits the store-whole token bound only without stamps will need a summary call when stamps are enabled.
A tilde marks a stored save time when a plausible host time is unavailable. Each provider call marks real leaf
labels with a fresh code. LCM-X also quotes body lines that match a label pattern with `> `, including the first line.
A merged message shows every source ID joined by `+` and the earliest usable time. If the earliest and latest
usable times are at least one minute apart, the stamp shows both. Version `5` marks a user label
`USER(SENDER RECORDED)` only if every covered user row has a recorded sender whose ID starts with a platform
in `LCM_SUMMARY_SENDER_PLATFORMS` or `lcm.summary_sender_platforms` in config.yaml. The environment takes
precedence. Enter a comma-separated list. Names are lowercased on load. Other tagged user lines use
`USER(NO SENDER)`. The tags appear when LCM-X finds sender evidence for the conversation and the call
includes a tagged user line. A recorded sender identifies the account the host named, and establishing
who typed the line requires separate evidence.
Set `LCM_SUMMARY_TIME_ZONE=Asia/Tokyo` to display times in that zone. The default is UTC.

### Local days

Hermes tells your agent the date in your time zone. A store that Hermes opens empty counts in the same days:
"yesterday" is your yesterday, and what you said at one in the morning stands under the day it was for you.

**A new store has its own time zone.** When LCM-X opens an empty store with rollups on, it notes one zone in it.
It takes the first of these that it finds:

1. `LCM_SUMMARY_TIME_ZONE`, if you set it to a valid name;
2. `timezone` in Hermes' `config.yaml` (or `HERMES_TIMEZONE`), if the name is valid;
3. the time zone of the machine, from `TZ` or `/etc/localtime`;
4. UTC. This is the case on servers that run in UTC, and on Windows and in some containers, where the machine's zone
   has no usable name.

`/lcm rollups` (it needs `LCM_ENABLE_SLASH_COMMAND=1`) shows the zone and where it comes from, for example ``days: Asia/Bangkok (from Hermes' `timezone`)``.

**To change it,** set `timezone` in Hermes' `config.yaml`, for example `timezone: Asia/Bangkok`. If you have set
`LCM_SUMMARY_TIME_ZONE`, change that instead, because it goes first. Then restart everything of Hermes that runs with
this profile: the gateway, open terminals and the desktop app. The store takes the new zone when a restarted process
opens it. A new zone costs about one model call for each day, week and month with content, because the rollups are
built again.

A gateway that was started with another `timezone` can hand the old one to the processes it starts, such as cron jobs
(`HERMES_TIMEZONE`). Each of them then moves the store back, the next start with the new setting moves it forward
again, and every move builds the rollups again. If the zone in `/lcm rollups` changes back, restart the gateway. A
zone that LCM-X only found on the machine never changes the store: a laptop that travels keeps its days. The date that
Hermes tells your agent travels with the machine, though. Set `timezone` if both should stay together. For UTC days
set `LCM_LOCAL_DAYS=false`.

**A store that existed before this release stays as it is** and counts in UTC days; `/lcm rollups` says so in one line.
So does a store made with rollups off, and one that something else filled before Hermes opened it, such as an import
script or the Claude Code adapter. Only a store that holds no messages and never had rollups on still counts as new. To
use your own days in an existing store, set both `LCM_LOCAL_DAYS=true` and `LCM_SUMMARY_TIME_ZONE`, for example to
`Asia/Bangkok`, in the profile's `.env`, and restart Hermes. The cost is the same.

**`LCM_LOCAL_DAYS` wins on every store.** `true` means the days of `LCM_SUMMARY_TIME_ZONE`, `false` means UTC days. A
store that is made while it is set gets no zone of its own; without the setting it counts in UTC.

One store has one zone. If processes start with two different zones set, each start moves the store once. If this
machine does not know the store's zone, `lcm_recent` answers in UTC days from summaries, says so in `time_zone_note`,
and no rollup is built or changed. The zone of the store does not change the times that `LCM_SUMMARY_INPUT_STAMPS` and
the coverage lines show; those follow `LCM_SUMMARY_TIME_ZONE`.

**What a local day is.** Weeks start on the local
Monday and months on the local first. `today` and `yesterday` follow the zone, the response of
`lcm_recent` names it in `time_zone`, and its `window` stays in exact UTC instants. A day can last 23
or 25 hours when the clocks change, and a date the zone skipped is an empty day for `lcm_recent`. In a
zone whose clocks went back over midnight, so that one date came in two pieces (Newfoundland until
2011), the last hour or two of the day before are counted to that date, in rollups and in search.

With local days, `lcm_grep` and `lcm_recall` accept plain `YYYY-MM-DD` dates as search bounds.
Use the same date for `time_from` and `time_to` to search the whole local day. The response names
the zone in `time_zone`. Search rejects dates the zone skipped and compact date strings such as
`20261125`. Unix seconds and timestamps with an offset or `Z` keep their meaning.
When a search goes across stores, every reader resolves plain dates in the caller's days: those of its
`LCM_LOCAL_DAYS` setting, else of its own store's zone. If the caller counts in UTC days without
`LCM_LOCAL_DAYS=true`, all stores refuse plain dates. The readers read both settings when they start: after a
change, restart the session, or the stores can search different hours.

The store notes the zone its rollups were built for. When the zone or the setting changes, the next
maintenance pass marks every rollup stale, adds the days, weeks and months the content now falls in,
and logs one warning that names the old and the new zone. Before that pass `lcm_recent` answers from
summaries with the reason `time_zone`. After it, each section of an answer uses a rollup that is ready
or summaries with the usual reasons, such as `rollups_unavailable` or `stale`. So a missing `time_zone`
reason does not mean that the rebuild is done; `/lcm rollups` counts what is left for the current
session. Except where Hermes allows [one compression call at a time](#rollups-one-compression-call), background passes
do the rebuild. It costs about one model call for each period with content and follows the usual
build limits; periods without content are removed without a call. `/lcm rollups` shows `time_zone`, and a note while the rollups belong to another zone.
`/lcm rollups rebuild` then takes a local date and prints the zone.

With `LCM_LOCAL_DAYS=true`, two processes with different zones on the same store move it back and forth,
and each move rebuilds the rollups. Turning the setting off is a change to UTC and works the same way.

A release from v0.33.1 on that does not know the store's own zone moves the rollups to UTC days, and this release
moves them back to the store's days when you return. Each way costs about one model call for each period with content.
Before you go back to a release older than v0.33.1, set `LCM_LOCAL_DAYS=false`, let one maintenance pass run and
check that `/lcm rollups` shows `time_zone: UTC`. Such a release does not read the note and
would serve rollups of local days as UTC days.

`LCM_SUMMARY_COVERAGE_LINE=true` adds a line to new leaf and condensed nodes. A condensed node derives the
range from its children's stored messages. Enabling the setting leaves existing summaries as written until
level-3 repair recomputes the coverage line of a node it repairs.
A leaf stored whole preserves source lines that look like the generated coverage line.
Rollups strip any exact coverage lines copied to the start of their output.

`LCM_SUMMARY_COVERAGE_LINE_LEGACY=true` derives the same time and ID range when a summary without a
coverage line is assembled into the prompt. It uses `LCM_SUMMARY_TIME_ZONE` and stores the line in
metadata for repeat renders. Summary text and message rows stay as written. Turning the setting off
hides the derived line in newly assembled prompts. A derived line keeps the time zone it was written
in: after a change to `LCM_SUMMARY_TIME_ZONE` only lines derived later use the new zone. A line is
derived again only when the stored summary text changes.

An older release does not recognize a summary that is still shown with a derived line. It stores the
messages around that summary a second time; no message is lost. Before you go back to a release
without this setting, turn it off and let each chat compact once more. That normally removes the
derived lines from the prompt. A summary that LCM-X restores from a stored copy can keep its line,
and such a chat can still store those messages twice. The same can happen after you restore a
database backup that is older than the derived line while Hermes still holds the newer prompt.

`LCM_SUMMARY_CITATION_DATES=true` writes the day beside a cited message number, for example
`(#12 on 12-04)` or `(#12, #15 on 12-04 to 12-05)`. It applies to new summaries that cover more than one
local day, because the coverage line already shows the day of the others. A line that already shows a
date such as `2026-12-04`, `12-04`, `12/04` or `4 December` gets none, and neither does a line whose nearest
heading shows that very day. LCM-X leaves message numbers between backticks or in fenced code blocks
as written. When the model copied a day in this form beside a message number, LCM-X checks it against
the stored message and corrects it. In a summary that covers one day it removes such a day instead,
because the coverage line shows that day, and it also removes a day beside a message without a usable
time. A tilde marks a day known only from the save time.
The year appears only when the summary covers more than one year.
The setting has an effect only with the coverage line, input stamps and prompt version `4` or `5`:
without stamps the messages reach the model without their numbers. For the same reason LCM-X adds no
days to a summary rewritten by level-3 repair. Existing summaries keep their text.
An issue or pull request number written as `(#12)` also gets a day when the summary covers message 12.

Versions `4` and `5` use their own merge contracts in the first temporal rollup prompt and their level-2
contracts on retry. Level-3 repair uses version `1` prompts at the node's depth. Both paths use plain input
and omit date and sender policy context.

All versions keep the integrity envelope and the `Expand for details about:` closing line.
`lcm_status` shows the active value as `summary_prompt_version` (#646).

### Summary circuit breaker

A summary call that raises or times out is a failure and counts toward
`LCM_SUMMARY_CIRCUIT_BREAKER_FAILURE_THRESHOLD`. A result that LCM rejects for its content counts toward
`LCM_SUMMARY_CIRCUIT_BREAKER_REJECTION_THRESHOLD` instead, and each one logs
`LCM summary result rejected (reason=..., source_tokens=..., result_tokens=..., model=...)`: `reason=no_content`
follows a line that names the kind (`LCM summary discarded empty output`, `... reasoning-only output` or
`... output that violated the integrity contract`); `reason=not_shorter` means the result was not shorter than its
source. A route opens with `LCM summary route circuit opened for <route> after N failure(s)` or
`... after N rejected result(s)`. For a contract rejection, the result line adds `contract=<check> fault=<code>`
after `reason=no_content`. The warning includes `check`, `fault`, and `reply_tokens`, the token count of the
reply checked against the contract. If the host reports that the reply reached its length limit, the warning adds
`finish=length`, the fault is `cut_at_limit`, and `parser=<code>` beside it holds the fault found in the text.
The INFO line remains `LCM summary contract shape: check=<check> last_line=<list|heading|bold|trailing|missing|other>`.
For empty and reasoning-only replies, the result line adds only `fault=<code>` after `reason=no_content`.
Where Hermes reports the provider and model of the call, each of these warnings adds `route=<provider>/<model>`
after `model=...`; `model=<default>` or `<task-default>` means that LCM-X itself names no model.
These diagnostics omit reply text and tag names.

If `cut_at_limit` returns often for one model, that model needs more room than the limit allows (with some
providers, hidden reasoning counts toward it). The second try asks for a
shorter summary and also has a lower limit, so the same model can be cut again. Add a fallback summary model that finishes
its replies (`LCM_SUMMARY_FALLBACK_MODELS`), or choose another summary model.

`hint_after_closer` is logged when the only `</lcm-summary>` is followed by a single recognized expansion hint.
The hint becomes the last line of the summary body. If the body already ends with a hint, that hint is kept.

| Fault | Meaning |
|---|---|
| `cut_at_limit` | The host reported that the reply reached its length limit, and the text that arrived failed the check. `parser=<code>` in the warning gives the fault from this table that the cut text showed. |
| `no_opener` | The reply did not start with the required opening tag. |
| `wrong_nonce` | The reply started with an envelope opener that did not match this call. |
| `text_after_closer` | Text followed `</lcm-summary>` outside the single-hint exception above. |
| `summary_tag` | A reply without its closing tag contained a summary wrapper tag. |
| `second_opener` | This call's opening tag appeared more than once. |
| `reasoning_tag` | A reply without its closing tag contained a reasoning marker or reserved tag name. |
| `unknown_tag` | A reply without its closing tag contained a tag that could not be matched to the source as a quote. |
| `reasoning_header` | A line in a reply without its closing tag began with a reasoning header. |
| `short_body` | The body contained too few tokens. |
| `no_hint` | The final line did not have a recognized expansion hint. |
| `empty_reply` | The model returned no text. |
| `reasoning_only` | No summary text remained after removing reasoning. |

When summary calls failed in a pass that stops this way, the stop warning names the error class instead, and says when it was a rate or quota limit: `LCM compaction stopped: summary call failed: RateLimitError, rate or quota limit; 0 leaves written, backlog kept`. If a reply was rejected in the same pass, both are named. `/lcm status` shows the same reason when the pass stored nothing.

A budget-bound call that hangs after receiving at least 90% of the full usable window opens its route's
circuit immediately (#1137). That window is the smaller of the configured summary timeout and the hard
foreground budget minus the finalize and leaf reserves. It logs one WARNING per opening naming the route
and saying it used the whole window. The current compaction still stops on its budget; a fallback route
can run on the next compaction. A cut after receiving only a partial window leaves the circuit unchanged.
When no other route is usable, the first hang since the conversation's last stored leaf holds automatic
compaction until foreground turn end, with a 600 s backstop (#1096). At turn end only that conversation's
hung circuit is released for one ordinary retry; bypassed sessions cannot release it. A second hang keeps
the 600 s sweep and no-progress holds. Without turn-end notifications the backstop applies as before.
A hang waived because a fallback route was usable also counts as the conversation's first hang, so a
later sole-route hang before a leaf is stored takes the 600 s path. On a first hang, `lcm_status` shows no no-progress hold; the 600 s backstop applies to the sweep hold.
A stored leaf or conversation/session reset clears the strike. Other circuit errors and hold reasons,
forced overflow and survival-ceiling exemptions are unchanged. INFO logs name the route at arm and release.

When a leaf's own level 1 and level 2 results are rejected and the survival fit can keep the request under the
window, the compaction writes no leaf and no node for it and keeps its rows for a later pass (#652). A level 3
leaf, a deterministic cut of its source that keeps the start and the end, is still written when the cut is the
whole source, in a forced overflow recovery, with the survival fit off (`LCM_SURVIVAL_FIT=false`) or when the
model window is unknown; its rows stay stored, and `lcm_expand` on that leaf reads them. The compaction line
counts these leaves (`, N level 3 leaves`).

An open circuit now pauses compaction instead of writing level 3 truncations: while every summary route is
refused, a compaction that is not a forced overflow recovery writes no new leaf or condensed node, keeps the rows
for a later compaction and logs `LCM compaction stopped: summary route unavailable (circuit open, Ns left); N
leaves written, backlog kept`. When it wrote no leaf, the threshold answer is held until a route is allowed again
(at most 600 s). A forced overflow recovery still converges through level 3.
With a summary route that never works, compaction pauses and the survival fit keeps the request under the window;
the rows stay stored and are summarised once a route works again, and the WARNING line repeats until then. With the
survival fit off (`LCM_SURVIVAL_FIT=false`) or the model window unknown, the plugin converges through level 3 as
before.

A summary route that cannot serve its model is a configuration error, not a transient failure (#682): an HTTP 400
or 404 whose message says the model is unknown, not found, does not exist or is not supported (context-length,
rate-limit, billing, timeout and 5xx errors are ordinary failures). It opens that route's circuit on the first
failure, so level 2 is not attempted, and logs one WARNING per episode:
`LCM summary route cannot serve the summary model: provider=<p> model=<m>; LCM-X sent no model (summary_model unset)
...`. The route is the one the host reports it used (`route_info`; "host default route" on a host that reports
none). Fix it in the profile's `config.yaml`: set `auxiliary.compression.provider` and `auxiliary.compression.model`
together, or make `model.provider` and `model.default` a pair the provider can serve. Each retry after the cooldown
that fails the same way logs at DEBUG; a successful summary ends the episode. Other failures keep the threshold and
cooldown above. `lcm_status` reports the circuit as `summary_route`: `state` (`open` while every summary route is
refused, else `closed`), `seconds_left`, and for the primary route `last_error_class` (`config_error`,
`provider_failure`, `hung`, `rejected` or null after a success) and the `provider` and `model` the host reported.

Each new leaf and condensed node records the level that produced it (1, 2 or 3) and the model that answered
(`""` for the host's default route, `deterministic` for level 3) in the `summary_node_provenance` table.
`lcm_describe(node_id=...)` shows them as `escalation_level` and `model`, and `lcm_status` counts the session's nodes
under `dag.nodes_by_escalation_level`. Nodes written before this change, and imported nodes, have no record and count
as `unrecorded`; they are not backfilled. The table sits beside `summary_nodes`, so the schema version does not
change and a rollback to an older plugin still opens the store (the older build ignores the table).

### Evidence and adaptive retrieval (0.21 RC)

When LCM is the active context engine, both native schemas and plugin-registry
registration advertise 13 tools on a stock install. Dormant tools are hidden
until their backing flag is on in the loaded process config:

- `lcm_compute`, `lcm_compile_evidence`, and `lcm_evidence_pack` are bounded,
  provider-neutral operations over caller-supplied exact refs. Calling them does
  not enable a store, run an extractor, or activate an answering model.
- `lcm_memory` is advertised only when `LCM_ENTITIES_ENABLED=1`; lookup/list read existing messages and optional assertion facts.
- `lcm_query_state` is advertised only when `LCM_ASSERTIONS_ENABLED=true`
  creates/binds the rebuildable assertion sidecar.
- `lcm_retrieve` is advertised only when
  `LCM_ADAPTIVE_RETRIEVAL_ENABLED=true`. The controller itself has no model or
  provider client, but retrieval calls it dispatches retain their existing
  embedding-provider behavior.

`LCM_DISABLED_TOOLS` still hides any named tool, including one whose backing
flag is on, and refuses direct calls to it. A host calling a cached dormant
schema still receives the handler's existing `status: disabled` response.
Restart after changing the loaded flags. `plugin.yaml` continues to declare
all 16 tools for manifest checks.

| Variable | Default | Use |
|----------|---------|-----|
| `LCM_ENTITIES_ENABLED` | `false` | Expose read-only `lcm_memory lookup/list` and create the `entity_memory_v1` family (six tables) on first flag-on open. Tables stay after the flag is turned off. Restart after changing the flag; see the [ADR rollback and forget boundary](entities-adr.md#d11-forget-e2). |
| `LCM_ASSERTIONS_ENABLED` | `false` | Create and bind the same-DB assertion sidecar so `lcm_query_state` can return typed, source-cited state. This alone performs no extraction or backfill. |
| `LCM_ASSERTION_EXTRACTION_ENABLED` | `false` | With assertions enabled, run bounded structured extraction over exact persisted rows before compaction. This may send source text to the configured extraction/summary model. |
| `LCM_ASSERTION_EXTRACTION_MODEL` | empty | Extraction-model override; otherwise uses `LCM_EXTRACTION_MODEL`, then the summary model. |
| `LCM_ASSERTION_EXTRACTION_MAX_SOURCES_PER_PASS` | `4` | Maximum exact source rows per extraction pass; runtime clamps to 1-8. |
| `LCM_ASSERTION_EXTRACTION_TIMEOUT_SECONDS` | `30` | Timeout for each exact-source extraction call; runtime clamps to 0.1-120 seconds. |
| `LCM_QUERY_VIEWS_ENABLED` | `false` | Create and bind demand-shaped evidence views without invoking a model or retrieval provider. |
| `LCM_ADAPTIVE_RETRIEVAL_ENABLED` | `false` | Enable `lcm_retrieve` and bind query views for evidence reuse. Episodes are bounded to existing retrieval tools and store evidence/traces, never final prose. |
| `LCM_PREANSWER_EVIDENCE_ENABLED` | `false` | Enable the automatic pre-answer evidence hook. Disabled preserves the ordinary hook context and performs no retrieval or computation. |
| `LCM_PREANSWER_EVIDENCE_MODE` | empty | When the master flag is enabled, empty selects legacy selective behavior; explicit values are `off`, `legacy_selective`, or `requirements_v1`. |
| `LCM_SELECTIVE_COMPILER_ENABLED` | `false` | Separately opt into the semantic selector for code-derived closed operations. Disabling the selective compiler does not prevent the pre-answer hook from retrieving a baseline. |
| `LCM_SELECTIVE_COMPILER_MODEL` | empty | Optional model override for the selective compiler. |

Entity rows use the profile name resolved by Hermes; if no name resolves, they
use the resolved profile home path. Moving or copying a home under the same
profile name keeps its entity scope. Renaming a profile starts a new entity
scope; a rekey path is a follow-up. Readers older than D11 do not honor forgets,
so rollback can expose forgotten rows again: forget is not purge (see the
[ADR boundary](entities-adr.md#d11-forget-e2)).

Installs or roots whose profiles resolve to the same Hermes name and share one
`database_path` share an entity scope; a home outside `profiles/` with no
resolvable name falls back to its resolved path.

When no caller-supplied baseline is available, routed pre-answer turns may call
`lcm_recall` to build one. If embeddings are enabled, this retrieval inherits
the configured embedding provider and may send the current question to that
provider. Disabling the selective compiler prevents its selector and answering
model calls; it does not disable this retrieval path.

Privacy boundary: assertion and query-view records live in the selected
profile's existing `lcm.db` and may include exact quotes, spans, and dependency
refs. Provider-neutral evidence tools do not upload them by themselves.
Embedding-backed retrieval, including automatic pre-answer baseline retrieval,
assertion extraction, and the optional selective compiler can send configured
content to their selected providers. Review those provider and redaction settings before opting in. Durable sensitive-pattern
redaction is default-off and forward-only. The separate experimental cloud embedding
filter is opt-in and applies only to provider input.

Advanced compaction, assembly, and extraction knobs are defined in `config.py`.

### Temporal rollup operations

Temporal rollups are on by default. Set `LCM_TEMPORAL_ROLLUPS_ENABLED=false`
to opt out. Restart Hermes after changing these settings. Rollup periods
are calendar periods in the [store's days](#local-days). Enabling the feature creates its tables lazily; a
disabled install creates no rollup tables and leaves the core schema untouched,
so a base build still opens the database.
A failed rollup build logs a warning naming the period.

Background maintenance emits one `LCM rollup build` INFO line for each build
that calls the summarizer. The `kind` and `period` fields give the day, week or
month and its start date, and `built` says whether the builder returned a
rollup. The `level` is the last returned escalation level (0 if none returned),
`passes` counts summarizer calls, `requests` counts model attempts including
fallbacks, and `elapsed_ms` is the builder's wall time in milliseconds.
`input_tokens_est` adds the source size for each request and
`output_tokens_est` adds the tokens in accepted model summaries across all
passes, using LCM-X's own token counter to estimate both independently of
provider-reported usage.

A new leaf summary marks every day it covers stale, along with the containing
weeks and months. A merge leaves those rollups ready. Background passes build
closed periods for the session. By default they try days first, then weeks and months,
with the newest periods first in each group. Up to `LCM_ROLLUP_BUILDS_PER_PASS`
rows can start summarization per pass. Restores use the same time budget and
leave those slots available. A closed day is eligible once a check proves that
summaries cover all of its messages, or once it has been closed for 24 hours. The check covers at most 2,000
messages per session, so a larger day waits the 24 hours. Until a ready daily summary can answer for a closed day,
`lcm_recent` answers for it from the day's stored summaries instead, within the same length limit; the
[retrieval tools](retrieval-tools.md) page describes those responses and how they give messages that no summary covers.
Automatic attempts use the
rollup spend guard and a 60-minute cooldown per row. With the default
`LCM_ROLLUP_BUILDS_PER_TURN=0`, after compaction,
maintenance runs additional bounded passes for the remaining closed days, weeks
and months and the eligible early retries. It requests another pass only while the rollup
spend guard has more calls left than twice the larger of the calls this pass
spent and the builds-per-pass setting; an unlimited guard always allows it. A
positive guard budget of at most twice the builds-per-pass setting therefore
allows no follow-up pass, and above that the number of follow-ups depends on
the calls each pass spends. After a build whose calls all failed because no model
answered, a pass requests no other one. A follow-up pass makes a summary call only while the guard has more calls left than twice the builds-per-pass setting; a build it interrupts for that reason is not stored, is logged as "LCM rollup not stored: continuation spend reserve reached", and stays stale for a later pass. A first pass that runs out of time before it builds
anything is retried once, and a follow-up pass that makes no progress ends the
chain. What is left then waits for a later pass, such as a session bind, a later
compaction or a reader's request. Rows marked failed still wait for the
cooldown, while deferred or reclaimed builds leave rows stale and may use their
one early retry. A matching source fingerprint lets the worker restore the
published rollup without a model call if its token count fits the current hard
ceiling for that period.

In a store that counts in [local days](#local-days), passes that did not follow a compaction request further passes,
too, as long as a closed day, week or month waits that was never built. The limits above apply to them as well.

<a id="rollups-one-compression-call"></a>

**Profiles that allow one compression call at a time.** Hermes gives every
compression call of a profile one of `auxiliary.compression.max_concurrency`
slots. At `1`, a rollup build and a compaction would share that one slot, and
the compaction would wait until the build ends. So LCM-X builds no rollups by
itself on such a profile, also on a store that already has some. A pass still
marks outdated rollups stale and logs one INFO line that names the setting. A
build that is under way when the value becomes `1` makes no further call. If the
running call still brings a usable summary, it is stored; otherwise the row is
left as it was. Ready rollups stay readable, and `lcm_recent` answers
for the other days from their summaries. `/lcm rollups` and `lcm_inspect` show
`automatic_builds: off`.

To get automatic rollups back, set the value to `2` or more in the profile's
`config.yaml` if the model can serve two requests at once, or remove the line.
Both Hermes and LCM-X read the file again when it changes, so no restart is
needed; the next background pass builds rollups again. `/lcm rollups rebuild`
works at `1` too: it first warns that a compaction may have to wait and prints
the same command with `apply`, which starts the rebuild. On other profiles
`apply` is accepted and changes nothing.

At `1` no later pass finishes what the command leaves open. A rebuilt day leaves
its week and month outdated. A week or month whose days are not built is only
deferred, and `all` builds its day and week again each time without reaching the
month at the default build limit. So rebuild by name and in this order: missing
days with `/lcm rollups rebuild day <date> apply`, then `week`, then `month`, each
once it is over. If a build failed and no day is missing, run the same command
again. After a change of time zone all rollups on such a profile are
outdated until you rebuild them this way.

LCM-X reads this value from the profile's own `config.yaml` as written. `true`, a
`${VAR}` reference, a value from Hermes' managed configuration, or a file that is
broken while Hermes runs can mean `1` to Hermes and nothing to LCM-X. Rollups are
then still built in the background. Write the number itself.

Set `LCM_ROLLUP_BUILDS_PER_TURN` above zero to give each completed turn's
session a fresh allowance of that many build starts and request a background
pass. Each turn end replaces any unused allowance. A build spends one slot
when it first calls the summarizer. Restores, deferrals before summarization,
deletions of rollup rows with no sources, and re-parks use no slot. With no
allowance, a pass can still drain invalidations, reclaim expired leases and
seed rows. The per-pass build limit, time budget and spend guard still apply.

At the end of each completed turn, LCM-X compares the prompt size it last
recorded with the compaction threshold. With a positive threshold, it
withdraws the allowance and skips the background pass request when the
recorded size is at or over the threshold. A threshold of zero or less leaves
the allowance available. A turn that does not reach this step, such as an
interrupted one, leaves the allowance as it was.

The recorded size changes in these ways:

- A response that Hermes reports with usage for the session's own
  conversation sets it to the prompt size in that report.
- A compaction that Hermes completes (an automatic one, an overflow
  recovery or a manual `/compress`) clears it, and the pause then cannot
  start again until a response with usage is reported. An attempt that
  Hermes rejects, for example because it made no progress, leaves it as it
  was.
- A response without usage never raises it. Hermes skips the usage report
  for such a response unless a compaction verdict is pending; in that one
  case the report sets the size to zero.
- A switch to another session or conversation, or a reset, sets it to
  zero. A model switch leaves it as it was.

So a provider that never reports usage does not start the pause. The
exception is a switch from a model whose provider did report: the old size
stays until the next compaction or session change.

The recorded size excludes the turn's final answer and the next user message.
If their addition brings the prompt to the threshold, the pause misses that
crossing and a rollup model call can run alongside compaction. The per-turn
allowance still applies.

A session whose turns keep ending with a recorded size at or over the
threshold stays paused, and no automatic rollup build starts in this mode.
An operator's rebuild still runs.

An admitted build that has yet to call the summarizer defers. A model call
already running finishes, and a pass still makes short store transactions for
claims, publication and invalidation drains.

In per-turn mode, all automatic passes use the allowance. Builds and early
retries go by most recent period end first. When periods end on the same day,
the day goes first, then the week, then the month.
Passes request no follow-ups. Work still pending after the
session's last turn waits for its next completed turn. A session bind has no
allowance of its own. Each process keeps allowances for at most 256 sessions.
If the process drops a session's allowance, automatic passes for that session
build nothing until its next completed turn. When requests with different
settings share a queued job, the first job's settings apply. A queued job with
the setting at zero retains the default behavior, including follow-up passes
bounded by the spend guard. A turn-end request adds at most one queued job
per session and can be refused when the 64-job queue is full. A day requested
by `lcm_recent` is lost from the request if the queue refuses it or the pass
expires before seeding it ([#3640](https://github.com/electricsheephq/lcm-x/issues/3640)).

With per-turn builds on, catch-up discovers missing closed days with summary content
inside `LCM_ROLLUP_LOOKBACK_DAYS`. The window includes its edge day, today's
date minus the look-back. A look-back of 1 covers yesterday, 13 covers the last
full week on any weekday, and 61 covers the last full month. If a session can sit
idle for days, add that many days to the look-back.
A pass checks up to 31 days and creates up to 16 missing rows during discovery.
Coverage is kept in memory per session and database, so a restart walks the dates
again. Existing day rows, reader requests and invalidation remain eligible outside
the window.

Automatic weeks and months must lie entirely inside the window and the dates
discovery has covered. They need at least one day row, with all day rows ready.
A parked or failed day blocks the period. In per-turn mode, automatic maintenance skips
building or rebuilding a week or month outside the window or crossing its edge, even if a
day rebuild makes it stale. Readers fall back to its days. In a store that counts in local days, such weeks and months
are built, too.

`/lcm rollups rebuild` builds directly at any age. In per-turn mode, automatic
passes finish a week or month that the rebuild deferred or did not attempt only
if the period lies entirely inside the window. For a period outside the window,
run the rebuild for that week or month again once its days are ready, or set the
look-back to 0. Where Hermes allows [one compression call at a time](#rollups-one-compression-call), no automatic pass
finishes them.

An idle week spanned only by a merged summary has no day row and gets no rollup.
Discovery checks the day's sources and a builder checks the summary frontier.
If the builder finds an additional content day, it defers and seeds the missing row as before.

<a id="first-level-stores"></a>

**Which stores build from first-level summaries.** While
`LCM_ROLLUP_FROM_FIRST_LEVEL` is unset or has an invalid value, the store
decides. LCM-X notes a store as new just before it first creates the rollup
tables there, and such a store builds its rollups from first-level summaries.
This includes a store with a long history in which rollups were never on, and one
whose broken rollup tables a schema repair removed. A store that already had the
tables keeps the older way, also if they are empty, and nothing is written to it.
`true` or `false` wins on every store. The line `days_built_from` in
`/lcm rollups` shows which way a store builds and whether the store or the
setting decided it; `lcm_inspect` has the same field.

**How exact a day is.** By default LCM-X writes one first-level summary for about
24,000 tokens of conversation (`LCM_LEAF_CHUNK_TOKENS`). In a chat with less than that
a day, one summary covers two or more days, and up to about twice that, many still cross
midnight. A summary can also hold messages that Hermes stored again, or stored a day after they were sent. In place
of such a summary, a day built from first-level summaries reads its own messages, and never the summary itself
([which day a message counts for](retrieval-tools.md)). They are prepared as for a first-level summary: long tool results are
shortened, and secrets are redacted if you switched that on.

The request for such a day may be twice as long as `LCM_LEAF_CHUNK_TOKENS`, so about 48,000 tokens by default. If the
day's own messages do not fit, what tools returned is shortened to its first 200 characters each. A summary whose messages
still do not fit, or can't be read, is left out, the newest summary first. If the day has nothing else to tell, they
are cut to that length: long ones first, then every second pair is left out until they fit.

If the first available model brings no usable answer, for example because its window is smaller, LCM-X asks again in the
same build. After a request that was longer than `LCM_LEAF_CHUNK_TOKENS`, the day's messages in each such summary get a
request of their own, no longer than that, and the day is then made of these answers and its whole summaries. If that
fails, too, or if there are more than six such summaries, LCM-X asks from the day's whole summaries alone, or, if it has none, from so many of its messages as have at
most 4,000 tokens with their headings; only this last request goes to the fallback models as well. While the first model
is paused after failures, the next one gets the requests with the messages.

`lcm_recent` names the messages that a text lacks beside it, also those that were cut, but not a tool result shortened to
200 characters; search finds the whole one. The texts of its week and month are
made of the texts of days, so they lack them, too.

A message that was stored after its day stands beside the text as well; it makes no text stale. A text that holds a
message of another day, because an older release wrote it or a sending time was filled in later, is written anew with
its week and month once `lcm_recent` is asked for that day. This takes one to three requests for the day, with a
small window one more for each night, and one or two each for the week and the month. An older release marks no text that shares a summary with another day, so such a text
is written anew once, too. A chat whose summaries cross every midnight loses the texts of its months for a while that way:
30 such days took 15 passes of the background worker and 30 requests, and until then the answer for the month held 10 of
the 30 days and named the others in `more_days`.

With `LCM_EVENT_TIME_DATES=false` a message counts for the day it was stored. A day's own messages still stand in for
a shared summary, but only if all of them fit; else its text is made of all its summaries whole, and can hold another
day's news. A text made with the setting on that takes a summary apart or leaves one out is written anew once, when its
day is asked for.

A day that shares a first-level summary with another day and has at most 512 tokens with
its own messages is stored in its own words, without a model call, unless a tool result,
picture or long text of it was saved as a file and that file is gone. So is a week or
month if the texts of its days or weeks have at most 512 tokens together. What stands in
such a text stays as it is, also what a summary would have left out, for example a
password from the chat: redaction is off by default. A lower `LCM_L3_TRUNCATE_TOKENS`
lowers this limit, a higher one does not raise it.

For all other days, weeks and months built from first-level summaries, a complete
answer of up to 5,000 tokens is stored even if it is not shorter than what the model
was given. A model that repeats its input and adds the closing line every summary needs
is stored too; nothing is lost then, and nothing is shorter. Without a usable answer the
period waits and is tried again. The extra request counts as a call for the spend guard:
if it was the last one allowed, the period waits for a later pass, and a long catch-up in
which many extra requests fail takes more passes. Day texts can also get longer this way.
If those of a week are then too long for the window of your summary model, the week waits
until one of its days or your settings change. In our tests with made-up chats a window of
32,768 tokens was enough; if the day texts of a week come to more than about 24,000 tokens
together, it is not. If the texts take longer than the week's time limit, the week is tried
again at growing intervals, at last once a day. Its month waits with it.

A day gets no rollup before a compaction has summarised it.

Do not switch a new store to `false` and later back to unset. The days that were
built the older way then hold up their week and month until you rebuild those days,
then the week, then the month. The same can happen when you go back to an older
release for a while. `/lcm rollups` shows the waiting period in `last_error`, and
the older text stays readable.

**Time for one call.** A call for a day gets 300 seconds and one for a week or month
600, unless `LCM_SUMMARY_TIMEOUT_MS` or Hermes' `auxiliary.compression.timeout` is set;
then that limit applies to all of them. A compaction keeps its 120 seconds. Exactly 120
in the Hermes profile counts as not set, because older Hermes versions often saved that
default into it. To get 120 seconds for all calls, set `LCM_SUMMARY_TIMEOUT_MS=120000`.
With a model that writes 25 to 40 tokens a second, for example a local one, that can be
too few for the weeks of a busy chat, and at 25 to 30 tokens a second also for most days
of a very busy one; they then stay without a text. A still slower model may need more than
the default. A build makes a second
call when the first one fails, and each fallback model adds two more. The second call
asks for a shorter text. For a week or month built from first-level summaries that is at
most 4,000 tokens, whatever `LCM_L2_BUDGET_RATIO` says, with at most 8,000 reserved for
the answer (12,000 with prompt version 2). This leaves the days more room in a model with
a small window, for example 32,768 tokens. A week or month that an earlier release parked
for its size is not tried again until one of its days or your settings change, or you
rebuild it. A day built from
first-level summaries can make one more before these, with its own messages.

So a build takes minutes, sometimes much longer. With one summary model, and every
call running into its limit, it is about 10 minutes for a day, about 15 for a first-level
day, and about 20 for a week or month. Each fallback model that hangs too adds 10 minutes
for a day and 20 for a week or month. LCM-X then ends the work that this compaction
started, and the next compaction or session start takes it up again. A build also gets
longer when Hermes falls back to
another provider inside the same call, when an answer keeps streaming, or when an answer
is too long and is summarised again. On some routes Hermes sets no upper limit of its own. With a
fallback model, a hanging week, month or first-level day can outlive its claim of 25
minutes, and with two of them any day can. With one model it takes a limit of your own:
above 500 seconds for a first-level day, above 750 for the others. Another process may
then take the period over, and the late text is dropped.

**Who waits for a build.** A build holds no database lock during a call, and a
compaction does not wait for it as long as the model takes both requests at once.
It does wait when:

- Hermes allows two compression calls (`auxiliary.compression.max_concurrency: 2`)
  and any two rollup builds or background preparations run at once. A rebuild by
  hand counts too.
- The model server takes one request at a time and Hermes does not know it. The
  compaction's calls can then run out of time in the queue. It usually ends without a
  new summary then and tries again later. Set `auxiliary.compression.max_concurrency: 1` there (then
  [no rollup is built by itself](#rollups-one-compression-call), and only a rebuild by
  hand can hold up a compaction), or
  `LCM_SUMMARY_TIMEOUT_MS=120000`, which makes the wait for a rollup call
  shorter but does not end it. A day, week or month that needs longer then fails,
  and LCM-X tries it again after an hour. In a store that builds from first-level
  summaries the wait then grows, up to a day.

One worker builds the rollups of all chats of a process, so a hanging week holds up
the other chats' rollups for as long.

**When calls fail.** Failed calls for rollups are counted apart from those of
compactions. After `LCM_SUMMARY_CIRCUIT_BREAKER_FAILURE_THRESHOLD` failures without a
success between them the model is paused for the rollups that this running agent builds,
for `LCM_SUMMARY_CIRCUIT_BREAKER_COOLDOWN_SECONDS`. The gateway keeps an agent per chat.
Refused answers are counted in the same way, up to
`LCM_SUMMARY_CIRCUIT_BREAKER_REJECTION_THRESHOLD`. After the pause each day, week or month
that is tried gets both of its calls, the normal one and the shorter one, as far as the
limit of calls allows. An error that says the provider can't serve the model pauses it at
once, and there is no second call to it while it is paused.

`/lcm rollups rebuild` uses the same limits and prints its result only when it has
finished. It can therefore keep the command busy for that long, once for each period
it builds.

With the older way, catch-up builds old days from the summaries as they stand. An
old day whose summaries have already been merged is then built from that merged
text. A later merge by itself leaves the existing rollup ready without rebuilding it.
Use `/lcm rollups rebuild` to redo a range. Rebuilds can start with an empty
allowance.

When every route in the summary model chain is tried at both level 1 and
level 2 and refuses each request solely for size, the rollup stays stale and is
marked parked. That refusal does not open the rollup circuit or pause other
rollup builds. Maintenance retries a parked rollup when its sources change or
when one of the LCM-X summary settings used for that rollup changes. An operator
can also retry a parked period with `/lcm rollups rebuild`.

With the default empty `summary_model`, Hermes selects the model. If you
change that model in Hermes, run `/lcm rollups rebuild` for the parked period.
Changing only the Hermes model leaves the rollup parked.

A week or month becomes `ready` once every day with content has a `ready`
daily rollup. If a closed content day has no row, the aggregate queues it for
a later pass. Publishing a changed daily marks its containing week and month
stale. An operator can rebuild a period while it is still open.

**Scope and rotation boundary.** Rollups are scoped to the LCM session id.
Summary nodes carry no conversation-family key at this layer, so a rollup does
not automatically span sessions across a `/new` rotation; after a rotation,
retained higher-depth summaries are carried into the new session and remain
retrievable, but per-period rollup rows are rebuilt under the new session scope.

With `LCM_ENABLE_SLASH_COMMAND=true`, operators can inspect the current
foreground session and request a bounded synchronous rebuild:

```text
/lcm rollups
/lcm rollups rebuild day 2026-07-15
/lcm rollups rebuild week 2026-07-15
/lcm rollups rebuild month 2026-07-15
/lcm rollups rebuild all 2026-07-15
```

The optional date defaults to today in the store's days. Week targets normalize to
Monday and month targets to the first day. `all` targets the containing day,
week, and month in that order. The command first **durably seeds a `stale` row
for every requested target** (creating one if it does not yet exist), then
attempts no more than the configured per-pass limit and prints an outcome for
every target. Targets beyond the bound are reported as `stale (bounded; not
attempted)`. A later maintenance pass rebuilds them with the current summary
model and prompt once the periods are closed and eligible, except where
[one compression call at a time](#rollups-one-compression-call) is allowed. To apply a changed
summary model, prompt, or instructions to unchanged sources across all three
periods, use `rollups rebuild all` for the date, except where Hermes allows
[one compression call at a time](#rollups-one-compression-call). `rollups rebuild day` rebuilds
the day, and the containing week and month can restore their published text
when their sources are unchanged and their token counts fit the current ceilings.
With `LCM_ROLLUP_FROM_FIRST_LEVEL` enabled, rebuilding a day withdraws the old
rows of its week and month until all their days can be built the new way.
Rebuilding a whole week also withdraws its first-level month. A day whose
messages have no first-level summary yet gets no rollup. Its week is built
without it, as before, and is rebuilt when a summary for that day arrives.
In this mode, maintenance tries fresh periods before retries. While inputs and
build settings stay unchanged, the retry wait grows to 1, 2, 4, 8, 16, then 24
hours. Some periods wait until their sources or build settings change.
After a change of build settings, maintenance retries a failed period on the
next pass at least an hour after its last attempt started.
An operator rebuild resets the wait for the periods it requests.
The command can build open periods that fit within its immediate limit. Rollup builds use
the summary circuit breaker, fallback routes, and timeout, with a separate
rollup spend guard.

`lcm_inspect` always includes a `temporal_rollups` block with the enabled flag,
ready/stale/building/failed counts for each period kind, oldest stale age,
and the last error. `/lcm rollups` renders the same data as a
table. Both paths are read-only and make no LLM calls. When the feature is off
or its tables are empty, the block remains present with zero counts and null
age/error values so monitoring consumers do not need a second schema. A few
fields are not always there. `days_built_from` is missing while rollups are off, no
session is bound or the store cannot be read. `time_zone` is there only if local
days are or were on. `automatic_builds` appears only while
[one compression call at a time](#rollups-one-compression-call) keeps rollups
from being built by themselves.

<a id="sensitive-pattern-redaction"></a>

> **Unsupported/experimental: not maintained; do not enable.** Durable sensitive-pattern redaction (`LCM_SENSITIVE_PATTERNS_ENABLED`) stays off by default. It is no longer maintained, and a bug that occurs only with it enabled is not fixed. The cloud embedding privacy filter (`LCM_EMBEDDING_PRIVACY_ENABLED`) is a separate setting, and this note does not cover it. If you already enabled it, set it to `false`; rows it already redacted stay redacted, and new content is then stored without redaction.

LCM is lossless by default: durable messages, FTS rows, summaries, and payloads
remain untouched unless `LCM_SENSITIVE_PATTERNS_ENABLED=true` is explicitly set.
The experimental cloud embedding filter applies to provider-bound copies
only and defaults to off. Set `LCM_EMBEDDING_PRIVACY_ENABLED=true` to opt in
for known cloud providers. The default sends unfiltered input and binds vectors
to `privacy:off`. Local providers receive byte-identical input.

When `LCM_SENSITIVE_PATTERNS_ENABLED=true`, matched
secret values are replaced with metadata-only placeholders before SQLite, FTS,
summaries, active replay, and externalized payload JSON receive the content. This
is intentionally not lossless for matching values: the raw matched secret is
unrecoverable after redaction.

Supported named catalog entries are:

- `api_key`: `api_key`, `api_token`, `access_token`, `secret_key`, and
  `client_secret` assignments or JSON keys.
- `bearer_token`: `Bearer ...` strings and token-like JSON keys.
- `password_assignment`: `password`, `passwd`, `pwd`, and `passphrase`
  assignments or JSON keys, including quoted values with spaces.
- `private_key`: PEM private-key blocks.

Redaction is forward-only. Enabling it does not rewrite existing SQLite rows,
FTS shadow tables, DAG summaries, or externalized payload JSON that were written
before the setting was enabled. Non-password placeholders include a short
truncated SHA-256 digest for correlation. `password_assignment` placeholders omit
the digest to avoid making password-like values easier to dictionary-check.
`lcm_status`, `lcm_inspect`, and `lcm_doctor` expose the enabled state, configured pattern names,
unknown names, source, and placeholder format without exposing raw secret values.

Cloud embedding input has an additional non-persistent privacy transform. It
canonicalizes historical redaction placeholders, replaces current matches with
pattern-only placeholders that contain no raw value, length, byte count, or
secret-derived digest, and rejects any residual detector match before transport.
The transform version and a digest of sorted active pattern names are stored in the vector
profile revision. The default stores the `privacy:off` revision. While the filter
is on, changing the pattern policy changes that identity, as
does flipping `LCM_EMBEDDING_PRIVACY_ENABLED` in either direction after warmup; either
change keeps existing vectors ineligible until re-embedded. `lcm_recall` serves full-text
hits with `degraded=true` and an `embedding_identity_stale:` reason; `lcm_grep` semantic
mode falls back to full-text, and `lcm_doctor` warns. When the filter is disabled
for an existing matching cloud summary profile, incremental catch-up re-embeds
summaries under `privacy:off`. For manual recovery, run `/lcm embed warmup` then
`/lcm embed backfill --apply`. Add `--corpus chunks` or `--corpus both` when the
doctor's `stale_tasks` lists `chunk`. Cloud providers require `--confirm-raw-text`
on every chunk or combined apply. Inspect the doctor's complete `remedy` and consent warning.
Repeat the backfill apply only while `remaining` is above 0 and each run lowers it.
Stop on `status: partial`, `status: error`, or `status: failed`, or if `remaining`
stops falling, and inspect the warnings, errors, and detail output. Pattern catalog
edits affect vector identity only while the filter is enabled.

The cloud gate applies to provider identity `voyage`/`voyageai` and
`openai-compatible` (including the `openai` and `siliconflow` configuration
aliases after resolution). An OpenAI-compatible endpoint can be local or
remote. The shipped provider identity follows the same opt-in filter and enabled
catalog requirements as Voyage. Set `LCM_EMBEDDING_BASE_URL` and the configured
API-key environment name.

### Cache policy boundary

`LCM_CACHE_FRIENDLY_CONDENSATION_ENABLED` and
`LCM_CACHE_FRIENDLY_MIN_DEBT_GROUPS` were removed in v0.30.0 (#1246); both are
parsed and ignored. Setting the flag true logs one warning per process.

LCM is not fully cache-aware. Current cache usage counters are retrospective
status data only; they do not tell the plugin whether the next prompt mutation will
break a hot provider cache. For that reason LCM does **not** implement
provider/model TTL heuristics, provider-family detection, cache-touch/cache-break
tracking, TTL delays, or full cache-aware deferred compaction.

`LCM_CRITICAL_BUDGET_PRESSURE_RATIO` is a narrow escape hatch. It is disabled by
default (`0.0`). When set, LCM compares prompt pressure against the context
window and only at or above that ratio may bypass the existing polite gates for
bounded deferred maintenance catch-up.
Below that pressure, simpler existing behavior is preserved. Revisit full
cache-aware deferred compaction only after Hermes core exposes reliable cache
state / cache-break signals.

### Threshold ownership

When `context.engine: lcm-x` is active, LCM takes its compaction threshold from,
in order: `LCM_CONTEXT_THRESHOLD`, then `lcm.context_threshold` in config.yaml,
then the Hermes core `compression.threshold` raised to at least the LCM default
(`0.75`). A bare Hermes install seeds `compression.threshold: 0.50`, so without
an LCM setting LCM uses `0.75`; `/lcm status` in Hermes' terminal or desktop app reports the source
`config_yaml:compression.threshold(floored)` and a config warning when the
inherited value was raised. To go lower, set `LCM_CONTEXT_THRESHOLD` or
`lcm.context_threshold`. When Hermes core `compression.enabled` is false, LCM
uses its own default; that flag is still the global gate that allows
compaction, so leave it enabled when using LCM.

If `LCM_ABSOLUTE_THRESHOLD_TOKENS` is set to a positive integer, it overrides the
ratio-derived trigger after window math runs. Use this when you want a fixed
context-health setpoint across model switches (for example `130000` for coding
agents) so a larger window does not silently delay compaction, lower recall, or
let long sessions accumulate more noise before LCM intervenes. Leave it at `0`
to keep ratio-based behavior. When the absolute override is active, Codex
GPT-5.5 ratio auto-raise is suppressed so the absolute setpoint stays pinned.
The same pin can be set as `lcm.context_threshold_tokens` in `config.yaml`;
`LCM_ABSOLUTE_THRESHOLD_TOKENS` takes precedence, and `lcm_status` reports which
one applied under `config_sources.absolute_threshold_tokens`.

A single fraction scales the trigger with each route's window. That is fine when
you want each route to use the same share of its window, but on a profile that
switches between windows of very different sizes it can put the trigger much
later than you want. With `LCM_CONTEXT_THRESHOLD=0.75`, a 200k primary route
triggers at 150k tokens, but a backup route that resolves to a 1,000,000-token
window triggers at 750k, so compaction does not run there until a prompt reaches
750k tokens. If you want a smaller prompt budget on that route, either give it
its own fraction (`LCM_MODEL_THRESHOLDS="glm-5.3:0.115"` gives about 115k on a
1M window and leaves every other route unchanged), or pin one trigger for every
route with `LCM_ABSOLUTE_THRESHOLD_TOKENS`. The pin also applies to routes with
a smaller window, so keep it below the smallest window you use. `/lcm status`
reports the resolved `context_length`, `threshold_tokens` and
`context_threshold_source` for the active route.

If startup/status output shows a host-side compression percentage that disagrees
with LCM, trust live LCM status after a normal message has initialized the
session.

### Hermes checkpoint gate (`compression.checkpoint_required`)

LCM-X declares `compacts_outside_compress = False` (#2215): `compress()` is the
only place it rewrites or removes host-transcript messages. The declaration was
written for the compaction-authority resolver `engine_compacts_outside_compress`
(hermes-agent#94983), which would refuse such an engine at agent init. No
supported Hermes (1.0.3 or current main) has that resolver or rejects any engine
on `compacts_outside_compress`, so today nothing reads the declaration. Hermes's
opt-in `compression.checkpoint_required` setting does exist: armed, it withholds
proactive tool-result pruning and server-side native compaction, and Hermes's
`compress()` needs an active API-v2 checkpoint memory provider, which Hermes does
not bundle; arm it only with one installed. It is off by default and LCM-X never
sets it.

One agent-init refusal does exist, independent of the context engine: with
`compression.checkpoint_required` on and the `codex_app_server` API mode, Hermes
raises `RuntimeError` (`BLOCKED_MISSING_PREREQUISITE`) when it builds the agent,
because the codex app-server compacts its own thread without a pre-compaction
boundary (`agent/conversation_compression_checkpoint.py`, called from
`agent/agent_init.py`). Disable the setting or use another API mode.

### The Codex app-server runtime is not supported

Known limitation ([#3653](https://github.com/electricsheephq/lcm-x/issues/3653)):
LCM-X does not support Hermes' opt-in Codex app-server runtime. It is on
when `model.openai_runtime` is `codex_app_server`, or when `model.api_mode`
is set to `codex_app_server`. With it on, Hermes runs each turn in a Codex
app-server subprocess. No compaction reaches LCM-X, its recall tools are
not offered to the model, and a session's turns are stored late or not at
all. Codex and GPT models work with LCM-X in Hermes' default runtime: unset
`model.openai_runtime` or set it to `auto`, and set `model.api_mode` to
another mode or unset it. The change takes effect in the next session, so
start a new one.

### OpenAI's own compaction (`compression.codex_responses_native`)

With a Codex sign-in, Hermes 1.0.3 and newer asks OpenAI by default
(`auto`) to compact the chat before LCM-X would: 8,192 tokens earlier, or
at `compression.codex_responses_compact_threshold` if that is lower. If that
happens, LCM-X makes almost no summaries, and older messages leave the
request without a summary ([#1068](https://github.com/electricsheephq/lcm-x/issues/1068)).
LCM-X's store keeps every message either way.

LCM-X takes this one instruction out of each request of the chats it runs,
through Hermes' `llm_request` middleware. It does not change your Hermes
config. Sub-agents, sessions LCM-X ignores and chats with another context
engine keep OpenAI's compaction. LCM-X now sends the older messages of its
chats to your summary model instead, and those calls count against that
model's quota or bill.

| `compression.codex_responses_native` | What happens | `openai_own_compaction` in `/lcm doctor`, in Hermes' terminal or desktop app |
|---|---|---|
| not set, or `auto` | LCM-X keeps OpenAI's compaction out | `pass kept out of the chats LCM-X runs` |
| `false` | Hermes does not ask OpenAI | `pass off by your own setting` |
| `true` | Your choice. On a Codex sign-in, or with an OpenAI key and a GPT-5.6 model, OpenAI compacts first, and LCM-X makes almost no summaries. LCM-X says so once in the log. With other providers it usually changes nothing | `warn on by your own setting` |

If the line says `warn this Hermes cannot keep it out`, set the option to
`false` and restart Hermes:

```bash
hermes config set compression.codex_responses_native false
```

With several Hermes profiles, do it for each one
(`hermes -p <profile> config set …`). If you edit Hermes' `config.yaml` by hand
instead, change or add the line inside the `compression:` block that is already
there. Don't add a second `compression:` block: Hermes then can't read the file
and goes on with its last good settings, so the change has no effect.

A chat that OpenAI already compacted before you updated LCM-X still holds
OpenAI's sealed item. Until LCM-X compacts that chat, the model sees the
item, the messages after it, and only part of the older ones. LCM-X does so
when the messages in the chat reach its limit. If most of the chat is large
tool results, LCM-X first moves those to files, so the item can stay much
longer.

LCM-X takes the item out when its summaries cover the older messages. In a
long chat the item can leave earlier, together with the message it sits in:
one compaction makes only as many summaries as fit into its time limit, and
the rest follows with the next ones. Until then the model sees neither the
item nor those older messages. They stay stored and searchable. In two test
chats this lasted 21 turns (12 seconds per summary call) and 41 turns (25
seconds). Switching OpenAI's compaction off by hand takes the item out at
once; it finished later in the first chat and 12 turns sooner in the second.
`/compress` makes LCM-X summarise at once; a long chat can need it several
times.

Going on in such a chat has not been tried against OpenAI's real server: the
sealed item stays in the request until LCM-X takes it out, but the
instruction that came with it is gone. If its turns fail after the update,
set the option to `false` and restart Hermes, which then leaves the item out.

After `/branch` in a messaging chat, older messages that had already left the
chat without a summary stay out of the branch's view, and a search in the
branch does not find them unless it covers other sessions too
([#3809](https://github.com/electricsheephq/lcm-x/issues/3809)).

The summary a branch starts with stays in view and goes into the branch's own
next summary, unless one of your `ignore_message_patterns` matches its text.
From the branch, `lcm_expand` opens that summary's number, and then the large
tool results named in the opened messages, up to the message where you branched.
The answers name that message (`branch_point_store_id`) and the session that
holds the summary: the first chat's, or a later one of that chat if a compaction
started a new session there (`compression.in_place: false`). `/new` in the first
chat changes nothing for the branch. If LCM-X stored some of the first chat's
messages late, that message can lie a little earlier. With the first chat's
session id, `lcm_load_session` reads all of it, later messages included. LCM-X
reads Hermes' database at the moment of the call, so this also works in branches
made before the update. If the first chat was deleted in Hermes, or was stored
by an LCM-X version that kept no message times, the answer only names the first
chat; `lcm_load_session` still reads it.

With Hermes' `compression.in_place: false` (the default is `true`), every
compaction starts a new session, and the same happens there: messages that
OpenAI's compaction had already taken out of the chat, and that LCM-X's first
compaction does not cover, never get a summary. If you use that option, set it
to `true` (`hermes config set compression.in_place true`, for each profile) and
restart Hermes before LCM-X first compacts such a chat.

LCM-X now needs its summary model in these chats. While that model is down,
older messages leave the request without a summary until it works again, as
with any other provider. OpenAI's compaction no longer steps in. The
messages stay stored.

One request is not covered: when a turn reaches Hermes' limit of model
calls, Hermes asks for a closing answer without calling the middleware.
OpenAI may compact that one request. Nothing of it stays in the chat.

To let a plugin change requests, Hermes copies each one first, with every
provider. In our tests with a Codex request of 1,500 messages, this step took
0.05 to 0.07 seconds at the median and 0.33 seconds at worst. LCM-X's own look
at the request took at most 1.4 milliseconds of that.

### Preset inspection and dry-run suggestions

Model-aware presets are inspectable, but they are not automatic live config
mutations. With `LCM_ENABLE_SLASH_COMMAND=true`, use:

```text
/lcm preset show codex_gpt_long_context
/lcm preset show codex_spark_context
/lcm preset suggest
/lcm preset apply codex_gpt_long_context --dry-run
/lcm preset apply codex_spark_context --dry-run
```

`/lcm preset show` reports the shipped preset metadata, benchmark provenance,
policy file, policy version, and metric summary. `/lcm preset suggest` chooses a
safe shipped suggestion for the current context window when one exists and emits
confidence reasons. The confidence is `benchmark-backed-route` only when host
metadata identifies an OpenAI Codex/GPT route; otherwise it stays `context-only`
and tells the operator to confirm provider/model family before applying any env
changes. `/lcm preset apply ... --dry-run` previews env-var settings only; it does not
write files, change process state, or override explicit parseable
preset-managed `LCM_*` environment variables. Invalid preset-managed env values
are reported as invalid instead of being treated as active runtime overrides.

The current runtime preset dry-run previews are:

```text
# codex_gpt_long_context: near-272k GPT/Codex routes
LCM_CONTEXT_THRESHOLD=0.75
LCM_FRESH_TAIL_COUNT=24
LCM_LEAF_CHUNK_TOKENS=24000
LCM_LEAF_TARGET_MAX_TOKENS=2000

# codex_spark_context: near-128k GPT-5.3 Codex Spark routes
LCM_CONTEXT_THRESHOLD=0.75
LCM_FRESH_TAIL_COUNT=16
LCM_LEAF_CHUNK_TOKENS=24000
LCM_LEAF_TARGET_MAX_TOKENS=2000
```

### Migrating off gpt-5.4 (codex-auth retirement 2026-08-31)

Move quality-first Codex-auth workloads to `gpt-5.6-sol` and cost-first
workloads to `gpt-5.6-luna`. The `codex_gpt_long_context` preset applies
unchanged. LCM-X budgets against the window Hermes reports for the route
(`context_length` in `/lcm status`); 272K is the window the preset was measured at.
[FINDING-F59](../bench/FINDING-F59-COMPACTION-PILOT-P0.md) recommends
single-session LCM for long runs and records the measured regime guidance.

The presets no longer carry `target_after_compaction`; the v0.27.1 low-water mark is part of background preparation (#787) and is off by default.

For dashboards and agents, `lcm_status` also exposes the same information under
`preset_suggestion` as read-only JSON: suggested preset name/family, selection
reason, match confidence, confidence reasons, provenance, explicit override diagnostics, invalid
override diagnostics, unsupported benchmark-only fields, and the dry-run delta.
This surface is safe to consume without scraping slash-command text; it does not
write files, mutate process state, expose local benchmark run paths, or apply
`LCM_*` environment changes.

### FAQ: tuning LCM for large context windows

Long-context models change the tuning problem. A 1M-token model does not mean
you always want to spend 750k prompt tokens before LCM starts compacting. Start
with the active prompt budget you are willing to pay for, then tune the threshold
around that budget.

The basic calculation is:

```text
compaction trigger = effective context window * LCM_CONTEXT_THRESHOLD
```

Or, working backwards:

```text
LCM_CONTEXT_THRESHOLD = desired compaction trigger / effective context window
```

Examples, as math rather than universal recommendations:

| Effective context window | Desired trigger | Threshold |
|--------------------------|-----------------|-----------|
| `128000` | `96000` | `0.75` |
| `200000` | `140000` | `0.70` |
| `400000` | `240000` | `0.60` |
| `1000000` | `250000` | `0.25` |
| `1000000` | `400000` | `0.40` |
| `1000000` | `600000` | `0.60` |

If your Hermes config caps the model's effective `context_length`, tune against
that effective value instead of the provider's advertised maximum. For example,
a 1M-token provider with an effective `context_length` of `400000` and
`LCM_CONTEXT_THRESHOLD=0.60` starts compaction around `240000` prompt tokens.

A reasonable first pass for a true 1M effective window is:

| Goal | Desired trigger | Threshold | Notes |
|------|-----------------|-----------|-------|
| Lower spend / earlier DAG building | `200000` to `300000` | `0.20` to `0.30` | Good when cost and latency matter more than maximum live context |
| Balanced large-context use | `350000` to `500000` | `0.35` to `0.50` | Good starting point for many long-running agents |
| Keep more raw context active | `600000+` | `0.60+` | Higher token burn, later compaction |

The default `0.75` suits windows up to about 272k tokens. On a true 1M window it
starts compaction at `750000` prompt tokens, so pick a row above, or set
`LCM_MODEL_THRESHOLDS` / `LCM_ABSOLUTE_THRESHOLD_TOKENS`, if that is later than
you want.

What the main knobs do:

- `LCM_CONTEXT_THRESHOLD` decides when compaction starts. Lower values build the
  DAG earlier and reduce active prompt burn, but compact more often.
- `LCM_FRESH_TAIL_COUNT` protects recent messages from compaction. Raise it if
  your agent often needs the last few tool calls or planning turns verbatim.
- `LCM_LEAF_CHUNK_TOKENS` is the raw-backlog floor before a leaf compaction pass
  starts. With the default `LCM_DYNAMIC_LEAF_CHUNK_ENABLED=false`, one leaf takes
  the oldest non-tail raw backlog up to max(`LCM_LEAF_CHUNK_TOKENS`,
  `LCM_DYNAMIC_LEAF_CHUNK_MAX`), capped at 40% of a known window (see below).
  When old messages are still stored but no longer shown in the chat, a recovery
  summary that covers only those messages can use up to 80,000 input tokens by
  default, capped at 40% of a known window. It uses the pace of the model's recent
  successful leaf summaries to size the request for the time left. Each larger
  block gets one model request. If it brings no summary for any reason, this
  model gets the normal size in all chats for a day, or until Hermes restarts.
  Larger blocks are disabled when fact or assertion extraction is enabled.
- `LCM_DYNAMIC_LEAF_CHUNK_ENABLED=true` changes leaf passes into chunk-sized
  work. In that mode `LCM_LEAF_CHUNK_TOKENS` is the base target and
  `LCM_DYNAMIC_LEAF_CHUNK_MAX` is the upper bound for a dynamic chunk target.
- `LCM_LEAF_TARGET_RATIO`, `LCM_LEAF_TARGET_MIN_TOKENS` and
  `LCM_LEAF_TARGET_MAX_TOKENS` set how long one leaf summary may be:
  `min(MAX, max(MIN, int(source_tokens * RATIO)))`, and the first summary call
  receives twice that as `max_tokens`. The defaults (`0.20`, `2000`, `2000`)
  give a fixed 2,000-token target. Setting only the ratio has no effect while
  MIN equals MAX and emits a config warning; set `LCM_LEAF_TARGET_MAX_TOKENS`
  above MIN to enable the ratio. A MIN above the default cap also needs MAX;
  otherwise MIN resets with a warning naming `LCM_LEAF_TARGET_MAX_TOKENS` (#614, #1138).
- `LCM_THRESHOLD_FULL_SWEEP_ENABLED=true` (the default) makes a threshold-triggered invocation
  keep draining oldest raw chunks outside the protected tail, even after prompt
  pressure falls below the trigger. `LCM_DEPTH_TARGET_RATIO` can stop the leaf passes
  early based on the whole-prompt estimate, including the host's fixed load.
  The sweep then condenses an oversized summary frontier toward the configured
  prefix budget. With leaf and merge preparation and a depth target, a sweep that
  used prepared leaves ends without a further model call once the estimate is at or
  below the low water, or the depth target if that is higher (`stop_reason`
  `prepared_leaves_promoted`, the line in `prepared_stop_line_tokens`).
  `depth_target_met` is false only if it ends above the depth target. After such a
  stop nothing went wrong; the log says
  "LCM compaction ended on prepared summaries". The whole invocation is bounded to 12 summary calls,
  persists each completed DAG pass,
  and publishes one active context at the end. It remains synchronous and does
  not enable deferred/background maintenance.
- With depth targeting active, the `lcm_status` sweep block reports
  `depth_target_tokens`, `fixed_load_tokens`, `whole_prompt_tokens_after`,
  `depth_target_met`, `depth_token_scale`, and `provider_prompt_tokens_next_request`.
  The pass estimate determines whether the target was met. `whole_prompt_tokens_after`
  is the plugin's estimate based on the returned context plus fixed load.
  `provider_prompt_tokens_next_request` records the first positive provider prompt
  count from a main-path response after the pass. A response without a positive
  count leaves the field `null` while it waits for a later response. If another
  compaction call, a reset or a conversation change comes first, the field stays
  `null`.
- Its time is one budget counted from `compress()` entry (#605). The progress
  call (a condensation pass when the summary frontier is over its target, else
  the first leaf) is tried while at least 15 s of usable time is left before
  `LCM_FOREGROUND_HARD_SECONDS` (`120`) less a finalize reserve (5-20 s, from
  recent finalize steps). After a stored leaf or condensed node, a call starts
  only if its recent duration (p90 of the route's last 8 calls, 15 s floor, 30 s
  before any; kept for each chat and summary model until Hermes restarts, also when
  the chat gets a new engine after an idle hour) says it ends, with the
  reserve, by the hard bound and by
  `LCM_FOREGROUND_SOFT_SECONDS` (`60`; `0` turns the soft target off); the stop
  reason is then `soft_target_reached`, a partial stop in `lcm_status`. Each call's timeout is at
  most the usable time left, and on a host that offers `aux_stream_deadline` a
  streamed call runs under that deadline too. A condensation before the first
  leaf leaves that leaf the usual time of one call, and the soft target does not
  stop that leaf, its retries or its fallback models: only a leaf takes messages
  out of the prompt (#2955). Such a pass takes one summary longer, retries
  included, up to the hard bound. With `LCM_EXTRACTION_ENABLED` the
  soft target still stops that leaf, because its extraction call would have no
  time left. Where the last condensation
  did not fit into the rest, the two take turns: the leaf goes first, and the
  condensation gets a whole pass when less than a full leaf is waiting or half a
  leaf would be enough. After five passes without it, it is tried beside the leaf
  again (#3450). If single calls regularly need more than a minute, set the hard
  bound a little above twice the slowest one: then both run in one pass. With
  `LCM_EXTRACTION_ENABLED`, raise the soft target as well. The
  plugin cannot interrupt a step that is already running (a store step, the
  host's stream read between two chunks, assembly, the fit), so a compaction can
  still end past the hard bound; the INFO line `LCM compaction stop:` gives the
  reason, the leaves and the seconds before, during and after the calls. When merges or
  prepared leaves were involved, a line `LCM compaction work:` follows: `merges_made` in
  this compaction, `merges_ready` from the background, `pieces_used` and
  `pieces_refused` of the prepared leaves, `calls` of the model while waiting, and
  `summary_tokens` in the prompt afterwards. With
  `reason=error`, a trailing `failure=` field names the cause when known, such as
  `publication_invariant_conflict` or `exception:RuntimeError` (one token). A call
  cut by the budget is not a summary-route failure, and a compaction uses one
  spend-guard slot however many calls it makes; rollups count on their own guard.
  The same budget covers a compaction with the sweep off, a manual `/compress`, a
  forced overflow recovery and a host recovery attempt, and their condensation
  passes; a manual `/compress` and a forced overflow recovery use the hard bound
  only. When the profile has a Hermes `config.yaml`, LCM-X reads the host idle limit the way Hermes resolves it, and
  caps the budget at that limit minus the greater of 30 seconds and 10% of the limit, but never below half the
  limit. The cap also applies to the depth-target catch-up budget. A missing or unreadable
  `compression.context_timeout_seconds` keeps the Hermes default, which is enabled. An enabled limit is raised to at
  least the greater of `auxiliary.compression.timeout` and 300 seconds (a NaN auxiliary value raises nothing). A zero
  or negative value disables the limit, and LCM-X then uses its own hard bound, as it does when the profile's
  `config.yaml` is missing or cannot be read, when the limit is infinite (unquoted `.inf`, `+.inf`, `-.inf`, `.Inf`, `+.Inf`, `-.Inf`, `.INF`, `+.INF`, or `-.INF` across all YAML loaders; quoted values such as `".inf"` remain strings), or when it is NaN (unquoted `.nan`/`.NaN`/`.NAN`; Hermes then times out at once, whatever LCM-X does).
  An auxiliary timeout written as an environment reference uses the 300-second floor. When ingest reaches the
  deadline on an identified automatic pre-API pass, the pass reports `deadline_yield`, keeps the committed ingest and
  takes the ordinary no-leaf exit: no summary call starts, and it returns the list an ordinary pass returns. It adds
  nothing to the zero-leaf streak and arms neither time-budget hold, so the next pass continues from the ingest. Post-tool passes, calls without an identifiable trigger, manual compression,
  forced overflow recovery, and host recovery attempts continue through their normal paths. So do automatic passes
  held for a fit, and passes whose host estimate or measured list is at an enabled survival fit ceiling.
  The yield needs a Hermes that tags pre-API compression dispatches (`trigger_source` `pre_api`), as upstream Hermes
  does from `63f68522` (2026-11-07). On a host with those dispatch tags,
  a yield spends that compression attempt, and Hermes's preflight gate then sees the same request pressure and stops
  further pre-API passes for the turn, so the request goes to the provider with the list that pass returned. Every pass that ingests logs `walk=<s> reruns=<n>` on its
  `LCM compaction stop:` line: the restart walk's seconds and reruns for that pass.
  On older hosts, the idle cap and walk timing still apply, and no pass is eligible to yield.
  When no call fits, a forced overflow recovery assembles to its cap with
  no call, and a recovery attempt is fitted under the threshold; time never makes
  a level 3 cut.
- With the full sweep off, a leaf is sized to at most max(`LCM_LEAF_CHUNK_TOKENS`,
  `LCM_DYNAMIC_LEAF_CHUNK_MAX`) of input, and to at most 40% of a known window of
  50k tokens or more; a single message or tool group larger than that is still
  kept whole (#605).
- A leaf or condensation source of at most `LCM_L3_TRUNCATE_TOKENS` (512) is
  written whole as a level 3 node with no summariser call (#605). Rollups and
  the level 3 repair still call the model.
- `LCM_EXPANSION_CONTEXT_TOKENS` controls how much recovered material
  `lcm_expand_query` may feed to the auxiliary model. It does not change what
  LCM stores.
- Large-output externalization is on by default and helps when large tool outputs,
  logs, media payloads, or raw JSON blobs dominate token pressure.

Common questions:

**Should I leave the default threshold on a 1M-token model?**

Not always. The default `0.75` means compaction starts around `750000` prompt
tokens on a true 1M effective window. That keeps the most raw history live, and
the survival fit (`LCM_SURVIVAL_FIT`, on by default, with `LCM_SURVIVAL_RESERVE`
`0.15`) keeps a prompt that outgrows the window from overflowing, so a low
trigger is not needed for safety. A lower threshold trades live context for
headroom: it compacts earlier and more often, lowers prompt spend, and moves
older details into summaries sooner. If `750000` is more than you want to spend
per prompt, pick a row from the table above.

**Should I change leaf chunk settings first?**

Usually no. Start with `LCM_CONTEXT_THRESHOLD`, `LCM_FRESH_TAIL_COUNT`, and large
output externalization. Only tune leaf chunking after checking `lcm_status` and
understanding whether your workload is dominated by huge raw backlog passes. If
you want chunk-sized leaf passes, enable dynamic leaf chunking explicitly.

**Does compacting earlier hurt recall?**

It changes the tradeoff. More content moves from the live prompt into summaries
earlier, but raw messages are still stored and recoverable through LCM tools. If
you need exact details later, use `lcm_grep`, `lcm_describe`, `lcm_expand`, or
`lcm_expand_query` instead of relying only on the active prompt.

**How do I know whether my settings are working?**

After a normal message has initialized the session, check `lcm_status` for the
effective context length, threshold tokens, prompt pressure, compression count,
raw rows, and summary nodes. Run `lcm_doctor` when behavior looks surprising.

### Small context windows on your own machine

For a model on your own computer with a window of about 64,000 tokens, which is the least Hermes asks for.

**Why the defaults can be too big.** In a window of 65,536 tokens, LCM-X compacts at 49,152 (75%). Three things
are still in the prompt afterwards: Hermes' own instructions and tools, the newest messages (up to 24,000
tokens) and the summaries (aim: at most 12,288). If Hermes' part is 29,000 tokens, that adds up to 65,288, and
the prompt can stay above 49,152 after every compaction. It still fits the window, but LCM-X compacts again on
nearly every turn, and the chat waits each time. Two commands bring the sum down to 40,000:

```bash
hermes config set LCM_FRESH_TAIL_MAX_TOKENS 6000
hermes config set LCM_SUMMARY_PREFIX_TARGET_TOKENS 5000
```

They write to Hermes' `.env`. For a named profile use `hermes -p <profile> config set …`. Restart Hermes afterwards.
The price: the model sees fewer of the newest messages word for word (9 instead of 24 in the test below). The
older ones stay stored and can be searched.

**Check it** with `/lcm map`. In a new chat,
after the first short answer, `Last real prompt` is about the size of Hermes' own part. After a compaction and
the next answer, a negative `Headroom to trigger` means that the prompt is still above the 75%.

**If summaries take too long.** A compaction stops a summary call after at most 115 seconds. A summary can read
about 24,000 tokens and aims at 2,000. A model too slow for that never finishes one, and older messages leave the
prompt without a summary (in the test below, up to 368 of 400). The log line `LCM compaction stop:` shows the seconds as `calls=`. Turn off thinking for
summaries first; not every model server obeys:

```bash
hermes config set LCM_SUMMARY_REASONING_EFFORT none
```

If that is not enough, allow more time. It takes both commands, and more than 270 seconds has no effect with
Hermes' default time limits. A chat can then wait 4.5 minutes for a compaction, and week and month rollups get 270
seconds a call instead of 600. Raising only `auxiliary.compression.timeout` does not help a compaction.

```bash
hermes config set LCM_FOREGROUND_HARD_SECONDS 270
hermes config set LCM_SUMMARY_TIMEOUT_MS 270000
```

Simulated chat of 200 turns with 1,200 tokens each and the 29,000 tokens from above. How many
compactions left the prompt at 49,152 or more, and how long the chat waited for compactions, averaged over all
turns, by the model's speed (tokens read / written per second):

| Settings | 1,000 / 50 | 500 / 25 | 250 / 12 |
|---|---|---|---|
| Defaults | 153 of 157, 34 s | 163 of 167, 30 s | 18 of 41, no summary finished |
| The first two commands | 0 of 22, 6 s | 8 of 30, 11 s | 18 of 41, no summary finished |
| Also more time | 0 of 22, 6 s | 0 of 22, 11 s | 6 of 30, 24 s |

At the first two speeds, the defaults were enough with 400 tokens a turn, and also with a window of 131,072. At
250 / 12 they finished no summary there either; more time helped.

**If your model server takes one request at a time,** see [rollups with one compression call](#rollups-one-compression-call).

**If llama.cpp serves your embeddings,** raise `--ubatch-size`. Its default of 512 is less than one piece of a message
(about 600 tokens). A contributor got HTTP 500 there and fixed it with 2048 (#3643). The built-in model needs no such setting.

### Session pattern syntax

Pattern matching checks multiple keys: raw `session_id`, `platform`, and
`platform:session_id`.

- `*` matches within one colon-delimited segment
- `**` can span across colons

Example: `cron:*` can match Hermes cron sessions, while exact raw session IDs
still work.

### Noise suppression

LCM offers two layers of noise filtering, sized to two different shapes of
noise:

- **Session-level filters** (`LCM_IGNORE_SESSION_PATTERNS`,
  `LCM_STATELESS_SESSION_PATTERNS`) catch the case where the noisy traffic
  arrives as its own session or platform, for example a dedicated `cron:*`
  session. Match keys cover the session id, the platform, and
  `platform:session_id`.
- **Message-level patterns** (`LCM_IGNORE_MESSAGE_PATTERNS`) catch the case
  where cron alerts or other noise are injected into a normal Telegram or
  WhatsApp conversation as ordinary user-visible messages. From LCM's
  perspective the session/platform is `telegram` or `whatsapp`, not `cron`,
  so only the message content is distinctive.

Message-level patterns are Python regex strings, comma-separated, compiled
once at engine start. They run against plain message text. For structured
multimodal payloads, LCM matches against concatenated text parts first, so
anchored patterns bind to the text an operator sees. If a structured payload
contains no text parts, matching falls back to the normalized JSON form that
LCM would have written to the store. Matching messages are skipped before
storage, so new matching rows do not enter the messages table or FTS index.
Filtering is role-agnostic by default, since cron alerts can be re-emitted
under any role depending on the gateway.

Example operator config:

```
LCM_IGNORE_MESSAGE_PATTERNS=^Cronjob Response:,^>>>Cronjob Response<<<:
```

Invalid regex entries are logged at warning level and dropped; the
surviving patterns in the same list still take effect, so a misconfigured
entry never crashes ingest. Pattern matching uses a 50 ms per-pattern timeout
when the optional `regex` package is installed. If `regex` is not installed,
LCM logs a warning and disables message-level regex filtering rather than
running unbounded stdlib `re` matches in the ingest path.

One operator-facing limitation to know about:

- **Compaction-window edge.** The filter runs at ingest time. When a
  matching message is part of the chunk being summarized in the same
  turn it arrived, the message's text may appear inside the resulting
  summary node text. In long-running sessions where compaction triggers
  every several dozen turns, this can affect multiple summary nodes per
  day rather than only happening rarely. The summary node's `source_ids`
  will not reference the filtered message (it was never written to the
  store), so DAG lineage stays clean; only the serialized summary text
  can carry it. Closing this window is tracked as follow-up work.

`lcm_status` surfaces the full filter contract under `session_filters`, including
`ignore_session_patterns`, `stateless_session_patterns`, `ignore_message_patterns`,
their `*_source` fields (`default` or `env`), the current session's `ignored` and
`stateless` booleans, and a process-lifetime `ignored_message_count` so operators
can confirm their patterns are loaded and watch how often message filters fire.
The counter resets on engine restart.

Ignored/stateless sessions are a storage ownership boundary, not a context-window
opt-out. LCM does not ingest raw messages or create DAG nodes for sessions that
match `LCM_IGNORE_SESSION_PATTERNS`, `LCM_STATELESS_SESSION_PATTERNS`, or the
in-process auxiliary/thread stateless marker. If those sessions cross the normal
context threshold, LCM delegates the compaction call to Hermes' native
`ContextCompressor` so the active request is still bounded before model overflow.
If the native compressor is unavailable, LCM falls back to a deterministic
head/tail trim as a last-resort safety net, still without writing the bypassed
session to `lcm.db`.

Known limitation (v0.30.0, [#2070](https://github.com/electricsheephq/lcm-x/issues/2070)): a delegated child of
an ignored or stateless session that rotated by compression is still stored when the child runs on a cloned or
prototype engine; only the shared engine refuses it. Rows are kept, never lost; the fix is planned for v0.30.x.

Delegated subagents (sessions the host's delegate tool starts) are stored under
their own session ids, with a link to the parent session in `session_lineage`,
but LCM does not manage their context: no compaction, summaries or context
rewriting, so the native fallback above still bounds a child's window. Their
rows are found from the parent by `lcm_grep` with the default
`session_scope='current'` (the current session plus its delegated subagents), by
`session_scope='all'`, by `session_scope='session'` with the child's id, and by
`lcm_recall`; a hit from a child carries `lineage: "subagent of <parent id>"`.
Auxiliary sessions (background memory review and auxiliary model calls such as
compaction and titles) stay excluded and store nothing. If a child's rows cannot be stored, LCM logs one warning naming the
child and the reason.

### Large tool-output handling

Externalization for ordinary large tool output is on by default. When enabled,
oversized tool results are written to plugin-managed JSON files and referenced
from summaries. They remain inspectable later through
`lcm_describe(externalized_ref=...)` and `lcm_expand(externalized_ref=...)`.

Active-replay stubbing is on by default and requires ordinary large-output
externalization. Newly ingested textual tool results above the first-sight token threshold (10,000)
are durably externalized at ingest, including results in the protected fresh tail.
Below threshold, provider-visible replacement waits for the next real boundary;
a size-only preflight can defer adopting the replay change. At a compaction, a second historical
assembly pass replaces older eligible results from the aged threshold (2,000 tokens)
before evaluating the assembly budget and respects the protected fresh tail. Tool roles, `tool_call_id` values, and
compatible structured text block types/keys are retained; the historical pass
does not rewrite raw SQLite/DAG lineage. Structured image/media tool results
remain inline, preserving the provider-replay contract established by PR #226.
Failure to durably externalize is fail-open: the provider receives the original
inline payload. Results from `lcm_describe` and `lcm_expand` also stay inline so
recovery does not recursively create another drilldown step.

An automatic compaction whose input reached the threshold first tries these free
cuts (#671): it assembles the summary prefix, the externalized placeholders and the
aged-tier stubs without a model call and, when the host-measured list is at or under
min(threshold - min(`LCM_LEAF_CHUNK_TOKENS`, 24,000), 0.95 x threshold), returns it with no leaf,
no condensation and no summariser call. The rows no leaf summarised stay stored and
are recorded as raw backlog; the stop reason `stub_first_exit` is a partial stop in
`lcm_status` (`last_stub_first_exit`, and the threshold sweep record when the sweep is
on), the doctor and the `LCM compaction stop:` line, with the tokens before and after,
the target and the backlog rows left. On error stops, `reason=error` stays unchanged
and a trailing `failure=` field names the known cause (#1180). Recovery attempts, forced overflow and calls
below the threshold never take this exit; when the cuts miss the target the
compaction runs as before.

When the summary then fails and the list is over the limit of the survival fit, the fit takes the aged-tier stubs before
it drops any message. If they bring the list under that limit, nothing is dropped. Otherwise the drop starts from the
list with the stubs. In the first compaction of a turn, while the list without the stubs is under the model window minus
its 15 % reserve, only turns that a summary covers may leave, as before. If nothing can leave, the stubs alone are
returned when the list is then under the threshold and more than 5 % smaller (Hermes calls less no progress); if not,
the fit works on the list without the stubs, except that the last shortening of one very long turn above that reserve
starts from the list with them. `last_survival_fit` in `lcm_status`
shows `dropped_rows: 0` and the number of `references` when stubs alone were returned. A recovery attempt after the
provider's own "too long" error, a compaction that failed with an exception and a summary that could not be saved fit the
list as before.

A published retained-occurrence escape logs one WARNING per pass naming the stored rows and the host/store order mismatch (#1162). The stop line adds `escaped=store_id:<id>,role:<role>,kind:<shown|mapped>,n:<count>` for published escapes only. The host copies stay live and the source rows stay stored; a failed summary emits neither this WARNING nor the token.

`LCM_STUB_FIRST_EXIT_TARGET_RATIO` (default `0`, env only) lowers that target to a
share of the threshold: the exit is taken only when the list is at or under
min(threshold - min(`LCM_LEAF_CHUNK_TOKENS`, 24,000), 0.95 x threshold, int(ratio x threshold)),
and cuts that stay over it take the leaf path as before. `0` keeps the built-in
target and a value of 0.95 or more changes nothing; a negative value, a value over
`1` or a non-number keeps the built-in target with a config warning. The target in
`last_stub_first_exit` and on the stop line is the one applied. It matters on a large
window: with a 750,000-token threshold the built-in target is 712,500, so an exit can
leave a live list of 600,000 tokens that reaches the threshold again soon, while `0.2`
takes the exit only at 150,000 tokens or under. The share follows the active model's
threshold, so a smaller window gets a smaller target and takes the leaf path more often.

`lcm_grep` keeps history-only behavior by default. Operators and agents may opt
into bounded active-session payload search with
`content_scope='externalized'|'both'`; optional `externalized_refs` narrows the
scan to known refs. The payload path rejects symlinks and foreign-session refs,
scans at most 256 files and 512,000 encoded content bytes per file, and returns
only bounded snippets plus recovery metadata. See the
[retrieval tools reference](retrieval-tools.md#searching-externalized-payloads)
for the exact contract.

The storage-boundary payload guard is separate from that configurable policy. LCM always
scans messages at the store boundary before writing `messages.content` or
`messages.tool_calls` to SQLite. Inline `data:*;base64,...` payloads and
conservative long base64-looking runs are replaced with compact placeholders and
written to the same plugin-managed externalized-payload directory. This is a
safer default for media-ish payloads: LCM still preserves lossless recovery via
the placeholder `ref` and `lcm_expand(externalized_ref=...)`, but it does not
duplicate those payload bytes into `lcm.db`, FTS shadow tables, WAL files, or
ordinary SQLite backups. If externalization fails, LCM logs a warning and leaves
the original text inline rather than dropping data.

`lcm_doctor` reports the effective SQLite database path, core schema-table
presence, SQLite `journal_mode`, `quick_check`, database/WAL sizes, the largest
content/tool-call rows, suspicious inline `data:*;base64` rows, suspicious long
base64-looking rows, and aggregate externalized-payload stats.
Doctor output is metadata-only for these scans; it intentionally does not print
raw payload previews.

The `embedding_provider_health` check warns when the configured provider cannot run in this process; see the [embedding-dependency recovery note](embeddings-setup.md#install-consent-updates-and-recovery).

`lcm_status` reports `hidden_only_streak`, which counts passes that publish summaries but free no host row. It clears on a session reset, a conversation change, a pass that consumes a host row, or when pressure falls under the trigger. While the streak is positive, `hidden_only_last_pass` gives the latest `frontier_store_id`, `leaves`, `hidden_rows`, and `hidden_rows_left`. The latter is an upper bound that includes ignored messages and proven copies, or null when unknown. `/lcm status` shows the streak and how many messages are left from the first hidden-only pass.

The `lcm_doctor` check `compaction_progress` warns at three hidden-only passes and shows the streak and latest pass, including `hidden_rows_left`. `/lcm doctor` shows the streak and estimate as an observation at the same point. Compaction works through these stored messages first, so the chat gets shorter only once the walk reaches messages the host still shows. Use `/new` to start a fresh chat while keeping this one searchable with `lcm_recall` or `lcm_grep` with `session_scope=all`.

When a session has cover notes, `lcm_status` reports their node and message counts in `dag.cover_notes`. `/lcm status` and `/lcm doctor` show the same counts as `cover_notes`. The message count covers stored source rows without a summary. Cover notes are excluded from the compression ratio and summary-quality diagnostics. If the note figures cannot be read, `lcm_status` reports both `dag.compression_ratio` and `dag.cover_notes` as `"unknown"`. With cover notes off, both commands name `LCM_COVER_NOTES_ENABLED` when their hidden-backlog estimate exceeds the note threshold. The estimate uses the active session’s rows. See the setting table before opting in.

Cover notes contain counts and dates. Use `lcm_expand` on a note or `lcm_grep` to read the stored messages. A message covered by a note leaves the prompt if the host sends it again. It stays stored and reachable through both tools. Daily rollups omit stretches covered by notes. Retention preview counts those stretches as covered and can list a session consisting entirely of notes as an archive candidate. Review that behavior before enabling archive apply or making notes the default.

Forced overflow can write notes. Extraction or assertion extraction disables note creation for the chat. The note path still requires an available summary route. The #628 level-3 merge restriction concerns model summaries. Cover notes contain only metadata and stay out of merges.

An older LCM-X version can merge a cover note as a regular leaf. After an upgrade back, a note merged by the older version can appear in daily rollup wording. The stored messages remain accessible.

The `two_window_replay_copies` check counts unstamped repeats and exact stamped copies in sessions shared by multiple windows. The JSON detail includes `unstamped`, `stamped_exact`, total row and session counts, and samples of session and store IDs. A genuine new message with the same replay identity and no stamp or host UID can count as well. See the v0.30.5 known issue in [Exactly-once ingest](exactly-once-ingest.md#38-lineage-a8).
The check scans at most 20,000 in-scope rows, the most recently written sessions first, and reports a partial count past that limit.

`lcm_doctor` JSON includes a top-level `guidance` array for every warning or
failure. The slash-command text also reports `triage_guidance` for the warning
and failure classes surfaced in the command output, using the same operator
action vocabulary. Each item maps a warning class to one of three operator
actions:

- `safe/ignore`: informational operating state; leave it alone unless it is
  crowding useful recall or repeatedly surprising operators.
- `inspect`: read the named rows/session IDs/config before making changes.
- `backup-first cleanup`: run the read-only preview command, create `/lcm backup`,
  then run the explicit apply command only if the preview still matches intent.

Warning-only classes should not auto-clean state: `summary_quality`, broad
`lifecycle_fragmentation`, payload-storage suspicion, and `context_pressure` are
evidence for review, not proof that mutation is safe.

This guard is scoped to LCM's own `lcm.db` write boundary. It does not prevent
Hermes core, or any other host layer, from writing inline payloads to Hermes
`state.db`; that is upstream/outside LCM scope. It also does not rewrite
historical rows already present in `lcm.db`. Cleaning older suspicious rows
requires a separate backup-first cleanup or migration flow.

Transcript GC was removed in v0.30.0 (#1246). Summarized tool rows are no
longer rewritten. Existing GC placeholders and their payload files remain
readable through `externalized_ref`, `lcm_expand`, and `lcm_expand_query`.

## Slash Commands

You can type `/lcm status`, `/lcm map`, `/lcm doctor` and `/lcm help` right after the install. They change
nothing themselves. Typed in a chat app, status and doctor give a short form without folders, chat keys or other chats;
Hermes' terminal and desktop app show the full one. The short doctor also leaves out two checks, because
chats would wait for them: SQLite's check of the file, and the full check of the word index. The full doctor in the
terminal or desktop app runs both. LCM-X also runs the full check of the word index by itself, when it opens
the store at a start and the last one is at least a day old. `LCM_FTS_INTEGRITY_CHECK_INTERVAL_HOURS` changes that
time; a negative value means never.

All other `/lcm` commands list, copy, change or delete stored data and are locked. Hermes lets everybody who may
talk to the agent type them, also in a group, unless you list admins there (`group_allow_admin_from`). This
setting unlocks them, and the full answers, for everybody who may type commands:

```bash
export LCM_ENABLE_SLASH_COMMAND=1
```

`LCM_ENABLE_SLASH_COMMAND=0` takes `/lcm` away. Restart Hermes after either change.

All commands, once unlocked:

- `/lcm` or `/lcm status` - current runtime/session status
- `/lcm doctor` - read-only health checks
- `/lcm doctor clean` - read-only scan for obvious junk/noise session candidates
- `/lcm doctor clean apply` - backup-first cleanup for safe pattern-matched candidates; requires `LCM_DOCTOR_CLEAN_APPLY_ENABLED=true`
- `/lcm doctor clean lifecycle` - read-only scan for lifecycle rows with zero messages/nodes
- `/lcm doctor clean lifecycle apply` - backup-first cleanup of empty lifecycle rows; requires `LCM_DOCTOR_CLEAN_APPLY_ENABLED=true`
- `/lcm doctor dedupe` - read-only report of exact-copy markers: rows, rows hashed and not yet hashed, marked copies by role, and markers no longer in effect.
- `/lcm doctor dedupe mark` - backfill a stored content hash and a copy marker for each row, in short batches that resume where the last run stopped (about 20 seconds a run; run it again until it reports `complete: true`). A copy is a later row in the same session, conversation and source, from the same sender, whose role, content and tool fields are byte-equal to an earlier row. It writes only the `lcm_message_copy` side table and deletes nothing. Search can leave marked copies out of its candidates; no recall tool does so by default.
- `/lcm doctor repair` - read-only SQLite/FTS repair diagnostics
- `/lcm doctor repair apply` - backup-first SQLite/FTS repair
- `/lcm doctor repair stuck-window` - preview the current session's recorded lineage refusal, including the number of matched copies, their first and last stored IDs, and the boundary ID. The preview writes nothing.
- `/lcm doctor repair stuck-window apply` - arm the recorded reset for the next compaction pass in this session. A pending reset cannot be armed again.
- `/lcm doctor repair level3` - read-only scan for level 3 truncation fragments and the condensed nodes built on them (also `lcm_doctor` with `action: repair_level3`)
- `/lcm doctor repair level3 apply` - repairs those nodes in place. Each connected group (fragments plus the nodes built on them) is re-summarised bottom-up by the configured summary route. The command backs up the store once, just before it first tries to save a group. If the backup fails, it stops without saving any repairs. Each group is saved in one transaction, with ids, links and raw rows kept. The command refuses to run when no summary route is available. A group with missing raw rows, a level 3 result or a concurrent change is left untouched and reported. Slash command only; the `lcm_doctor` tool refuses `apply`. Run it while the agent is idle: a group a condensation in this process has selected is rolled back, but a condensation in another process that finishes during the apply can still build a parent on the old fragment text (no data is lost; that parent is as it would have been without the repair). Without the `summary_node_provenance` table the scan's detection is a heuristic (the truncation marker within the truncation bound): a short model summary that quotes the marker is flagged, and a fragment written under a larger bound is missed.
- `/lcm doctor source` - read-only scan for legacy blank-source rows
- `/lcm doctor source apply` - backup-first normalization of legacy blank-source rows to `unknown`
- `/lcm doctor retention` - read-only retention analysis
- `/lcm doctor retention archive` - read-only whole-database preview: which closed sessions' raw rows are already fully summarized, below the published frontier, unpinned, assertion-free, aged past `LCM_RETENTION_ARCHIVE_DAYS` (default 30) and unbound, plus a per-table byte footprint of `lcm.db` (dbstat when available) and the externalized payload store size. Nothing is deleted or modified; no row-level apply command ships — there is no supported store reset (`/lcm rotate` previews a compact but is read-only and its apply is refused, #1141) — because deliberate raw-row deletion changes what recall and resume see and needs archive-readback doctrine settled first.
- `/lcm backup` - timestamped SQLite backup. The snapshot holds the database only; copy the externalized payload directory named in the output alongside it when moving a backup to another host.
- `/lcm rotate` - read-only preview of an in-place tail-preserving compact of the active session
- `/lcm rotate apply` - refused on Hermes (#1141); use `/compress here N`
- `/lcm embed warmup` - explicitly prepare the configured provider/model and register its vector dimension
- `/lcm embed backfill [--limit N] [--corpus summary|chunks|both] [--policy conversational|heads|full]` - preview pending embeddings, token use, batches, and estimated cost for a corpus
- `/lcm embed backfill --apply [--limit N] [--corpus summary|chunks|both] [--policy ...] [--confirm-raw-text]` - populate a bounded set of pending embeddings for a corpus
- `/lcm help` - command help

`--corpus` selects which corpus to backfill (default `summary`); `--policy` chooses the chunking
policy and applies only to the chunk corpus; `--confirm-raw-text` acknowledges that the chunk corpus
sends raw verbatim text to a cloud provider (required for `--corpus chunks|both --apply` on a cloud
provider — see *Embedding backfill* below).

Start with diagnostics before cleanup or repair. The stuck-window reset records a
selection change and keeps all stored originals.

### Reset a stuck compaction window

If the chat has no loaded session, send one message before running the stuck-window repair.

After three consecutive `selected leaf chunk lacks raw store lineage` refusals
at the same frontier, `/lcm status` points to the preview. If the preview finds
matches, the user can run `apply`. The next compaction pass rechecks the
recorded window. It keeps the fresh tail and excludes the matched head copies
from leaf selection. The host sees the removal after a leaf publishes. The
originals stay stored, summarized and searchable. If the preview says
`ambiguous_occurrence`, the store lacks the host identity evidence needed for
this reset. `unstamped_unproven` means the reset could not prove that a row
without a timestamp has exactly one stored original within its search limit.
In either case, the workaround is to start a new session.

After `apply`, restart any other process that compresses this session, for
example a second gateway on the same store. Until it restarts, that process does
not see the armed reset, and its passes keep refusing as before. Nothing is
lost.

LCM treats a host message UID as the message's identity. If the host reuses a
UID with exactly the same timestamp and payload, including API content, LCM
treats it as the same occurrence. The reset can remove that copy from the live
window. Its byte-identical stored original remains available.

The log records `LCM stuck-window reset armed` and emits one
`LCM stuck-window reset:` warning per applying pass. The warning lists the
excluded count, endpoint IDs, boundary and frontier. `reset not applied` gives
the failing position and reason. `reset cancelled` means the recorded window
changed. `reset adopted` means a later ingest found the copies absent.
`reset expired` means three passes elapsed without a leaf or host adoption.
Status shows recent reset states.

### Rotate: read-only preview

`/lcm rotate` previews the tail-preserving frontier for the active session
without changing `session_id` or `conversation_id`. It reports the configured
fresh tail, pre-tail message count, current and planned lifecycle frontier, and
rolling backup path. The preview refuses ignored or stateless sessions.

`/lcm rotate apply` is refused on Hermes (#1141): Hermes reloads its own
transcript after a restart, so advancing the frontier without summaries leaves
rows LCM-X cannot map. No backup is created and no lifecycle state is changed.
Use `/compress here N` to summarise everything except the most recent N messages.
If an earlier LCM-X already rotated this session and Hermes restarted since, compaction can stop on rows below that frontier and `/compress here N` will not repair it: start a new session with `/new` (raw rows stay recoverable via `lcm_load_session`; in-place fix tracked in #1184).
Raw source rows remain recoverable through `lcm_load_session` and `lcm_expand`.

`lcm_status` and `/lcm status` still surface `last_rotate_at` and the rolling
backup path for existing stores.

## Embedding backfill

FastEmbed runs its model with 2 threads. `FASTEMBED_CACHE_PATH` selects a model cache,
including a shared, read-only cache. Pre-seed a read-only cache because
`/lcm embed warmup` cannot download into it.

Embedding backfill is opt-in and dry-run-first. Configure and warm the model
before applying any work:

```bash
export LCM_EMBEDDINGS_ENABLED=true
export LCM_EMBEDDING_PROVIDER=ollama   # voyage or fastembed are also supported
export LCM_EMBEDDING_MODEL=nomic-embed-text
# Optional experimental filter for known cloud providers (default off).
# export LCM_EMBEDDING_PRIVACY_ENABLED=true

/lcm embed warmup
/lcm embed backfill
/lcm embed backfill --apply
```

The default invocation previews up to 200 newest pending depth-0 summaries. It
reports the total pending count, selected count, estimated input tokens,
provider batches, estimated cost, remaining work, and duration. It makes no
provider call and opens SQLite read-only, so it performs no database write.
Use `--limit N` to choose a smaller bounded invocation before adding `--apply`.

Local Ollama and FastEmbed estimates are `$0`. Voyage estimates use the known
per-token rate for the configured model (or a conservative generic Voyage
rate when the model is not in the built-in table); treat the line as a planning
estimate and verify current provider pricing before a large run. The estimate
uses gross list price and does not subtract account-specific free tokens.

Apply mode is safe to resume. Rows already embedded for the current registered
profile are skipped by the discovery query, and a run that stops leaves its
unwritten rows pending for the next invocation. Repeat the backfill apply only
while `remaining` is above 0 and each run lowers it. Stop on `status: partial`,
`status: error`, or `status: failed`, or if `remaining` stops falling, and inspect
the warnings, errors, and detail output. The command serializes apply
runs with a single-flight claim; a crashed claim becomes eligible for takeover
after 10 minutes. Provider calls occur before per-row SQLite writes, and each
row is committed independently, so one malformed row does not roll back the
rest of a successful provider batch.

Voyage authentication failures abort immediately because later batches would
fail the same way. Transient provider failures are reported for the affected
rows and later batches continue; rerun the command to retry anything still
pending. Documents rejected by a provider token cap are listed under
`skipped_overcap` and also remain pending. The claim is released on normal,
provider-error, and row-write-error exit paths.

### Corpora: summary vs chunks

Status and doctor show `in flight` for unsent claimed rows and dispatches owned by a live lease.
Expired or abandoned dispatches and recovered markers show `uncertain`; inspect
provider records before authorizing `--retry-uncertain`. Zero counts are omitted.
Failure counts and the first warning belong to each database. Deferred maintenance
keeps both. A pass with no failure in any corpus that embedded rows or completed resets
the count and re-arms the warning; a failure in any corpus counts as a failure, even
if another corpus wrote rows.
At process exit, scheduler work and orphaned local encoder workers share one deadline.
Exit waits for occupied worker slots only within its remaining budget. A provider
timeout does not stop native inference or guarantee that the encoder thread has exited.
The drain does not fence new slot acquisitions after it returns, including a preparing
model or a late recall query embed (see [#1832](https://github.com/electricsheephq/lcm-x/issues/1832)).

`--corpus` selects what gets embedded:

- `summary` (default) — the generated leaf-summary embeddings described above.
- `chunks` — the **raw-history chunk corpus**: verbatim message text chunked by
  `--policy` (`conversational` | `heads` | `full`), used for verbatim/chunk-KNN
  recall. This is a **separate corpus with its own backfill run** — a
  summary-only backfill leaves it empty, and verbatim/chunk recall returns
  nothing beyond FTS until you run `--corpus chunks --apply` as well (with
  `--confirm-raw-text` on every apply for cloud providers).
- `both` — runs the summary backfill, then the chunk backfill, in one command.

```bash
/lcm embed backfill --corpus chunks              # dry-run preview for the chunk corpus
/lcm embed backfill --corpus chunks --apply --confirm-raw-text
/lcm embed backfill --corpus both --apply --confirm-raw-text
```

**Source-derived-text consent gate.** Unlike summaries, the chunk corpus derives
provider input from **raw, verbatim message text** — including tool-result and
error/traceback content. The v0.23.1 cloud boundary transforms configured
sensitive-pattern matches before transport, but it cannot classify every
possible sensitive fact. When the provider is a cloud provider (e.g. Voyage),
`--corpus chunks|both --apply` **refuses** unless you also pass
`--confirm-raw-text` on every apply. Repeat the backfill apply only while `remaining`
is above 0 and each run lowers it. Stop on `status: partial`, `status: error`, or
`status: failed`, or if `remaining` stops falling, and inspect the warnings, errors,
and detail output. FastEmbed is in-process and exempt. The shipped Ollama
provider is also exempt from the cloud gate, so use raw-chunk backfill only with
a verified trusted local/loopback endpoint; #337 tracks endpoint-aware locality.
Historical source remains unchanged; only provider input is transformed. See
[embeddings-setup.md](embeddings-setup.md) for the full discussion.

### Contextualized chunk grouping

Voyage's `voyage-context-*` chunk models (the chunk-corpus default for the
`voyage` provider, see `default_chunk_model`) are contextualized-embedding
models: one message's chunks are sent to the provider's
`/v1/contextualizedembeddings` endpoint as a single grouped document — an inner
list of that message's chunks — instead of as independent inputs, so the model
actually conditions each chunk's embedding on its sibling chunks from the same
message. Non-context providers and models (fastembed, ollama, plain Voyage
embedding models) are unaffected and continue to embed chunks independently.
Grouped requests are bounded by the provider's per-document and per-request
caps (32K tokens per chunk, 32K tokens per document, 120K tokens and 16,000
chunks per request); a document over the per-document budget is split into
contiguous sub-documents so no single request is rejected. The retry path for
uncertain chunks (`/lcm embed backfill`'s retry-uncertain pass) selects rows
out of store_id order, so it stably re-sorts the selected documents by
`(store_id, chunk_index)` before batching — otherwise interleaved retry rows
would collapse into singleton groups and silently defeat contextualization for
that pass.

### Vector storage scale options (v3)

The default embedding storage path is float32 at full provider dimension, with
an exact scan bounded by `LCM_EMBEDDING_BOUNDED_SCAN_ROWS` once a corpus
outgrows that bound (see the `coverage` contract in the
[retrieval tools reference](retrieval-tools.md#full-text-semantic-and-hybrid-modes)).
That path is unchanged from pre-v3 installs. At real-archive scale — tens of
thousands of vectors and up — a full brute-force scan gets slow and
memory-heavy, and the recency-bounded fallback stops reaching the whole corpus.
Four v3 environment variables, all opt-in, additive, and default-off, trade
some exactness for full-corpus reach at much lower query cost:

- `LCM_EMBEDDING_STORAGE_DTYPE` (default `float32`) selects the vector storage
  dtype for **newly-registered** embedding profiles. `int8` stores each vector
  as a per-vector symmetrically-quantized signed-byte array plus a
  little-endian float32 scale in the same blob, and always writes a
  companion sign-bit prescreen. `dtype` is part of the profile identity hash,
  so an int8 identity never mixes with an existing float32 one.
- `LCM_EMBEDDING_STORE_DIM` (default `0`, meaning the full profile dimension)
  applies an optional Matryoshka truncation to newly-registered profiles. When
  set to a value less than the provider's native dimension, vectors are
  truncated to that many leading dimensions and renormalized before
  storage/quantization and before scoring search queries. The stored dimension is also part of the profile
  identity hash, so truncated vectors never mix with full-dimension ones.
- `LCM_EMBEDDING_BINARY_PRESCREEN` (default `false`) writes the sign-bit
  Hamming prescreen for float32 identities too (int8 identities always write
  it), unlocking the two-stage KNN described below.
- `LCM_KNN_PRESCREEN_MULTIPLIER` (default `4`) sets the two-stage KNN's stage-1
  prescreen breadth: `M = multiplier × k` lowest-Hamming-distance survivors are
  loaded and exact-rescored in stage 2. Larger values widen the approximate
  prescreen toward exact recall at more cost.

**Two-stage KNN.** With a sign-bit prescreen present, `knn` packs the query's
sign bits, Hamming-XORs against every corpus row's prescreen bits (the whole
corpus, not a recency-bounded slice), keeps the `M = LCM_KNN_PRESCREEN_MULTIPLIER
× k` lowest-Hamming survivors, then loads only those survivors' full vectors and
ranks them by exact cosine. The response reports `coverage='full_approx'`: the
whole corpus was reached, but stage-1 keeps only the closest `M` candidates
before the exact rescore, so the result is an approximate top-k rather than the
exhaustive top-k that exact-scan `coverage='full'` gives.

**Safety design (flipping the prescreen flag never silently truncates a
corpus).** `LCM_EMBEDDING_BINARY_PRESCREEN` growing a companion sign-bit table
means a prescreen corpus must never be read as if it were a legacy
binary-free float32 corpus. Flipping the flag on an already-populated float32
identity therefore mints a **new, distinct profile identity** (folded into the
identity hash) rather than adding sign-bits to the existing one in place. As a
second, independent guard, the two-stage path only engages when the sign-bit
table is a **complete** mirror of the vector table for that identity — every
stored vector has a matching sign-bit row. If the two tables disagree (a
partially-populated prescreen, or none at all), `knn` falls back to the
existing exact bounded/full scan and reports honest `bounded`/`full` coverage
instead of silently dropping rows the sign-bit table doesn't cover while still
claiming `coverage='full'`.

**Measured trade-offs (C1 bench, 92,997-vector real chunk archive, Voyage
`voyage-context-3`, dim 1024):**

| Path | Coverage | Query latency (warm) | Peak RSS | recall@10 vs. exact |
|---|---|---|---|---|
| float32 full-scan (default) | `full` | ~195ms | ~3.3GB | — (exact) |
| float32 + binary prescreen, two-stage | `full_approx` | ~67ms | ~279MB | 0.96 |
| int8, two-stage | `full_approx` | ~65ms | ~279MB | 0.84 |

The int8 path trades additional recall for roughly a quarter of the disk
footprint of stored vectors (quantized bytes vs. float32), making it the option
for installs with limited disk space; the float32+binary path keeps full-precision
vectors on disk and gives up less recall for the same query-time and RAM win.

**Current limitation.** Enabling `LCM_EMBEDDING_BINARY_PRESCREEN` (or switching
to `int8`) on an archive that is already fully embedded requires a full
re-backfill under the newly-minted identity — there is no shipped operator path
yet to derive the prescreen bits (or quantized vectors) locally from the
existing float32 corpus without re-registering and re-running
`/lcm embed backfill --apply` against the new identity. A local-derive
migration path (computing sign-bits/quantization from already-stored float32
vectors, no provider re-call) is planned but not yet built.

## Use LCM-X memory from Claude Code (read-only)

`scripts/lcm_x_mcp.py` (`lcm-x mcp`) lets Claude Code read a Hermes profile's
LCM-X memory while Hermes keeps running. It is a stdio MCP server over ONE store
and serves five tools with their production schemas and outputs: `lcm_recall`,
`lcm_grep`, `lcm_expand`, `lcm_load_session` and `lcm_describe`.

The reader needs a source checkout of this repository (`git clone
https://github.com/electricsheephq/lcm-x`): the Hermes catalog payload does not
carry `scripts/`, so a catalog install has no `scripts/lcm_x_mcp.py`. Register it
from the checkout with the Hermes venv Python (3.10 or newer; an older interpreter
exits with one line saying so):

```bash
claude mcp add lcm-x -- <hermes-venv-python> <lcm-x-checkout>/scripts/lcm_x_mcp.py \
  --store <path/to/lcm.db> --hermes-home <HERMES_HOME> [--log-dir <dir>]
```

`--store` is the profile's `lcm.db` (it can live outside `HERMES_HOME` when
`LCM_DATABASE_PATH` moves it). `--hermes-home` is that profile's home: the server
resolves externalized payloads against it and reads its configuration from it.

What it reads:

- the store, opened `mode=ro` with a new connection for each tool call, so no read
  snapshot outlives a call and Hermes' WAL checkpoints keep progressing;
- the profile's externalized payload files (read only, never created);
- `<HERMES_HOME>/.env`. It reads the whole file but parses and keeps only the
  `LCM_*` lines and `FASTEMBED_CACHE_PATH`. Provider API keys and every other line
  are in the server's memory while it parses, and are never kept, logged or
  forwarded. The `LCM_*` settings of the shell that
  started the server are ignored, including `LCM_HERMES_BASE_DIR`.
  `LCM_DISABLED_TOOLS` from the profile hides those tools.

What it never does: write the store. It runs no migrations, FTS repair or
integrity scan, stem backfill, embedding-table creation, marker write or
checkpoint, and it never goes through Hermes' tool dispatch (which ingests).
The test suite runs a full five-tool sweep under a SQLite authorizer on every
connection the server opens and requires zero main-database writes.

Behaviour without an active session:

- `lcm_grep` defaults to `session_scope='all'` (or `'session'` when a `session_id`
  is given);
- `lcm_expand`/`lcm_describe` with a `node_id` but no `session_id` resolve the
  node in its own session;
- externalized payloads (by `externalized_ref`, or attached to a `store_id`
  expansion) resolve from any session of the store when the payload directory is
  inside the profile. With `LCM_LARGE_OUTPUT_EXTERNALIZATION_PATH` outside it, a
  lookup without a session filter returns not found.

Result flags. Every result is the production JSON object prefixed with
`store_uuid` and a `reader` object:

| Field | Meaning |
| --- | --- |
| `store_uuid` | The store's id. Hermes does not stamp one, so for a Hermes store it is derived from the file's identity (its path, device and inode), with `store_uuid_source: derived`. It stays the same while the file stays in place; a copy, a move to another volume or a restore that replaces the file gets a new id, so ids a client qualified with the old one are refused as `foreign_store` (bare ids still work). A store whose writer stamped an id in its metadata reports that id, with `store_uuid_source: metadata`. |
| `reader.degraded` | `embedding_identity_mismatch`: the store's active embedding identity (provider, model, revision, dimension, dtype) differs from the reader's model. `provider_unavailable`: no local model is cached (the server never downloads one), the profile uses a cloud provider, which the reader never calls, or the model is still warming up after the server started. Either way only full text answers. |
| `reader.tokenizer` | `estimate` while the tokenizer is not loaded; content cut by token budget can then differ from Hermes' cut. The server answers at once and loads the tokenizer and the query model in the background, so its first calls can be `estimate` and `provider_unavailable`. |
| `reader.capabilities` | Optional parts of the store: FTS indexes, the stem index, embeddings, chunk vectors, the summary provenance sidecar, lifecycle state. A missing one degrades that feature instead of failing the call. |

Ids in tool arguments (`store_id`, `node_id`, `session_id`, `externalized_ref`,
`after_store_id`, and the entries of `seen_refs`, `exclude_session_ids` and
`externalized_refs`) may be bare or prefixed `<store_uuid>:`. A prefix naming
another store is refused with a `foreign_store` error.

Errors:

- `store_offline`: the store is in WAL mode and its `-wal` or `-shm` file is gone
  (its writer stopped on a system that removes them). The server checks this from the
  database header before opening, reading it once more about 50 ms later because a
  writer may switch the store to rollback journal mode as it exits, and does not open
  the store, because a read-only open would recreate the files. Retry once the writer
  has written to the store; the next call retries. Residual race:
  a reader that opens in the instant the agent stops may recreate the two empty
  coordination files; the agent's next start handles them.
- `schema_refused`: the store is stamped newer than this plugin, is below schema
  v5, or lacks a required core table. Nothing is opened for write.

Logs go to `lcm-x-mcp-<pid>.log` under `--log-dir` (default `$TMPDIR`): one
metadata line per call (tool, argument hash, latency, size). The server's own lines
never carry argument text or `.env` values, but the production tool code it runs
can log a warning that quotes an argument (an unsupported `lcm_grep`
`session_scope` value), and that warning goes to the same file. Stdout carries
only protocol lines.

## Resolve message keys from another Hermes plugin

Fetch the engine on each use and never keep it between calls.

```python
from hermes_cli.plugins import get_plugin_context_engine
resolve = getattr(get_plugin_context_engine(), "resolve_message_key", None)
source = resolve(key) if resolve else None   # "lcm:123" or None
```

The key is `hermes:<session_id>:<h>:<ms>:<b|a>`. Compute `h` from the first 12
lowercase hex digits of SHA-256 over the UTF-8 bytes of `role + "\n" + content`.
Use text content as-is, use `json.dumps(content, ensure_ascii=False, sort_keys=True)`
for structured content, and use the empty string for null content. Use the
observed UTC time in milliseconds for `ms`.

In `pre_llm_call`, Hermes can hold two texts for the current user message: the
clean one in `user_message`, and the one the model sees in the last user row of
`conversation_history` (with an image description, a quoted reply or a restart
note, for example). LCM-X stores one or the other, depending on when it first
reads the turn. If the two differ, make a key for each and try both.

Use `b` if you stamp before storage. It returns the earliest match from 5 seconds
before the stamp to 24 hours after it. Use `a` if you stamp after storage. It
returns the latest match from 24 hours before the stamp to 5 seconds after it.
Both windows include their endpoints and use the exact session ID. Under `a`,
a copy stored again at a restart can be the answer. It holds the same text.

An answer names a stored message with the same session, role and text. If that
text occurs more than once in the window, it can be another occurrence: a "Done."
repeated within 5 seconds of the stamp, or an earlier or later one when the
message itself was not stored with the same text.

Some messages can remain unresolved because storage changes the content: text of
more than about 100,000 characters or 25,000 tokens, tool results over the
configured threshold (12,000 characters by default), embedded base64 data, runaway
repeated assistant output, text with lone surrogates, and secrets when
`sensitive_patterns_enabled` is on. The lookup also leaves messages unresolved
if LCM-X stores them under another session ID, such as after the host starts a
new session, joins them with the next user message, or does not store them.

One lookup reads at most 5,000 messages of the session, starting at the stamp's
side of the window. A match behind more messages than that stays unresolved, so
`None` does not prove that a message was not stored. A store that belongs to
another Hermes profile is refused, as everywhere else in LCM-X.

## Import and backfill

### Historical tool-output sidecars

`scripts/backfill_externalized_tool_outputs.py` pre-creates Hermes-native
externalized-payload sidecars for large textual tool rows already in an LCM
database. It opens SQLite read-only and never rewrites messages or summaries.
The default is a dry run:

```bash
python scripts/backfill_externalized_tool_outputs.py \
  --database "${HOME}/.hermes/lcm.db" \
  --hermes-home "${HOME}/.hermes" \
  --manifest ./externalization-backfill.json

# Create only eligible sidecars after reviewing the scrubbed manifest.
python scripts/backfill_externalized_tool_outputs.py \
  --database "${HOME}/.hermes/lcm.db" \
  --hermes-home "${HOME}/.hermes" \
  --manifest ./externalization-backfill.json \
  --apply
```

The manifest contains references, digests, counts, sizes, and token estimates,
not raw payload content, session ids, or tool-call ids. Repeated apply runs are
idempotent. Rollback is also dry-run by default and accepts only an applied
manifest; `--apply` deletes a manifest-owned sidecar only when its content still
matches the recorded digest and neither a message nor a summary references it:
Sidecar retention and redaction: before a historical tool result is written to
the externalized-payload directory the command applies the currently enabled
`LCM_SENSITIVE_PATTERNS` policy to its content, exactly as live ingest does, so no
un-redacted secret is copied onto the new retention surface. Every manifest digest,
ref, and provenance proof is derived from the redacted content that is actually
stored. Each sidecar mirrors the live externalized-payload shape (kind, role,
session id, tool-call id, and the redacted content) so recovery through
`lcm_expand(externalized_ref=...)` keeps working. The manifest records the active
redaction policy and refuses to resume a journal written under a different policy.

The manifest is a durable ownership journal containing references, digests,
provenance proofs, target-identity hashes, the redaction policy, counts, sizes, and
token estimates, not raw payload content, session ids, or tool-call ids; the refs
carry a `historical-backfill` marker rather than a tool-call stub. Reusing the same
manifest path preserves every sidecar created by earlier apply runs. An interrupted apply
can be rerun with the same path to recover its pending journal entries. The
journal is bound to one database file and one externalized-payload storage root;
the command refuses reuse or rollback against another target. Manifest files and
sidecars are opened without following their final symlink and rollback rechecks
file identity before deletion. A new manifest is published with a no-clobber
link; an existing journal is updated with an atomic name exchange and restored
if the displaced inode is not the validated manifest. A regular file or symlink
that races into the manifest leaf is therefore preserved and the command fails
closed. Existing-journal updates require atomic name-exchange support from the
host OS and filesystem. Apply and rollback require the storage directory to be
owned by the current user and not writable by group or other users. They also
hold an advisory lock on the opened directory so concurrent invocations of this
script cannot mutate it together.

The command also refuses database schemas newer than this build before scanning
rows or writing sidecars. Apply failures are recorded in `counts.failed` and
`failed_paths` and cause a nonzero exit status. Rollback is dry-run by default
and accepts only a complete, applied ownership journal for the historical-
externalization operation; `--apply` deletes a sidecar only when its backfill
provenance binds it to that journal, its content still matches the recorded
digest, and no message content, nested `messages.tool_calls` value, or summary
references it:

```bash
python scripts/backfill_externalized_tool_outputs.py \
  --database "${HOME}/.hermes/lcm.db" \
  --hermes-home "${HOME}/.hermes" \
  --rollback ./externalization-backfill.json
```

Stop the profile that owns the target database before an operator apply or
rollback. Sidecar creation is additive, but a quiescent profile makes the
reviewed manifest and reference checks a stable operator boundary.
Stop the profile that owns the target database and every other process running
as that account that can write the externalized-payload directory before an
operator apply or rollback. The directory lock coordinates this script only;
writers that ignore it are outside the supported integrity boundary. POSIX has
no unlink-by-open-file-descriptor primitive, so rollback moves an owned sidecar
to a random quarantine name, checks that inode again immediately before the
name-based unlink, and fails closed with the quarantine entry retained if a
replacement is detected. This quiescent, owner-controlled directory is the
precondition that makes the final unlink safe.

### OpenClaw/lossless-claw history

`scripts/import_lossless_claw.py` is the local, dry-run-by-default operator path
for moving OpenClaw history into an LCM-X `lcm.db`. It supports two source
families:

- `--source-db <path>`: import from an existing lossless-claw/OpenClaw SQLite
  `lcm.db`. Use `--include-summaries` when you also want compatible source
  summaries imported into Hermes `summary_nodes`.
- `--source-jsonl <path>` / `--source-jsonl-dir <path>`: import OpenClaw JSONL
  session exports when there is no source SQLite database, for example fresh
  installs, plugin-off catch-up, or one-off session migrations. JSONL import is
  raw-message-only because the session files do not contain a summary DAG.

Examples:

```bash
# SQLite source, dry-run
python scripts/import_lossless_claw.py \
  --source-db "${HOME}/.openclaw/path/to/lcm.db" \
  --target-db "${HOME}/.hermes/lcm.db" \
  --agent sammy \
  --json

# JSONL source directory, dry-run
python scripts/import_lossless_claw.py \
  --source-jsonl-dir "${HOME}/.openclaw/agents/sammy/sessions" \
  --target-db "${HOME}/.hermes/lcm.db" \
  --agent sammy \
  --json

# Apply only after reviewing the report
python scripts/import_lossless_claw.py \
  --source-jsonl-dir "${HOME}/.openclaw/agents/sammy/sessions" \
  --target-db "${HOME}/.hermes/lcm.db" \
  --agent sammy \
  --import-id sammy-jsonl-2026-07 \
  --apply
```

Safety and reconciliation behavior:

- dry-run is default; writes require `--apply`
- apply mode backs up an existing target DB before writing
- `--json` reports `scanned`, `eligible`, `would_import`, `imported`,
  `skipped_existing`, `skipped_empty`, `invalid_rows`, `warnings`, and summary
  counters
- reruns are idempotent for the same `--import-id`; pass a stable explicit
  import id if the same source files may be copied to different paths
- JSONL imports preserve session id, role, content, timestamp, tool call/result
  metadata, and provenance in target `session_id` / `source`
- no OpenClaw config or separate secret tables are imported; raw transcripts,
  summaries, and tool payloads may still contain sensitive user data

## Related references

- [Retrieval tools reference](retrieval-tools.md)
- [Architecture notes](architecture.md)
- [Benchmarking and stress checks](../benchmarks/README.md)
- [Release validation](release-validation.md)
- [Packaging and distribution posture](packaging.md)
