# Recover a damaged store

Use this when the Hermes log or an LCM-X answer says `database disk image is malformed` or `file is not a database`, or
when `/lcm doctor` shows an error on its `sqlite_integrity` line. Your agent's `lcm_doctor` tool makes the same check. Type
`/lcm doctor` in Hermes' terminal or desktop app: in a chat app it leaves those lines out. For the `/lcm` commands that
back up or repair, start Hermes with `LCM_ENABLE_SLASH_COMMAND=true`.

**Is only a search index damaged?** Then the `sqlite_integrity` line starts with `fts5:`, or it is `ok` and only
`messages_fts` or `nodes_fts` fails. Then your messages are usually fine: `/lcm doctor repair apply` makes a backup and
rebuilds the index. Wait a few minutes and look again: part of the index is rebuilt in the background. You need this page
only if the doctor still reports the error then.

**Does only `/lcm backup` say `file is not a database`?** Then a second file, `lcm.db.records`, is damaged. Very few stores
have it. Stop Hermes, move the files whose names start with `lcm.db.records` to another folder, and start Hermes again.
Your messages are in `lcm.db`.

Hermes keeps its own history in `state.db`. That is another file, and a damaged LCM-X store does not touch it.

## Moving or restoring a whole Hermes profile

If you still have the original profile, upgrade there first. In each chat you want to go on
with, let it save a new turn with message ids before moving the profile. Older backups can lack the evidence that identifies the original folder. Shared
databases still keep each profile's ids separate. Missing result files can cause a call and its result to be
stored again when Hermes supplies the text.

Stop all writers at both ends before copying. Keep the original until you have checked the restored chat. A backup from
`/lcm backup` alone does not include Hermes' history or the files holding large results.

1. Copy the profile's `lcm.db` first, with its matching `.records` file if present.
2. Copy the same profile's `state.db` next. It holds the sessions and the message ids. If the snapshots cannot be
   simultaneous, take this one last among the databases so it includes the messages LCM-X has already seen.
3. Copy `lcm-large-outputs/` (or your configured output directory), preserving the filenames. Without it, a reference
   can be all that remains of a tool result. The prepared summaries in `lcm.db.prepared/` are optional.

Use a fresh destination. For each database use a SQLite backup or a cleanly closed, checkpointed copy. A live
database file alone can be missing committed writes still in its WAL. Never pair a replacement with an old WAL.
Check both copies with `PRAGMA integrity_check` before restarting. Keep two working copies separate after they
resume. Never mix files from different profiles or merge the histories of copies that have diverged.

## 1. Stop Hermes and put the damaged files aside

Stop every Hermes process that uses the store: Desktop, gateway, dashboard, terminal chats and backfills. Go to the
folder of the store. That is your Hermes folder, unless you set `LCM_DATABASE_PATH`. If that setting gives the file
another name, use it wherever this page says `lcm.db`. There, `lsof lcm.db` must print nothing. Then move all files of
the store together, and keep them until everything works again:

```bash
mkdir damaged && mv lcm.db* damaged/
```

Now choose one of the two ways.

## 2a. With a recent backup

This is the safest way. `/lcm backup` writes to `backups/lcm/` in your Hermes folder. (If your store is in another folder,
give `cp` the full path. If it has another name, the names of its backups start with that one.) Copy the newest file back
and check it. The second command must print `ok`:

```bash
cp backups/lcm/lcm-YYYYMMDD_HHMMSS.sqlite3 lcm.db
sqlite3 lcm.db "PRAGMA integrity_check;"
```

**Not `ok`?** A backup of a damaged store is damaged too. Try the next older one. If none is `ok`, go on with 2b.

LCM-X then lacks what it stored after the backup. If a file with the same name and the ending `.records` lies beside the
backup, copy it back too, as `lcm.db.records`.

## 2b. Without a backup

You need a `sqlite3` program that has the `.recover` command. The one in macOS has it. The one in Ubuntu 24.04 does not;
it answers `no such table: sqlite_dbpage`. Take the command-line tools from [sqlite.org](https://sqlite.org/download.html)
in that case. Plan for free disk space of the size of the store.

```bash
sqlite3 -readonly damaged/lcm.db ".recover" | sqlite3 recovered.db > /dev/null
```

Then rebuild the search index, which the recovery does not bring back in full. LCM-X makes its other indexes (`…_stem`, `…_tri`)
anew when it opens the store. The optional three-character index needs SQLite 3.42 or newer with FTS5.
Use that version for recovery if the store has the index. Also remove the entries of embeddings whose vector is gone, so that LCM-X can embed these texts
again:

```bash
sqlite3 recovered.db <<'SQL'
INSERT INTO messages_fts(messages_fts) VALUES('rebuild');
INSERT INTO nodes_fts(nodes_fts) VALUES('rebuild');
DROP TABLE IF EXISTS messages_fts_stem;
DROP TABLE IF EXISTS messages_fts_stem_config;
DROP TABLE IF EXISTS messages_fts_stem_data;
DROP TABLE IF EXISTS messages_fts_stem_docsize;
DROP TABLE IF EXISTS messages_fts_stem_idx;
DROP TABLE IF EXISTS messages_fts_tri;
DROP TABLE IF EXISTS messages_fts_tri_config;
DROP TABLE IF EXISTS messages_fts_tri_data;
DROP TABLE IF EXISTS messages_fts_tri_docsize;
DROP TABLE IF EXISTS messages_fts_tri_idx;
DROP VIEW IF EXISTS messages_tri_text;
DELETE FROM metadata WHERE key GLOB 'fts_tri_*';
DELETE FROM lcm_migration_state WHERE step_name = 'fts_tri_v1';
DELETE FROM lcm_chunk_meta WHERE NOT EXISTS (SELECT 1 FROM lcm_chunk_vectors v
  WHERE v.chunk_id = lcm_chunk_meta.chunk_id AND v.identity_hash = lcm_chunk_meta.identity_hash);
DELETE FROM lcm_embedding_meta WHERE NOT EXISTS (SELECT 1 FROM lcm_embedding_vectors v
  WHERE v.embedded_id = lcm_embedding_meta.embedded_id AND v.identity_hash = lcm_embedding_meta.identity_hash);
PRAGMA integrity_check;
SELECT count(*) || ' messages, the last number given out was ' ||
  max(coalesce(max(store_id), 0), coalesce((SELECT seq FROM sqlite_sequence WHERE name = 'messages'), 0)) FROM messages;
SELECT count(*) || ' rows without a table' FROM lost_and_found;
SQL
```

- `no such table` is fine for these names. `lcm_chunk_meta` or `lcm_embedding_meta`: you do not use that kind of
  embeddings, or their list is lost; step 3 then shows what has to be embedded again. `lost_and_found`: nothing more was
  found.
- `no such table` for `lcm_chunk_vectors` or `lcm_embedding_vectors` means that the recovery lost all vectors of that kind.
  Then empty the list that belongs to them, so that LCM-X embeds these texts again:
  `sqlite3 recovered.db "DELETE FROM lcm_chunk_meta;"` or `sqlite3 recovered.db "DELETE FROM lcm_embedding_meta;"`.
- The check must say `ok`.
- LCM-X numbers its messages. So there should be nearly as many messages as the last number given out. If you have deleted
  sessions, their messages are missing too, and that is fine.
- **Stop if far more are missing than you have deleted, if there are none, or if you see any other error,** although the
  check says `ok`. Do not use this store. Keep the folder `damaged`, whose files are unchanged, and write to us
  in [#3534](https://github.com/electricsheephq/lcm-x/issues/3534). If there are many rows without a table, the missing
  messages are probably among them and can usually be brought back. (Messages that you deleted can be among them too.)
- **The first command says `file is not a database`?** Then the beginning of the file is gone, and `.recover` cannot read it.
  Write to us as well.

If it worked, put the recovered store in place:

```bash
chmod 600 recovered.db && mv recovered.db lcm.db
```

Some stores have a second file, `lcm.db.records`, with notes on some messages. If it is in the folder `damaged`, copy it
back too, together with its journal, and check the copy. It must print `ok`:

```bash
cp damaged/lcm.db.records* .
sqlite3 lcm.db.records "PRAGMA integrity_check;"
```

**Not `ok`?** Delete the copies (`rm lcm.db.records*`) and go on without them. The messages themselves are in `lcm.db`.

## 3. Start Hermes and check

The doctor must say `sqlite_integrity: ok`. If you use embeddings, `/lcm embed backfill --corpus both` shows what has to be
embedded again. Keep the folder `damaged` for a while.

## What comes back

We damaged eight test stores with two processes that wrote at the same time (#3534) and recovered them with these steps:

- 4,416 of 4,455 messages came back. Four stores were complete; the worst lost 26 of its 300 messages.
- No message was changed, and none came back twice.
- Summaries can be lost as well, and the numbers above do not show that. Search still finds the messages that they
  covered, if those came back.
- A chat that was running goes on after the restart. If its newest messages are missing, LCM-X stores them again from
  Hermes' list. Gaps further back stay.

SQLite's own page is more careful: a recovered database can also have wrong or old content. See
[sqlite.org/recovery.html](https://sqlite.org/recovery.html).

## How a store gets damaged

The two causes that we know both need a second process that writes to the same store:

- Something in a Hermes process opened `lcm.db`, `lcm.db-wal` or `lcm.db-shm` directly (#3534). See
  [While Hermes runs, leave the store's files alone](../operator-guide.md#while-hermes-runs-leave-the-stores-files-alone).
- SQLite before 3.51.3 has a fault in its write-ahead log (#1085).

Please tell us in [#3534](https://github.com/electricsheephq/lcm-x/issues/3534) when it happens to you: the doctor's output
and what ran at that time help most.
