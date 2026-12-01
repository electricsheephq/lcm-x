- New: Opt-in row-level retention archive for `lcm.db`: `/lcm doctor retention archive` previews (read-only)
  which closed-session raw message rows may leave the live store losslessly — only sessions that are closed,
  summarized into the DAG, fully below the published frontier, aged, unpinned, unasserted, not sidecar lanes,
  and not bound by any live engine. `/lcm doctor retention archive apply` (requires
  `LCM_RETENTION_ARCHIVE_ENABLED=true`, off by default) takes a full SQLite backup, exports the archived rows
  to a gzip JSONL archive with a sha256 manifest, verifies readback, re-checks scope in the delete transaction,
  and deletes only the archived raw rows; summary nodes, rollups, lifecycle state, and session lineage always
  stay. Optional incremental vacuum runs only when `auto_vacuum` is on. Nothing is ever automatic.
