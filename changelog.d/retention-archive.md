- New: Read-only row-level retention analysis for `lcm.db`: `/lcm doctor retention archive` previews
  which closed-session raw message rows are already losslessly condensable — only sessions that are closed,
  summarized into the DAG, fully below the published frontier, aged past `LCM_RETENTION_ARCHIVE_DAYS`,
  unpinned, unasserted, not sidecar lanes, and not bound by any live engine — and prints a per-table
  footprint of the database (dbstat page bytes when available) plus the size of the externalized
  payload store, so operators can see where growth lives before choosing a policy. Nothing is deleted
  or modified; no row-level apply command ships in this build (`/lcm rotate` remains the only supported
  store reset), because deliberate raw-row deletion changes what recall and resume see and needs the
  archive-readback doctrine settled first.
