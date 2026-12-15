- Fix: LCM-X refuses a database stamped for a different Hermes profile when opened outside the active profile's
  default store path. Set `LCM_ALLOW_SHARED_DATABASE=true` to share a store deliberately. Check inherited
  `LCM_DATABASE_PATH` settings on gateways that serve multiple profiles (#1340).
  LCM-X stamps a store only in its profile's home (`<home>/lcm.db`). A store that has only ever been at a custom path stays
  unstamped: LCM-X logs a warning when it opens an existing one and does not refuse other profiles. A store stamped in a
  profile's home keeps that stamp when it is opened from a custom path: other profiles are refused, and so is that profile
  after a rename. Then move the store into the renamed profile's home and point `LCM_DATABASE_PATH` there or unset it, or set
  `LCM_ALLOW_SHARED_DATABASE=true`. Move a store only with every process that uses it stopped, together with every file
  whose name starts with the store's file name (its `-wal`, `-shm` and `.records` files), each renamed with the same ending
  (`a.db-wal` becomes `lcm.db-wal`). Tools that open copies of a store under another profile's name set
  `LCM_ALLOW_SHARED_DATABASE=true`.
