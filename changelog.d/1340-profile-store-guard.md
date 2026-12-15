- Fix: LCM-X refuses a database stamped for a different Hermes profile when opened outside the active profile's
  default store path. Set `LCM_ALLOW_SHARED_DATABASE=true` to share a store deliberately. Check inherited
  `LCM_DATABASE_PATH` settings on gateways that serve multiple profiles (#1340).
  LCM-X stamps a store only in its profile's home (`<home>/lcm.db`). A store at a custom path outside every profile home,
  new or old, is never stamped: LCM-X logs a warning when it opens an existing one and does not refuse other profiles. A store stamped in
  a profile's home and later opened from a custom path keeps that profile's name, so after a profile rename move it back into
  the renamed profile's home or set `LCM_ALLOW_SHARED_DATABASE=true`. Tools that open copies
  of a store under another profile's name set `LCM_ALLOW_SHARED_DATABASE=true`.
