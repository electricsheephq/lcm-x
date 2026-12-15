- Fix: LCM-X refuses a database stamped for a different Hermes profile when opened outside the active profile's
  default store path. Set `LCM_ALLOW_SHARED_DATABASE=true` to share a store deliberately. Check inherited
  `LCM_DATABASE_PATH` settings on gateways that serve multiple profiles (#1340).
  A profile renamed after its store was created through an explicit path outside its home is refused, because the stamp
  holds the old name: move the store into the profile's home or set `LCM_ALLOW_SHARED_DATABASE=true`. Tools that open copies
  of a store under another profile's name set `LCM_ALLOW_SHARED_DATABASE=true`.
