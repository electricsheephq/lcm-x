- Fix: a Hermes profile that was restored from a backup, moved or renamed finds its stored message ids again,
  so it no longer stores part of a chat a second time. In a folder that nobody moved, nothing changes.
  Keep the profile's own `lcm.db`, `state.db` and `lcm-large-outputs/` together.
