- Fix: a Hermes profile that was moved, renamed or restored from a backup finds its stored message ids again, so it
  no longer stores part of a chat a second time. The profile must have saved a turn with this version before
  (an older backup can still store a part twice), and it must have a store of its own. In a folder that nobody
  moved, nothing changes. Keep `lcm.db`, `state.db` and `lcm-large-outputs/` together.
