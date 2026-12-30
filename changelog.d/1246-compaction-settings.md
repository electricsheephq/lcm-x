- Removed: `LCM_DYNAMIC_LEAF_CHUNK_ENABLED` (grew leaf chunks as the raw backlog grew). It was off by default
  and no test showed a gain. Threshold sweeps and background preparation use the configured leaf size and their
  existing limits. `LCM_DYNAMIC_LEAF_CHUNK_MAX` still bounds a single ordinary leaf outside the sweep.
- Removed: `LCM_DEFERRED_MAINTENANCE_ENABLED`, `LCM_DEFERRED_MAINTENANCE_MAX_PASSES` and
  `LCM_CRITICAL_BUDGET_PRESSURE_RATIO` (recorded backlog debt and let later passes catch up, including below
  the threshold at critical pressure). This was off by default and no test showed a gain. Threshold sweeps,
  background preparation and forced overflow handle the backlog. An old debt note stays in the store and counts
  again if you roll back to an older release with deferred maintenance enabled.
- Removed: `LCM_STUB_FIRST_EXIT_TARGET_RATIO` (lowered the token target for a compaction to finish with stubs
  alone). It was off by default and no test showed a gain. Stub-first exits still use the built-in target and
  respect the active depth target.
- Removed: `LCM_TURN_START_DEFER_CEILING` (postponed eligible compaction during tool turns below a configured
  share of the window). It was off by default and no test showed a gain. The normal threshold, budget hold
  and forced-overflow gates determine when compaction runs.
- Each of these six settings logs once at start that it was removed in v0.36.0 and has no effect, if its value isn't the default or is invalid. `lcm_status` no longer shows their values, and `/lcm doctor` no longer asks for an action because of an old debt note.
