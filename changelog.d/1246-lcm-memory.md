- Removed: the tool `lcm_memory` and its switch `LCM_ENTITIES_ENABLED` (#1246), which showed what was said about a person
  or a thing. It was off by default and nobody measured a gain. `lcm_grep` or `lcm_recall` with the name finds the same
  messages. The six tables of a store that had it on stay as they are, also for a way back to an older release. If the
  setting is set, the log says once at start that it was removed in v0.36.0 and has no effect.
