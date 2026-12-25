- Fix: Background preparation spends less on summaries that are never used (#1145, off by default).
  When a chat's prepared summaries are refused or passed over twice in a row, only one at a time is prepared
  for it until a compaction uses one. `lcm_status` counts this as `brake_trips`, and the log says when it starts and ends.
