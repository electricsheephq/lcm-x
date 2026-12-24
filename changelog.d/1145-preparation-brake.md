- Fix: Background preparation no longer pays without end for summaries that are never used (#1145, off by default).
  When two compactions in a row refuse every prepared summary of a chat, only one at a time is prepared for it
  until a compaction uses one. `lcm_status` counts this as `brake_trips`, and the log says when it starts and ends.
