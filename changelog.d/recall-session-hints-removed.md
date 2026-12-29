- Removed: `LCM_RECALL_SESSION_HINTS` (a ready call beside each hit for reading around it). Together with
  `LCM_RECALL_MIN_SESSIONS` it gained 0.6 of 100 questions, where 4 was the line. `expand_hint` opens a hit, and
  `lcm_load_session` with `after_store_id` reads on from it.
