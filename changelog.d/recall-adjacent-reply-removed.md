- Removed: `LCM_RECALL_ADJACENT_REPLY` (the stored answer placed behind the best hit and behind hits that are
  questions). It was off by default and no test showed that it helps. `lcm_load_session` with `after_store_id` reads
  what came after a message.
