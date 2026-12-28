- Changed: another local embedding model in the settings now takes effect after a restart. LCM-X registers it and indexes
  the store again in the background; before, the change had no effect until `/lcm embed warmup`. Until the new index is
  complete, `lcm_recall` finds the messages not yet done by their words only, and `lcm_status` shows how far it is. The former model's vectors
  are kept (Refs #1072, #3223).
