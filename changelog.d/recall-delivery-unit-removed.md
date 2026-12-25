- Removed: `LCM_RECALL_DELIVERY_UNIT=session` (whole neighbourhoods of messages in place of the ranked hits). It was
  off by default and no test showed that it answers more. `lcm_load_session` with `after_store_id` reads on in a
  chat from any message.
