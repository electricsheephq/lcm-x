- Removed: `LCM_RECALL_SNIPPET_WINDOW_HITS` (up to 2,400 characters of the message for the first hits of an answer,
  in place of 300). It was off by default and no test showed that it helps. `lcm_expand` with the `store_id` of a
  hit reads the whole message.
