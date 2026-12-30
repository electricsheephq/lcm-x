- Removed: `LCM_RECALL_GUIDANCE` with its values `look` and `v2` (both were off by default). What `v1` did is what everybody
  gets, without a setting. `look` told the agent in about 350 tokens per prompt when to search; in two tests with made-up
  chats the agent did that by itself (55 of 56 short chats and 48 of 55 long ones, with the paragraph 55 and 52), so it
  isn't needed. `v2` described reading across several sessions and was never measured; the argument `min_sessions` of
  `lcm_recall`, which only it showed, goes with it (Refs #1188). A chat that was begun with `look` keeps the paragraph
  in its stored prompt until Hermes builds that anew.
