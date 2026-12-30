- Removed: `LCM_RECALL_GUIDANCE` with its values `look` and `v2` (both were off by default). What `v1` did is what everybody
  gets, without a setting. `look` told the agent in about 350 tokens per prompt when to search. In a first test it had
  brought more right answers (121 instead of 91 of 160). In two later ones, with new made-up chats, the agent looked by
  itself (55 of 56 short chats and 48 of 55 long ones; with the paragraph 55 and 52), so by the rule set beforehand it
  goes. `v2` described reading across several sessions and has no measurement; the argument `min_sessions` of
  `lcm_recall`, which only it showed, goes with it (Refs #1188). A chat that was begun with `look` keeps the paragraph in
  its stored prompt until Hermes builds that anew: at the chat's own compaction, or on the next turn after
  `hermes sessions refresh-prompts`.
