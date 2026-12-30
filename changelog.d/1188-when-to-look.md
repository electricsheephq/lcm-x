- Changed: From v0.36.0, LCM-X's section of the system prompt by default has one more paragraph, which tells the agent
  when to search the store before it writes something. On a made-up chat of about 3,600 messages, right answers rose
  from 91 to 121 of 160, on another from 146 to 193 of 220; on a third, where the agent already searched often,
  there was no clear gain (65 and 69 of 80, together with two other changes). Real chats haven't been measured. The price: about 347 more tokens in
  each prompt and more searches. A search takes a few seconds in a very large store (about 4 seconds at 739,157
  made-up messages, with one more model call) and can find nothing; the agent also searched where nothing was
  needed, in 8 instead of 1 of 114 such answers and in 80 instead of 38 of 262. If several people write to one
  agent, a search can bring one person's facts into another's answer more often than before.
  `LCM_RECALL_GUIDANCE=v1` (YAML `lcm.recall_guidance: v1`) leaves the paragraph out; whoever has set `v1` or `v2`
  keeps what they have (Refs #1188).
