- New: `LCM_RECALL_GUIDANCE=look` (YAML `lcm.recall_guidance: look`; the default stays `v1`) adds one paragraph to LCM-X's section of
  the system prompt that tells the agent when to search the store before it writes something. On a made-up chat of about 3,000
  messages, right answers rose from 91 to 121 of 160. It costs about 350 tokens in each prompt, and the agent also searches somewhat
  more often when nothing is needed (Refs #1188).
