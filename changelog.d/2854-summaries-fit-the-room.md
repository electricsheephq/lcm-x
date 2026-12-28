- Fix: in a chat with very many tools or very long instructions the summaries no longer fill the room that is left (#2854).
  When the fixed part of the prompt takes more than half of the compaction threshold (48,000 tokens in a window of 128,000)
  and the rest is too small for the summaries and the newest messages, which stay whole, LCM-X now merges older summaries
  sooner: they take a quarter of the rest, and at least a twelfth of the threshold. Where that fits, such a chat compacts much
  less often. If the newest messages and two more turns do not fit beside these shorter summaries, nothing changes: a merge
  costs a call and has to save turns. LCM-X goes by the largest size they had in a compaction of the chat, so one very long
  turn, also a long run of tool calls, can bring the old limit back. The agent sees less detail of the oldest turns; every
  message stays stored and can be looked up. The fixed part is what the host counts beyond the messages, so a chat whose
  messages the host counts much higher than LCM-X can get the lower limit too. `LCM_SUMMARY_PREFIX_TARGET_TOKENS`
  and `LCM_SUMMARY_PREFIX_TARGET_RATIO` keep their meaning.
