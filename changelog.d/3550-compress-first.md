- Fix: `/compress`, or Hermes' own clean-up before a turn, can now be the first thing LCM-X sees of a chat: one that is older than the
  installation, or a fresh `/branch`. Hermes builds a helper agent with only the memory tool for both. LCM-X took that for the background
  memory review and stepped aside, so Hermes' own compressor shortened the chat and the older messages never reached the store. Now LCM-X
  stores the chat first and then compacts it. The background review and the curator are still told apart, by the mark that Hermes sets on
  them. What this also changes: a chat, a scheduled job or a subagent that has only the memory or skills tools is no longer skipped (a
  subagent is stored under its own id, like every other subagent). And with `cli` in `LCM_IGNORE_SESSION_PATTERNS`, the clean-up of a chat
  on another platform is no longer skipped with it (#3550).
