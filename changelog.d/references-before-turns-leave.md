- Changed: when a summary fails and the chat is over its limit, LCM-X first shows old large tool outputs (from 2,000 tokens)
  as references that the agent can open with `lcm_expand`, and only then lets whole turns leave the list. Before, it did so
  only when one of its summaries stood alone at the front; in every other chat turns left while old outputs stayed in full.
  Chats without large tool outputs, or with `LCM_LARGE_OUTPUT_ACTIVE_REPLAY_STUBBING_ENABLED=false`, work as before.
