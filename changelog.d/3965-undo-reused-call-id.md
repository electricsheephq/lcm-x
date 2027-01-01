- Fix: after `/undo`, a new tool call and its result are stored even if the provider gives them a call id that was used
  before (#3965). Until now they were missing from the store until the next restart. Some rare cases stay as they were:
  `/undo` back to the very first message, the same id a third time after a second `/undo`, a stopped turn with two reused
  ids, an earlier call that was stored without a clear message id (as with `LCM_HOST_MESSAGE_UID=off`), and very large
  chats (more than 10,000 stored rows, 10,000 tool calls or 15 MB of stored text).
