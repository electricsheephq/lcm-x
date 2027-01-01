- Fix: after `/undo`, a new tool call and its result are stored even if the provider gives them a call id that was used
  before (#3965). Until now they were missing from the store until the next restart. Some rare cases stay as they were:
  `/undo` back to the very first message, the same id a third time after a second `/undo`, a stopped turn with two reused
  ids, chats with more than 10,000 stored rows or 15 MB of stored text, and `LCM_HOST_MESSAGE_UID=off`.
