- Fix: after `/undo`, a new tool call and its result are stored even if the provider gives them a call id that was used
  before (#3965). Until now they were missing, and a restart brought them back only as long as they were still in the
  chat. LCM-X tells the old and the new ones apart by Hermes' message ids. Where one of them has no clear id of its own,
  nothing changes, as with `LCM_HOST_MESSAGE_UID=off`. Some rare cases stay as they were, too: `/undo` back to the very
  first message, the same call id a third time after a second `/undo`, a stopped turn with two reused ids, and very large
  chats (more than 10,000 stored rows, 10,000 tool calls or 15 MB of stored text).
