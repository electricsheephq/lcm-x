- Fix: the error for a tool that does not exist, or for arguments that do not validate, is no longer stored a second time together with its
  call. Hermes gives such a result its tool name in another field until the chat is saved, so LCM-X did not recognise it after a restart
  that followed `/undo`, or in a compacted chat. This needs the message ids of Hermes; copies that are already in the store stay (#2886).
