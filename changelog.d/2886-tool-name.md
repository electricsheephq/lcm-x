- Fix: the error for a tool that does not exist, or for arguments that do not validate, is no longer stored a second time together with its
  call when it comes back under its own Hermes message id after a restart that followed `/undo`, or in a compacted chat. Hermes gives such
  a result its tool name in another field until the chat is saved, so LCM-X did not recognise it. The copy is still made with
  `LCM_HOST_MESSAGE_UID` set to `on` or `off`, without message ids, when Hermes joined the call with the message before it, and when a
  further result of the call arrives later. Copies that are already in the store stay (#2886).
