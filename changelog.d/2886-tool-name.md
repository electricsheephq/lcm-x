- Fix: the error for a tool that does not exist, or for arguments that do not validate, is no longer stored a second time together with its
  call when it comes back under its own Hermes message id: after `/undo` once Hermes builds the agent anew (a messenger does that at once,
  the terminal at the next start), after a restart in a compacted chat, and inside a turn in which the chat is compacted. Hermes gives such
  a result its tool name in another field until the chat is saved, so LCM-X did not recognise it. The copy is still made with
  `LCM_HOST_MESSAGE_UID` set to `on` or `off`, without message ids, when Hermes joined the call with the message before it, and when a
  further result of the call arrives after another message was stored. Copies that are already in the store stay (#2886).
