- Fix: fewer chats stop compacting because some of their messages were stored behind later ones, for example after a restart stored them
  again. The summary now takes the messages that are in order, and a later pass summarises the late ones. Some chats that were already stuck
  this way go on by themselves after the update, without `/new`. Others still stop, above all when many messages are late. With
  `LCM_HOST_MESSAGE_UID=on` (not the default) nothing changes yet (#1162, #3548).
