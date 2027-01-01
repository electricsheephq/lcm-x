- Fix: a chat with a message that LCM had stored late goes on compacting when Hermes gives it a new session after a
  compaction (Refs #1162). The late message hid the messages behind it from the new session. Its next summary then covered
  only the late one, and compaction stood still from there on.
  With `LCM_HOST_MESSAGE_UID=on` nothing changes.
