- Fix: Messages that Hermes sends again with an id LCM-X already knows, and with the same text, are no
  longer stored a second time. This happened after a broken-off turn, after a restart and in chats with
  a Hermes task list, and the copies then came up twice in search. LCM-X's own summary block is no
  longer stored as if the user had typed it. Neither applies while `LCM_IGNORE_MESSAGE_PATTERNS` is set. If a finished compaction never reaches
  Hermes (the process ends first), old messages can stay out of the model's sight for longer than before,
  until the next summary is saved; they stay in the store.
