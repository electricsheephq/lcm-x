- Fix: a message sent into the chat with `hermes send` while a turn runs is stored while the session goes on. Hermes joins it with the
  neighbouring reply or tool call when it loads the chat for the next turn, and LCM-X took the joined row for one it had stored; a compaction
  before the next restart made the loss permanent. The message ids now show that a part is new, and only that part is stored (#2116);
  with `LCM_HOST_MESSAGE_UID=off` nothing changes.
  Where `LCM_IGNORE_MESSAGE_PATTERNS` is set, a restart stores the joined message once more, so the sent text is there twice. A message sent
  after a compaction and before your next message can be stored twice too. Two messages sent in a row with no reply or tool call beside
  them are still stored only at the next restart, as before.
