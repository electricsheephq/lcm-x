- Fix: a message sent into the chat with `hermes send` while a turn runs is stored while the session goes on. Hermes joins it with the
  neighbouring reply or tool call when it loads the chat for the next turn, and LCM-X took the joined row for one it had stored; a compaction
  before the next restart made the loss permanent. The message ids now show that a part is new, and only that part is stored (#2116).
