- Fix: a chat compacts again when the text behind its summary is stored behind the messages that follow it. LCM-X
  tied the first message of the chat to that late stored message, and every compaction ended without a summary
  (#3548; @Alberto7131 sent a fix for the same fault in #3549).
