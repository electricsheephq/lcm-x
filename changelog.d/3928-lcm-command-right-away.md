- New: Type `/lcm status`, `/lcm map` or `/lcm doctor` right after the install; no setting is needed any more. They
  change nothing. In a chat app, also in a group, status and doctor give a short form without folders, chat keys or
  other chats, and without the check that would make other chats wait; Hermes' terminal and desktop app show the full
  one. All other `/lcm` commands stay locked until `LCM_ENABLE_SLASH_COMMAND=1`, which works as before.
  `LCM_ENABLE_SLASH_COMMAND=0` takes `/lcm` away. `/lcm doctor` now also answers in a chat whose agent Hermes has not
  started yet (#3928).
