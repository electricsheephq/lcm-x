- Fix: an older, large tool result is no longer stored a second time after a stopped or crashed turn. A compaction replaces such a result in
  the chat with a short pointer to a file, and Hermes keeps the message's id. A new engine that looked the message up by its id compared
  the pointer with the full text, took it for a changed message, and stored the call and its result again at the end. The copies could
  also keep later compactions from putting a stored summary to use (#3073).
