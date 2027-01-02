- Fix: when two chats saved while a search was running, the whole Hermes process could freeze for 30 seconds.
  Other chats now keep running while a save waits for the store. If another writer commits during the search,
  the save can finish on the same turn once the search ends (#4147).
