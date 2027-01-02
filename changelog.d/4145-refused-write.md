- Fix: when another program held the store locked for longer than LCM-X waits, and another thread read at that very moment, a message or
  the state of a chat could look stored although it wasn't. Now such a write always ends as "database is locked", and LCM-X tries again as
  it does for any locked store. It was rare (#4145).
