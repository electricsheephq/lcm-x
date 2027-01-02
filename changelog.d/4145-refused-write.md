- Fix: when another program held the store locked and another thread read at that very moment, a refused write could look stored, and in
  rare cases no further message of the chat was stored until the next restart. Such a write now ends as "database is locked", and the
  chat goes on (#4145).
