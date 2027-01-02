- Fix: when another program held the store locked and another thread read at that very moment, a refused write could look stored. In rare
  cases no further message of the chat was stored until the next restart, or the last two of a chat that ended just then were lost.
  Such a write now ends as "database is locked", and the next turn stores what is missing (#4145).
