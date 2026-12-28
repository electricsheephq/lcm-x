- Fix: a question with a start or an end date finds ordinary words in a big chat history again (#2748). The word search
  read message after message to look at its date, and the time ran out. An end date did not help at all. For a word that
  stands in more than 1,000 messages, `lcm_recall`, and `lcm_grep` over all sessions sorted by relevance, now take the
  messages of the range from two indexes that ordinary stores already have. Hits, order and fields stay the same. A store
  that never received the times of the host, for example with `LCM_IDENTITY_ANCHOR` off, has only one of them and is
  searched as before.
