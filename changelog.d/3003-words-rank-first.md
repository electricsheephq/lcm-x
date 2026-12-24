- Fix: a question with ordinary words no longer reads almost every message of a big chat history to find the best
  matches (#3003, #2951). `lcm_recall`, and `lcm_grep` sorted by relevance, now rank inside the word index first and read
  only the messages that can still be among the first hits. The hits, their order and their fields stay the same.
  Where that can't be shown from the index, for example with hundreds of equally good short messages, the search runs as before.
