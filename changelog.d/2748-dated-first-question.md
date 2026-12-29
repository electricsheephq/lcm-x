- Fix: in a big history the first `lcm_recall` with a start or end date after a restart no longer loses its time by reading the messages one after
  the other to see which lie in the range. It compares the stored vectors first and then looks up only the best ones. The hits are the same.
  Stores with at most 128 MB of vectors, questions about chosen chats, and existing float32 indexes with a binary prescreen work as before (#2748).
