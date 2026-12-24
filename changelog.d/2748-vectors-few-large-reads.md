- Fix: in a big history `lcm_recall` spends far less time in the search by meaning. It reads the stored vectors in pieces of 2 to 15 MB instead of
  one by one, and a question with a start date begins at the recent messages. The hits are the same. When many copies of one text are equally
  good, the newest come first; before, rounding could change their order. Nothing changes with `embedding_binary_prescreen` on, with `int8`
  vectors, and for `lcm_grep`. A stored vector that is damaged is named once in the log, and that search reads one by one as before (#2748).
