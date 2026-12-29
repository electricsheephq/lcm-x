- Fix: in a big history `lcm_recall` spends far less time in the search by meaning. It reads the stored vectors in pieces of 2 to 15 MB instead of
  one by one, and a question with a start date begins at the recent messages. The hits are the same. When many copies of one text are equally
  good, the ones stored last come first; before, rounding could change their order. Nothing changes with an existing float32 binary prescreen, with `int8`
  vectors, and for `lcm_grep`. The log names the first damaged vector once, and such a store is read one by one as before (#2748).
