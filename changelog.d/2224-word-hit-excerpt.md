- Fix: `lcm_recall` shows more of a message it found by its words (#2224). It showed the 40 words SQLite picks, often
  only half of the 300 characters it may show, and the answer could stand just outside. Where that piece leaves
  something out, recall now fills it up to 300 characters on both sides, as plain text without match marks. Which
  messages are found, and their order, stay the same.
