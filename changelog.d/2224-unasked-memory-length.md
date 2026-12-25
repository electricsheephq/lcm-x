- Fix: longer excerpts in `lcm_recall` do not push memories out of the block LCM-X can add without being asked
  (`LCM_PROACTIVE_RECALL_ENABLED`, off by default). That block has a fixed budget, so a message found only by its words
  is shown there with the word search's own short piece, as before. Otherwise fewer memories would fit in Russian,
  Chinese and Japanese (#2224).
