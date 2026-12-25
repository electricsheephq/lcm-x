- Fixed: while the local embedding index is still being built, for example after a change of the model, `lcm_grep` with
  `mode='semantic'` or `'hybrid'` searched the finished part and called it complete. It now answers from the word search
  and says why, as `lcm_recall` does (Refs #1072).
