- Changed: without search by meaning, or when it failed or ran out of time, `lcm_recall` now keeps the best word matches
  of older chats on the page when the model calls it. The bonus for recent messages used to move nearly every recent hit
  above a much better match of an older chat; now it is worth at most seven places. A changed fact whose newer message uses
  other words than the question now more often shows its old value, with its date, instead of nothing. The printed
  `score` of these calls is about nine times as large. Memory added without a call, the evidence tools, `lcm_grep` and
  every search that also found something by meaning keep their order.
