- New: when a search was cut off, the answer says so first, in words. `incomplete` is then the first key of the answer and says what was searched
  to the end and what was not, for example "only summaries were searched to the end; the search by words and the search over messages were cut off."
  Before, such an answer could start with "0 results" and read like "nothing found". It covers `lcm_recall`, `lcm_grep` (semantic and hybrid),
  `lcm_recent`, and the evidence tools that ask `lcm_recall`. Answers whose searches all finished are unchanged.
