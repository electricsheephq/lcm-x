- New: when a search was cut off, the answer says so first, in words. `incomplete` is then the first key of the answer and says which searches
  finished and which did not, for example "only the search by words finished; the search by meaning over messages was cut off." Before, such an
  answer could start with "0 results" and read like "nothing found". It covers `lcm_recall`, `lcm_grep` (semantic and hybrid), `lcm_recent`, and
  the evidence tools that ask `lcm_recall`. Answers whose searches all finished are unchanged.
