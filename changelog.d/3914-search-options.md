- Removed: `LCM_RECALL_HIDE_COPIES` (grouping of marked copies in `lcm_recall`). It never showed a gain. Copies of one
  message with the same host time are still shown as one hit.
- Removed: `LCM_RECALL_LATER_STATEMENTS` (a later message on the same subject placed behind a hit). A trial with the
  bench judge found no gain (#1590). Each hit says with `event_time` or `stored` how old it is.
- Removed: `LCM_RECALL_MIN_SESSIONS` (a default for how many chats a page of `lcm_recall` must cover). It was never
  shown to help. The argument `min_sessions` of a single call works as before.
