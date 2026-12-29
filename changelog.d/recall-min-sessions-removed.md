- Removed: `LCM_RECALL_MIN_SESSIONS` (a default for how many chats a page of `lcm_recall` must cover). Together with
  the session hints it gained 0.6 of 100 questions, where 4 was the line. The argument `min_sessions` of a single
  call works as before; the model is told about it with `LCM_RECALL_GUIDANCE=v2`.
