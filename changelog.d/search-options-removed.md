- Removed: `LCM_RECALL_ADJACENT_REPLY` (the stored answer placed behind the best hit and behind hits that are
  questions). It was off by default and no test showed that it helps. `lcm_load_session` with `after_store_id` reads
  what came after a message.
- Removed: `LCM_EMBEDDING_BINARY_PRESCREEN` (sign bits beside full-size vectors, for a faster but approximate search
  by meaning). An index that was built with it stays in use and nothing is embedded again, unless there is an older
  index of the same model without it and you change the model and come back. Before going back to v0.35.0 or older, set
  it again. For a small, fast index there is `LCM_EMBEDDING_STORAGE_DTYPE=int8`.
- Removed: `LCM_RECALL_HIDE_COPIES` (grouping of marked copies in `lcm_recall`). It gave no better answers, and a
  page could lose a message and take up to a second longer. Copies of one message with the same host time are still
  shown as one hit.
- Removed: `LCM_RECALL_DELIVERY_ORDER=time` (hits oldest first in place of best first). It was off by default and no
  test showed that it helps. A hit shows when it was said (`event_time`) or the day it was stored (`stored`), if that is known.
- Removed: `LCM_RECALL_DELIVERY_UNIT=session` (whole neighbourhoods of messages in place of the ranked hits). It was
  off by default and no test showed that it answers more. `lcm_load_session` with `after_store_id` reads on in a
  chat from any message.
- Removed: `LCM_RECALL_EXACT_RERUN_ENABLED` (a second full-text try for names and quoted words when the first was
  cut short but the search by meaning had hits). The word search is fast enough now not to need it. `incomplete` at
  the top of an answer says when a search was cut, and the model can ask again.
- Removed: `LCM_RECALL_EXTRA_ENTRIES` (short extra entries below the hits of an answer). It was off by default and
  no test showed that it helps. A call can ask for up to 25 hits with `limit`.
- Removed: `LCM_RECALL_LATER_STATEMENTS` (a later message on the same subject placed behind a hit). A trial with the
  bench judge found no gain (#1590). A hit shows when it was said (`event_time`) or the day it was stored (`stored`), if that is known.
- Removed: `LCM_RECALL_MIN_SESSIONS` (a default for how many chats a page of `lcm_recall` must cover). Together with
  the session hints it gained 0.6 of 100 questions, where 4 was the line. The argument `min_sessions` of a single
  call works as before; the model is told about it with `LCM_RECALL_GUIDANCE=v2`.
- Removed: `LCM_RERANK_WINDOW_LIMIT` and `LCM_RERANK_MARGIN` (a smaller window for the reranker, and a lead it
  needed before it could change the first hit). `LCM_RERANK_ENABLED` works as before and uses the reranker's order
  as it is.
- Removed: `LCM_RECALL_SESSION_HINTS` (a ready call beside each hit for reading around it). Together with
  `LCM_RECALL_MIN_SESSIONS` it gained 0.6 of 100 questions, where 4 was the line. `expand_hint` opens a hit, and
  `lcm_load_session` with `after_store_id` reads on from it.
- Removed: `LCM_RECALL_SNIPPET_WINDOW_HITS` (up to 2,400 characters of the message for the first hits of an answer,
  in place of 300). It was off by default and no test showed that it helps. `lcm_expand` with the `store_id` of a
  hit reads the message, a long one in parts (`has_more`, `next_content_offset`).
