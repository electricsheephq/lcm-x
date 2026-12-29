- Removed: the unsolicited memory block in the prompt (#1246). It was off by default. The agent can ask
  `lcm_recall` for relevant messages and `lcm_expand` for their exact text. Older stored blocks are still recognized.
  `LCM_PROACTIVE_RECALL_ENABLED`, `LCM_PROACTIVE_RECALL_MIN_SCORE`, `LCM_PROACTIVE_RECALL_BUDGET_TOKENS`
  and `LCM_PROACTIVE_RECALL_PROVIDER` are read and ignored.
- Removed: the opt-in `lcm_retrieve` controller. It was off by default. The agent can call `lcm_recall`,
  `lcm_expand` and `lcm_compile_evidence` directly. Search still recognizes stored answers as the agent's own.
  `LCM_ADAPTIVE_RETRIEVAL_ENABLED` is read and ignored.
- Removed: saved evidence views in `lcm.db`. They were off by default. `lcm_evidence_pack` and
  `lcm_compile_evidence` read the original messages to build evidence when asked. Existing tables, rows and
  triggers stay for rollback. `LCM_QUERY_VIEWS_ENABLED` is read and ignored. Each removed setting logs once
  at start when it contains a non-default or invalid value.
- Updated the tool descriptions and schemas for these off-by-default features. Remove `persist_view` from
  `lcm_compile_evidence` calls and use exact message spans for `lcm_compute`. Old calls with `persist_view`
  get the ordinary evidence response. The compatibility response to an assertion ID and existing stored data
  are unchanged.
