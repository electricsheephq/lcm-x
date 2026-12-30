- Removed: the block of memories that LCM-X could put into the prompt without being asked (#1246). It was off by default.
  The agent asks `lcm_recall` for what it needs. Blocks of this kind in stored messages are still recognized. The settings
  were `LCM_PROACTIVE_RECALL_ENABLED`, `LCM_PROACTIVE_RECALL_MIN_SCORE`, `LCM_PROACTIVE_RECALL_BUDGET_TOKENS` and
  `LCM_PROACTIVE_RECALL_PROVIDER`. `lcm_status` no longer has the entry `proactive_recall`.
- Removed: the tool `lcm_retrieve`, which chose between the other searches (#1246). It was off by default. The agent calls
  `lcm_recall`, `lcm_expand` and `lcm_compile_evidence` itself. Stored answers of the tool still count as the agent's own
  in a search. Hermes 1.1.0 refuses a call to `lcm_retrieve` as an unknown tool before LCM-X receives it.
  The setting was `LCM_ADAPTIVE_RETRIEVAL_ENABLED`.
- Removed: saved evidence views (#1246). A saved view could be reused for seven days. They were off by default.
  `lcm_evidence_pack` and `lcm_compile_evidence` read the messages each time. The five `lcm_query_*` tables of
  a store that had them on keep their quotes after the seven days, and their triggers go on adding a small row
  without text for each message. The setting was `LCM_QUERY_VIEWS_ENABLED`.
- Each of these six settings logs once at start that it was removed in v0.36.0 and has no effect, if its value isn't the
  default or is invalid.
- Changed: two tools no longer name what is gone (#1246). `lcm_compile_evidence` has no argument `persist_view` any more, and
  a call that still sends it gets the ordinary answer. `lcm_compute` no longer offers "latest state" or assertion ids. Both
  needed the stored facts that were off by default, so such a call was refused before and is refused now.
