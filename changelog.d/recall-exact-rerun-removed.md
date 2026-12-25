- Removed: `LCM_RECALL_EXACT_RERUN_ENABLED` (a second full-text try for names and quoted words when the first was
  cut short but the search by meaning had hits). The word search is fast enough now not to need it. `incomplete` at
  the top of an answer says when a search was cut, and the model can ask again.
