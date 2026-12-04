- Changed: After upgrading, installs with both a summary and a chunk profile
  for the configured cloud provider embed their message history automatically using their
  own provider key. Catch-up runs in bounded passes after session bind, leaf
  publication and turn completion. Set `LCM_EMBEDDING_AUTO_CATCHUP_ENABLED=false`
  to restore manual cloud chunk indexing and single-pass summary maintenance.
  With cloud catch-up active, a dispatched pass that writes no vectors and ends
  without HTTP 429 pauses automatic summary and chunk maintenance for that
  database for 600 seconds.
  HTTP 429 schedules a delayed pass using `Retry-After` (60 seconds by default,
  capped at 3,600). If the delayed pass also ends in HTTP 429 without progress,
  both corpora are held for the latest retry delay.
  After an authentication error (HTTP 401 or 403) that starts a hold, the next
  trigger after the hold can retry pending work.

  Refs #2898
