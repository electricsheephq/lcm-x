- Changed: After upgrading, installs with both a summary and a chunk profile
  for the configured cloud provider embed their message history automatically using their
  own provider key. Catch-up runs in bounded passes after session bind, leaf
  publication and turn completion. Set `LCM_EMBEDDING_AUTO_CATCHUP_ENABLED=false`
  to restore manual cloud chunk indexing and single-pass summary maintenance.
  With cloud catch-up active, a dispatched pass that writes no vectors pauses
  automatic summary and chunk maintenance for that database for 600 seconds.
  After an authentication error (HTTP 401 or 403) that starts a hold, the next
  trigger after each hold sends the same batch again until the key is fixed.

  Refs #2898
