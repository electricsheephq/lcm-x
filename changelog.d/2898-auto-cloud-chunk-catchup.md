- Changed: After upgrading, installs with both a summary and a chunk profile
  for the configured cloud provider embed their message history automatically using their
  own provider key. Catch-up runs in bounded passes after session bind, leaf
  publication and turn completion. Set `LCM_EMBEDDING_AUTO_CATCHUP_ENABLED=false`
  to restore manual cloud chunk indexing and single-pass summary maintenance.

  Refs #2898
