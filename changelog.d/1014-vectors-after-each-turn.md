- Changed: with the local FastEmbed model, new messages get their vectors right after each turn, in the background
  (#1014). Before, they got them only at the next session start or compaction, so another open chat could find them by
  their words but not by meaning. The turn does not wait for it. `LCM_EMBEDDING_AUTO_CATCHUP_ENABLED=false` turns it
  off. Cloud providers already worked this way; Ollama stays as it was.
