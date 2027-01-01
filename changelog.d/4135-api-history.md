- Fix: chat apps that send the whole conversation to Hermes’ OpenAI-compatible API no longer
  make LCM-X save the earlier messages again after a tool call. Edits are kept, and a new
  question still counts even when it repeats an earlier one. This does not remove existing copies.
