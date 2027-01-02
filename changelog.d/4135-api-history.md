- Fix: When chat apps send the whole conversation to Hermes’ OpenAI-compatible API,
  LCM-X recognizes earlier messages even after tool calls or extra line breaks between
  streamed pieces. Editing an earlier answer no longer stops later summaries. Long
  streamed turns can be summarized in parts while the answer stays visible. Existing
  copies remain in the store.
