- Fix: OpenAI-compatible and Ollama chunk backfill retries a request rejected with HTTP 400 in smaller pieces, so one
  chunk over the model's input limit no longer keeps the other chunks in its batch from being embedded. Only the
  rejected chunk stays without a vector; it is counted as failed, never truncated or marked embedded (#3751).
