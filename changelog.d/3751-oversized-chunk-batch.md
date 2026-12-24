- Fix: OpenAI-compatible and Ollama chunk backfill retries a request rejected with HTTP 400 or 413 in smaller pieces,
  so one chunk over the model's input limit no longer keeps the other chunks in its batch from being embedded. A
  rejected chunk is counted as failed, never truncated or marked embedded; automatic passes hold it for an hour
  before trying it again (#3751).
