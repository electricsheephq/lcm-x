- Newly published summaries store their sources' event-time range alongside the existing write-time range. Store contract version 3 adds these fields and keeps earlier cloud replicas readable.
  v0.30.0 and later read the upgraded store with full fidelity. v0.28.1 and v0.29.0 can open,
  read, write and replay it without data loss, but rank summary search hits by event time
  instead of relevance.
