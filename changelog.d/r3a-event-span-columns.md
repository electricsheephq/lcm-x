- Newly published summaries store their sources' event-time range alongside the existing write-time range. Store contract version 3 adds these fields and keeps earlier cloud replicas readable.
  v0.30.0 and later read the upgraded store with full fidelity. v0.28.1 and v0.29.0 can open,
  read, write and replay it without data loss. They rank summary search hits with populated spans
  oldest event first in relevance mode. Hybrid mode applies recency weighting to that rank.
  Hits with NULL spans sort last in both modes.
