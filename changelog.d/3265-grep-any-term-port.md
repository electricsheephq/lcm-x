- Fix: `lcm_grep` retries a full-text search with any-term matching when a question has prose
  parentheses and its all-term search finds no hits.
- Fix: when a keyword search (`lcm_grep`, full text) finds nothing with all its words, the retry with
  any word ranks by relevance unless the caller asked for an order.
