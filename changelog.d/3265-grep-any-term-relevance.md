- Fix: when a keyword search (`lcm_grep`, full text) finds nothing with all its words, the retry with
  any word ranks by relevance unless the caller asked for an order.
