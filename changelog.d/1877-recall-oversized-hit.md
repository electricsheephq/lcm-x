- Fix: with proactive recall on, a memory too long for the token budget no longer keeps the shorter ones after it out of
  the "relevant memories" block. When the top match was the long one, no memories were added at all.
