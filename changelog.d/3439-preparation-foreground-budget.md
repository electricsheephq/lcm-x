- Changed: with background leaf and merge preparation and a depth target, automatic compaction still uses ready summaries
  down to the target. When preparation falls behind, it keeps the ordinary time limits and can leave more recent messages
  in full until the next compaction. A typed `/compress` is unchanged (#3439).
- Fixed: with both background preparations on, larger prepared pieces no longer enlarge the ordinary automatic leaf
  beyond 24,000 tokens. The free exit reserves at most 24,000 tokens even without a depth target, and a refused
  piece after a promotion costs no call when the free cuts already suffice (#3439, #4026).
- Fixed: With both background preparations on and pieces larger than 24,000 tokens, a rejected larger
  summary retries at the ordinary limit. After a prepared piece is refused, the next preparation can
  finish that piece and reuse those behind it without making you wait for a larger call (#4026).
  This also works when the pass continues above low water or you restart after the gap is filled.
- Fixed: If an earlier cut hid messages, automatic compaction could spend its turn summarizing only those messages
  and delay the next attempt. Above the threshold it can now keep going until a summary reaches the visible chat (#4026).
