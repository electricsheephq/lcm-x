- Fixed: `lcm_recall` and `lcm_grep` no longer find their own earlier answers before the message those answers came
  from. An answer repeats the question and copies what was found, so after a few searches about the same thing `lcm_grep`
  could miss the message altogether. Stored answers of LCM-X's own tools now go behind every message, summary and other
  tool's result. They are still found when nothing else matches and with
  `role="tool"`, and a saved output opened with `lcm_expand` counts as the output itself. In a store written by LCM-X for
  Claude Code nothing changes: its tool results do not say which tool they came from.
