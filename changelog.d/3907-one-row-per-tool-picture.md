- Fix: a screenshot that a tool returned was stored a second time, together with its call and the other results of that step,
  when Hermes gave it back as text (message ids `shadow`, the default, or `off`). The step is now stored once, and in a chat
  with many screenshots a compaction can shorten the list again. Steps that are already stored twice stay as they are (#3907).
