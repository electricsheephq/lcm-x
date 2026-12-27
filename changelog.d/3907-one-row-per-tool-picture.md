- Fix: a screenshot that a tool returned was stored a second time, together with its call and the other results of that step,
  when Hermes gave it back as text (message ids `shadow`, the default, or `off`). The step is now stored once, and in a chat
  with many screenshots a compaction can shorten the list again. Steps that are already stored twice stay as they are (#3907).
- Fix: after a restart, asking the same question again without a timestamp now keeps the new turn even when the model
  reuses its call id and the screenshot has the same caption (#3466, #3907).
