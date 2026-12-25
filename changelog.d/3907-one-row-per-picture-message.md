- Fix: a message with a picture or sound was stored a second time when Hermes gave it back as text. The same happened to
  a message that names Hermes' memory tag, and to a picture from a tool. Each is now stored once, and background
  summaries that cover such a message are used instead of thrown away (#2989, #3907).
- Fix: LCM-X did not recognise a tool result that quotes Hermes' task-list heading or its frame around a message sent
  mid-turn, once the result was long or shown as a short note. Summaries that cover it are used now.
