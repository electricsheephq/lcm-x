- Fix: with Hermes' message timestamps on (`gateway.message_timestamps`), LCM stored its own summary block as a user
  message, and the next compaction summarized that block as if the person had written it. It also stored each new
  message twice, once with its send time and once without. The block now stays LCM's own, and a message is one row with
  its time or without it. A time that a person typed or quoted stays part of the message. Rows and summaries that were
  already stored this way are not repaired (#3774).
