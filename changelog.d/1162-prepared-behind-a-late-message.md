- Fix: with background preparation on, a prepared summary was refused when a message in front of it or inside it belonged to a row
  that was stored later, for example the second copy of a message with a picture. The chat then waited for new summary calls,
  and the prepared ones were lost. The prepared summary is now used, and that message stays in the chat until a later summary
  covers it (#1162).
