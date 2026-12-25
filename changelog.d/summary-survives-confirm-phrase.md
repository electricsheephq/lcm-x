- Fix: the agent no longer loses its whole summary when one line of it says "confirm shutdown", "confirm reboot" or one of
  nine similar phrases, or part of it when it quotes a `<memory-context>` tag or the first line of Hermes' task list. Hermes
  removes such text from user messages, and the summary message is one. It also stopped using prepared summaries in these chats.
  The summary message now shows "confirm-shutdown (expired: ask again)" and `<memory context>`; the stored summary is
  unchanged.
