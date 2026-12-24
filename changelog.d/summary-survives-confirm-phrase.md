- Fix: the agent no longer loses its whole summary when one line of it says "confirm shutdown", "confirm reboot" or one of
  nine similar phrases. Hermes empties a user message with such a phrase after 60 seconds, as a guard against old
  confirmations, and the summary message was hit too. The summary now shows "confirm-shutdown"; the stored one is unchanged.
