- Fix: when LCM-X searched in a chat at the moment that chat saved and another chat of the same Hermes saved, too, the whole Hermes could
  stand still for up to 30 seconds. Now the others go on. A save also waits for a busy store while a search is running, instead of being
  put off to the next turn (#4147).
