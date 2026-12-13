- Fix: The full output of a long command or code run is stored again. Since Hermes v0.23.4 the note about a saved output
  shows its start and its end, and LCM-X kept only that note. In gateway chats this also stored messages a second time
  after every restart. Refs #3560.
