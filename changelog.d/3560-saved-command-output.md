- Fix: The full output of a long command or code run is stored again. Since Hermes v0.23.4 the note about a saved output
  shows its start and its end, and LCM-X kept only that note. In gateway chats this also stored messages a second time
  after every restart. Refs #3560.
- Changed: The stored row of such an output is now a reference to its full text, as for other large results. So the
  default `lcm_grep` search no longer finds the words that the note showed; with `content_scope="both"` it finds the
  words of the output, also those in its middle, within the first 512,000 bytes of each stored file. Refs #3560.
