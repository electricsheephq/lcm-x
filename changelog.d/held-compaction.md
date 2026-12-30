- Fixed: between turns, when a timeout pauses summaries, LCM-X makes room by removing
  turns already summarised and using references to stored tool results. It keeps the other
  turns in view when they fit with the configured reserve. Switching to a smaller window
  lets it try the same prompt again. A busy model delays preparation on its own route.
