- Fix: a message sent on one day and stored on a later one is named with its number in the `lcm_recent` answer for the
  day it was sent, beside that day's stored text. Before, it was missing there without a word when the same summary held
  it and a message of the day (#3666).
- Changed: the description of `lcm_recall` says that a summary's `stored` is the day of its last message.
- Fix: a user message that Hermes kept and joined to the next one stands once, not twice, in a day's stored text built
  from its own messages (#3666).
- Fix: `lcm_recent` no longer counts a stored copy of the summary head as a message left to load, which
  `lcm_load_session` never returned (#3688).
