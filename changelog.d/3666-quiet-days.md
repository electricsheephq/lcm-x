- Changed: A day rollup built from first-level summaries reads the day's own messages in place of a summary that covers
  several days (#3666), so in a chat with no more than about 24,000 tokens a day, a day holds what was said on it. A day
  longer than one first-level summary may read (24,000 tokens), and one for which this brings no usable answer, is built
  from the summaries as before. A day with such a summary and at most 512 tokens of its own is stored in its own words,
  without a model call; so are weeks and months whose days or weeks have at most 512 tokens together. For all rollups
  built from first-level summaries, a complete answer of up to 5,000 tokens is stored even if it is not shorter than its
  source; before, a very short period could wait without end. The second request for such a week or month asks for at
  most 4,000 tokens and reserves 8,000 for them (before, 10,000 and 20,000 by default), which leaves the days more room
  in a model with a small window. Days that are already built stay as they are until something makes them stale or you
  rebuild them.
