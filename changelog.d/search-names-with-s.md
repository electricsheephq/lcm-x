- Fix: `lcm_grep` finds messages about Kit when the agent searches for "Kit's". It took the "s" for a word of its own, so
  it left out every message that says just "Kit", and for a name that isn't stored it brought messages with "it's" or
  "that's". "it's", "what's", "let's", "something's" and the like are searched for as before, and so are a phrase in
  quotation marks and a name in Chinese, Japanese or Korean script with an "'s".
