- Fix: `lcm_recent` fallback counts the full window, keeps its newest-first sections, and lists
  omitted IDs when space permits. Use `lcm_expand` for shortened sections or listed omissions.
  Request a narrower period for omitted sections whose IDs are missing.
