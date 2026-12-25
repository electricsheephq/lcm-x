- Fixed: `lcm_expand_query` with `output="evidence"` returned an empty page when the matching messages used up
  `context_max_tokens`, for example one very long message, or a small budget and an earlier search answer beside the
  message. Now the last matches are cut or left out until the page fits, and `context_pagination` says where to go on
  (Refs #2376).
