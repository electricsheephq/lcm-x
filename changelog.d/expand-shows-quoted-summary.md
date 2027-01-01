- Fix: `lcm_recall` can quote LCM-X's own summary that stands in front of a person's words in a stored message. If it
  knows the place, the `lcm_expand` call it suggests shows that text again; otherwise the message opens at the person's
  words. The new key `summary_in_front` says where these begin and how to see the summary. The `exact_ref` of
  `lcm_expand` covers the person's words only.
