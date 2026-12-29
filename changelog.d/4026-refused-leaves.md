- Fixed: With both background preparations on and pieces larger than 24,000 tokens, a rejected larger
  summary retries at the ordinary limit. After a prepared piece is refused, the next preparation can
  finish that piece and reuse those behind it without making you wait for a larger call (#4026).
