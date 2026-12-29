- Fix: after `/undo`, a new tool call and result that reuse an earlier call id are now stored
  when host message ids are enabled (`shadow` or `on`), the new rows carry unbound message ids,
  and every stored row for that call id and role has only clean canonical `stored_new` bindings
  for different message ids. (#3965)
