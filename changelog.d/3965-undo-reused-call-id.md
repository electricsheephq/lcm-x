- Fix: after `/undo`, a new tool call and result that reuse an earlier call id are now stored
  when host message ids are enabled (`shadow` or `on`), the new rows carry unbound message ids,
  an earlier row in the list already has a canonical binding, and every stored row for that call
  id and role has only clean canonical `stored_new` bindings for different message ids (including
  undone calls that had no stored result, and late results whose caller is cleanly bound
  (`canonical`, `stored_new`, no disagreement or extra bindings) to a newer stored call). A chat
  above the presence-window limits (10,000 stored rows, 15 MB stored bytes, or 10,000 tool-call
  entries) keeps the previous behavior. (#3965)
