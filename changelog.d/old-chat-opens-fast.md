- Fix: `lcm_load_session` opens a chat quickly again when the store is very large. To find stored rows that carry LCM-X's
  own summary in front of the person's words, it read the chat to its end, and for each such row it searched the whole
  chat and the chats before it for the original. Now it reads only the summaries such a row names and looks up the one
  message with the same host time.
- Changed: such a row is shown with `[summary taken off] ` and the words alone, unless the same words of the same time
  stand earlier in the list. `lcm_expand(store_id=...)` shows it in the same form instead of answering "not found".
