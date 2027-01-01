- Fix: `lcm_expand` now shows which tool calls stand in a message, with name and arguments, so "which command was it?"
  gets an answer (#2519). Before, a message that held only a call opened as an empty text. The calls share the room of
  `max_tokens` after the text; in a summary, each is cut at 400 characters. A cut call comes with the `lcm_load_session`
  call that reads it whole. Inline data in old rows, such as a picture in base64, shows only as a short mark;
  base64 whose line breaks stand as `\n` in JSON arguments still shows as stored.
