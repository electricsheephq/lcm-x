- Changed: with merge preparation and a depth target, background preparation starts as soon as one whole leaf lies above
  the target, if that is earlier than before. A chat far below its threshold leaves half of the background calls to
  chats that are in use (#3439).
- Fix: a turn in another chat, or the end of another chat's agent, no longer ends the preparation of a chat. It goes on
  where it stopped (#3439).
