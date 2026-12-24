- Fix: a chat moved from Hermes Desktop to a messaging chat with `/handoff` goes on compacting (#1250). Before, every
  compaction was refused once the chat was long, after paying for a summary, until the messages from before the move
  had left the view; they were in no summary. The same holds for a chat that goes on in Desktop after `/new` or
  `/branch` in the messaging chat, and for a chat begun in the terminal that goes on in Desktop. A chat with message ids
  (Hermes 1.0.3 or later) that compacted before the move no longer stores its kept messages a second time, except one
  begun in the terminal and some with ignored messages. A chat that is already stuck this way compacts again after the update. Only messages of that
  same Hermes session are taken over, and only with proof from Hermes' own session row; everything else stays refused.
  Not repaired yet: a chat that moves on from one messenger to another, and Desktop with a backend of its own beside
  the gateway. With `compression.in_place: false` it is repaired only in part.
- Fix: a chat that you come back to after `/new`, with `/resume` in a messaging chat or by opening it again in the same
  Desktop window, goes on compacting (#1250). Before, once the next chat had used the same conversation, compactions of
  the old chat were refused after their summary was paid for.
