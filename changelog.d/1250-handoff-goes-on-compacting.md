- Fix: a chat moved from Hermes Desktop to a messaging chat with `/handoff` goes on compacting (#1250). Before, every
  compaction was refused once the chat was long, after paying for a summary, until the messages from before the move
  had left the view; they were in no summary. The same holds for a chat that goes on in Desktop after `/new` or
  `/branch` in the messaging chat. A chat that compacted before the move no longer stores its kept messages a second
  time. A chat that is already stuck this way compacts again after the update. Only messages of that same Hermes
  session are taken over, and only with proof from Hermes' own session row; everything else stays refused. Not repaired
  yet: Desktop with a backend of its own beside the gateway. With `compression.in_place: false` it is repaired only in
  part.
