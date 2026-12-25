- Feature: `lcm_grep` over all chats, or over one named chat, now finds text in saved tool outputs (#3661, #2518).
  Tool outputs over the size limit are stored as files, and a search from another chat could not see into them. A
  full-text search now looks into these files by itself, newest first, up to 16 MiB of each file and for about half a
  second, unless a message of another chat holds all the words. `partial` says how many files it searched when it
  stopped early.
