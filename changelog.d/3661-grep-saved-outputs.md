- Feature: `lcm_grep` over all chats, or over one named chat, now finds text in saved tool outputs (#3661, #2518).
  Tool outputs over the size limit are stored as files, and a search from another chat could not see into them. When no
  message holds all the words, a full-text search now looks into these files by itself, newest first, up to 16 MiB of
  each file and for at most half a second. `partial` says how many files it searched when it stopped early. A search
  that finds a message answers as before.
