- Fix: in a big history `lcm_recall` about one day or one week, at any place in it, now reads only the stored vectors of that range. Before, it
  read all of them and looked up thousands of dates; for a day some months ago the time ran out. Hits, order and scores stay the same. A range
  with more than every sixteenth vector, or every 32nd when they lie scattered in the file, is searched as before. So are questions about chosen
  chats or sources, existing float32 indexes with a binary prescreen, and stores that never received the times of the host (#2748).
