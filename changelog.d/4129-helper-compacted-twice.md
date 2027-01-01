- Fix: a helper whose chat Hermes compacted twice or more no longer leaves extra rows in the store (#4129). Until now
  LCM-X could store Hermes' own summary as if a person had written it, shortened tool results, and some messages a
  second time, so a search showed them and counts were too high. Now it stores each message of such a helper once. The
  fault only added rows, it removed none. Extra rows that are already stored stay where they are.
