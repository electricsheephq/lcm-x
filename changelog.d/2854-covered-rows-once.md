- Fix: A compaction is faster in a large store (#2854). After every summary it asked which stored messages a summary
  already covers, and each question unpacked every summary of the whole store. A pass now unpacks them once and then
  only the new ones. The answer is the same, also when a summary is deleted meanwhile.
