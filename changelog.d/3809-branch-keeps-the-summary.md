- Fix: after `/branch` in a chat that was compacted before, the agent forgot everything from before the branch at the
  branch's next compaction. The copied list begins with the first chat's summary; LCM-X took it for its own, removed it
  and had nothing to write in its place. Now that summary is treated like any message of the branch and goes into the
  branch's next summary (#3809). This also helps branches made before the update, as long as the old summary is still in
  view. The same holds for a message in which you quote another chat's summary.
