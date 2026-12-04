- Fix: a session that compacted under its session id and then moved to its gateway conversation compacts again in
  the gateway window. The gateway window takes over the published frontier of the session's earlier window when that
  window is not live: it served no turn for 10 minutes, its process is gone, or it is the same engine's own earlier
  binding. A window that served a turn in the last 10 minutes keeps the session, and the other window still shows
  `session_owned_by_other_window`. The takeover works in both directions, so a returning session-id window can take
  the session back from an idle gateway. It stops at the first row no summary covers, and it moves, copies or
  deletes no row (#2938).
- Fix: a returning session-id window no longer stores a second copy of the rows it wrote after its last compaction
  that the gateway then took over (#2938).
- New: `/lcm status` shows `last_frontier_adoption` after a takeover. No schema change and no new setting: each bind
  writes a `window_binding:<conversation>` key into the existing `metadata` table (#2938).
