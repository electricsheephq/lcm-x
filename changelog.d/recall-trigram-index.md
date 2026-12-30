- New: `lcm_recall` can find words inside Chinese, Japanese, Korean, Thai and Arabic messages, even when
  search by meaning is unavailable. For example, `什么时候重启服务器的？` can find a message about restarting
  the server without matching the whole question. Earlier tool answers leave room for the original message.
  On SQLite 3.42 or newer with FTS5 a background pass builds an extra index for these scripts.
  It needs no setting. Older SQLite keeps the previous search.
- Fixed: after a chat resumes, edits and deletions still reach the index. Recall uses the previous search
  while a writer is busy and keeps short words in long questions. A copy made with a removal list leaves
  the index out even if an older writer already deleted the message.
- Fixed: `/lcm doctor repair apply` waits for a running word index rebuild and restores index updates
  without a restart. Recall keeps quoted phrases in long questions, recognises Arabic vowel marks and
  retries the previous search when an outdated entry crowds out a match.
