- Fix: When a picture preview cuts out the middle of a caption, `lcm_compile_evidence` checks the saved text or
  reads up to 1 MiB from each of eight picture files. It withholds the count if it finds a missing event that
  could fall in the requested period. An unreadable caption no longer costs you the count, but an event hidden
  in the unread part can still go uncounted.
- Fix: A repeated request could put a copy of the request before a summary. The evidence and calculation tools now
  recognise the summary even after a quoted header and still use the person's message after it. Opening the
  session or message keeps the task visible.
- Fix: When compression moved a summary to the next session, the evidence and calculation tools could mistake a
  copy in the earlier session for the person's words. They now check the recorded link between the two sessions.
- Fix: `lcm_expand` no longer gives an exact reference for a file preview that the evidence pack rejects because it
  can contain LCM-X's own summary. The link to open the file stays.
