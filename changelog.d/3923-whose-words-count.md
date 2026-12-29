- Fix: When the middle of a picture caption is missing from the searchable preview, `lcm_compile_evidence` no longer
  reports a complete count if the saved text mentions an event the preview missed or is unavailable for comparison.
- Fix: A repeated request could put a copy of the request before a summary. The evidence and calculation tools now
  recognise the summary there and still use the person's message after it.
- Fix: When compression moved a summary to the next session, the evidence and calculation tools could mistake a
  copy in the earlier session for the person's words. They now check the recorded link between the two sessions.
- Fix: `lcm_expand` no longer gives an exact reference for a file preview that the evidence pack rejects because it
  can contain LCM-X's own summary. The link to open the file stays.
