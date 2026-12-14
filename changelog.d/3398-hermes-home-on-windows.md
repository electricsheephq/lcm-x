- Fix: On Windows, more places of LCM-X now ask Hermes for its home folder (#3398): the command that `/lcm doctor` prints
  to switch on local embeddings, the check that keeps the Claude Code store out of that folder, the recorder, and one
  fallback of the diagnostics. Before, they looked in the folder that Linux and macOS use, unless `HERMES_HOME` was set.
  The printed command now works in PowerShell too, and in a gateway with several profiles it names the profile of the
  chat. Restoring from the cloud still has the gap. Thanks to @Alberto7131.
