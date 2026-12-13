- Fix: On Windows, LCM-X now asks Hermes for its home folder everywhere at runtime (#3398). Before, some places
  looked in `~/.hermes`, which does not exist there unless `HERMES_HOME` is set. The command that `/lcm doctor` prints
  to switch on local embeddings now works in PowerShell too. Thanks to @Alberto7131.
