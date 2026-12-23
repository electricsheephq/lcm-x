- Changed: when a summary model's reply is cut off at the length limit and rejected, the log now says so by name
  (`fault=cut_at_limit`, with the parser's own reason beside it as `parser=<code>`). Before, it named only what the cut text
  lacked, such as `no_hint`. The operator guide says what to do when it returns often (#3752).
