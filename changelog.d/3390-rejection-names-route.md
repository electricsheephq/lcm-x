- Changed: when LCM-X refuses a summary, the log line now also names the provider and model that Hermes reports for that
  call, as `route=<provider>/<model>` after `model=...`. Before, a profile without its own summary model showed only
  `model=<default>` or `<task-default>`. Where Hermes reports nothing, the lines stay as they were (#3390).
