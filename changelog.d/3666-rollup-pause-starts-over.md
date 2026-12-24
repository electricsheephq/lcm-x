- Fix: after a pause, day, week and month summaries have room for both of their requests again (with a threshold of 2 or
  more, the default). Before, two failures in a row (a short outage, or one week that fails twice) left every later day
  with only the first request, so a model that writes a day only with the second, shorter one wrote none until the agent
  was started again (#3666).
