- Fix: when several summaries are merged into one, the request to the model now says how many there are and asks for every one of them. Before,
  some merged summaries told only the first and the agent didn't know that there was more. Merged summaries get somewhat longer. Prompt version
  `2` keeps its own words, and summaries that already exist stay as they are (#3982).
