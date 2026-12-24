- Fix: a stored summary is also put to use when the chat shows the same messages in another order or with another text than the store: a
  message that came in while the agent worked, a stopped tool call, a picture, or a reply that Hermes' own stop cut off. LCM-X now knows
  such messages by the id Hermes gives them. Before, a compaction that was stopped in such a chat made every later one end with
  `selected leaf chunk lacks raw store lineage` (#3802).
