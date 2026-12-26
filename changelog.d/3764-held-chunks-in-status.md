- New: while automatic embedding passes hold chunks after a rejected request, `/lcm status` (`embedding_held_chunks`)
  and `lcm_status` (`embeddings.held_chunks`) say how many, when the first is tried again, and which manual command
  skips the wait. With nothing held, the output is unchanged (#3764).
