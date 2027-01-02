- Fix: with the local embedding model, one text it cannot encode no longer keeps the up to 31 texts sent with it out
  of search by meaning. A failed batch is sent again text by text. A text that fails alone twice in a row while the model
  encodes another text of its length is set aside, `/lcm status` counts it as `not indexable`, and the catch-up can
  finish. (#3938)
