- Changed: with background preparation, merge preparation and a depth target, a typed `/compress` without a topic uses
  the summaries that are ready, also below the threshold. Below the usual low line it asks the model only if they cover
  less than its one call would, and below the threshold for at most one merge, once the summaries take more than twice
  their target. So more small summaries can stay in the prompt than before (#3439).
