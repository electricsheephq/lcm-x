Installs with cloud embeddings enabled and a configured model and key start embedding eligible history without warmup. A store with only a summary profile also gets a chunk profile, so the cloud provider automatically embeds raw message text.

Changing the model, a supported prefix, the privacy revision, or the storage dtype registers the new setup and re-embeds the store on your configured key. If stored profiles carry an older privacy revision that differs from your current settings, including settings that resolve to `privacy:off`, upgrading re-embeds both summaries and chunks. Previously, that upgrade re-embedded only summaries.

A dimension-only change still requires `/lcm embed warmup`. Set `LCM_EMBEDDING_AUTO_CATCHUP_ENABLED=false` to keep manual cloud registration and chunk indexing.
