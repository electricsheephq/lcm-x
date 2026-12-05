---
name: hermes-lcm
description: Use, configure, diagnose, and retrieve exact evidence with LCM-X (plugin hermes-lcm-x, context engine lcm-x).
---

# LCM-X

Use this skill when a task concerns LCM-X setup, operation, compaction,
diagnostics, session behavior, or recall from compacted and cross-conversation
history. The plugin is `hermes-lcm-x` (formerly `hermes-lcm`); this skill keeps the name `hermes-lcm`.

Start here:

1. Confirm that the `hermes-lcm-x` plugin is enabled and `context.engine` is `lcm-x` (legacy `lcm` works with a deprecation warning; see `lcm_doctor` `identity_migration`).
2. For exact historical claims, use the recall workflow instead of trusting a compacted summary.
3. Use `lcm_status`, `lcm_inspect`, and `lcm_doctor` before changing configuration or attempting repair.
4. Treat slash-command apply paths as mutations: preview first, keep backups, and require the user's authorization.
5. Load the relevant reference rather than guessing arguments or lifecycle semantics.

Reference map:

- Configuration, activation, and installation (both installers): `references/configuration.md`
- Contributing a change upstream: `references/upstream-contribution.md`
- Free Voyage AI setup: [Free cloud embeddings](references/configuration.md#free-cloud-embeddings-voyage-ai)
- Architecture and data ownership: `references/architecture.md`
- Diagnostics and safe operator workflow: `references/diagnostics.md`
- Recall tools and routing: `references/recall-tools.md`
- `/new`, session continuity, and `/lcm rotate`: `references/session-lifecycle.md`
- Canonical runtime recall policy: `references/recall-policy.md`

Working rules:

- Raw stored messages are authoritative; summaries are bounded recall cues.
- Prefer newer source-backed evidence when it conflicts with an older summary.
- Start with the narrowest useful scope and expand only when exact detail is needed.
- Do not infer exact commands, paths, timestamps, values, counts, or causal chains from summaries alone.
- Keep current-session, cross-conversation, and Hermes history outside `lcm.db` distinct.
- Do not treat open-cardinality results as complete without product-verifiable enumeration or coverage.
- Use `lcm_compile_evidence` when a historical answer needs several named facets, exact operands, conflict handling, or latest-state selection; treat its semantic proposal as untrusted until the product returns validated evidence.
- Keep default-off entity, assertion, query-view, adaptive-retrieval, and destructive operator paths default-off unless the user explicitly asks to enable them.
- A setting has three homes (env var, top-level `lcm:` in `config.yaml`, `compression.threshold`); a key in the wrong home is silently inert. `hermes config set lcm.<key>` warns that the key is unrecognized — that notice is expected for a plugin namespace, not a failure.
- Read the effective value from `lcm_status`, not from `config.yaml`: the engine resolves its config once at construction, so an edit applies only after a restart.
- Under `gateway.multiplex_profiles: true`, LCM-X reads the **launch** profile's config and database for every routed profile: it resolves the home from `os.environ["HERMES_HOME"]` (pinned at launch) instead of the per-turn override. Put LCM settings in the launch profile's `$HERMES_HOME/.env` — those are process-wide and do reach the plugin — and treat a per-profile `config.yaml` LCM key as inert. Confirm which profile is launch via `lcm_status.runtime_identity.hermes_home`; see `references/configuration.md`. **Upstream v0.28.1+ fixed this** (`_hermes_config_path()` now uses `get_hermes_home()`); on v0.26.0 and earlier the bug is live and the workaround above is required.
- Tune one setting per restart: apply it, restart, then verify in `lcm_status` and check DB health before changing the next. A tuning sweep gates the work downstream of it, so finish it rather than batching several changes and guessing which one moved the result.
- The summary model must be capable of producing structured output: a compaction that returns `stop_reason: summary_result_rejected` produces no leaf and no condensation, leaves a `no_progress` hold, and keeps `compression_count` at zero. Diagnose via `lcm_status.summary_route` (state, last_error_class, provider, model) and the auxiliary compression model in `config.yaml`. Fix the auxiliary model, not an LCM key.
- With `auxiliary.compression.provider: auto`, Hermes may resolve the compression model onto a **fallback-provider** model (e.g. the second entry of `fallback_providers`) instead of the main model. If that model returns its output as reasoning tokens rather than content, LCM gets empty output, every compaction rejects, and `survival_fit` silently amputates live context (`dropped_rows`, `projected=False`) with no summaries to replace it. Pin `auxiliary.compression.provider` and `auxiliary.compression.model` explicitly to a model verified to return content in non-streaming mode; never rely on `auto` for the compression slot.
- A model switch changes the window and the trigger together: `LCM_MODEL_THRESHOLDS` keys match substrings of the active route's name, and an unmatched route falls back to the global `lcm.context_threshold`. Switching from a 1M model (keyed at 0.40) to a 262k model (unkeyed, 0.75) drops the trigger by more than half. Read `lcm_status` after any model change.
