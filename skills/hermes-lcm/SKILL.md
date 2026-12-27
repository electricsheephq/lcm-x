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

- Configuration and activation: `references/configuration.md`
- Free Voyage AI setup: [Free cloud embeddings](references/configuration.md#free-cloud-embeddings-voyage-ai)
- Architecture and data ownership: `references/architecture.md`
- Diagnostics and safe operator workflow: `references/diagnostics.md`
- Recall tools and routing: `references/recall-tools.md`
- `/new`, session continuity, and `/lcm rotate`: `references/session-lifecycle.md`
- Canonical runtime recall policy: `references/recall-policy.md`

Working rules:

- Raw stored messages are authoritative; summaries are bounded recall cues. Compaction summarizes older turns; it does not by itself erase their original text.
- A cover note records a stretch of unsummarised messages. Before answering from that stretch, page through the note with `lcm_expand` or search with `lcm_grep`.
- Keep conversation recall apart from document indexing. A report saved to disk, an attachment path or a helper's summary does not show that the document's full text is stored or indexed; run the coverage checks below before saying it is.
- Prefer newer source-backed evidence when it conflicts with an older summary.
- Start with the narrowest useful scope and expand only when exact detail is needed.
- Do not infer exact commands, paths, timestamps, values, counts, or causal chains from summaries alone.
- Keep current-session, cross-conversation, and Hermes history outside `lcm.db` distinct.
- If a search answer has `incomplete`, part of the search was cut off: ask once more (`lcm_recent`: or for fewer days). If it is cut off again, tell the person what was not searched. Never report it as "nothing found".
- At the computer (command line, Desktop) `lcm_recent` brings the other local chats of the window in `other_chats`: use them for "what did we do yesterday?" in a new chat, and read one without content, or with cut content, with the call in `load_rest` if it has one. Never call such a day empty. Anywhere else it brings only the earlier sessions of the same conversation, so an empty day there says nothing about other chats.
- Do not treat open-cardinality results as complete without product-verifiable enumeration or coverage.
- Use `lcm_compile_evidence` when a historical answer needs several named facets, exact operands, conflict handling, or latest-state selection; treat its semantic proposal as untrusted until the product returns validated evidence.
- Keep default-off entity, assertion, query-view, adaptive-retrieval, and destructive operator paths default-off unless the user explicitly asks to enable them.

## Checking whether a report or document is covered

1. Tell apart the file itself, the parts of it a tool returned into the conversation, and any helper's summary of it. Reading part of a file does not store the whole file. A helper agent's work can sit in its own session, so search across sessions before saying something is absent.
2. Search a distinctive phrase from the document with `lcm_grep` (`mode="full_text"`), then open the hit with `lcm_expand`. A large tool output may be stored as a separate payload: to search its words, pass `content_scope="both"`. With `session_scope="all"` or `"session"` a search that finds no message of another chat holding all the words looks there by itself, for about half a second; `partial` says how many payloads it searched. In the current session it reads the first 512,000 bytes of each payload as stored, so escaped characters such as newlines and quotes leave less of the text inside that window; naming the session with `session_scope="session"` reads up to 16 MiB. Any `role`, `conversation_id`, `source` or time filter skips the payloads; when the result reports `externalized_results_omitted`, search again without those filters. Open another session's payload with `lcm_expand(externalized_ref=..., session_id=...)`. A hit on the file's path shows only that the path was mentioned.
3. Full-text and semantic coverage differ. For `mode="semantic"` or `"hybrid"`, read the result's `coverage`, `degraded_to_fts` and `note` fields. A `note` says that the session has no summaries yet: the hits are then full-text matches, although `degraded_to_fts` is false and `coverage` is full; `lcm_status` shows how far embeddings are behind. An empty semantic result does not show that the text is missing, even when it reports full coverage.
4. LCM-X stores conversations, not a document library. `lcm_grep` narrows by session, conversation, role and message time (`time_from`, `time_to`); it has no document type, project or report tags, so do not promise filters by them.
5. LCM-X does not index files on disk. To say whether a folder of documents is searchable, count the files themselves (by type and folder depth) and check whichever tool is meant to index them. Stored messages that mention a file do not mean its text is stored.
6. State the boundary plainly: conversation memory finds what entered its store. Talking about a separate document-indexing tool does not authorize installing it, giving it private data, paying for embeddings or changing the memory setup.
