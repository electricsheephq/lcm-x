# Embeddings setup — free and local options

Local semantic recall is **on by default**, using in-process `fastembed` and its
effective default model `BAAI/bge-small-en-v1.5` (384 dimensions). The configured
model stays empty: only FastEmbed supplies this built-in default. An explicit
`LCM_EMBEDDING_MODEL` wins with an explicit provider; a runtime model alone keeps
the historical missing-provider rejection and stays inert when enable is unset.
Non-local providers (including Ollama) require `LCM_EMBEDDINGS_ENABLED=true` and
their own explicit model, retaining their privacy and consent requirements.
For programmatic constructors, an omitted enable boolean never consents to cloud use.
Unrecognized enable values resolve OFF with a warning. A set-but-blank value also
resolves OFF, without a warning; leave the variable unset to keep the local default. The ignored config.yaml
key `lcm.embeddings_enabled` does not opt out; use `LCM_EMBEDDINGS_ENABLED=false`.
Set `LCM_EMBEDDINGS_ENABLED=false` to opt out: no provider load or model download,
and existing rows and vectors remain intact. Other providers are explicit options.

When local embeddings are enabled by the product default, hosts with at most
2 effective CPUs use full-text recall immediately, including summaries-only
requests. Recall reports `degraded=true`, reason `cpu_limited`, and the arms'
actual coverage; doctor explains the limit. Effective capacity respects affinity
and cgroup quotas (including ancestor limits and fractional CPUs), cached per
process. Background catch-up continues. An explicit `LCM_EMBEDDINGS_ENABLED`
value or programmatic config keeps control; explicit semantic `lcm_grep` is
unchanged. Doctor still checks provider availability and readiness; a
healthy CPU-limited host needs only an explicit opt-in if semantic recall is wanted.

## TL;DR

| Option | Cost | Signup | Install | Best for |
|---|---|---|---|---|
| Voyage AI | 200M free tokens per model for voyage-4-lite / voyage-4 / voyage-4-large / voyage-context-4, then paid usage | yes; check the dashboard for your current limits | none | best quality, zero local footprint |
| fastembed | $0 | no | Host-managed dependency companion (ONNX, no torch) | local default — no accounts, no daemon |
| Ollama | $0 | no | Ollama app/daemon | you already run Ollama |
| OpenAI-compatible | provider pricing | yes (per provider) | none | reuse an existing `/v1/embeddings` service (SiliconFlow, llama.cpp, vLLM) |

All providers feed the same store. Switching provider/model is one config change plus a backfill;
each full identity keeps its own vectors, so switching **back** to a
previously-registered provider reactivates its vectors with no re-backfill (see *Switching or
removing providers*).

## Option 1 — Voyage AI (free tier)

Every account gets **200M free tokens per model** for `voyage-4-lite` (recommended),
`voyage-4`, `voyage-4-large`, and `voyage-context-4` (used by the chunk corpus).
`voyage-3.5`, `voyage-3-large`, and `voyage-context-3` no longer include free tokens.
Allowances for other models (for example the code and domain models) are listed on
[pricing](https://docs.voyageai.com/docs/pricing) (checked 2026-10-27). Adding a payment method raises
[usage-tier rate limits](https://docs.voyageai.com/docs/rate-limits); the free tokens
still apply. Check the dashboard for your current limits.

At the [API keys dashboard](https://dashboard.voyageai.com/organization/api-keys),
choose "Create new secret key" and set `VOYAGE_API_KEY` in Hermes' environment
([key setup](https://docs.voyageai.com/docs/api-key-and-installation)). Set the
following environment variables and restart Hermes. The model line is required;
LCM-X has no default Voyage model.

```bash
export LCM_EMBEDDINGS_ENABLED=true
export LCM_EMBEDDING_PROVIDER=voyage
export LCM_EMBEDDING_MODEL=voyage-4-lite   # or voyage-4 / voyage-4-large
export VOYAGE_API_KEY=...
```

On the next session bind, the background worker registers the configured setup
and catches up on eligible summaries and message chunks using your key. Check
progress with `/lcm status` or `/lcm doctor`.
If chunk registration fails, summary embedding continues with a matching active
profile, and a failed summary batch pauses it until the next registration attempt.

Known cloud providers receive unfiltered embedding documents, queries, and
rerank inputs by default under the `privacy:off` vector revision. Set
`LCM_EMBEDDING_PRIVACY_ENABLED=true` to opt in to experimental provider-input
filtering with `LCM_SENSITIVE_PATTERNS`. Changing the setting requires
re-embedding. `LCM_SENSITIVE_PATTERNS_ENABLED=true` separately enables
irreversible redaction on future durable ingest (unsupported; do not enable).

Notes: requests are batched under Voyage's caps — both the token budget and the 1000-item
per-request cap; over-length documents are skipped and reported, never silently truncated;
rate-limit responses are honored with bounded waits under one absolute per-operation deadline.
That deadline starts before document conversion/token counting and covers every split, retry, and
backoff, plus response decoding and validation. Automatic HTTP resend is deliberately narrower:
Voyage `429` is an authoritative rejection and may be retried within the remaining deadline, but a
timeout/network failure or `5xx` after transport starts may follow remote acceptance and is never
automatically resent. A deadline that expires after durable dispatch marking but before transport
is a typed `not started` outcome, so backfill can safely clear those exact rows. Individual
token-count calls run in bounded workers; an overrun returns at the deadline without dispatching a
later request (the timed-out worker may finish in the background while holding one of the fixed
worker slots).

## Option 2 — fastembed (local, no signup, recommended local default)

[fastembed](https://github.com/qdrant/fastembed) runs ONNX models on CPU with no PyTorch and no
external service. The host installs its Python package through the stable companion plugin.

```bash
hermes plugins install electricsheephq/lcm-x/companions/hermes-lcm-x-local-embeddings --ref 5f3848c49456db48bdbf11ed42cace5d9d9823cf --enable
```

For a named profile, write `hermes -p` and its name. Accept the host's question about the Python package (about
40 to 55 MB to download), then restart Hermes. The model (67 MB) follows by itself. No `LCM_*` setting is needed. To
check, have the agent call `lcm_doctor`, or type `/lcm doctor` in Hermes' terminal or
desktop app.

If your agent or a script runs the command, Hermes can't ask. It then installs the plugin but leaves it switched off,
and says so. Run this as well, for the same profile (`hermes -p` and its name, if it is a named one), then restart
Hermes:

```bash
hermes plugins enable hermes-lcm-x-local-embeddings
```

The commit is fixed: this folder rarely changes, so the same command fits every LCM-X release that names it. While
the package is missing, `lcm_doctor` prints the command for your profile. The agent's first `lcm_recall` answer
in a store carries it too, so that the agent can tell you once; not after a search written mostly in non-Latin letters
(unless you named another model), and not on a machine with 2 or fewer processors, where search by meaning needs an explicit opt-in first.

The model understands English only. In our test with 30 questions in other words than the message, search by meaning
found 18 in English, 7 in Thai, and 0 to 2 in German, French, Spanish, Portuguese, Russian, Arabic, Chinese, Japanese
and Korean.

An existing history is worked through in the background after the first restart. On a small machine (2 virtual
processors) that ran at 1 to 2.3 messages a second and used about half of one processor, so 100,000 messages would take
roughly 12 to 27 hours. The newest messages come first, and `lcm_recall` finds them by meaning as soon as a pass has
noted how far the finished part reaches; word search finds the others meanwhile. While more than 200 messages are missing, each answer begins with how far
the index has got:
`"indexed": "search by meaning covers 12,400 of 50,000 messages so far"`.

Model preparation runs the warmup path automatically in the background; it may
download an uncached model there, never during a query or on the turn path.
Catch-up then embeds existing history in bounded background batches. An offline
cold start uses full text, with bounded preparation retries; preparation can
complete after connectivity returns. A missing/disabled companion and an uncached
or loading model keep `lcm_recall` on full text, with `degraded=true`, a precise
reason and actual coverage. An incomplete index is used together with full text,
also with `degraded=true` and the reason; only a summaries-only request keeps to
full text until the index of the summaries is complete. Three other cases keep a question
on full text during the build: `LCM_EMBED_CONTENT_POLICY=full`, which proves no finished part; a
question for which counting the finished part fails or takes too long; and a vector that somebody
deleted, until an indexing pass has checked the finished part anew. Full-text coverage of `none` is not a successful fallback.
`lcm_doctor` reports preparing, unavailable (with the remedy), or model ready
with separate summary coverage and chunk coverage/backlog. Model ready does not
mean index ready. Manual `/lcm embed warmup` and `/lcm embed backfill --apply`
remain operator tools, rather than prerequisites for the default local path. All `/lcm embed` commands
on this page are locked until you set `LCM_ENABLE_SLASH_COMMAND=1` and restart Hermes.
That unlocks every `/lcm` command, with full answers, for everybody who may type commands to the agent.
An existing cloud profile stays held when returning to the local default. Doctor
names its provider: restore that provider's settings with `LCM_EMBEDDINGS_ENABLED=true`,
or switch to the local model with `/lcm embed warmup`. Existing vectors stay intact.

To use another local model, set `LCM_EMBEDDING_PROVIDER=fastembed` and `LCM_EMBEDDING_MODEL`, then restart. The worker
prepares the model, registers it and indexes the store again in the background. Until that is complete, `lcm_recall`
finds the messages not yet done by their words only; `lcm_status` (`embeddings.local_index`) and, in Hermes' terminal or desktop app,
`/lcm status` (`embedding_local_index`) show how many are done, without numbers when counting would take too long. The former model's vectors are kept: going back computes only what is new. To go back to the
shipped model, name it (`BAAI/bge-small-en-v1.5`): a process that names no model never replaces the store's,
and `lcm_doctor` then names the settings that use it. A model
that cannot be loaded changes nothing in the store. If two processes on one store name different models, the one that
started later wins, and `lcm_recall` in the other finds messages by their words only until its restart.
Queries use the model's query-specific encoding (distinct from document encoding) so query/passage asymmetry is
preserved. When `LCM_EMBEDDINGS_ENABLED=false`, `warmup` is inert: it does not resolve a provider,
download a model, create embedding tables, or create the configured database.

FastEmbed uses one ONNX Runtime intra-op thread for `BAAI/bge-small-en-v1.5`
and two for other models; this is not a process CPU quota.
To load it from another cache, for example one shared, read-only
cache for several profiles, set fastembed's own `FASTEMBED_CACHE_PATH` (default: the user cache directory).
Pre-seed a read-only cache: `warmup` cannot download into it.

### ONNX Runtime usage reports

FastEmbed runs on Microsoft's ONNX Runtime. On macOS and Linux that library sends usage reports to Microsoft
by default from version 1.29.0: details of the computer, an install id, facts about the model, speed, and error
messages of the library. We found no message text in the reports we read (#3769). LCM-X sets
`ORT_DISABLE_TELEMETRY=1` when it loads, which stops them. To allow the reports, set `ORT_DISABLE_TELEMETRY=0`
yourself.

If another plugin loads ONNX Runtime before LCM-X, that comes too late, and the log says so. Set
`ORT_DISABLE_TELEMETRY=1` in the environment that starts Hermes instead.

On Windows the library can use the reporting built into Windows, which the variable does not control. There
LCM-X calls the library's own off switch right after loading it, so a first start-up event can still be recorded.

FastEmbed 0.10.0 and newer also switch the reports off.

### Install consent, updates and recovery

`scripts/install.sh` links LCM-X core and its skill as before, enables the core
through the host's enable verb, then runs the companion install command above.
It passes the selected profile through `-p` to every host command with `HERMES_HOME`
set to the install root: a named profile targets `root/profiles/<name>`, and
with a root-shaped home, unset or `default` targets the root even with a sticky active profile. The installer
requires canonical lowercase, unpadded ASCII profile names and
refuses other spellings before links or host calls (use `default` for `Default`
and `work` for padded `Work`). Printed
retry/enable commands retain that root and profile. A separate older copy prevents
automatic core enablement until the printed migration is completed. Optional
companion failure preserves successful core installation and full-text recall;
for a non-Git archive, it prints the command with the fixed commit above. Context-engine selection remains manual.
A profile-shaped `HERMES_HOME=<root>/profiles/<name>` selects that profile; a conflicting `HERMES_PROFILE` is refused before links.
The installer never links the companion or runs pip. The qualified host
pins require a repository subdirectory identifier rather than a local directory;
`--ref` pins it to the installer's checkout commit. Everybody else, catalog users included, runs the companion
command above as printed.

On hosts with the shared plugin manager, the native install owns the questions.
Noninteractive installation or a decline leaves the companion installed but
**disabled**. LCM-X stays enabled and full-text recall stays available. To consent
later, run the host's printed command:

```bash
HERMES_HOME=<root> hermes -p <profile> plugins enable hermes-lcm-x-local-embeddings
```

The CI host pins for dependency qualification are Hermes v1.0.3, v1.0.5, v1.0.7, v1.0.8, v1.1.0, v1.1.2
and the pinned upstream main. All have the shared plugin manager, so the
questions and the printed command above apply to each. An older Hermes with
the legacy dependency installer (for LCM-X v0.32.x, the last release line that
supports it) asks no separate dependency-consent question on enable, and its first session may need a restart before fastembed
becomes available. Restart Hermes after enable, then have the agent call `lcm_doctor` to check
provider health. Use the root and profile
printed by the installer (`default` for the root profile); a profile-shaped home
is normalized to its root and profile. Doctor names the same enable command when
the companion is disabled, and the install command when it is missing. No model download is part of companion installation;
local model preparation and catch-up start automatically in the running plugin.

The companion is a normal host-managed plugin: use host verbs to enable, disable
or uninstall it. A pinned install does not move with `hermes plugins update`.
To deliberately replace an existing host-managed companion, use:

```bash
hermes plugins install electricsheephq/lcm-x/companions/hermes-lcm-x-local-embeddings --force --ref 5f3848c49456db48bdbf11ed42cace5d9d9823cf --enable
```

The installer prints this command, with the commit of its own checkout, instead of forcing replacement. These host
pins reject external symlinks before processing `--force`. If an earlier install
linked the companion, move only that link aside by hand, preserve its target,
then run the original install command without `--force`. The installer preserves
the link and prints this prerequisite and the pinned host command. Keep the
companion selected across host updates: the host records its dependency, while
ordinary LCM-X version updates leave the stable carrier manifest unchanged.
Disabling or uninstalling the carrier may remove fastembed on the next sync.

### Source checkouts: check optional host extras after enabling the companion

A Hermes source checkout installed outside the host installer may have no recorded
extras. Enabling the companion can build a new plugin generation environment that
drops extras such as `acp`: LCM-X still loads, but an ACP editor transport can fail
to start with an import error. After enabling, check each extra you use with the
Python interpreter from the plugin generation reported by Hermes, for example:

```bash
<plugin-python> -c 'import acp'
```

If it is missing, read the `acp` optional dependency in **that Hermes checkout's**
`pyproject.toml` and install its exact pinned requirement into that same environment:

```bash
uv pip install --python <plugin-python> '<host-pinned-acp-requirement>'
```

Replace both placeholders with the active generation's interpreter and the host's
requirement. `hermes pm install --extra acp` can refuse before environment sync on
these checkouts when the tool closure is absent. Recheck the import, then restart
Hermes and retry ACP. A later generation sync can drop a manual install again.

If fastembed is missing after an update, install or enable the companion, restart
Hermes and have the agent call `lcm_doctor`; background preparation and catch-up fill the gap. The
store and existing vectors are preserved while recall degrades to full text.
As a last resort on an unmanaged host, `pip install -r requirements-semantic.txt`
installs into its active environment; manual installs can be dropped on update.

## Option 3 — Ollama (trusted local daemon)

If you already run [Ollama](https://ollama.com), use its embeddings endpoint:

```bash
ollama pull nomic-embed-text        # 768-dim; mxbai-embed-large and bge-m3 also work
export LCM_EMBEDDINGS_ENABLED=true
export LCM_EMBEDDING_PROVIDER=ollama
export LCM_EMBEDDING_MODEL=nomic-embed-text
export LCM_EMBEDDING_QUERY_PREFIX="search_query: "
export LCM_EMBEDDING_DOCUMENT_PREFIX="search_document: "
export LCM_ENABLE_SLASH_COMMAND=1   # unlocks every /lcm command, for everybody who may type commands
# LCM_OLLAMA_BASE_URL defaults to http://127.0.0.1:11434
/lcm embed warmup && /lcm embed backfill --apply
```

If Ollama listens only on IPv6, set `LCM_OLLAMA_BASE_URL=http://[::1]:11434` or use `http://localhost:11434` as its value.

Prefixes are raw strings; quote them to preserve the trailing space. Empty defaults leave
requests and vector identities unchanged. Only Ollama and OpenAI-compatible providers use them.
[Contributor dhaern's measurements](https://github.com/electricsheephq/lcm-x/issues/1118#issuecomment-6358033279) on two public BEIR sets
found model-card prefixes raised EmbeddingGemma 2 nDCG@10 by about 6% and pixie-rune-8k by under 3%; these are not LCM-X history numbers.

The contributor reported that `embeddinggemma-2:270m` with Ollama's default batch size rejected inputs over about 2,000 tokens
with HTTP 413 even with `num_ctx` 8192; raising `num_batch` to 8192 as well worked. LCM-X does not send Ollama `options`.
Setting both on a derived model with Modelfile `PARAMETER` entries works; the contributor verified it on Ollama 0.40.13
([#1118](https://github.com/electricsheephq/lcm-x/issues/1118#issuecomment-6550418215)):

```text
FROM embeddinggemma-2:270m
PARAMETER num_ctx 8192
PARAMETER num_batch 8192
```

```bash
ollama create embeddinggemma-2-8k -f Modelfile
```

Then set `LCM_EMBEDDING_MODEL=embeddinggemma-2-8k`.

Ollama requests set `truncate: false`, so an input that exceeds the model's context fails loudly
rather than being silently truncated to a misleading embedding. As with Voyage, an Ollama
timeout/network failure after transport starts is acceptance-ambiguous and is not automatically
resent.

The shipped Ollama provider assumes the configured endpoint is trusted and does
not apply the cloud privacy gates for sensitive patterns or raw-text consent. Keep
`LCM_OLLAMA_BASE_URL` on a verified local/loopback service. A forwarded,
container-network, private-network, or remote Ollama endpoint may send text off
the machine; endpoint-aware locality remains #337.

Bulk document embedding uses `LCM_EMBEDDING_BACKFILL_TIMEOUT_S` as its
per-provider-operation deadline (120 seconds by default) for Voyage, Ollama,
and fastembed. This is intentionally separate from the latency-sensitive
`LCM_EMBEDDING_QUERY_TIMEOUT_S` (3 seconds by default), so a normal document
batch or local model load is not aborted by the interactive query policy. The
optional `LCM_EMBEDDING_BACKFILL_BUDGET_S` still caps the whole apply run
between batches (`0`, the default, means no whole-run cap); the lease and
post-call ownership CAS remain authoritative independently of both timeouts.

## Option 4 — OpenAI-compatible API (reuse an existing embeddings service)

If you already run any OpenAI-format `/v1/embeddings` endpoint — SiliconFlow,
llama.cpp server, vLLM, or a local embedding model on a workstation — point
LCM at it instead of running a second embedding stack:

```bash
export LCM_EMBEDDINGS_ENABLED=true
export LCM_EMBEDDING_PROVIDER=openai-compatible
export LCM_EMBEDDING_MODEL=BAAI/bge-m3     # any model id your endpoint serves
export LCM_EMBEDDING_BASE_URL=https://api.siliconflow.cn/v1
export LCM_EMBEDDING_API_KEY=sk-...        # falls back to SILICONFLOW_API_KEY
```

Restart Hermes to register the setup and index eligible history in the background.

`LCM_EMBEDDING_BASE_URL` is the API root (a trailing slash is stripped) and
`/embeddings` is appended. The request body is the standard OpenAI shape —
`{"model": ..., "input": [...]}` with a `Bearer` authorization header — so any
compatible server works, including local llama.cpp/vLLM instances that cost
nothing per call. For an asymmetric model such as `nomic-embed-text`, set `LCM_EMBEDDING_QUERY_PREFIX="search_query: "`
and `LCM_EMBEDDING_DOCUMENT_PREFIX="search_document: "` to its model-card values.
Both HTTP providers send the complete prefixed input after any cloud privacy transform;
server size errors follow the existing error path, without silent truncation or a vector write
for the rejected item. There is no new client-side input limit.

The same deadline, spend-guard, and identity rules apply as for the other
remote providers: `LCM_EMBEDDING_QUERY_TIMEOUT_S` bounds interactive queries,
`LCM_EMBEDDING_BACKFILL_TIMEOUT_S` bounds each backfill batch, and vectors are
stored under the full `(provider, model, ...)` identity so switching back to
this provider reactivates existing vectors without re-backfilling.

## What you get

`lcm_grep` gains two modes on top of the existing ones:

- `semantic` — paraphrase-tolerant vector search; local providers make this $0
- `hybrid` — keyword ∪ semantic, fused with reciprocal-rank fusion (RRF); the best
  "have we discussed X?" mode. (Fusion is RRF only — there is no external reranker.)

Semantic and hybrid requests use one absolute deadline beginning at `lcm_grep` entry. It includes
provider resolution, query embedding, optional NumPy import, bounded KNN, result hydration, any FTS
fallback, both hybrid arms, and fusion. A semantic failure can degrade to full-text with
`degraded_to_fts`; a session without any summary yet gives full-text hits with a `note` instead. The fallback uses separate read-only SQLite connections with progress
interruption. If hybrid already computed FTS results before its semantic arm times out, it may
return that existing payload without starting new I/O. If no usable result exists when time runs
out, the request returns an explicit `timeout` error and starts no later fallback/arm. Provider
authentication errors also remain operator-visible instead of degrading. Explicit `full_text`
mode itself is unchanged and byte-for-byte identical to prior behavior.

Role, time, conversation, and broader-session filters degrade to raw FTS before provider work,
because summaries cannot prove those raw-message dimensions. Source is different: SQL first selects
a bounded candidate window, then verifies descendant source lineage inside that window. The lineage
walk is itself capped; a missing legacy `source` column or an over-budget lineage graph fails closed
with `unverifiable_provenance`, so it never becomes an allow-all. A source-filtered semantic result
therefore reports bounded coverage rather than claiming universal pre-bound source coverage.

## New content is embedded automatically

With embeddings enabled and a registered profile (automatic for FastEmbed and
configured cloud providers, or explicit `/lcm embed warmup` for other providers), LCM-X
embeds new content in the background: after each leaf summary is published (condensed summaries
are not embedding targets, as with `/lcm embed backfill`),
once when a session binds, and with FastEmbed or cloud catch-up also after a turn that stored new
messages. Each pass handles at most one backfill batch per corpus, runs off the
turn path, and uses the same lease, privacy policy, operation budget and provider timeout as
`/lcm embed backfill`. If a manual backfill or another process holds the lease, the pass skips;
the next pass picks up whatever is still unembedded. A manual backfill started while a pass runs
is refused until the pass ends, as with two manual runs.

- **Summaries** are embedded with any provider. With a cloud provider this means new summaries
  are sent to it automatically, one bounded batch per pass, without a manual backfill.
- **Message chunks** are embedded automatically with FastEmbed, loopback Ollama
  (`localhost`, `127.0.0.0/8`, `::1`), and configured cloud providers. Set
  `LCM_EMBEDDING_AUTO_CATCHUP_ENABLED=false` to keep manual cloud registration and
  chunk indexing, with one summary pass per trigger after warmup. Remote Ollama chunk embedding
  stays operator-initiated. Manual cloud chunk backfill requires `--confirm-raw-text`
  for each invocation.
- **FastEmbed** also works on a turn's new messages right after the turn, in the background; the turn does not wait.
  So another open chat can find them by meaning a moment later, not only after the next session start or compaction.
  This needs a loaded model and `LCM_EMBEDDING_AUTO_CATCHUP_ENABLED=true` (the default). It is left out where recall
  does not search by meaning either: with two CPUs or fewer at default settings. While a pass still has rows left,
  recall finds just those by their words only.
- **Cloud catch-up** also starts when a turn stores new messages and continues in bounded passes on the
  embedding worker. Passes prioritize new messages before scanning older history. Catch-up
  stops after a whole-run error or repeated lack of progress. If a pass sends a request,
  writes no vectors, and ends without HTTP 429, automatic summary and chunk
  maintenance for that database pauses for 600 seconds in the current process
  while cloud catch-up is active.
  After an authentication error (HTTP 401 or 403) that starts a hold, the next trigger
  after the hold can retry pending work.
  A corpus that sends a request and writes no vectors while the other corpus makes progress pauses alone
  for 600 seconds, unless the pass ended in a whole-run error (an authentication error, for example), was
  refused or found the lease held, or lost its lease or its embedding identity: catch-up then stops and
  no per-corpus pause starts. Rate
  limits use the provider's `Retry-After` (60 seconds by default, capped at 3,600) to schedule a delayed
  retry. If the delayed pass also ends in HTTP 429 without progress, both corpora
  are held for the latest retry delay.
- If the provider is unavailable (for example fastembed is not installed), the pass is skipped and
  counted; the first skip in a process logs a `WARNING`, later ones log at `DEBUG`.

`/lcm status` shows `embedding_backlog_summaries`, `embedding_backlog_chunks` (what the automatic passes
still have ahead of them, counted over at most 2,000 messages and shown as `N+` beyond that; a chunk the
passes skipped inside the embedded range is not counted, and a dry run of
`/lcm embed backfill --corpus chunks` gives the exact total), the time and outcome
of the last incremental pass (`embedding_incremental_last_pass`) and the process's skipped-pass
count (`embedding_incremental_failures`). While automatic passes hold chunks after a rejected request,
`embedding_held_chunks` adds how many, when the first is tried again, and the manual command that skips
the wait. The holds live in the memory of the process that runs the passes: a status read from another
process, or after a restart, does not show them. `/lcm embed backfill --apply` is still the way to embed
an existing history in one go. When the regular backlog drains or stops making progress,
active cloud catch-up retries uncertain rows in successive bounded passes while each
retry pass writes vectors. A retry pass that writes none delays automatic uncertain retries
for 3,600 seconds in the same process. A row definitively rejected with HTTP 400 waits
3,600 seconds before the same process can send it again. When cloud catch-up is inactive
or the provider is remote Ollama, uncertain rows are resent only by `--retry-uncertain`,
and only a manual chunk backfill clears the append marker.

A failed batch of the local model is sent again text by text. If a text fails alone in two passes in a row
and the model still encodes a neutral text of about the same length each time, `/lcm status` counts the text as `not indexable`, and
automatic passes leave it out.
It gets no vector, so only its words find it. A timeout never sets a text aside. Run
`/lcm embed backfill --corpus chunks --apply --retry-uncertain` to send such texts again.

## Performance & footprint

- NumPy remains optional. When available, it enables vectorized search and the
  float32 chunk-loader fast path; the import guard and pure-Python fallback remain.
  Install it in the Python environment that actually runs Hermes: for a user-managed
  environment, `python -m pip install numpy`; for a managed build, use that host's
  supported dependency-installation mechanism rather than modifying a generated venv.
  Restart long-lived hosts after changing their dependency environment.
- Float32 chunk matrices are loaded directly from their little-endian BLOBs,
  avoiding a round trip through Python float objects. Joining the BLOBs still
  copies bytes; this is not an end-to-end zero-copy pipeline. Int8 decoding,
  stored vector identities, and search coverage are unchanged.
- Reproduce the loader comparison without a profile or provider call with
  `python benchmarks/benchmark_float32_chunk_loader.py --count 2000 --dim 384`.
  The synthetic benchmark checks exact IDs, matrix values and dot-product scores;
  timings are host-dependent and are not asserted by tests.
- Metadata/id resolution uses a temp-table join rather than a giant `IN (...)` list, so it scales
  past the SQLite host-parameter limit that previously failed near ~32k ids (validated to 40k).
- Without numpy, search scans the most recent `LCM_EMBEDDING_BOUNDED_SCAN_ROWS` vectors (default
  2,000) and reports `coverage: bounded`. The candidate enumeration is bounded at the SQL layer
  (`ORDER BY` recency `+ LIMIT`), so a large corpus never materializes every id in host memory.
- With numpy, the cache is still only for that bounded candidate set and is keyed by canonical
  identity, transactional `data_version`, and candidate ids; it is not a corpus-sized matrix.

## Switching or removing providers

A prefix change (including removal) uses a new identity. For a configured cloud
provider with automatic catch-up enabled, restart Hermes to register it and catch
up. For Ollama or with cloud catch-up off, restart Hermes, then run `/lcm embed
warmup` and `/lcm embed backfill --apply` with corpus and consent options as needed.
Provider caches keep their existing provider/model keys.

Prefixed profiles use distinct `summary+prefix` / `chunk+prefix` tasks as well as the
revision digest. v0.28.1 cannot select these profiles or write into them on rollback;
it uses an existing unprefixed corpus or falls back to full text. Empty prefixes keep
the original requests, tasks and identity hashes.

If you tested prefixes on v0.29.0-rc1, restart on the updated build and run
`/lcm embed warmup`, then `/lcm embed backfill --apply`. Warmup retires rc1's
revision-only profiles, even if you have since removed the prefixes. Their derived
vectors are retained but never reused: an earlier rollback may have mixed them with
unprefixed vectors. Backfill rebuilds the selected corpus from the unchanged source
rows. For chunks, also run `/lcm embed backfill --apply --corpus chunks --confirm-raw-text`
with your existing chunk policy. No raw messages or summary DAG nodes are migrated.

For a configured cloud provider, restart Hermes after changing the provider or
model. The worker registers the new identity and catches up automatically. If only
`LCM_EMBEDDING_STORE_DIM` changes, run `/lcm embed warmup` to register the new width.
With automatic catch-up off, run `/lcm embed warmup` and `/lcm embed backfill --apply`
to switch profiles and index history. Every vector is published under the exact identity that produced it
— the identity is captured at provider-resolution time and carried through the write, so switching
the active provider A→B mid-backfill can never rebind an A-vector onto B. If A becomes inactive
after its request was accepted but before publication, the exact A request is atomically moved to
`uncertain`, the still-owned backfill lease is released, and the run stops before another dispatch.
Because each identity
`(provider, model, revision, dim, dtype, byteorder, task)` owns its own vectors, switching **back**
to a previously registered identity reuses its existing vectors and embeds only
eligible rows added or missed since the previous run. The stored representation is currently restricted to `float32` / `little` / `summary`;
unsupported identity variants are rejected rather than normalized onto another profile.

Backfill records each actual remote dispatch durably. Every accepted sub-batch is published
immediately under the captured identity and current lease CAS. If remote acceptance is ambiguous or
local publication fails after acceptance, those rows become `uncertain` and normal discovery will
not bill them again. Recovery is deliberately operator-authorized:

```bash
/lcm embed backfill --apply --retry-uncertain --limit 32
```

The authorization is bound to the exact oldest uncertain rows selected by that invocation, up to
`--limit`; the risky recovery run does not mix in ordinary pending rows. Their durable uncertainty
markers are not cleared before discovery or dispatch, and any row not successfully published
(including a skipped row, definitive rejection, budget stop, or lease loss) remains `uncertain` for
another explicit decision. The command reports the uncertain count and warning because retrying may
rebill. Disable everything with `LCM_EMBEDDINGS_ENABLED=false` — data stays, behavior reverts to
FTS-only instantly.

## The chunk corpus — source-derived text, privacy transform, and consent gate

`/lcm embed backfill` has two corpora, selected with `--corpus`:

- `summary` (default) — embeds the generated **summaries** of your history.
- `chunks` — embeds provider input derived from **raw, verbatim message text**, chunked by `--policy`
  (`conversational` | `heads` | `full`), for verbatim/chunk-KNN recall.
  `conversational` (the default) embeds every non-empty user and assistant turn, however short; `heads` adds the
  head and error chunks of tool results; `full` embeds every role.
- `both` — runs the summary backfill, then the chunk backfill, in one command.

For Voyage contextualized chunk embeddings, each document (one list of chunks) has a limit
of 32,000 tokens. A long message is sent as several documents in chunk order. Each request
can contain up to 1,000 documents, 120,000 total tokens, and 16,000 total chunks.

When a Voyage contextualized, OpenAI-compatible or Ollama endpoint rejects a chunk request with
HTTP 400 (for example, one chunk is over the model's input limit; OpenAI-compatible and Ollama
requests are also split on HTTP 413), the chunk backfill sends the request again in halves, so the
other chunks of the request still get their vectors. A chunk left without a vector is never
truncated or marked embedded:

- A chunk the endpoint rejects on its own counts as `failed`. Automatic passes hold it for an
  hour before trying it again; a manual run tries it again on the next run.
- A batch costs at most `4 * (ceil(log2(n)) + 1)` rejected requests (24 for 32 chunks). When an
  OpenAI-compatible or Ollama batch runs out, the chunks still unresolved, sent or not, also
  count as `failed`: automatic passes hold them for an hour, and a manual run leaves them as
  uncertain remote acceptance (retry them with `--apply --retry-uncertain`), as a rejected
  request without the split does.
- When the backfill is asked to stop between two of these requests, the chunks not yet sent
  again are released without counting as `failed`; the next run picks them up.

The distinction matters for privacy. The summary corpus starts from model-generated summaries; the
chunk corpus starts from raw message bytes, including tool-result output and error/traceback content.
Known cloud providers receive unfiltered chunk text by default under the
`privacy:off` revision. Set `LCM_EMBEDDING_PRIVACY_ENABLED=true` to opt in to the
experimental filter, which applies configured patterns to the provider input
and rejects residual matches before transport. Both modes read from the same
durable history.

Because of this, `--corpus chunks --apply` and `--corpus both --apply` **refuse** on a cloud provider
unless you pass an explicit acknowledgment:

```bash
/lcm embed backfill --corpus chunks --apply --confirm-raw-text
```

FastEmbed is in-process, so the gate is waived. Ollama is also exempt in the
current implementation; that is safe only when its configured endpoint is a
verified trusted local/loopback service (#337). Dry runs (no `--apply`) never
send anything and never require the flag.

> **Provider-input boundary.** Durable history is never retro-redacted. The cloud embedding transform
> applies only to outbound provider input, uses pattern-only placeholders, and binds its policy to the
> vector identity. Prefer a local provider for the chunk corpus when broader source content should not
> leave the machine even after configured detector matches are removed.

### Request fill for manual chunk backfill

`LCM_EMBEDDING_REQUEST_FILL` defaults to `0` (off). For manual chunk backfill
with `--apply`, a value such as `0.5` groups whole messages into batches that
target half of Voyage's request token and input limits. This applies to both
Voyage embedding endpoints. Other providers ignore the setting. The run can
exceed `--limit` by the remaining chunks of the last selected message.
A dry run selects whole messages the same way. The two differ when an
interrupted run left rows claimed: `--apply` recovers those first, and a dry
run leaves them out. With fill on, the `--apply` report adds `outer_batches`,
the number of outer batches the run built, including default-sized ones after
a fallback and, when a run stops early (its time budget, a shutdown or a lost
lease), one batch that was built and not sent; `estimated_batches` keeps the
default request estimate. A run with
`--retry-uncertain` does not use fill: it sends default batches, and its report
has no `outer_batches`.
If Voyage rate-limits a filled request, the run uses default-sized batches for
the unpublished documents from the refused batch, followed by the remaining
selected documents. The report shows `request_fill_backed_off: rate_limit`
and, for a positive `Retry-After` of at most 86,400 seconds, `retry_after_s`
rounded up to whole seconds. The next run starts with fill enabled again.
The same fallback follows an HTTP 400 on a filled request containing multiple documents when the endpoint does not split and retry it.
The setting is meant to raise request size, so a fill value that produces
requests smaller than the default batch size makes fallback batches larger
than the refused request.
