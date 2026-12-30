![LCM-X](docs/media/banner.png)

Lossless memory for Hermes Agent: every turn kept in a local store, not compacted away, and searchable by your agent.
[Watch the demo](https://x.com/ElectricSheepIO/status/2119777119873925155)

https://github.com/user-attachments/assets/c215bf7f-e8c8-428f-9510-ba1da3571f53

[![CI](https://github.com/electricsheephq/lcm-x/actions/workflows/ci.yml/badge.svg)](https://github.com/electricsheephq/lcm-x/actions/workflows/ci.yml)
[![Latest release](https://img.shields.io/github/v/release/electricsheephq/lcm-x)](https://github.com/electricsheephq/lcm-x/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Hermes >= 1.0.3](https://img.shields.io/badge/Hermes-%3E%3D1.0.3-blue)](plugin.yaml)

## Install

```bash
hermes plugins install hermes-lcm-x --enable
hermes config set context.engine lcm-x
```

This installs the version the Hermes catalog currently pins, which can trail the [latest release](https://github.com/electricsheephq/lcm-x/releases/latest) by a few days (see [catalog payload](docs/operations/catalog-payload.md)).
The default local setup needs no API key; optional cloud embeddings and Voyage reranking use configured provider keys (see [embeddings setup](docs/embeddings-setup.md)).
The first line installs and enables the plugin; the second selects it as the context engine (both checked on a clean Hermes 0.23.0 home). Restart Hermes afterwards.

### Activate it

The plugin has two names:

- plugin manifest name: `hermes-lcm-x`
- runtime context engine name: `lcm-x`

Both must be configured. The two commands above do this. If the plugin is installed but not active, run:

```bash
hermes plugins enable hermes-lcm-x
hermes config set context.engine lcm-x
```

If you edit Hermes' `config.yaml` by hand instead, add `- hermes-lcm-x` to the
`enabled:` list inside the `plugins:` block, and set `engine: lcm-x` inside the
`context:` block. Add a block or list only if the file has none: with the same
name twice, Hermes can't read the file and goes on with its last good settings,
or with its defaults if it has none.

Restart Hermes after changing plugin or context-engine config.

### Claude Code

For Claude Code, use LCM-X for Claude Code, which we recommend for every Claude Code user on macOS
and Linux. It captures your Claude Code sessions into their own local, lossless store and gives the
agent the same five recall tools. Download the asset from the newest
release titled
[LCM-X for Claude Code](https://github.com/electricsheephq/lcm-x/releases?q=%22LCM-X+for+Claude+Code%22&expanded=true)
(these releases are never marked Latest, which stays with the Hermes plugin), unpack it, and start Claude Code
with `claude --plugin-dir <unpacked folder>`; the steps are in the release notes and in
[its README](adapters/claude-code/README.md). The read-only server under
[Use LCM-X memory from Claude Code](#use-lcm-x-memory-from-claude-code-read-only) is a different
thing: it reads a Hermes profile's store from Claude Code.

## Try it

1. Run the two commands above and restart Hermes.
2. Send a message, then ask your agent to call `lcm_status`.
3. You will see runtime health, context pressure, configuration, and storage counts for the active session.

> Bounded context, unbounded memory. Nothing is ever lost.

That is [the promise](VISION.md#the-promise). We are not there yet: the same page names the ways a message can still be lost today.

Two opt-ins discard content by design: durable sensitive-pattern redaction (`LCM_SENSITIVE_PATTERNS_ENABLED`) and message ignore patterns (`LCM_IGNORE_MESSAGE_PATTERNS`); the operator's `/lcm doctor clean apply` deletes on purpose (off by default, takes a backup first). Sessions matched by `LCM_IGNORE_SESSION_PATTERNS` or `LCM_STATELESS_SESSION_PATTERNS` (both empty by default) are not stored at all.

<!-- results-highlights:start -->
<a id="benchmark-highlights"></a>
**Benchmark highlights** ([OmniMemEval](https://github.com/MemTensor/OmniMemEval/blob/8d1ff33904abccbcdef9363cf8ae82fc97574b26/docs/user_memory/results.md), contributor-run, accepted upstream)

| Benchmark | LCM-X | Placement |
| --- | ---: | --- |
| BEAM 100K | 71.84 | [1st of 12](https://github.com/MemTensor/OmniMemEval/blob/8d1ff33904abccbcdef9363cf8ae82fc97574b26/docs/user_memory/results.md#result-summary) |
| BEAM 10M | 63.32 | [1st of 12](https://github.com/MemTensor/OmniMemEval/blob/8d1ff33904abccbcdef9363cf8ae82fc97574b26/docs/user_memory/results.md#result-summary) |
| LongMemEval | 87.00 | [2nd of 13](https://github.com/MemTensor/OmniMemEval/blob/8d1ff33904abccbcdef9363cf8ae82fc97574b26/docs/user_memory/results.md#result-summary) |
| LoCoMo | 78.83 | [5th of 15](https://github.com/MemTensor/OmniMemEval/blob/8d1ff33904abccbcdef9363cf8ae82fc97574b26/docs/user_memory/results.md#result-summary) |
| HaluMem | 81.68 | [5th of 13](https://github.com/MemTensor/OmniMemEval/blob/8d1ff33904abccbcdef9363cf8ae82fc97574b26/docs/user_memory/results.md#result-summary) |
| PersonaMem v2 | 33.96 | [8th of 13](https://github.com/MemTensor/OmniMemEval/blob/8d1ff33904abccbcdef9363cf8ae82fc97574b26/docs/user_memory/results.md#result-summary) |

Configuration, evidence and disclosures: [benchmarks/RESULTS.md](benchmarks/RESULTS.md).
<!-- results-highlights:end -->

LCM-X replaces one-shot active-context compression with a SQLite-backed,
DAG-based context engine. It keeps the live prompt bounded, preserves raw
messages, and gives the agent tools to recover exact detail after compaction.
[The promise](VISION.md#the-promise) says exactly what "nothing is ever lost" covers and where
we are not there yet; known exceptions are bugs against it, listed in the latest release's
[Known issues](https://github.com/electricsheephq/lcm-x/releases/latest).

The project name is **LCM-X**. From v0.24.0 the plugin is named
`hermes-lcm-x` and the runtime context engine `lcm-x`
([#471](https://github.com/electricsheephq/lcm-x/issues/471)); this is a
**breaking change** for existing installs — see
[Migrating from hermes-lcm](#migrating-from-hermes-lcm-v023x-and-earlier).
Unchanged: `lcm.db`, the `lcm:` config block, `LCM_*` environment variables,
the `lcm_*` tools, `/lcm`, and the bundled skill name `hermes-lcm`.

Based on the [LCM paper](https://papers.voltropy.com/LCM) by Ehrlich & Blackman
(Voltropy PBC, Feb 2026). Inspired by
[lossless-claw](https://github.com/martian-engineering/lossless-claw) for
OpenClaw. For an interactive visualization of the LCM idea, see
[losslesscontext.ai](https://losslesscontext.ai/). Project site:
[losslesscontext.com](https://losslesscontext.com/).

What we are building and why: [VISION.md](VISION.md). What ships when:
[ROADMAP.md](ROADMAP.md) and the tracker
[#658](https://github.com/electricsheephq/lcm-x/issues/658).

## Table of contents

- [What it does](#what-it-does)
- [Project status](#project-status)
- [LCM vs built-in compression](#lcm-vs-built-in-compression)
- [Quick start](#quick-start)
- [Commands and tools](#commands-and-tools)
- [Recall skill and policy](#recall-skill-and-policy)
- [Configuration](#configuration)
- [Retrieval contract](#retrieval-contract)
- [Use LCM-X memory from Claude Code (read-only)](#use-lcm-x-memory-from-claude-code-read-only)
- [OpenClaw/lossless-claw import](#openclawlossless-claw-import)
- [Troubleshooting](#troubleshooting)
- [Architecture](#architecture)
- [How it works](#how-it-works)
- [Documentation](#documentation)
- [Development](#development)
- [Contributing](#contributing)
- [License](#license)

## What it does

Hermes Agent's built-in compressor is a practical continuity layer: when the
prompt crosses its configured threshold, it prunes older tool results, asks an
auxiliary model to summarize the middle/older conversation, and rebuilds the
active prompt from that summary plus a protected recent tail. The original
session rows can still live in Hermes `state.db` and remain searchable through
host tools such as `session_search`, but the model's active context no longer
contains the compacted turns verbatim or a structured drill-down path back to
them.

LCM-X instead:

1. **Persists messages** in a plugin-local SQLite store with FTS metadata.
2. **Compacts older context** into depth-aware summary nodes.
3. **Condenses summaries** into a hierarchical DAG as they accumulate.
4. **Assembles active context** from system prompt, highest-value summaries, and
   the protected fresh tail.
5. **Provides recall tools** so agents can search, inspect, and expand compacted
   material without flooding the main prompt.

Raw messages stay recoverable in bounded pages, summaries retain source lineage, and oversized externalized payloads keep
stable refs for later expansion.
Two opt-ins discard content by design: durable sensitive-pattern redaction (`LCM_SENSITIVE_PATTERNS_ENABLED`) and message ignore patterns (`LCM_IGNORE_MESSAGE_PATTERNS`); the operator's `/lcm doctor clean apply` deletes on purpose (off by default, takes a backup first). Sessions matched by `LCM_IGNORE_SESSION_PATTERNS` or `LCM_STATELESS_SESSION_PATTERNS` (both empty by default) are not stored at all.

<p align="center">
  <img src="docs/standard_compression.png" alt="Standard compression" width="700">
</p>

<p align="center">
  <img src="docs/lcm_compression.png" alt="LCM compression" width="700">
</p>

<p align="center"><sub>Illustration. The protected fresh tail is configurable: by default it is the last 24 messages (<code>LCM_FRESH_TAIL_COUNT</code>) within a token cap (<code>LCM_FRESH_TAIL_MAX_TOKENS</code>). Under host-observed context pressure it yields once it alone has blocked compaction three times in a row (the default). See <a href="#common-settings">Common settings</a>.</sub></p>

Core capabilities:

- **SQLite message store** - preserves raw messages before compaction
- **Summary DAG** - builds depth-aware summary nodes over compacted history
- **Bounded recovery** - pages raw messages, child summaries, and externalized
  payloads instead of dumping everything into the prompt
- **Agent tools** - `lcm_grep`, `lcm_recall`, `lcm_compute`, `lcm_compile_evidence`, `lcm_evidence_pack`, `lcm_recent`, `lcm_load_session`,
  `lcm_describe`, `lcm_expand`, `lcm_expand_query`, `lcm_status`, `lcm_inspect`,
  and `lcm_doctor`
- **Source-aware retrieval** - filters raw rows and summaries by descendant
  source lineage
- **Session controls** - ignore noisy sessions or keep sessions read-only with
  glob patterns
- **Large payload controls** - externalize oversized tool/media/raw payloads and
  protect SQLite from inline media-ish base64 blobs
- **Sensitive-pattern controls** - two independent layers: opt-in durable redaction of API
  keys, bearer tokens, passwords, and private keys before LCM stores or summarizes them
  and a separate experimental opt-in filter for copies sent to known cloud embedding
  providers. Both flags default to off
- **Diagnostics** - runtime health, database checks, `/lcm` slash
  commands, backup-first repair/rotate paths

Beyond the core loop, three feature families extend LCM
from a compression layer into a memory system: **large-output externalization
and context-budget controls** (giant tool results move to recoverable refs
instead of crowding the prompt), **temporal memory** (day/week/month rollups
plus natural-time recall through `lcm_recent`), and **semantic retrieval**
(automatic local recall with in-process FastEmbed, plus `lcm_grep`
semantic/hybrid modes and explicit Voyage, OpenAI-compatible or Ollama options). See the
[Feature overview](docs/features-overview.md) for what each family does and
why, and [Agent configuration profiles](docs/agent-config-profiles.md) for
copy-paste setups per agent type. Externalization and temporal rollups are on by default.

## Project status

The latest stable release is the one marked **Latest** on the
[releases page](https://github.com/electricsheephq/lcm-x/releases/latest) (plugin
`hermes-lcm-x`, engine `lcm-x`). Its notes say what changed, what is still open and how
to go back. See [project status](docs/project-status.md) for how releases are made and qualified.
From LCM-X v0.33.0, LCM-X requires Hermes 1.0.3 or newer (#3586); v0.32.x supports older Hermes, so on an older
Hermes stay on LCM-X v0.32.x. The latest release carries
the v0.23.2 lossless
default (durable sensitive-pattern redaction is opt-in; cloud-embedding privacy
is an independent flag that transforms only the provider-bound copy — see
"Sensitive-pattern redaction" below), the PEM private-key redaction hardening,
loud privacy-policy failures on the recall path, and the rc-first release
gauntlet, while preserving schema-5 core storage and
default-off experimental features.

Stable release identity and the continuing `main` development line are
separate proof planes; do not describe an arbitrary `main` checkout as the
installed stable product.

Releases are cut from a `release/*` branch, so the version a `main` checkout reports
(`plugin.yaml`) can be older than the latest release. Verify a release by its tag and commit.
The manifest and runtime discovery list 13 tools. `LCM_DISABLED_TOOLS` can hide any of them.

On known hosted models, LCM-X now prepares summaries and merges between turns.
When a long chat fills up, it can reuse that work and answer sooner. This can
send more text to the summary model, including work the chat never uses.
To turn both steps off, set `LCM_BACKGROUND_LEAF_PREP_ENABLED=false` and restart Hermes.

Preparation stays off by default if Hermes allows only one compression request
at a time, or if the summary model or a fallback has a local, private or unknown
address. A provider name alone can be misleading. For example,
`DEEPSEEK_BASE_URL=http://localhost:8000` points to a local server.
Container and home addresses ending in `.internal`, `.lan`, `.home.arpa` or
`.ts.net` also count as local. When summaries follow the chat model, `/model`
checks the new route without a network lookup. See `/lcm status` for the
reason. To opt in on a server with spare capacity, set
`LCM_BACKGROUND_LEAF_PREP_ENABLED=true` and restart Hermes.

With either preparation switch off, the default piece size is 24,000 tokens
and the depth target is off. Explicit settings still win. Typing `/compress` can
use ready pieces. Typing `/compress <topic>` asks for fresh summaries.
Both commands keep the usual 24,000-token input budget for new leaf summaries unless you set a different size.

When enabled, the worker aims for 40,000 tokens per piece and reduces that size for slower
or smaller models. Without usable work for this chat, automatic compaction
follows the same schedule as with preparation off. A queued or refused piece
doesn't count. A pass that publishes a prepared leaf or merge, or follows a
background publication for this chat, uses ready summaries toward 60% of the
window. A new foreground leaf uses 24,000 tokens by default, or your explicit
piece size. After one visible leaf, the pass can continue if the prompt still
reaches the trigger or a cut would hide unsummarized messages. This can take it past the
60-second soft target. The usual 120-second limit applies once a visible
leaf is covered. While only hidden messages have been summarized, bounded
catch-up stays open until a summary covers visible messages (#4026).

See [VISION.md](VISION.md), the [roadmap](ROADMAP.md), the tracker
[#658](https://github.com/electricsheephq/lcm-x/issues/658),
[Current project state](docs/project-status.md) and
[Benchmark methodology](benchmarks/METHODOLOGY.md) for current identities,
gaps, and proof boundaries.

### AML Cycle 2

Both entries ran the LCM-X v0.28.0 engine ([`v0.28.0`](https://github.com/electricsheephq/lcm-x/tree/v0.28.0), `709099b3`) behind our AML gateway, `bench/aml/aml_server.py`. They used the OmniMemEval client adapter in [our OmniMemEval fork](https://github.com/electricsheephq/OmniMemEval/tree/162640314863db64b5af62138b5b81776516d1ff) (`scripts/client_factory/lcmx_client.py`, commit `16264031`).
- Coding: tag [`v0.28.0-coding-r3`](https://github.com/electricsheephq/lcm-x/tree/v0.28.0-coding-r3) at `9917c35b`. The gateway file is byte-identical to the one that ran.
- Textual: tag [`v0.28.0-aml-textual`](https://github.com/electricsheephq/lcm-x/tree/v0.28.0-aml-textual) at `533c5956`. The gateway file is content-equivalent: the deployed copy differed only in how it found the OmniMemEval checkout.
- Embedder: a local BAAI/bge-small-en-v1.5 through FastEmbed, with no generative LLM in the memory path. We disclosed this deviation to AML, which acknowledged it in writing on 6 November 2026.
- Prior work: the [LCM paper](https://papers.voltropy.com/LCM) by Ehrlich & Blackman; [lossless-claw](https://github.com/martian-engineering/lossless-claw); and [stephenschoettler/hermes-lcm](https://github.com/stephenschoettler/hermes-lcm), the repository LCM-X continues (its root commit is `d6c32609`).

### Results

BEAM 100K 1st of 12; BEAM 10M 1st of 12 among backends in the upstream reproduced Result Summary.
See the [benchmark highlights](#benchmark-highlights) above and [results, configuration, evidence and disclosures](benchmarks/RESULTS.md).

## LCM vs built-in compression

Hermes core may persist original conversation history in `state.db` before
built-in compression rewrites the active prompt. Built-in compression can still
be lossy in the active context, but previous content may be recoverable later
through host-level history tools such as `session_search`.

LCM-X is different because recall is part of the active context engine:

- plugin-local store and DAG built specifically for drill-down
- current-session retrieval through LCM tools, not an auxiliary cross-session
  search step
- explicit source-lineage and session-boundary rules

Position LCM around retrieval quality, autonomy, and drill-down behavior. Do not
claim that Hermes core has no persisted record of pre-compression history.

## Quick start

### Prerequisites

- Hermes Agent 1.0.3 or later (`requires_hermes` in `plugin.yaml`); on an older Hermes, stay on LCM-X v0.32.x
- Not supported: Hermes' opt-in Codex app-server runtime (`model.openai_runtime: codex_app_server`, or `model.api_mode: codex_app_server`). Codex and GPT models work with LCM-X in Hermes' default runtime: unset `model.openai_runtime` or set it to `auto`, set `model.api_mode` to another mode or unset it, then start a new session ([#3653](https://github.com/electricsheephq/lcm-x/issues/3653))
- On a Codex sign-in, Hermes also asks OpenAI to compact the chat, a little before LCM-X would. LCM-X takes that request out of its own chats. Leave `compression.codex_responses_native` in Hermes' `config.yaml` at `auto` or set it to `false`; with `true`, LCM-X makes almost no summaries on such a sign-in ([#1068](https://github.com/electricsheephq/lcm-x/issues/1068))
- Python 3.11+
- No required third-party runtime dependencies

`tiktoken` is used if available; otherwise LCM falls back to character-based
token estimates. `/lcm status` and `/lcm doctor` show which one is active
(`token_counter: tiktoken` or `token_counter: char_estimate`; `not_loaded` before
anything has been counted in the process).
`regex` is used if available to apply timeouts to message ignore
patterns; without it, message-level regex filtering is disabled with a warning
rather than running unbounded stdlib `re` matches.

### Install the plugin

Catalog installs use the [generated runtime payload](docs/operations/catalog-payload.md) pinned to an immutable dist commit.

#### Developers and profile installs

Clone LCM-X as a general user plugin into
`plugins/hermes-lcm-x`.

```bash
git clone https://github.com/electricsheephq/lcm-x \
  "${HOME}/.hermes/plugins/hermes-lcm-x"
```

For a profile-specific install:

```bash
git clone https://github.com/electricsheephq/lcm-x \
  "${HOME}/.hermes/profiles/myprofile/plugins/hermes-lcm-x"
```

From an existing checkout, install a symlink:

```bash
./scripts/install.sh

# Optional profile-aware install:
HERMES_PROFILE=myprofile ./scripts/install.sh
```

The installer requires canonical lowercase, unpadded ASCII profile names
(1–64 letters/digits, with `_` or `-` allowed after the first character).
Use `HERMES_PROFILE=default ./scripts/install.sh` for `Default`, or
`HERMES_PROFILE=work ./scripts/install.sh` for padded `Work`. Other spellings
are refused before links or host calls; the native Hermes CLI still accepts its aliases.

Run `scripts/install.sh` even when the checkout already lives at the canonical
plugin path. It leaves that checkout in place and exposes the bundled
`hermes-lcm` skill in the matching global/profile `skills/` directory. The
installer preflights both paths and refuses conflicts before creating links.
When it finds a pre-0.24 install (`plugins/hermes-lcm`, or a `config.yaml` that
enables `hermes-lcm` / selects `context.engine: lcm`), it prints the migration
steps below and never deletes the old directory. With Hermes available it enables
the core through the host (which updates `config.yaml`) and natively installs the
optional local-embeddings companion with host-owned consent. A separate older copy
prevents automatic core enablement until migration. `HERMES_PROFILE` selects a named
profile; with a root-shaped home, unset or `default` selects the root, even with a sticky active profile.
`HERMES_HOME` sets that install root. Printed host commands preserve both selections.
A profile-shaped `HERMES_HOME=<root>/profiles/<name>` selects that profile; a conflicting `HERMES_PROFILE` is refused before links.
Companion failure leaves a successful core install usable with full-text recall
and prints a retry command; context-engine selection remains manual.

Local semantic recall is enabled by default with `fastembed`. The model config
stays empty; FastEmbed resolves it to `BAAI/bge-small-en-v1.5`. An explicit model
wins with an explicit provider; a runtime model alone stays disabled/unconfigured.
Non-local providers require `LCM_EMBEDDINGS_ENABLED=true`, an explicit model and
their existing privacy/consent steps. Invalid enable values fall back to OFF with
a warning; a set-but-blank value also means OFF, without a warning, so leave the
variable unset to keep the local default. The companion uses the host's normal dependency consent;
see [installation and recovery](docs/embeddings-setup.md#install-consent-updates-and-recovery).
After it is enabled and Hermes restarts, model warmup and index catch-up run in
the background. While the dependency, model or index is unavailable or preparing,
recall uses full text with `degraded=true`, a reason and actual arm coverage;
queries never wait for a model download or a backfill (a recall that finds no
local model starts the background preparation, which may download it). `lcm_doctor` distinguishes model
readiness from summary/chunk coverage. Existing rows and vectors are preserved.
Set `LCM_EMBEDDINGS_ENABLED=false` to opt out without loading or downloading a model.
Under the product default, hosts with at most 2 effective CPUs use full-text recall
immediately while background catch-up continues. An explicit
`LCM_EMBEDDINGS_ENABLED` value or programmatic config keeps control;
see [small-host behavior](docs/embeddings-setup.md).

### Optional: free Voyage AI embeddings

For stronger recall, Voyage AI offers every account free tokens per model; local FastEmbed stays the default and needs no account.

```bash
export LCM_EMBEDDINGS_ENABLED=true
export LCM_EMBEDDING_PROVIDER=voyage
export LCM_EMBEDDING_MODEL=voyage-4-lite
export VOYAGE_API_KEY=...
export LCM_ENABLE_SLASH_COMMAND=1   # unlocks every /lcm command, for everybody who may type commands
```

Set these in Hermes' environment and restart. On session bind the worker registers
the configured profiles and indexes eligible history using your provider key.
Use `/lcm status` to check progress. A change to `LCM_EMBEDDING_STORE_DIM` alone
needs `/lcm embed warmup`. See [Voyage setup and key creation](docs/embeddings-setup.md#option-1--voyage-ai-free-tier) and [cloud privacy](#cloud-embedding-privacy).

### Verify it loaded

Run:

```bash
hermes plugins list
```

Expected signals:

- plugin list includes `hermes-lcm-x`
- selected context engine is `lcm-x`
- tool list includes `lcm_grep`, `lcm_recall`, `lcm_recent`,
  `lcm_load_session`, `lcm_describe`, `lcm_expand`, `lcm_expand_query`,
  `lcm_compute`, `lcm_compile_evidence`, `lcm_evidence_pack`,
  `lcm_status`, `lcm_inspect`, and `lcm_doctor` (13 tools)
- the normal available-skills index includes `hermes-lcm`; current hosts can
  also resolve the explicit plugin-qualified skill `hermes-lcm-x:hermes-lcm`

On the `main` line, the plugin list shows:

```text
Plugins (1):
  ✓ hermes-lcm-x v0.30.0 (13 tools)

Provider Plugins:
  Context Engine: lcm-x
```

Older `v0.23.x` stable tags instead report plugin `hermes-lcm`
and engine `lcm`; verify the loaded commit before treating either name as
release proof.

For source checkouts, `lcm_status`, `/lcm status`, `lcm_inspect`,
`lcm_doctor`, and `/lcm doctor` also report the loaded plugin path and
best-effort git identity:
`plugin_git_commit`, `plugin_git_branch`, and `plugin_git_dirty`.

If startup logs say LCM tools are available through `context-engine schemas` or
mention the `Path B fallback`, that is expected: it is the normal path on every
supported Hermes (1.0.3 and later), none of which advertises the registry route.
The 13 default `lcm_*` tools and any flag-enabled tools are served through the
context-engine path; standalone plugin-registry registration is not required.

### Update it

Stop Hermes first, every process that uses the profile: one that handles a turn while the files change
mixes old and new modules. Then check out the release that the
[releases page](https://github.com/electricsheephq/lcm-x/releases/latest) marks **Latest**, and start Hermes
again. `git pull` would follow `main`, the development line, and it fails in a clone that stands on a release.

If you cloned directly into the plugin directory:

```bash
cd "${HOME}/.hermes/plugins/hermes-lcm-x" && git fetch --tags && git checkout <tag>
```

For a profile-specific install:

```bash
cd "${HOME}/.hermes/profiles/myprofile/plugins/hermes-lcm-x" && git fetch --tags && git checkout <tag>
```

A clone from v0.23.x or earlier still lives at `plugins/hermes-lcm`. Stop
Hermes, update that clone in place (Hermes matches the manifest name, not the
directory), then make the config change in
[Migrating from hermes-lcm](#migrating-from-hermes-lcm-v023x-and-earlier)
before you start Hermes again:

```bash
cd "${HOME}/.hermes/plugins/hermes-lcm" && git fetch --tags && git checkout <tag>
# profile-specific:
cd "${HOME}/.hermes/profiles/myprofile/plugins/hermes-lcm" && git fetch --tags && git checkout <tag>
```

If you installed a symlink from a separate checkout, update that checkout and
rerun the installer (it is idempotent):

```bash
git -C /path/to/lcm-x fetch --tags && git -C /path/to/lcm-x checkout <tag> && /path/to/lcm-x/scripts/install.sh
```

A catalog install (`hermes plugins install hermes-lcm-x`) updates only through
the reviewed catalog pin: `hermes plugins update hermes-lcm-x`. LCM-X ships no
self-updater. An install pinned with `--ref <sha>` (outside the catalog) refuses
`hermes plugins update`; move it to the new reviewed commit with
`hermes plugins install https://github.com/electricsheephq/lcm-x --force --ref <40-character commit SHA>`
(the refusal prints that command).

Restart Hermes after updating — and restart every other long-running process
that imports Hermes or LCM-X, not only the gateway: for example a separately
launched web UI, dashboard, or custom runner. This applies after `hermes update`
as well as after an LCM-X update. A process that keeps running holds the old
modules in memory and mixes them with the new files on disk the next time it
imports one lazily. See
[Troubleshooting](#errors-in-one-process-after-hermes-update-or-an-lcm-x-update).

Before upgrading to v0.23.1, resolve the effective database path from
`LCM_DATABASE_PATH` or `lcm_status`. For an online backup, set
`LCM_ENABLE_SLASH_COMMAND=true` in the old runtime's launch environment,
restart that runtime so `/lcm` is registered, then run `/lcm backup`.
Otherwise stop every SQLite writer and copy that configured database with its
WAL/SHM companions as one cold set. While Hermes runs, a script or plugin inside
a Hermes process must not open, copy or hash these files itself
([why](docs/operator-guide.md#while-hermes-runs-leave-the-stores-files-alone)). Check out the exact stable tag/SHA, restart
Hermes, and verify the loaded path, version, database path, schema 5, and the
tools advertised by that release and its enabled flags. No manual core migration
is required for the upgrade itself. Existing cloud vectors from a pre-v0.23.1 identity require privacy-policy warmup, an
identity check from the warmup/profile output, and the finite monotonic
dry-run/apply loop in the operator guide before semantic coverage is complete.

<a id="cloud-embedding-privacy"></a>
Cloud embeddings are a separate opt-in. The experimental provider-input filter
defaults to off, which sends unfiltered copies under the `privacy:off` vector
revision. Set `LCM_EMBEDDING_PRIVACY_ENABLED=true` to opt in to filtering through
the configured sensitive-pattern catalog. When the filter is on, the
catalog must be nonempty and contain only supported pattern names (any unknown
name fails warmup and dispatch loudly). Dry-run the backfill first;
raw-chunk cloud backfill also requires explicit raw-text consent.
See [the operator upgrade and privacy notes](docs/operator-guide.md#upgrade-to-v0231)
before selecting a cloud embedding provider.

### Migrating from hermes-lcm (v0.23.x and earlier)

**BREAKING in v0.24.0.** The plugin manifest is now `hermes-lcm-x` and the
context engine `lcm-x` (#471). Hermes matches `plugins.enabled` against the
manifest name, not the install directory, so a config that enables only
`hermes-lcm` stops loading LCM-X after an update. Run exactly one LCM copy, and
change the config while Hermes is stopped:

1. **Stop Hermes** (every process that uses this profile).
2. **Update the code:** `git fetch --tags && git checkout <tag>` in the existing
   clone (it may stay at `plugins/hermes-lcm`; see [Update it](#update-it)), or
   install a new checkout with `scripts/install.sh`.
3. **Config:** in `plugins.enabled`, replace `hermes-lcm` with `hermes-lcm-x`,
   and set `context.engine: lcm-x`:

   ```bash
   # only if a separate older copy is still installed:
   hermes plugins disable hermes-lcm
   # always:
   hermes plugins enable hermes-lcm-x
   hermes config set context.engine lcm-x
   ```

   - The first command also puts `hermes-lcm` on Hermes' list of disabled
     plugins. For a rollback, `hermes plugins enable hermes-lcm` takes it off.
   - If you edit `config.yaml` by hand instead, change the lines inside the
     `plugins:` and `context:` blocks you have. With the same block twice,
     Hermes can't read the file.
   - If a separate older copy is still installed (for example v0.23.x left at
     `plugins/hermes-lcm` next to a new `plugins/hermes-lcm-x`), do **not** keep
     both names enabled: both copies would load. LCM-X detects that state, logs
     `Another LCM generation is already loaded`, and stays inert so only one
     copy writes `lcm.db`, but LCM-X itself is then not running.
   - Keeping `hermes-lcm` listed next to `hermes-lcm-x` is harmless only when
     `plugins/hermes-lcm` is this same checkout (an in-place clone, or the
     link `scripts/install.sh` reuses): there is one physical copy.
   - The legacy `context.engine: lcm` still selects LCM-X through an alias, but
     logs a once-per-process `DEPRECATED LCM-X config` warning and reports an
     `identity_migration` field in `lcm_status` and a `warn` check in
     `lcm_doctor` naming the exact change.
4. **Start Hermes and verify:** `hermes plugins list` shows `hermes-lcm-x` as
   enabled and `hermes-lcm` as not enabled (an old directory kept for rollback
   may still be listed), and the log shows
   `LCM plugin loaded — lossless context management active`.
5. **Later, by hand:** after verifying, remove a separate old directory (and
   its `skills/hermes-lcm` link). Keep it until then for rollback (a rollback
   also needs the steps in the
   [operator guide](docs/operator-guide.md#rollback)). The installer never
   deletes anything. Host-owned core enablement updates `config.yaml`, except
   when a separate older copy requires the manual migration above first.

**If the config is not updated:** Hermes logs
`Context engine 'lcm' not found — falling back to built-in compressor` and runs
without LCM-X. The existing `lcm.db` is untouched, but turns handled while
Hermes runs without LCM-X (built-in compressor) are not in `lcm.db` and their
compacted content may not be recoverable. Therefore update the config before
restarting Hermes after the update.

**Managed fleets** (PCS / managed-plugin payloads) stay pinned to v0.23.x until
their config stages `hermes-lcm-x` in `plugins.enabled`. That staging is a
separate fleet-migration change owned outside this repository.

### Hermes plugin catalog and install-scanner notes

The catalog build follows the plugin-catalog admission rules: no self-updater
(`scripts/update.sh` was removed; catalog installs update only through
`hermes plugins update hermes-lcm-x`), `provides_hooks` lists every hook that
`register()` can register (`pre_llm_call`, `pre_api_request`, `post_api_request`,
`post_llm_call`, `subagent_start` and `subagent_stop`, all through
`ctx.register_hook`; `post_api_request` only when the turn-start defer gate is
set with `LCM_TURN_START_DEFER_CEILING`), and `provides_middleware` lists
`llm_request`. On Hermes 1.0.3, Hermes 1.0.5, Hermes 1.0.7, Hermes 1.0.8, Hermes 1.1.0 and the
pinned upstream main, the install scanner's verdict is `safe`. Its medium-or-higher findings in
plugin code are the committed baseline in `tests/fixtures/catalog-scanner-findings.json`:
`python_subprocess` (medium) in `inactive_record.py` and `runtime_identity.py`.
Hermes 1.0.3 and later treat the CPU detector's read-only `/proc/self/cgroup` and
`/proc/self/mountinfo` reads in `cpu_capacity.py` as benign; older hosts reported
them as `proc_access` (high), which made the verdict `caution`.
`docs/operations/catalog-payload.md` explains them, and the real-host cell fails
when a medium-or-higher occurrence is added or removed.
Planted-secret fixtures build their PEM markers by string concatenation, so test
data is not read as a real key.

The scanner also lists these lower-severity (medium/low) findings:

- `embedded_private_key`, `hardcoded_secret`, `openai_key_leaked` — planted,
  non-functional fixtures in `tests/` that prove redaction and privacy controls.
- `python_subprocess` (beyond the two baseline files), `hex_encoded_string`,
  `uv_run`, `path_traversal` — benchmark and release-gauntlet harnesses under `bench/` and `benchmarks/`
  that drive local Hermes runs; not loaded by the plugin.
- `git_clone`, `unpinned_pip_install`, `dump_all_env` — install/contributor
  docs and CI (`pip install pytest numpy`), plus one doc describing an env
  dump; documentation only.
- `eval_string`, `system_passwd_access` — test assertions that such strings are
  rejected or handled.
- `oversized_file`, `oversized_bundle`, `too_many_files` — the repository
  ships docs images, large test modules, and benchmark tooling with the plugin.
- `agent_config_ref`, `hermes_config_ref`, `hardcoded_ip_port` (low) —
  maintainer skills and config examples that reference `AGENTS.md`,
  `config.yaml`, or loopback endpoints.

`hermes plugins validate` also warns that the 13 `provides_tools` are not
registered by `register()`: LCM-X serves its tools through the context-engine
tool schemas (`ContextEngine.get_tool_schemas`), which is the intended path.

## Commands and tools

### Agent tools

Use these tools for recall after compaction; their default scopes differ
(see [Retrieval contract](#retrieval-contract)). Use Hermes `session_search`
for cross-session history outside the LCM database.

Both host paths advertise 13 tools. `LCM_DISABLED_TOOLS` hides any named tool.

| Tool | Use |
|------|-----|
| `lcm_grep` | Search current-session raw messages and summaries. Opt into `content_scope='externalized'|'both'` for bounded payload search, or `session_scope='all'|'session'` for bounded archive recovery; broader scopes return raw-message hits and, when no message of another chat holds all the words, saved tool outputs. |
| `lcm_recall` | Search the entire memory across ALL conversations and all time by meaning. Fuses full-text, summary-vector, and chunk-vector arms with RRF, then applies a recency prior and a ranking bonus (`scope_bias`) for the running chat, its earlier parts before compression rotations, and its delegated subagents. Returns bounded summary and verbatim-excerpt hits with `lcm_expand` handles; uses the finished part of the local index while the rest is being built, and full text with visible coverage/reason while the local model prepares or is unavailable, and when embeddings are disabled. |
| `lcm_compute` | Execute supported dates, distinct counts, compatible-unit sums, directed/absolute differences, and ordering over exact cited evidence. Planning, arithmetic, and trace verification are dependency-free and provider-neutral; ambiguous or incomplete inputs fail closed. |
| `lcm_compile_evidence` | Validate one bounded provider-neutral semantic proposal against exact stored refs and return a compact evidence brief with explicit sufficiency state and an optional canonical computation. It never returns final prose or treats model claims as finite-coverage proof. |
| `lcm_evidence_pack` | Hydrate and validate bounded baseline exact refs in the same `lcm.db`, repair only unique in-window quote spans, preserve occurrence/observation time separation, and optionally emit an immutable canonical computation trace without prose. |
| `lcm_recent` | Retrieve recent summaries by day, week or month in the store's time zone, preferring ready rollups and transparently falling back to time-bounded leaf summaries. |
| `lcm_load_session` | Load one ordered raw-message transcript page for an explicit `session_id`. Continues with `after_store_id` from `next_cursor`; opt into exact slice refs with `include_exact_ref=true`. |
| `lcm_describe` | Inspect the current-session DAG or preview an `externalized_ref` without loading full content. |
| `lcm_expand` | Recover source messages, child summaries, or externalized payloads with pagination. Use `store_id` to fetch a single raw message from a cross-session `lcm_grep` result and `include_exact_ref=true` when its returned slice must be cited or computed. |
| `lcm_expand_query` | Answer a question using expanded current-session LCM context while returning a bounded answer. |
| `lcm_status` | Show runtime health, context pressure, config, source lineage, and lifecycle stats. `hidden_only_streak` counts passes that publish summaries but free no host row. It clears on a session reset, a conversation change, a pass that consumes a host row, or when pressure falls under the trigger. While the streak is positive, `hidden_only_last_pass` shows the latest frontier store ID, leaves, hidden rows processed, and `hidden_rows_left`, an upper bound or null when unknown. |
| `lcm_inspect` | Read-only operator inventory for current-session lineage, frontier/fresh-tail metadata, externalized refs/readability, compaction skip/no-op reasons, and matched ignore/stateless patterns. Returns metadata only; use retrieval tools for content. |
| `lcm_doctor` | Run database, FTS, lifecycle, config, and context-pressure diagnostics. `compaction_progress` warns at three hidden-only passes because the host context can only shrink once compaction reaches rows the host still holds. |

## Recall skill and policy

For a question such as `什么时候重启服务器的？`, the word search in `lcm_recall` can match
`重启` and `服务器` inside a longer message. It uses overlapping groups of three
characters for Chinese, Japanese, Korean, Thai and Arabic. This works even
when search by meaning is unavailable. Try distinctive words if a paraphrase misses.

This needs FTS5 and SQLite 3.42 or newer in the Python that runs the plugin.
Check with `python -c "import sqlite3; print(sqlite3.sqlite_version)"`.
Debian 12's system Python uses SQLite 3.40. There, messages still save and
the previous search still works. A whole question may miss a phrase inside a
longer word. Try two distinctive words. An index brought from another machine
stays untouched on that Python.

There is no setting. The first pass reads existing messages in the background
and indexes only those containing these scripts. New messages catch up after
a turn. With only English text, it saves its place every 64 messages and may
check up to 63 again after restart. A search can catch up 300 rows itself.
Until then, a read-only reader or a search with a larger backlog uses the
previous search. An earlier answer from a recall tool leaves room for the
original message. A common fragment can still push a better answer down.

If an index update fails after an edit, the next background pass normally
rebuilds from the saved messages. If the index has lost its structure record,
run `/lcm doctor repair apply` or restart. A crash between commits or an edit by an older
writer can leave old entries. Recall checks the current text but may miss
the replacement. Use `/lcm doctor repair apply` on a supported SQLite to rebuild.

When a forgotten session must be removed from a replica, use this version
with SQLite 3.42 or newer. Older SQLite can refuse a filtered copy with
`view_unsupported_table` if it cannot discard the index. Older LCM-X can refuse
one with `view_unsupported_table` even for an English-only store. Retry on
the newer reader. A full copy still contains the index.

LCM-X ships `skills/hermes-lcm/SKILL.md` plus progressive-disclosure
references for configuration, architecture, diagnostics, recall routing, and
session lifecycle. The installer links that directory into the active Hermes
profile so it appears in ordinary skill discovery. On hosts with plugin skill
registration, it is also available explicitly as `hermes-lcm-x:hermes-lcm`.

The canonical policy is distributed through that bundled skill. It is not
injected through `pre_llm_call`: current Hermes persists hook context in the
current user's `api_content` and replays it as user-authored history. Keeping
policy out of that seam prevents attribution errors and one-copy-per-user-turn
replay growth while preserving clean transcript and LCM ingest. The policy:

- treats summaries as recall cues rather than exact proof;
- prefers newer source-backed evidence and verifies contradictions;
- teaches narrow FTS query construction and bounded scope selection;
- routes current compacted, cross-conversation, and recent/time-bounded recall
  through the appropriate existing tools;
- does not force a tool call when the current context is already sufficient.

The canonical bytes live in
`skills/hermes-lcm/references/recall-policy.md`. The active-LCM
`pre_llm_call` hook remains available for bounded pre-answer evidence when that
feature is explicitly enabled, but it never prepends the recall policy. Older
hosts without skill or hook registration keep their existing schema-driven
behavior.

### Slash commands

You can type `/lcm status`, `/lcm map`, `/lcm doctor` and `/lcm help` right after the install. They change
nothing themselves. Typed in a chat app, status and doctor give a short form without folders, chat keys or other chats;
Hermes' terminal and desktop app show the full one. The short doctor also leaves out two checks, because
chats would wait for them: SQLite's check of the file, and the full check of the word index. The full doctor in the
terminal or desktop app runs both. LCM-X also runs the full check of the word index by itself, when it opens
the store at a start and the last one is at least a day old. `LCM_FTS_INTEGRITY_CHECK_INTERVAL_HOURS` changes that
time; a negative value means never.

All other `/lcm` commands list, copy, change or delete stored data and are locked. Hermes lets everybody who may
talk to the agent type them, also in a group, unless you list admins there (`group_allow_admin_from`). This
setting unlocks them, and the full answers, for everybody who may type commands:

```bash
export LCM_ENABLE_SLASH_COMMAND=1
```

`LCM_ENABLE_SLASH_COMMAND=0` takes `/lcm` away. Restart Hermes after either change.

All commands, once unlocked:

- `/lcm` or `/lcm status` - current runtime/session status
- `/lcm doctor` - read-only health checks
- `/lcm doctor clean` - read-only scan for obvious junk/noise session candidates
- `/lcm doctor clean apply` - backup-first cleanup for safe pattern-matched
  candidates; requires `LCM_DOCTOR_CLEAN_APPLY_ENABLED=true`.
  It doesn't remove every trace of a chat
  ([what stays, and where](docs/operator-guide.md#slash-commands))
- `/lcm doctor dedupe` - read-only report of exact-copy markers
- `/lcm doctor dedupe mark` - resumable backfill of stored content hashes and copy
  markers; deletes nothing
- `/lcm doctor repair` - read-only SQLite/FTS repair diagnostics
- `/lcm doctor repair apply` - backup-first SQLite/FTS repair
- `/lcm doctor source` - read-only scan for legacy blank-source rows
- `/lcm doctor source apply` - backup-first normalization of legacy blank-source
  rows to `unknown`
- `/lcm doctor retention` - read-only retention analysis
- `/lcm doctor retention archive` - read-only whole-database preview of summarized,
  frontier-below, aged raw-row candidates plus a per-table footprint of `lcm.db` and
  the externalized payload store; nothing is deleted or modified
- `/lcm backup` - timestamped SQLite backup. The snapshot holds the database only; copy the externalized payload directory named in the output alongside it when moving a backup to another host.
- `/lcm rotate` - read-only preview of an in-place tail-preserving compact of
  the active session
- `/lcm rotate apply` - refused on Hermes (#1141); use `/compress here N`
- `/lcm help` - command help

Apply paths are intentionally narrow and backup-first. Start with diagnostics
before cleanup or repair.

### Rotate: read-only preview

`/lcm rotate` previews the tail-preserving frontier for the active session
without changing `session_id` or `conversation_id`. It reports the configured
fresh tail, pre-tail message count, current and planned lifecycle frontier, and
rolling backup path. The preview refuses ignored or stateless sessions.

`/lcm rotate apply` is refused on Hermes (#1141): Hermes reloads its own
transcript after a restart, so advancing the frontier without summaries leaves
rows LCM-X cannot map. No backup is created and no lifecycle state is changed.
Use `/compress here N` to summarise everything except the most recent N messages.
If an earlier LCM-X already rotated this session and Hermes restarted since, compaction can stop on rows below that frontier and `/compress here N` will not repair it: start a new session with `/new` (raw rows stay recoverable via `lcm_load_session`; in-place fix tracked in #1184).
Raw source rows remain recoverable through `lcm_load_session` and `lcm_expand`.

`lcm_status` and `/lcm status` still surface `last_rotate_at` and the rolling
backup path for existing stores.

## Configuration

The [generated scalar environment reference](skills/hermes-lcm/references/configuration.md#generated-scalar-environment-reference) lists every scalar registry key, type, declared default, diagnostic range/choice, and deprecation release. The tables below provide behavior and tuning guidance.

Most installs only need `plugins.enabled` and `context.engine: lcm-x`.

In Hermes Desktop, Settings ▸ Plugins ▸ hermes-lcm-x offers masked inputs for `VOYAGE_API_KEY` and `LCM_EMBEDDING_API_KEY`; secret values are stored in the profile's `.env`, never `config.yaml`.

`LCM_SQLITE_MMAP_SIZE` sets the SQLite memory-map size in bytes (default
`268435456`, unchanged). On SD-card or single-board hosts, set
`LCM_SQLITE_MMAP_SIZE=0`: a storage read error on a mapped page kills the process
with SIGBUS, while `0` returns a catchable I/O error. Invalid or negative values
use the default with one WARNING per process. `/lcm doctor` shows the effective
`sqlite_mmap_bytes` value; SQLite may cap it below the requested size.

### Common settings

| Variable | Default | Use |
|----------|---------|-----|
| `LCM_CONTEXT_THRESHOLD` | `0.75` | Fraction of the context window that triggers LCM compaction; the survival fit (`LCM_SURVIVAL_FIT`) protects against overflow, so the trigger does not need to be low for safety |
| `LCM_TURN_START_DEFER_CEILING` | `0` | Opt-in share of the model window below which automatic compaction waits during a tool turn. The Hermes `post_api_request` hook arms the tool-turn phase when its `finish_reason` is `tool_use` or `tool_calls`. Use `0` to disable or a finite ratio greater than zero and below `1 - LCM_SURVIVAL_RESERVE`. |
| `LCM_ABSOLUTE_THRESHOLD_TOKENS` | `0` | If `> 0`, force compaction at this absolute prompt-token count instead of `context_length × LCM_CONTEXT_THRESHOLD`. Cross-model context-health setpoint (common coding default: `130000`) so large windows do not delay compaction and degrade recall. Also settable as `lcm.context_threshold_tokens` in config.yaml; the environment variable wins when it holds an integer (`0` turns the YAML value off); an empty or non-integer value falls back to the YAML key. |
| `LCM_MODEL_THRESHOLDS` | empty | Per-model threshold overrides. Format: `"glm-5.2:0.70,glm-5.2-1M:0.25"`. Keys matched as substrings (longest wins). Also settable as `lcm.model_thresholds` in config.yaml. |
| `LCM_FRESH_TAIL_COUNT` | `24` | Recent messages protected from compaction |
| `LCM_FRESH_TAIL_MAX_TOKENS` | `24000` | Token cap for the protected fresh tail; while `LCM_FRESH_TAIL_COUNT` is nonzero it always retains the newest message and complete assistant/tool-result groups (`LCM_FRESH_TAIL_COUNT=0` keeps no fresh tail, whatever the cap). `0` removes the explicit cap (on a window of 50k tokens or more the engine then derives one at half the window) |
| `LCM_FRESH_TAIL_PRESSURE_YIELD_ENABLED` | `true` | Default-on: when compaction is deadlocked because the count-protected tail covers the whole over-threshold session (#441), the tail yields to a derived token bound so compaction can progress; `false` restores the strict count tail (rollback switch) |
| `LCM_FRESH_TAIL_PRESSURE_YIELD_MIN_OBSERVATIONS` | `3` | Consecutive tail-blocked compaction attempts under host-observed pressure before the yield engages; any attempt not blocked by the tail resets the count; `1` yields on first observation |
| `LCM_INCREMENTAL_MAX_DEPTH` | `3` | Max DAG condensation depth (`-1` = unlimited, `0` = leaf only); enables hierarchical summarization |
| `LCM_LEAF_CHUNK_TOKENS` | `40000` | Defaults to 24000 with either preparation switch off. Base input size for the oldest messages in a leaf summary. Dynamic chunking can raise it. |
| `LCM_LEAF_TARGET_RATIO` | `0.20` | Leaf summary target as a share of the leaf's source tokens (`> 0` and `<= 1`); target = `min(MAX, max(MIN, int(source_tokens * RATIO)))` and the first summary call gets `max_tokens` = 2 × target (#614). Setting only the ratio has no effect while MIN equals MAX and emits a warning; set `LCM_LEAF_TARGET_MAX_TOKENS` above MIN to enable the ratio |
| `LCM_LEAF_TARGET_MIN_TOKENS` | `2000` | Floor of the leaf summary target (`>= 1`); a minimum above the default cap also needs `LCM_LEAF_TARGET_MAX_TOKENS`, otherwise it resets with a warning naming that key |
| `LCM_LEAF_TARGET_MAX_TOKENS` | `2000` | Cap of the leaf summary target (`>=` the floor); an out-of-range value of any of the three keys falls back to its default with a config warning |
| `LCM_DYNAMIC_LEAF_CHUNK_ENABLED` | `false` | Enable backlog-sized leaf chunk targets; when off, one leaf takes at most max(`LCM_LEAF_CHUNK_TOKENS`, `LCM_DYNAMIC_LEAF_CHUNK_MAX`) of the oldest non-tail raw backlog, capped at 40% of a known window |
| `LCM_DYNAMIC_LEAF_CHUNK_MAX` | `40000` | Upper bound for dynamic leaf chunk targets |
| `LCM_THRESHOLD_FULL_SWEEP_ENABLED` | `true` | At threshold, run one synchronous bounded sweep that drains chunked raw history before publishing one new active context; `false` compacts only until pressure falls below the trigger |
| `LCM_SUMMARY_PREFIX_TARGET_TOKENS` | `0` | Positive values override the ratio. When the tokens setting is not positive and the ratio is `0`, the sweep uses one leaf budget capped at a quarter of the compaction threshold. When the fixed part of the prompt (system prompt and tools, observed as the host's count minus the messages LCM-X counts) takes more than half of the threshold, and this budget and the fresh tail do not both fit into the rest, the cap is a quarter of the rest, and at least a twelfth of the threshold. If the fresh tail and two more turns do not fit beside that, the budget stays as it was. The largest fresh tail that a compaction met in the chat counts, and the largest size of a turn (fresh tail divided by the user messages in it) (#2854) |
| `LCM_SUMMARY_PREFIX_TARGET_RATIO` | `0` | Summary-frontier budget as a share of the model window, used when the tokens setting is not positive. Env only, valid from `0` up to but excluding `1` |
| `LCM_BACKGROUND_LEAF_PREP_ENABLED` | `true` | #787 slice 1: after each turn, summarise the oldest raw backlog above the frontier off-turn (never the fresh tail) once the host count passes P = threshold − 0.15 × window (earlier with a depth target, see below), and at the threshold crossing publish those prepared leaves through the fenced publication, with no model call, down to L = threshold − max(2 × chunk, 0.1 × window); still above L, the turn runs the normal path. With merge preparation and a depth target it starts as soon as one whole leaf lies above the target, if that is earlier; a chat that ends before its next compaction then has made up to 32 summaries that nobody used. While a chat is more than 15 % of the window below the threshold, it leaves half of the calls to the other chats of the same database, as long as one of them ended a turn in the last ten minutes. `/compress` without a topic uses the prepared summaries too, also below the threshold: with a depth target and merge preparation it goes down to that target without a call. Above L it is content once the chat is down to L. Below L it asks the model only if the ready summaries cover less than its one call would. With both preparations and a depth target such a `/compress` stores the merges that are ready. Below the threshold it asks for one, at most, and only if no ready leaf fitted and the summaries take more than twice their target, so more small summaries can stay in the prompt than before. An immediate answer comes first: over L, such a `/compress` is content once the ready summaries bring the chat down to L, and over the threshold once it is down to the target, although its calls would have gone lower (at 60 % of 200,000 tokens with one ready summary 98,524 tokens instead of 82,121 afterwards; at 90 % 63,505 instead of 23,746). LCM-X uses no topic for automatic summaries or merges, but Hermes' own compressor derives one for ignored and stateless chats. Only `/compress <topic>` asks LCM-X to summarise and merge afresh with a topic. Prepared summaries that still fit afterwards wait for the next compaction without a topic. For either command, the default input budget for a new leaf summary is 24,000 tokens. Ready pieces keep their size. An explicit `LCM_LEAF_CHUNK_TOKENS` still applies. What is prepared also lies in a small file per chat in `<database>.prepared` (readable by its owner only), so a restart doesn't lose it. At the next start each part is checked against its messages and the settings, and what no longer fits is dropped and prepared again. The folder can be deleted at any time; deleting a session empties it. Off on windows where P ≤ 0.30 × window or L ≤ 0, and while ignore-message patterns are set. Local, unknown and one-slot routes default to off. `/lcm status` reports `background_leaf_prep` counters while on |
| `LCM_BACKGROUND_LEAF_PREP_MAX_CALLS` | `12` | The background preparation's own spend guard: summariser calls per window (it also waits while the foreground guard has fewer than 2 calls left, and uses its own `prep:` circuit keys). At the limit preparation holds back and starts no backoff (#3443): the held job waits and goes on once enough calls have left the window (the other admission checks still apply), also in a session that stays idle, until all is ready or its session goes on. A summary that failed, or found no call left for its next try, is begun once more. The `lcm_status` tool counts each job it holds back as `held_by_spend_guard` (under `background_leaf_prep`), and one INFO line per window says it is holding back. When a chat's prepared leaves are refused or passed over twice in a row, at most one leaf waits until one is used (`brake_trips`). If the chat gets ahead of the worker twice, preparation pauses until the idle gap grows by half (at least one second) or reaches ten minutes |
| `LCM_BACKGROUND_LEAF_PREP_WINDOW_S` | `600` | The window of that guard, in seconds |
| `LCM_BACKGROUND_MERGE_PREP_ENABLED` | `true` | With leaf preparation enabled, prepare merges after the leaf step on turn ends that already enqueue a job, even when the leaf level rule prepares no leaves. Merges use at most half the shared call window, a merge call needs more than half of the limit left and at least two calls, so a limit of 1 allows none. That changes with a depth target once the prepared leaves are enough for the next compaction: due merges then go before further leaves and may use every call left in the window. A last-resort merge result is retried only after the sources or summary route change. Compaction can publish matching merges from memory without a model call. With `LCM_DEPTH_TARGET_RATIO` set as well, an automatic compaction that used prepared leaves makes no model call once the prompt is at or below the low water L (or the depth target, if that is higher); a merge that is due then waits for the background until the summaries reach twice their budget; above that, a due merge is made in front (#3439) |
| `LCM_FOREGROUND_SOFT_SECONDS` | `60` | Sweep soft target, counted from `compress()` entry: after the first stored leaf or condensed node, no summariser call starts unless its recent duration says it ends by then. A pass's first leaf is exempt, unless extraction is on (`0` = none; at most the hard bound) |
| `LCM_FOREGROUND_HARD_SECONDS` | `120` | Sweep hard bound, counted from `compress()` entry: no summariser call starts unless it is expected to end, with a finalize reserve, by then, and none gets a timeout past it (`0` or invalid = `120`) |
| `LCM_NEW_SESSION_RETAIN_DEPTH` | `2` | DAG depth retained after manual `/new` (`-1` all, `0` none); no Hermes from 1.0.3 on triggers this, so after `/new` all summaries stay |
| `LCM_DATABASE_PATH` | auto | SQLite database path. Empty config resolves to `HERMES_HOME/lcm.db`; plugin installs or operators may set this env var to another profile-scoped path such as `${HOME}/.hermes/hermes-lcm.db`. |
| `LCM_ALLOW_SHARED_DATABASE` | false | Allow a profile to deliberately open a database outside its own default path, even if the store has another profile's stamp. |
| `LCM_FTS_INTEGRITY_CHECK_INTERVAL_HOURS` | `24` | Minimum hours between startup FTS5 deep integrity-checks (O(index size)). `0` checks every startup; a negative value never checks on startup. Structural checks always run regardless. |
| `LCM_ENABLE_SLASH_COMMAND` | unset | Unset: `/lcm status`, `map`, `doctor` and `help` answer, in chat apps in a short form. `1` unlocks every `/lcm` command and the full answers for everybody who may type commands; `0` takes `/lcm` away |
| `LCM_EMBEDDING_AUTO_CATCHUP_ENABLED` | `true` | Register missing or changed cloud profiles and catch up in bounded background passes; with FastEmbed, also embed a turn's new messages right after the turn. When catch-up is inactive, registered summary profiles use single-pass maintenance and cloud chunks require manual backfill |

When `LCM_FRESH_TAIL_MAX_TOKENS` is above `0`, the protected suffix must satisfy
both the message-count and token bounds. While `LCM_FRESH_TAIL_COUNT` is nonzero
the newest message is never dropped (`0` keeps no fresh tail), and a boundary
that would begin inside an assistant tool-call/result group is moved back to that
assistant even when doing so exceeds a configured bound.

### Filtering and storage settings

Keep one store per Hermes profile at `<home>/lcm.db`. LCM-X refuses a
database stamped for another profile when opened outside that default path.
Check inherited `LCM_DATABASE_PATH` values on gateways serving multiple
profiles, and set `LCM_ALLOW_SHARED_DATABASE=true` only for deliberate sharing.

Recall experiments can opt into a different recency floor or stemmed full-text
grep through `config.yaml` (the corresponding environment variables take precedence):

```bash
# LCM_RECALL_RECENCY_FLOOR; 0..1, 1 disables decay
hermes config set lcm.recall_recency_floor 0.5
# LCM_RECALL_GREP_STEMMED; ready Porter index, OR relevance
hermes config set lcm.recall_grep_stemmed false
```

Hermes says that it doesn't know an `lcm.` key, but saves it, and LCM-X reads it. If you edit the
file by hand, keep all these keys in one `lcm:` block.

These values preserve existing recall and grep answers. Invalid recency floors
warn and use `0.5`. Enabling stemmed grep also sorts a top-level uppercase `OR`
query by relevance when `sort` is omitted; an explicit sort is preserved.
The [configuration reference](skills/hermes-lcm/references/configuration.md#recall-ranking)
describes index fallback and timestamp handling.

**What is stored where**

- Raw messages and summaries live in the local SQLite store, `lcm.db`.
- Large tool outputs move to separate plugin-managed JSON payload files under the Hermes home by default.
- Keep those payload files with the database: they are needed to recover externalized content.
- Local FastEmbed runs in process; non-local embedding providers receive copies only when configured and enabled.
- Optional Voyage reranking sends the query and candidate snippets; cloud-copy privacy is separate from durable redaction.

| Variable | Default | Use |
|----------|---------|-----|
| `LCM_IGNORE_SESSION_PATTERNS` | empty | Comma-separated session globs excluded from LCM storage |
| `LCM_STATELESS_SESSION_PATTERNS` | empty | Comma-separated session globs kept read-only |
| `LCM_IGNORE_MESSAGE_PATTERNS` | empty | Comma-separated regex patterns; matching message content is excluded from LCM storage |
| `LCM_SENSITIVE_PATTERNS_ENABLED` | `false` | **Unsupported/experimental: not maintained; do not enable.** Opt in to durable deterministic redaction before LCM storage, FTS indexing, summarization, active replay, and externalized ingest payloads; it does not control cloud embedding privacy |
| `LCM_EMBEDDING_PRIVACY_ENABLED` | off (unset or `false`) | Experimental filter for provider-bound copies on known cloud embedding providers. Opt in with `true`. The default sends unfiltered input under the `privacy:off` vector revision |
| `LCM_SENSITIVE_PATTERNS` | `api_key,bearer_token,password_assignment,private_key` | Comma-separated named sensitive pattern catalog entries to apply when redaction is enabled |
| `LCM_HOST_ROW_RECOVERY_ENABLED` | `false` | Off by default because of two known issues: live-child recovery duplicates (#2624) and task-list user-row loss during catch-up reconciliation (#2042). `true` enables host-row recovery, recent unended failed-turn catch-up, and the ingest guard together; recovery uses background host reads and a strict durable proof. |
| `LCM_LARGE_OUTPUT_EXTERNALIZATION_ENABLED` | `true` | Store oversized ingest payloads, including tool results, media blocks, and generic raw content, in plugin-managed JSON files |
| `LCM_LARGE_OUTPUT_EXTERNALIZATION_THRESHOLD_CHARS` | `12000` | Externalization threshold for normalized payload text |
| `LCM_LARGE_OUTPUT_ACTIVE_REPLAY_STUBBING_ENABLED` | `true` | Externalize token-heavy textual tool results at ingest; below-threshold size-only host adoption waits for a real compression boundary; historical assembly respects the protected fresh tail; requires large-output externalization |
| `LCM_LARGE_OUTPUT_ACTIVE_REPLAY_STUB_THRESHOLD_TOKENS` | `10000` | First-sight threshold: a new tool result over this many tokens is stubbed at ingest |
| `LCM_LARGE_OUTPUT_ACTIVE_REPLAY_STUB_AGED_THRESHOLD_TOKENS` | `2000` | Aged tier: at a compaction, a tool result outside the fresh tail is stubbed from this many tokens (`0` = the first-sight threshold; never above it) |
| `LCM_STUB_FIRST_EXIT_TARGET_RATIO` | `0` | Lowers the stub-first exit's target (#671) to min(built-in, int(ratio x threshold)); `0` keeps the built-in min(threshold - min(`LCM_LEAF_CHUNK_TOKENS`, 24,000), 0.95 x threshold); `>= 0` and `<= 1`, else the built-in target with a config warning |
| `LCM_DEPTH_TARGET_RATIO` | `0.60` | Stop a threshold sweep when the estimated whole prompt reaches this share of the model window. Defaults to `0` with either preparation switch off. Env only, off at `0`, and active only below the compaction trigger. Active sweeps calibrate estimated token savings against the host prompt figure after subtracting booked fixed load, using a scale from 1 to 4. The default target applies when preparation has helped this chat. While a pass has summarized only messages already out of view, bounded catch-up stays open until a summary covers visible messages (#4026). Otherwise the ratio enables bounded catch-up with the default foreground budgets. Known issue with catch-up: a pass can make more leaf calls, so each pass has more chances to meet [#2869](https://github.com/electricsheephq/lcm-x/issues/2869) (see the v0.31.0 release notes). |
| `LCM_LARGE_OUTPUT_TRANSCRIPT_GC_ENABLED` | `false` | Removed in v0.30.0; parsed and ignored (#1246). Setting it true logs one warning per process; summarized tool rows are no longer rewritten |
| `LCM_DOCTOR_CLEAN_APPLY_ENABLED` | `false` | Permit destructive `/lcm doctor clean apply` in trusted operator contexts |
| `LCM_EMPTY_LIFECYCLE_GC_ENABLED` | `true` | Master toggle for automatic pruning of lifecycle rows for sessions that never ingested any messages or summary nodes |
| `LCM_EMPTY_LIFECYCLE_GC_THRESHOLD` | `200` | Number of lifecycle rows at which the GC pass fires |
| `LCM_EMPTY_LIFECYCLE_GC_MAX_AGE_HOURS` | `24` | Automatic GC only deletes empty lifecycle rows at least this old; set `0` only in trusted/test environments that intentionally want immediate empty-row pruning |
| `LCM_DISABLED_TOOLS` | empty | Comma-separated `lcm_*` tool names excluded from injected tool schemas, refused in `handle_tool_call` before message ingest, and filtered from plugin-registry registration — disabled tools cost zero tokens per turn. Unset to restore all tools. |

### Model and timeout settings

If you said “yesterday” on Monday, the summary writer can now tell which Sunday you meant.
Prompt 4 gives it the message number and time in the store's time zone. A tilde marks a save
time when the send time is uncertain. The writer can still omit or misread a date.
`lcm_recall` shows the earliest and latest known message times for a summary in UTC.
Those times describe the messages. An event they discuss can fall outside that range.
LCM-X also adds the local day to eligible citations such as `(#12 on 12-04)`.

LCM-X still reads `LCM_SUMMARY_COVERAGE_LINE` and `LCM_SUMMARY_COVERAGE_LINE_LEGACY`.
Enabling a retired setting logs one warning per setting at startup and has no effect.
Stored summaries keep their dates and wording. A range that used to appear only when displaying
an old summary disappears when the prompt is rebuilt. LCM-X still recognizes that earlier prompt.

In a test with model-written summaries, the full set of date features added about 4.5% to
the writer’s input. [See the comparison and its limits](docs/operator-guide.md#how-often-did-the-reader-get-the-date-right).

To restore the previous defaults, set these environment variables and restart the agent.

```dotenv
LCM_SUMMARY_PROMPT_VERSION=1
LCM_SUMMARY_INPUT_STAMPS=false
LCM_SUMMARY_CITATION_DATES=false
LCM_RECALL_SUMMARY_EVENT_TIME=false
```

| Variable | Default | Use |
|----------|---------|-----|
| `LCM_SUMMARY_MODEL` | auxiliary | Override summarization model |
| `LCM_SUMMARY_REASONING_EFFORT` | task/provider default | Summary reasoning override: `none`, `minimal`, `low`, `medium`, `high`, or `xhigh`; YAML key: `lcm.summary_reasoning_effort`. An unsupported value is ignored (falling back to this default) and reported by `/lcm status` and `/lcm doctor` |
| `LCM_SUMMARY_FALLBACK_MODELS` | empty | Comma-separated summarization models tried after `LCM_SUMMARY_MODEL` or the auxiliary task default fails |
| `LCM_SUMMARY_CIRCUIT_BREAKER_FAILURE_THRESHOLD` | `2` | Consecutive failed summarization calls before a route is skipped temporarily |
| `LCM_SUMMARY_CIRCUIT_BREAKER_COOLDOWN_SECONDS` | `300` | Seconds to skip an open summary route before retrying it |
| `LCM_SUMMARY_CIRCUIT_BREAKER_REJECTION_THRESHOLD` | `6` | Consecutive rejected summary results (no usable text, or not shorter than the source) before a route is skipped temporarily |
| `LCM_EXPANSION_MODEL` | summary model / auxiliary | Override `lcm_expand_query` synthesis model |
| `LCM_EXPANSION_REASONING_EFFORT` | task/provider default | Expansion synthesis reasoning override with the same supported values and the same ignore-and-report handling; YAML key: `lcm.expansion_reasoning_effort` |
| `LCM_EXPANSION_CONTEXT_TOKENS` | `32000` | Context budget used by the auxiliary LLM for `lcm_expand_query` |
| `LCM_SUMMARY_TIMEOUT_MS` | `120000` | Timeout for one summarization call (inherits `auxiliary.compression.timeout` when that is set); the foreground time budget can cut a call shorter. While neither is set, a day rollup gets 300 seconds a call and a week or month rollup 600 |
| `LCM_SHUTDOWN_COMPACTION_WAIT_S` | `10.0` | Seconds shutdown waits for active compaction after taking the lifecycle lease; on timeout connections stay open for a later shutdown retry. New compactions return the host messages unchanged once shutdown starts. Finite nonnegative float, capped at `86400`; invalid values use the default. |
| `LCM_SUMMARY_PROMPT_VERSION` | `4` | `1` uses the original prompts. `2` uses six headings, focus directives in the policy, and a 3× output ceiling. `3` keeps names paired with values in condensed summaries. `4` records rules and requests as dated events. `5` adds sender-origin guidance with stamps, terse wording and a rule's stated or implied end. The date audit reads only `YYYY-MM-DD` dates in a reply. Its unsourced-date count excludes today and dates within one day of the node's time window. With `4` or `5`, temporal rollups use the merge contract and level-3 repair uses version `1` prompts. Versions `4` and `5` warn when input stamps are off because the summariser is missing the current date. |
| `LCM_RECALL_SUMMARY_EVENT_TIME` | `true` | Show the UTC range of known source times on summary hits. Also `lcm.recall_summary_event_time` in YAML. |
| `LCM_SUMMARY_INPUT_STAMPS` | `true` | Add stored message times and IDs to leaf input and the current date and time to leaf and merge prompt policy. Each provider call marks real leaf labels with a fresh code. LCM-X also quotes body lines that match a label pattern. A merged message shows all source IDs joined by `+` and the earliest usable time. If the earliest and latest usable times are at least one minute apart, the stamp shows both. Environment only. LCM-X ignores YAML entries for this setting and reports a warning in `/lcm status`. |
| `LCM_SUMMARY_SENDER_PLATFORMS` | `telegram,discord,whatsapp,whatsapp_cloud,slack,signal,mattermost,matrix,sms,dingtalk,feishu,wecom,weixin,bluebubbles,qqbot,yuanbao,desktop,local` | Also `lcm.summary_sender_platforms` in config.yaml. The environment takes precedence. Enter comma-separated platform names, lowercased on load. In version `5` with stamps on, sender tags appear only when LCM-X finds sender evidence for the conversation. A tag is `USER(SENDER RECORDED)` when every covered user row has a sender from a listed platform, and `USER(NO SENDER)` otherwise. Empty or invalid values warn and keep the default. Including `*` allows every platform. A recorded sender identifies the account the host named, and establishing who typed the line requires separate evidence. |
| `LCM_SUMMARY_CITATION_DATES` | `true` | In a new summary that covers more than one local day, write the day beside a cited message number where the line shows no date: `(#12 on 12-04)`. It needs `LCM_SUMMARY_INPUT_STAMPS=true` and prompt version `4` or `5`. Existing summaries keep their text. Environment only. LCM-X ignores YAML entries for this setting and reports a warning in `/lcm status`. |
| `LCM_SUMMARY_TIME_ZONE` | `UTC` | New summaries follow the store’s days. This IANA setting supplies the clock where no store zone is recorded, otherwise UTC if unset. An unknown or unavailable zone falls back to UTC with a config warning. Environment only. LCM-X ignores YAML entries for this setting and reports a warning in `/lcm status`. It is also the first source of a new store's own time zone, and with `LCM_LOCAL_DAYS=true` it sets the days of any store; a change of days rebuilds the rollups. |
| `LCM_LOCAL_DAYS` | by store | Unset: with rollups on, the store counts in the time zone Hermes shows your agent. An existing store [moves once](docs/operator-guide.md#existing-stores) if this setting and `LCM_ROLLUP_FROM_FIRST_LEVEL` are both unset. `false` means UTC days on every store. With `true`, the days, weeks and months of the rollups and of `lcm_recent` are those of `LCM_SUMMARY_TIME_ZONE` instead of UTC, and `lcm_recent` names the zone in `time_zone`. The store notes the zone its rollups were built for. After a change of zone or this setting, maintenance marks the old texts stale. A store that moved automatically uses the 45-text batch. For new stores and with `LCM_LOCAL_DAYS=true`, a zone change costs about one model call for each period with content. Hermes can pause building when it allows [one compression call at a time](docs/operator-guide.md#rollups-one-compression-call). While texts rebuild, `lcm_recent` answers from dated evidence. One store has one zone. Environment only. |
| `LCM_RECENT_OTHER_CHATS` | `true` | `lcm_recent` also brings the text of the other local chats at the computer, and of the earlier sessions of the same conversation elsewhere. `false`: nothing is added, it reads the running chat with its last finished session only. |
| `LCM_NATIVE_RECOVERY` | `false` | removed in v0.25.0; ignored if set (`true` logs one WARNING each time the plugin loads) |
| `LCM_SURVIVAL_FIT` | `true` | When compaction cannot bring the returned list under the model window (a publication failure, a sweep deadline, a lock), drop the oldest whole user turns from live context until it fits; an oversized newest turn gets a bounded projection. After the provider has rejected a request, finished tool steps of the newest turn can leave it too, oldest first. They also leave from the second compaction of one turn on that stored no summary while the request is over the threshold, because Hermes allows a turn three compactions and can close the chat after that (#3448). Nothing is deleted: the rows stay stored and reachable with `lcm_grep` / `lcm_load_session`. Logs `LCM survival fit applied`, warns only when messages leave the prompt, and `/lcm doctor` reports `survival_fit` as history without changing its status. The `lcm_doctor` tool returns it in the top-level `survival_fit` field, or null when no fit is recorded |
| `LCM_SURVIVAL_FIT_NOTICE` | `chat` | Hermes v1.1.0 asks for the `chat` warning before its next automatic compaction. A new cut can warn again once summaries cover all messages in the first cut. `log` leaves the warning out of the chat, also in unattended runs. Either way every shortening fit is logged (`LCM survival fit applied`) and counted by `/lcm doctor`. An unsupported value warns and uses `chat` |
| `LCM_SURVIVAL_RESERVE` | `0.15` | Share of the model window the survival fit keeps free for the response and host overhead (the fit target is window x (1 - reserve), minus the observed host overhead) |
| `LCM_EXPANSION_TIMEOUT_MS` | `120000` | Timeout for one `lcm_expand_query` synthesis call |
| `LCM_CRITICAL_BUDGET_PRESSURE_RATIO` | `0.0` | Disabled at `0.0`; when set, permits critical-pressure bypasses for bounded deferred catch-up only |

For agents that read untrusted content, consider keeping prompt version `5` off.
Version `5` lowers the chance that a summary reports text from tools, files or other agents as a
person's instruction. It can still happen. Quoting label-like text and adding a per-call code to
real labels are safeguards. A replay found no measured gain from the code over the version `5` rules
alone. If the stamped text cannot be coded, the summariser gets the labels without the code.
A leaf stored whole has no per-call code.

Explicit `openai-codex/<model>` overrides select the registered Hermes Codex
provider rather than sending the entire string to the auxiliary task's default
endpoint. For example, `LCM_SUMMARY_FALLBACK_MODELS=openai-codex/gpt-5.6-luna`
keeps the primary summary route and tries Codex only after it fails or is rejected.
Hermes must expose `openai-codex` in its provider registry and have working Codex
authentication; LCM does not provision credentials. `custom:openai-codex/<model>`
normalizes to the same built-in provider, not a separate custom endpoint.
OpenRouter namespaces such as `anthropic/...` and `google/...` remain model-only.

Advanced compaction, assembly, and extraction knobs are defined in `config.py`.

### Sensitive-pattern redaction

> **Unsupported/experimental: not maintained; do not enable.** Durable sensitive-pattern redaction (`LCM_SENSITIVE_PATTERNS_ENABLED`) stays off by default. It is no longer maintained, and a bug that occurs only with it enabled is not fixed. The cloud embedding privacy filter (`LCM_EMBEDDING_PRIVACY_ENABLED`) is a separate setting, and this note does not cover it. If you already enabled it, set it to `false`; rows it already redacted stay redacted, and new content is then stored without redaction.

LCM is lossless by default: durable messages, FTS rows, summaries, and payloads
remain untouched by redaction unless `LCM_SENSITIVE_PATTERNS_ENABLED=true` is explicitly set.
Two opt-ins discard content by design: durable sensitive-pattern redaction (`LCM_SENSITIVE_PATTERNS_ENABLED`) and message ignore patterns (`LCM_IGNORE_MESSAGE_PATTERNS`); the operator's `/lcm doctor clean apply` deletes on purpose (off by default, takes a backup first). Sessions matched by `LCM_IGNORE_SESSION_PATTERNS` or `LCM_STATELESS_SESSION_PATTERNS` (both empty by default) are not stored at all.
The experimental cloud embedding privacy filter defaults to off. Set
`LCM_EMBEDDING_PRIVACY_ENABLED=true` to opt in for known cloud providers.
Warmup, backfill, and semantic-query dispatch require a nonempty catalog
of known patterns when the filter is enabled. The default `privacy:off`
vector revision sends unfiltered provider input. Local providers receive
byte-identical input.

When `LCM_SENSITIVE_PATTERNS_ENABLED=true`, matched
secret values are replaced with metadata-only placeholders before SQLite, FTS,
summaries, active replay, and externalized payload JSON receive the content. This
is intentionally not lossless for matching values: the raw matched secret is
unrecoverable after redaction.

Supported named catalog entries are:

- `api_key`: `api_key`, `api_token`, `access_token`, `secret_key`, and
  `client_secret` assignments or JSON keys.
- `bearer_token`: `Bearer ...` strings and token-like JSON keys.
- `password_assignment`: `password`, `passwd`, `pwd`, and `passphrase`
  assignments or JSON keys, including quoted values with spaces.
- `private_key`: PEM private-key blocks.

Redaction is forward-only. Enabling it does not rewrite existing SQLite rows,
FTS shadow tables, DAG summaries, or externalized payload JSON that were written
before the setting was enabled. Non-password placeholders include a short
truncated SHA-256 digest for correlation. `password_assignment` placeholders omit
the digest to avoid making password-like values easier to dictionary-check.
`lcm_status`, `lcm_inspect`, and `lcm_doctor` expose the enabled state, configured pattern names,
unknown names, source, and placeholder format without exposing raw secret values.

The experimental cloud embedding filter applies to provider input only.
It is off by default. Set `LCM_EMBEDDING_PRIVACY_ENABLED=true` to opt in.
While it is on, cloud warmup, summary/chunk
backfill, and semantic-query dispatch require a nonempty, known
`LCM_SENSITIVE_PATTERNS` catalog; matching provider input becomes pattern-only
placeholders, residual matches are rejected, and the transform version plus
active-pattern-name hash bind into the vector profile revision.
The default binds the `privacy:off` revision. Recall falls back to full
text while the configured revision and stored vector identity differ. See the
[operator guide](docs/operator-guide.md#sensitive-pattern-redaction) for how to
rebuild the affected vectors.
FastEmbed is in-process. The shipped Ollama provider does not apply the cloud
gate, so use it only with a trusted local/loopback endpoint; #337 tracks
endpoint-aware locality for remote Ollama configurations.

### Threshold ownership

When `context.engine: lcm-x` is active, LCM takes its compaction threshold from,
in order: `LCM_CONTEXT_THRESHOLD`, then `lcm.context_threshold` in config.yaml,
then the Hermes core `compression.threshold` raised to at least the LCM default
(`0.75`). A bare Hermes install seeds `compression.threshold: 0.50`, so without
an LCM setting LCM uses `0.75`; `/lcm status` reports the source
`config_yaml:compression.threshold(floored)` and a config warning when the
inherited value was raised. To go lower, set `LCM_CONTEXT_THRESHOLD` or
`lcm.context_threshold`. When Hermes core `compression.enabled` is false, LCM
uses its own default; that flag is still the global gate that allows
compaction, so leave it enabled when using LCM.

If `LCM_ABSOLUTE_THRESHOLD_TOKENS` is set to a positive integer, it overrides the
ratio-derived trigger after window math runs. Use this when you want a fixed
context-health setpoint across model switches (for example `130000` for coding
agents) so a larger window does not silently delay compaction, lower recall, or
let long sessions accumulate more noise before LCM intervenes. Leave it at `0`
to keep ratio-based behavior. When the absolute override is active, Codex
GPT-5.5 ratio auto-raise is suppressed so the absolute setpoint stays pinned.
The same pin can be set as `lcm.context_threshold_tokens` in `config.yaml`;
`LCM_ABSOLUTE_THRESHOLD_TOKENS` takes precedence, and `lcm_status` reports which
one applied under `config_sources.absolute_threshold_tokens`.

A single fraction scales the trigger with each route's window. That is fine when
you want each route to use the same share of its window, but on a profile that
switches between windows of very different sizes it can put the trigger much
later than you want. With `LCM_CONTEXT_THRESHOLD=0.75`, a 200k primary route
triggers at 150k tokens, but a backup route that resolves to a 1,000,000-token
window triggers at 750k, so compaction does not run there until a prompt reaches
750k tokens. If you want a smaller prompt budget on that route, either give it
its own fraction (`LCM_MODEL_THRESHOLDS="glm-5.3:0.115"` gives about 115k on a
1M window and leaves every other route unchanged), or pin one trigger for every
route with `LCM_ABSOLUTE_THRESHOLD_TOKENS`. The pin also applies to routes with
a smaller window, so keep it below the smallest window you use. `/lcm status`
reports the resolved `context_length`, `threshold_tokens` and
`context_threshold_source` for the active route.

If startup/status output shows a host-side compression percentage that disagrees
with LCM, trust live LCM status after a normal message has initialized the
session.

For the 2026-08-31 gpt-5.4 Codex-auth retirement, migrate to `gpt-5.6-sol`
(quality) or `gpt-5.6-luna` (cost); `codex_gpt_long_context` still applies.
LCM-X budgets against the window Hermes reports for the route (shown as
`context_length` in `/lcm status`); 272K is the window the preset was measured at.

### Tuning for large context windows

Long-context models change the tuning problem. A 1M-token model does not mean
you always want to spend 750k prompt tokens before LCM starts compacting. Start
with the active prompt budget you are willing to pay for, then tune the threshold
around that budget. If the budget itself should stay fixed across models, set
`LCM_ABSOLUTE_THRESHOLD_TOKENS` instead of recomputing a ratio per window.

```text
compaction trigger = effective context window * LCM_CONTEXT_THRESHOLD
LCM_CONTEXT_THRESHOLD = desired compaction trigger / effective context window
# or, model-independent:
# LCM_ABSOLUTE_THRESHOLD_TOKENS = desired compaction trigger
```

Examples, as math rather than universal recommendations:

| Effective context window | Desired trigger | Threshold |
|--------------------------|-----------------|-----------|
| `128000` | `96000` | `0.75` |
| `200000` | `140000` | `0.70` |
| `400000` | `240000` | `0.60` |
| `1000000` | `250000` | `0.25` |
| `1000000` | `400000` | `0.40` |
| `1000000` | `600000` | `0.60` |

This profile example defers
eligible mid-turn passes from 500,000 up to 700,000 prompt tokens on a
1M-token window. At 700,000, on forced overflow, or at the next turn start,
the normal gates decide whether to compact.

```dotenv
LCM_CONTEXT_THRESHOLD=0.50
LCM_TURN_START_DEFER_CEILING=0.70
```

LCM-X checks the ceiling against the live compaction trigger, including after
Hermes or the LCM assembly cap lowers it. The effective ceiling is the lower of
the configured ceiling and any assembly cap, where forced overflow takes over.
An effective ceiling at or below the trigger warns as inert. An effective
ceiling above an absolute or lowered trigger warns as unanchored. Global and
per-model ratio triggers below the effective ceiling are quiet while they
retain their window-derived value. Both warnings show the effective ceiling and
trigger in tokens and name the cap when it limits deferral. The first deferral
in an episode logs at INFO and subsequent deferrals log at DEBUG. An episode runs from its first deferral until a foreground gate check that does not defer, the turn's final response, the turn end, a foreground pass or a session reset. With the
ceiling enabled, `/lcm status` shows the configured share and its token value
alongside `turn_start_deferred_checks`, the number of gate checks deferred
since the last session bind or reset (a side-channel session's bind resets it
too). A foreground pass at or above the ceiling, or on forced overflow, clears the
tool-turn phase, so if it leaves the prompt above the trigger, the host's next
check in the same turn can start another pass, as with the setting off. The
host's progress latch and attempt cap bound it; that pass logs no deferral line
and does not move the counter.

A reasonable first pass for a true 1M effective window is:

| Goal | Desired trigger | Threshold | Notes |
|------|-----------------|-----------|-------|
| Lower spend / earlier DAG building | `200000` to `300000` | `0.20` to `0.30` | Good when cost and latency matter more than maximum live context |
| Balanced large-context use | `350000` to `500000` | `0.35` to `0.50` | Good starting point for many long-running agents |
| Keep more raw context active | `600000+` | `0.60+` | Higher token burn, later compaction |

The default `0.75` suits windows up to about 272k tokens. On a true 1M window it
starts compaction at `750000` prompt tokens, so pick a row above, or set
`LCM_MODEL_THRESHOLDS` / `LCM_ABSOLUTE_THRESHOLD_TOKENS`, if that is later than
you want.

Tune against your effective `context_length` if Hermes caps the provider's
advertised window.

Start with `LCM_CONTEXT_THRESHOLD`, `LCM_FRESH_TAIL_COUNT`, and large output
externalization. Only tune leaf chunking after checking `lcm_status` and
understanding whether your workload is dominated by huge raw backlog passes.

`LCM_THRESHOLD_FULL_SWEEP_ENABLED` (default `true`) is a cache-shape policy. Once
threshold pressure triggers compaction, the invocation keeps summarizing the
oldest raw chunks outside the protected fresh tail even after pressure falls
below the trigger. With the default `LCM_DEPTH_TARGET_RATIO=0.60`, the sweep can stop the leaf
passes early when the estimate reaches the target, including the host's fixed
load. The sweep then condenses an oversized summary frontier toward the prefix
budget. A positive `LCM_SUMMARY_PREFIX_TARGET_TOKENS` takes precedence over
`LCM_SUMMARY_PREFIX_TARGET_RATIO`.
By default, one invocation is bounded to 12 total leaf plus
condensation calls and 120 seconds between calls, persists each completed DAG
pass, and publishes one newly assembled active context at the end. It is
synchronous and independent of deferred/background maintenance.

### Cache policy boundary

`LCM_CACHE_FRIENDLY_CONDENSATION_ENABLED` and
`LCM_CACHE_FRIENDLY_MIN_DEBT_GROUPS` were removed in v0.30.0 (#1246); both are
parsed and ignored. Setting the flag true logs one warning per process.

LCM is not fully cache-aware. Current cache usage counters are retrospective
status data only; they do not tell the plugin whether the next prompt mutation will
break a hot provider cache.

`LCM_CRITICAL_BUDGET_PRESSURE_RATIO` is a narrow escape hatch. It is disabled by
default (`0.0`). When set, LCM compares prompt pressure against the context
window and only at or above that ratio may bypass existing polite gates for
bounded deferred maintenance catch-up.
Revisit full cache-aware deferred compaction only after Hermes core exposes
reliable cache state / cache-break signals.

### Session pattern syntax

Pattern matching checks multiple keys: raw `session_id`, `platform`, and
`platform:session_id`.

- `*` matches within one colon-delimited segment
- `**` can span across colons

Example: `cron:*` can match Hermes cron sessions, while exact raw session IDs
still work.

### Noise suppression

LCM offers two layers of noise filtering:

- **Session-level filters** (`LCM_IGNORE_SESSION_PATTERNS`,
  `LCM_STATELESS_SESSION_PATTERNS`) catch noisy traffic that arrives as its own
  session or platform.
- **Message-level patterns** (`LCM_IGNORE_MESSAGE_PATTERNS`) catch cron alerts or
  other noise injected into a normal Telegram or WhatsApp conversation as
  ordinary visible messages.

Message-level patterns are comma-separated Python regex strings compiled once at
engine start. They run against plain text first; structured multimodal payloads
use concatenated text parts first, then normalized JSON fallback when there are
no text parts. Matching messages are skipped before storage.

Example operator config:

```bash
LCM_IGNORE_MESSAGE_PATTERNS=^Cronjob Response:,^>>>Cronjob Response<<<:
```

Invalid regex entries are logged at warning level and dropped. Pattern matching
uses a 50 ms per-pattern timeout when the optional `regex` package is installed.
If `regex` is not installed, LCM logs a warning and disables message-level regex
filtering rather than running unbounded stdlib `re` matches in the ingest path.

Known limitation: the filter runs at ingest time. When a matching message is part
of the chunk summarized in the same turn it arrived, the text may appear inside
the resulting summary node. The filtered message is still not written to the
message store, so DAG lineage stays clean; only serialized summary text can carry
it.

`lcm_status` surfaces the full filter contract under `session_filters`, including
pattern sources, whether the current session is ignored/stateless, and a
process-lifetime `ignored_message_count`.

Ignored/stateless sessions are a storage ownership boundary, not a context-window
opt-out. LCM does not ingest raw messages or create DAG nodes for sessions that
match `LCM_IGNORE_SESSION_PATTERNS`, `LCM_STATELESS_SESSION_PATTERNS`, or the
in-process auxiliary/thread stateless marker. If those sessions cross the normal
context threshold, LCM delegates the compaction call to Hermes' native
`ContextCompressor` so the active request is still bounded before model overflow.
If the native compressor is unavailable, LCM falls back to a deterministic
head/tail trim as a last-resort safety net, still without writing the bypassed
session to `lcm.db`.

Known limitation (v0.30.0, [#2070](https://github.com/electricsheephq/lcm-x/issues/2070)): a delegated child of
an ignored or stateless session that rotated by compression is still stored when the child runs on a cloned or
prototype engine; only the shared engine refuses it. Rows are kept, never lost; the fix is planned for v0.30.x.

Delegated subagents (sessions the host's delegate tool starts) are stored under
their own session ids, with a link to the parent session in `session_lineage`,
but LCM does not manage their context: no compaction, summaries or context
rewriting, so the native fallback above still bounds a child's window. Their
rows are found from the parent by `lcm_grep` with the default
`session_scope='current'` (the current session plus its delegated subagents), by
`session_scope='all'`, by `session_scope='session'` with the child's id, and by
`lcm_recall`; a hit from a child carries `lineage: "subagent of <parent id>"`.
Auxiliary sessions (background memory review and auxiliary model calls such as
compaction and titles) stay excluded and store nothing. If a child's rows cannot be stored, LCM logs one warning naming the
child and the reason.

### Large tool-output handling

Storage-boundary payload guard contract: LCM prevents media-ish inline payloads from being written into plugin-local SQLite rows at the storage boundary.

Externalization for ordinary large tool output is on by default. When enabled,
oversized tool results are written to plugin-managed JSON files and referenced
from summaries. They remain inspectable through
`lcm_describe(externalized_ref=...)` and `lcm_expand(externalized_ref=...)`.

Active-replay stubbing is a second replay policy, on by default. When
both externalization and active-replay stubbing are enabled, newly ingested
textual tool results above the first-sight token threshold (10,000) are durably externalized at ingest,
including results in the protected fresh tail. When both original and replay token estimates
are below the compaction threshold, size-only changes wait for the next threshold,
overflow or independently required maintenance boundary before the host adopts the stubs.
The host can keep carrying the original payload until then. Quarantine, ignore and
sensitive-redaction cleanup still request immediate adoption; direct `compress()` callers
still receive the cleaned replay. At a compaction, a historical assembly pass
stubs older tool results from the aged threshold (2,000 tokens) before budgeting,
while respecting the protected fresh tail. Tool-call ids and compatible structured text block types/keys are
retained; raw SQLite rows and DAG lineage are not rewritten by the historical
pass. Structured image/media results remain inline, preserving the provider
replay contract established by upstream Hermes-LCM PR #226. If durable externalization
cannot be confirmed, replay keeps the original payload inline. Results from
`lcm_describe` and `lcm_expand` also remain inline so recovery does not
recursively produce another ref.

An automatic compaction whose input reached the threshold first tries these free
cuts (#671): it assembles the summary prefix, the externalized placeholders and the
aged-tier stubs without a model call and, when the host-measured list is at or under
min(threshold - min(`LCM_LEAF_CHUNK_TOKENS`, 24,000), 0.95 x threshold), returns it with no leaf,
no condensation and no summariser call. The rows no leaf summarised stay stored and
are recorded as raw backlog; the stop reason `stub_first_exit` is a partial stop in
`lcm_status` (`last_stub_first_exit`, and the threshold sweep record when the sweep is
on), the doctor and the `LCM compaction stop:` line, with the tokens before and after,
the target and the backlog rows left. On error stops, `reason=error` stays unchanged
and a trailing `failure=` field names the known cause (#1180). Recovery attempts, forced overflow and calls
below the threshold never take this exit; when the cuts miss the target the
compaction runs as before.

`LCM_STUB_FIRST_EXIT_TARGET_RATIO` (default `0`, env only) lowers that target to a
share of the threshold: the exit is taken only when the list is at or under
min(threshold - min(`LCM_LEAF_CHUNK_TOKENS`, 24,000), 0.95 x threshold, int(ratio x threshold)),
and cuts that stay over it take the leaf path as before. `0` keeps the built-in
target and a value of 0.95 or more changes nothing; a negative value, a value over
`1` or a non-number keeps the built-in target with a config warning. The target in
`last_stub_first_exit` and on the stop line is the one applied. It matters on a large
window: with a 750,000-token threshold the built-in target is 712,500, so an exit can
leave a live list of 600,000 tokens that reaches the threshold again soon, while `0.2`
takes the exit only at 150,000 tokens or under. The share follows the active model's
threshold, so a smaller window gets a smaller target and takes the leaf path more often.

The storage-boundary payload guard is separate from that configurable policy. LCM always
scans messages at the store boundary before writing `messages.content` or
`messages.tool_calls` to SQLite. Inline `data:*;base64,...` payloads and
conservative long base64-looking runs are replaced with compact placeholders and
written to the same plugin-managed externalized-payload directory.

This avoids duplicating media-ish payload bytes into `lcm.db`, FTS shadow tables,
WAL files, or ordinary SQLite backups while preserving lossless recovery via the
placeholder `ref` and `lcm_expand(externalized_ref=...)`. If externalization
fails, LCM logs a warning and leaves the original text inline rather than
dropping data.

`lcm_doctor` reports SQLite `journal_mode`, `quick_check`, database/WAL sizes,
largest content/tool-call rows, suspicious inline payload rows, and aggregate
externalized-payload stats. Doctor output is metadata-only for these scans.

This guard is scoped to LCM's own `lcm.db` write boundary. It does not prevent
Hermes core, or any other host layer, from writing inline payloads to Hermes
`state.db`, and it does not rewrite historical rows already present in `lcm.db`.
If bytes already landed in Hermes `state.db`, that is upstream/outside LCM scope;
use backup-first cleanup or migration procedures before mutating historical host
rows.

Transcript GC was removed in v0.30.0 (#1246). Summarized tool rows are no
longer rewritten. Existing GC placeholders and their payload files remain
readable through `externalized_ref`, `lcm_expand`, and `lcm_expand_query`.

## Retrieval contract

Default scopes in Hermes (all reads stay within this profile's local LCM store):

| Tool | Default scope |
|------|---------------|
| `lcm_grep` | Active session and its delegated descendants; `session_scope='all'` or `'session'` opts into broader archive search. |
| `lcm_recall` | All conversations and all time; the running chat, also its parts before a compaction, and its subagents get a soft ranking boost, not a scope restriction. |
| `lcm_recent` | Active conversation; leaf fallback includes its last-finalized session. Asked at the computer (command line, Desktop), also the other local chats of the window; elsewhere the earlier sessions of the same conversation. |
| `lcm_load_session` | Requires an explicit `session_id`; no implicit scope. |
| `lcm_describe` | Current-session DAG or payload; explicit `session_id` selects another DAG. |
| `lcm_expand` | Current-session node or payload; explicit `session_id` selects another session, while `store_id` works across sessions. |
| `lcm_expand_query` | Current session; explicit `session_ids` selects up to 20 sessions. |
| `lcm_compute` | Supplied exact evidence refs. |
| `lcm_compile_evidence`, `lcm_evidence_pack` | Baseline exact refs; any retrieval probe uses cross-conversation `lcm_recall`. |

Payload reads also include compression-rotation predecessors; node expansion can follow source rows from earlier sessions.

`lcm_grep` accepts
`session_scope='all'` or `session_scope='session'` as an explicit opt-in for
bounded archive search over rows already present in `lcm.db`: raw messages and,
when no message of another chat holds all the words, saved tool outputs. Once a session id is known, `lcm_load_session` can enumerate that
session's raw transcript in chronological `store_id` pages without a search
query. Use Hermes `session_search` for broad cross-session history outside the
LCM database.

Within the current session, `source` filters raw rows directly and filters
summary nodes by descendant raw-message source lineage. `unknown` is a real
source value, not a wildcard. Legacy blank-source rows are treated as `unknown`.
The `lcm_grep` message search query applies `role`, `time_from`, and `time_to`
before result limiting.
Current-scope full-text search also returns summaries whose covered span overlaps
the time window, inclusive at both ends. With a `role` or `conversation_id` filter,
it returns only raw message hits and reports `summary_results_omitted`.

Tool responses are bounded so one retrieval call cannot flood the main context.

### Lossless raw recovery contract

Lossless recovery means raw content is stored with stable source lineage and can
be recovered in deterministic pages:

- `lcm_expand(node_id=...)` pages immediate sources with `source_offset` and
  `source_limit`
- `lcm_load_session(session_id=...)` pages ordered raw session rows with
  `after_store_id` and `next_cursor`
- oversized raw messages continue with `content_offset`
- `lcm_expand(externalized_ref=...)` pages payload content with `content_offset`
- `lcm_expand_query` uses `context_max_tokens` for auxiliary context and reports
  truncation/pagination hints when needed

Carried-over summary nodes can become current-session content after `/new`, but
their source eligibility still comes from descendant raw messages. Expanding a
carried-over current-session node recovers the original raw message sources even
when those sources still belong to a previous session.

## Use LCM-X memory from Claude Code (read-only)

To keep a memory of your Claude Code sessions themselves, use LCM-X for Claude Code
([Install](#claude-code)). This section reads a Hermes profile's store from Claude Code.

`scripts/lcm_x_mcp.py` is a stdio MCP server over one Hermes profile's LCM-X
store. It serves `lcm_recall`, `lcm_grep`, `lcm_expand`, `lcm_load_session` and
`lcm_describe` with the same schemas and outputs as inside Hermes. It is not in
the Hermes catalog payload, so a catalog install has no `scripts/lcm_x_mcp.py`:
run it from a source checkout of this repository (`git clone
https://github.com/electricsheephq/lcm-x`), with the Hermes venv Python (3.10 or
newer):

```bash
claude mcp add lcm-x -- <hermes-venv-python> <lcm-x-checkout>/scripts/lcm_x_mcp.py \
  --store <path/to/lcm.db> --hermes-home <HERMES_HOME>
```

- **Reads only.** The store is opened read-only, with a fresh connection per tool
  call; the server never migrates, repairs, backfills, checkpoints or creates
  tables, so Hermes stays the only writer, and Hermes' new rows show up on the next
  call. It also reads the profile's externalized payload files and
  `<HERMES_HOME>/.env`, which it reads whole but of which it parses and keeps only
  the `LCM_*` lines and `FASTEMBED_CACHE_PATH`.
- **No active session.** `lcm_grep` defaults to `session_scope='all'`, a `node_id`
  without `session_id` resolves in the node's own session, and externalized
  payloads resolve from any session of the store when the payload directory is
  inside the profile (outside it, a lookup without a session filter returns not
  found).
- **Flags.** Every result starts with `store_uuid` and a `reader` object.
  `reader.degraded` lists `embedding_identity_mismatch` or `provider_unavailable`
  when vectors are off and only full text answers; vectors are used only when the
  locally cached embedding model matches the store's active identity in full, and
  cloud providers are never called. `reader.tokenizer` is `estimate` until the
  tokenizer has loaded. `reader.capabilities` shows optional tables the store
  lacks. Ids may be sent bare or as `<store_uuid>:<id>`; another store's prefix
  is refused.
- **Offline.** If the store's writer is not running and the store's `-wal`/`-shm`
  coordination files are gone (the header is read twice, about 50 ms apart), a
  call returns a `store_offline` error without opening the store (so the reader
  never creates those files), and the next call retries. A reader that opens
  in the instant the agent stops may recreate the two empty coordination files; the
  agent's next start handles them. A store stamped newer than the plugin, or below
  schema v5, is refused with `schema_refused`.

See the [operator guide](docs/operator-guide.md#use-lcm-x-memory-from-claude-code-read-only)
for details.

## OpenClaw/lossless-claw import

LCM-X includes an opt-in operator script for backfilling OpenClaw history into
the local LCM-X SQLite store. It supports two source shapes:

1. **SQLite LCM database** (`--source-db`) for migrations from an existing
   lossless-claw/OpenClaw `lcm.db`.
2. **JSONL session exports** (`--source-jsonl` / `--source-jsonl-dir`) for fresh
   installs, plugin-off catch-up, or migrations where no source SQLite database
   is available.

SQLite source example:

```bash
python scripts/import_lossless_claw.py \
  --source-db "${HOME}/.openclaw/path/to/lcm.db" \
  --target-db "${HOME}/.hermes/lcm.db" \
  --agent sammy
```

JSONL source example:

```bash
python scripts/import_lossless_claw.py \
  --source-jsonl "${HOME}/.openclaw/agents/sammy/sessions/session-a.jsonl" \
  --target-db "${HOME}/.hermes/lcm.db" \
  --agent sammy \
  --json
```

For a directory of session exports:

```bash
python scripts/import_lossless_claw.py \
  --source-jsonl-dir "${HOME}/.openclaw/agents/sammy/sessions" \
  --target-db "${HOME}/.hermes/lcm.db" \
  --agent sammy
```

The script is intentionally conservative:

- dry-run is the default; pass `--apply` to write
- run it against an explicit target DB path, preferably while Hermes is stopped
  for that profile
- writes create a timestamped target DB backup first when the target already
  exists
- SQLite imports can include OpenClaw summaries with `--include-summaries`; this
  migrates compatible summary rows into Hermes `summary_nodes`
- JSONL imports migrate raw message rows only; JSONL does not carry a summary DAG
- imported rows keep explicit provenance in `session_id` and `source`, for
  example `openclaw-lcm:agent:example:<source-session>` or
  `openclaw-jsonl:agent:example:<source-session>`
- the SQLite default provenance identity is the source `conversations.session_id`,
  preserving source session boundaries even when many conversations share one
  `session_key`
- pass `--session-identity session_key` only for SQLite imports when you
  intentionally want conversations with the same source session key grouped into
  one imported LCM session
- reruns are idempotent for the same `--import-id`; the default `import_id` is
  source-path-derived, so pass a stable `--import-id` if you may import the same
  copied DB or JSONL export set from different paths
- `--json` prints a reconciliation report with `scanned`, `eligible`,
  `would_import`, `imported`, `skipped_existing`, `skipped_empty`,
  `invalid_rows`, `warnings`, and summary counters
- changing `--agent`, `--namespace`, or `--session-identity` under the same
  `--import-id` is treated as the same import and will skip already-tracked
  source messages; use a new `--import-id` for a different mapping
- no OpenClaw config or separate secret tables are imported, but raw transcripts,
  summaries, and tool payloads may contain sensitive user data

This is a local archive migration path. It does not make LCM a general memory
provider, and it does not change the per-tool retrieval scopes above.

For databases that already contain large historical tool rows,
`scripts/backfill_externalized_tool_outputs.py` can pre-create native recovery
sidecars without rewriting SQLite. It is dry-run by default, writes a scrubbed
digest/count manifest, is idempotent on repeat apply, and supports guarded
manifest-based rollback. See the [operator guide](docs/operator-guide.md#historical-tool-output-sidecars).

## Troubleshooting

### `hermes plugins` shows `lcm-x (not found)` but LCM tools exist

If `plugins.enabled` contains `hermes-lcm-x`, `context.engine: lcm-x` is set, and
the runtime exposes LCM tools, LCM is loaded. The `lcm-x (not found)` line is a
Hermes host discovery/status mismatch, not an LCM storage or compaction failure.

### `/lcm status` looks unbound after restart

Compatible Hermes gateway hosts expose task-local lane metadata while
dispatching `/lcm`. Once that lane has constructed an agent, `/lcm status`
resolves the same active LCM runtime as `lcm_status`, including its foreground
view while an ignored or stateless side channel is bound. Before the first
normal message constructs an agent, or in a genuinely sessionless process,
`session_id: (unbound)` and `threshold_tokens: (uninitialized)` remain expected.

### `database disk image is malformed` or `file is not a database`

The store is damaged. Stop every Hermes process and follow
[Recover a damaged store](docs/operations/recover-damaged-store.md).
[SQLite audit hook and store locks](docs/sqlite-audit-hook.md).

### Errors in one process after `hermes update` or an LCM-X update

If one process fails after an update while others work, for example with
`ImportError: cannot import name ...`, `TypeError: ... got an unexpected keyword
argument ...`, or `Context engine '...' not found — falling back to built-in
compressor`, check how long that process has been running. A process started
before the update still holds the old Hermes or LCM-X modules in memory and
mixes them with the new files on disk. Restart that process (and the Hermes
gateway). This is separate from the
config case in the [migration section](#migrating-from-hermes-lcm-v023x-and-earlier), where `Context engine 'lcm' not found` means
`config.yaml` still names the old engine.

### Reporting a bug

Run the read-only `/lcm status` and `/lcm doctor` diagnostics, or ask your agent to use
`lcm_status` and `lcm_doctor` with default arguments if slash commands are unavailable.
The other `/lcm` commands are locked by default; never run repair or apply modes to reproduce a bug.
From the next release, ask your Hermes agent to "report a problem with LCM-X"; it shows a draft for your approval.
Search existing issues, then use the [bug report form](https://github.com/electricsheephq/lcm-x/issues/new?template=bug_report.yml).
Include versions and short, redacted excerpts from `hermes logs -n 300 | grep -i lcm`.
For security problems, use the [private advisory form](https://github.com/electricsheephq/lcm-x/security/advisories/new).

## Architecture

The engine sits between Hermes context assembly and the backing conversation
store. It records raw messages, compacts old material into a summary DAG, and
exposes retrieval tools that can drill back into exact stored sources.

<p align="center">
  <img src="docs/architecture.png" alt="LCM-X architecture" width="700">
</p>

<p align="center"><sub>Illustration. The fresh tail defaults to the last 24 messages (<code>LCM_FRESH_TAIL_COUNT</code>) within a token cap (<code>LCM_FRESH_TAIL_MAX_TOKENS</code>). The store is a local SQLite file that keeps every raw message by default. It is not write-protected. The opt-ins listed under <a href="#try-it">Try it</a> (sensitive-pattern redaction, message ignore patterns and the operator's <code>/lcm doctor clean apply</code>) remove content on purpose, and sessions matched by the ignore or stateless session patterns are not stored at all.</sub></p>

## How it works

1. **Ingest** - persist each message in SQLite with FTS metadata
2. **Compact** - summarize older messages outside the fresh tail into D0 leaf
   nodes
3. **Condense** - merge same-depth nodes into higher-depth summaries
4. **Escalate** - shrink oversize summaries from detailed to bullets to
   deterministic truncate
5. **Assemble** - combine system prompt, highest-depth summaries, and fresh tail
6. **Retrieve** - use LCM tools to drill into compacted history or synthesize
   from expanded context

## Documentation

- [Feature overview](docs/features-overview.md) — every feature family, what
  it does, why it exists, and the switch that enables it
- [Agent configuration profiles](docs/agent-config-profiles.md) — copy-paste
  env profiles: coding agent, long-horizon assistant, fully-local, cost-guarded
- [Operator guide](docs/operator-guide.md) — install, activation, full
  configuration reference, diagnostics
- [Retrieval tools reference](docs/retrieval-tools.md) — exact tool contracts
- [Current project state](docs/project-status.md) — stable release,
  separate main-development identity, active work, and proof boundaries
- [Benchmark methodology and results](benchmarks/METHODOLOGY.md) — retrieval
  and judged-QA evaluation contracts, reproduction, and landed result index
- [Embeddings setup](docs/embeddings-setup.md) — free-tier and local embedding
  providers, warmup, backfill
- [LCM paper](https://papers.voltropy.com/LCM)
- [Architecture diagram](docs/architecture.png)
- [Standard compression diagram](docs/standard_compression.png)
- [LCM compression diagram](docs/lcm_compression.png)
- [Contributing guide](CONTRIBUTING.md)
- [Code of conduct](CODE_OF_CONDUCT.md)
- [Security policy](SECURITY.md)
- [Tags](https://github.com/electricsheephq/lcm-x/tags)

## Development

Important files:

```text
plugin.yaml      manifest
__init__.py      plugin registration and slash-command registration
engine.py        LCMEngine main orchestrator
store.py         SQLite message store and FTS
dag.py           summary DAG and FTS
config.py        env var defaults and overrides
command.py       /lcm command handlers
tools.py         lcm_grep, lcm_load_session, lcm_describe, lcm_expand, lcm_expand_query
schemas.py       tool schemas shown to the model
tests/           standalone pytest coverage
```

Run tests:

```bash
pip install pytest numpy
python -m pytest tests/ -v
```

No Hermes Agent checkout is required for the test suite; tests include a
lightweight ABC stub.

## Contributing

Issues and PRs welcome. Bug fixes and correctness improvements are highest
priority. New features should be scoped, backwards-compatible, and tested.

See [CONTRIBUTING.md](CONTRIBUTING.md) for branch, validation, and PR guidance.
See [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) for project conduct expectations
and [SECURITY.md](SECURITY.md) for vulnerability reporting.
See the [releases page](https://github.com/electricsheephq/lcm-x/releases),
[tags page](https://github.com/electricsheephq/lcm-x/tags), and
[CHANGELOG](CHANGELOG.md) for version history. The release marked **Latest** is the current
stable one; verify its exact SHA before installation.

## License

[MIT](LICENSE)

## Star history

<a href="https://www.star-history.com/?repos=electricsheephq%2Flcm-x&type=timeline&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=electricsheephq/lcm-x&type=timeline&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=electricsheephq/lcm-x&type=timeline&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=electricsheephq/lcm-x&type=timeline&legend=top-left" />
 </picture>
</a>
