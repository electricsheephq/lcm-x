# Hindsight embedded daemon: uv environment ownership

Established 2026-11-27 on a Hermes deployment host, written during incident
follow-up and revised after review.

**Authoritative copy:** this file in the repository. It ships as a runtime
payload asset via the release payload-asset allowlist, and the plugin bundle is the
source `register_skill` serves to profiles and the installer seeds skill copies
from, so the content survives re-seeds, re-installs, and tag checkouts. A copy
that lives only in one deployed checkout's working tree does not: it is
untracked by git, dies at the next checkout/stash cycle, and every installed
skill mirror then diverges from it (this note itself died that way once before
landing here).

## Why the daemon re-downloaded ~7 GB of CUDA wheels repeatedly

- Hermes launches the Hindsight memory daemon through
  `hindsight_embed/daemon_embed_manager.py`. When the Hermes venv has no
  `hindsight-api` entry point next to its interpreter, the manager falls
  back to a hard-coded `["uv", "tool", "uvx", "hindsight-api@<version>"]`
  (verified in hindsight_embed 0.10.3; `_find_api_command`). There is no
  plugin config knob to add uv flags or env to that child.
- `uvx`/`uv tool uvx` DOES reuse an installed `uv tool install` env when
  tool name@version matches exactly (verified via `-v` logs: online uvx
  prints "Using existing tool"). The 2026-11-27 CUDA churn was pre-pin
  generations re-resolving after their ephemeral envs were pruned — an
  unconstrained re-resolution picks plain PyPI torch = the CUDA build.
  (An `--offline` probe with a pristine cache fails resolution outright —
  that is offline mode, NOT proof of non-reuse. Don't re-derive the
  mechanism from offline probes.)
- Default uv cache = `~/.cache/uv`, which `uv cache prune` is designed to
  delete. Prune + daemon restart = full re-resolve and re-download.
- `hindsight-api` -> `hindsight-api-slim[all]` -> `sentence-transformers`
  (hard torch requirement) and a local cross-encoder reranker. The default
  PyPI torch on Linux is a CUDA build: torch ~1.15 GB + nvidia/* ~3.0 GB +
  triton ~1.0 GB per generation, on a host with no GPU.
- `HINDSIGHT_API_EMBEDDINGS_LOCAL_FORCE_CPU` /
  `HINDSIGHT_API_RERANKER_LOCAL_FORCE_CPU` in
  `~/.hindsight/profiles/hermes.env` choose CPU at RUNTIME only; they do
  not affect wheel selection. Wheels need an index/constraint pin.

## The layout that stops it

Two writers inject the uv environment, and the daemon runs from whichever
tool dir its spawner carried:

| Path | Role |
|---|---|
| `~/.hermes/.env` | sets `UV_TOOL_DIR=~/.hermes/installs/hindsight-tool` and `UV_CACHE_DIR=~/.hermes/installs/uv-cache`. Loaded by `hermes_cli.env_loader` into os.environ of EVERY Hermes process (gateway, dashboard, workers); the daemon manager copies os.environ into the daemon child. Deliberately contains NO index/constraint — resolution knobs stay in the wrapper (a global index changed every unrelated resolution on the host when it lived here). |
| `~/.local/bin/uvx` | bash wrapper (real binary at `~/.local/bin/uvx.bin`). For argv containing `hindsight-api` it exports (only if unset) `UV_CONSTRAINT=~/.hermes/installs/hindsight-tool/constraints.txt`, `UV_INDEX=https://download.pytorch.org/whl/cpu`, `UV_INDEX_STRATEGY=unsafe-best-match`, and `UV_CACHE_DIR=~/.hermes/installs/uv-cache` as fallback when .env is gone (caches consolidated 2026-11-27; formerly a second private cache that was a byte-duplicate). Other uvx calls pass through untouched. **Scope limit:** the manager's fallback spawns the `uv` binary (`uv tool uvx`), not `uvx`, so the wrapper's exports only reach the daemon when the spawner's own environment already carried them. If the pinned tool env is missing, a fresh resolution on that path runs WITHOUT the CPU constraint and re-pulls CUDA. The mitigation is keeping the pinned env present (the uvx reuse above); recovery is rebuilding it with the recipe below. |
| `~/.config/uv/uv.toml` | `cache-dir = ~/.hermes/installs/uv-cache` — the fallback-for-the-fallback for bare `uv` calls outside Hermes; matches `~/.hermes/.env` so every non-PM uv consumer lands in the ONE shared cache (consolidated 2026-11-27). Keep resolution knobs OUT of this file. |
| `~/.hermes/installs/hindsight-tool/constraints.txt` | `torch==2.15.0+cpu` (cp314 x86_64 wheel verified present on the CPU index). |
| `~/.hindsight/profiles/hermes.env` | `HINDSIGHT_API_EMBEDDINGS_PROVIDER=local`, `HINDSIGHT_API_EMBEDDINGS_LOCAL_FORCE_CPU=true`, `HINDSIGHT_API_RERANKER_LOCAL_FORCE_CPU=true`, `HINDSIGHT_EMBED_API_VERSION=0.10.3`. All `HINDSIGHT_*` keys are forwarded verbatim into the daemon child env. |

**Which environment the daemon actually runs from (verified 2026-11-27):**
there are TWO pinned CPU tool installs because the two observed spawn paths
carry different environments:

- Spawn with `UV_TOOL_DIR` present (the normal case — launcher inherited
  `~/.hermes/.env`): daemon exe is
  `~/.hermes/installs/hindsight-tool/hindsight-api/bin/python`. This is the
  `uv tool install hindsight-api==0.10.3` env (receipt:
  `~/.hermes/installs/hindsight-tool/hindsight-api/uv-receipt.toml`, records
  constraints + CPU index + unsafe-best-match).
- Spawn WITHOUT it (e.g. from a shell that never sourced `~/.hermes/.env`):
  uvx falls to the default tool dir and runs
  `~/.local/share/uv/tools/hindsight-api/bin/python`. Also CPU-pinned
  (built through the wrapper).

Both answer `2.15.0+cpu None` and carry no `nvidia/` or `triton/` dirs, so
either spawn is safe — but check the running process against this table
instead of assuming. Identify the environment from the daemon's command line
(`ps -o command= -p <pid>` — its argv carries the env path) rather than from
`readlink /proc/<pid>/exe`: on uv-managed interpreters `/proc/<pid>/exe`
resolves to the shared base interpreter (a real file under the uv python
dir), not to the venv, so it names the interpreter, not the environment. One
uv CACHE serves the daemon chain: `~/.hermes/installs/uv-cache` (from
`~/.hermes/.env`, `uv.toml`, and the wrapper — holds `torch-2.15.0+cpu`;
both tool envs hardlink its archive-v0 entries, verified by (dev,ino) census
2026-11-27). A private second cache that was a byte-duplicate of it was
deleted 2026-11-27 (census proved zero external hardlinks first, daemon
stayed healthy through the purge; 2.3 GiB reclaimed). Hermes PM keeps its own
machine cache `~/.hermes/cache/uv` (code-fixed via `pm/packages.py:uv_cache_path()`).
A bare `~/.cache/uv` may reappear empty — harmless; keep it unused.

## Reclaiming CUDA payload from a uv cache

`uv cache prune` does NOT reclaim wheel-archive generations whose
bookkeeping still looks referenced — it answers "No unused entries found"
while gigabytes of dead CUDA archives sit in `archive-v0`. Use uv's
package-scoped removal instead (it removes archive + wheels-v7 entries
together, no hand-deleting):

```bash
uv cache clean --cache-dir <CACHE> torch triton \
  nvidia-cublas nvidia-nvjitlink nvidia-nvtx nvidia-cusparselt-cu13 \
  nvidia-cufft nvidia-cusolver nvidia-cudnn-cu13 nvidia-cuda-runtime \
  nvidia-cusparse nvidia-cufile nvidia-cuda-nvrtc nvidia-ml-py \
  nvidia-nvshmem-cu13 nvidia-cuda-cupti nvidia-cuda-cccl nvidia-nccl-cu13
```

Proven 2026-11-27 on a retired private cache directory before its contents
consolidated onto `~/.hermes/installs/uv-cache`:
"Removed 15943 files (5.1GiB)", cache 8197 MB -> 3019 MB, disk 17G -> 22G
avail, daemon restarted through the clean with zero downloads. Before removing,
verify no env references the archives: `find <tool dirs> <cache>/environments-v2
-type l | grep <archive-hash>` and a `/proc/*/exe` scan; a CPU tool env
never links a CUDA archive. `uv cache clean <cache> torch` is safe when the
live envs are +cpu. The +cpu protection holds only while a pinned tool env
exists (uv reuses it) or after a rebuild through the recipe below; a fresh
resolution with the pinned env missing — the manager's `uv tool uvx` fallback
above — runs WITHOUT the constraint and re-pulls CUDA. So if an env is lost,
restore it with the rebuild recipe below rather than letting the fallback
re-resolve.

## Drift checks / restore recipe

- If a uv upgrade re-materialises `~/.local/bin/uvx` over the wrapper (file
  becomes a stripped ELF again), the CPU pin for *fresh resolutions* silently
  regresses. Restore: `mv ~/.local/bin/uvx ~/.local/bin/uvx.bin`, re-create
  the wrapper per the table above, `chmod +x`. (`~/.hermes/.env` still holds
  the tool dir + caches; the installed envs stay CPU unless re-resolved
  without the constraint.)
- Verify a running daemon env is CPU-only: take the env path from
  `ps -o command= -p <pid>` argv (see the note above on
  `/proc/<pid>/exe`), then `ls <that env>/lib/python*/site-packages/` must
  have NO `nvidia/` or `triton/` dirs, and the dist-info must be
  `torch-2.15.0+cpu.dist-info`.
- Torch can be re-pinned by bumping the single line in
  `constraints.txt` to a `+cpu` version listed at
  `https://download.pytorch.org/whl/cpu/torch/`.
- To rebuild a pinned tool install deliberately, rebuild the env your
  spawner actually uses — both, if both spawn paths are live. Hermes tool
  dir (spawn that inherited `~/.hermes/.env`):

  ```bash
  UV_TOOL_DIR=~/.hermes/installs/hindsight-tool uv tool install \
    --constraints ~/.hermes/installs/hindsight-tool/constraints.txt \
    --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
    hindsight-api==0.10.3
  ```

  Default uv tool dir (spawn WITHOUT `UV_TOOL_DIR`; recreates
  `~/.local/share/uv/tools/hindsight-api`; same pin, with `UV_TOOL_DIR`
  unset so uv resolves the default dir):

  ```bash
  env -u UV_TOOL_DIR uv tool install \
    --constraints ~/.hermes/installs/hindsight-tool/constraints.txt \
    --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
    hindsight-api==0.10.3
  ```

  (exact-version argument; add `--force` to recreate an existing env.
  Verified against uv 0.13.6.)

## Related surfaces

- Daemon log: `~/.hindsight/profiles/hermes.log` (shows `Downloading ...`
  lines on env rebuild; absence across a restart is the cheap health
  signal).
- Plugin entry: `~/.hermes/plugins/hindsight/embedded.py`.
- The Hermes-managed uv copies under `~/.hermes/tools/uv-*` and Hermes's OWN
  plugin packages use `~/.hermes/installs/<hash>/environments/...` envs; do
  not conflate them with the daemon's uvx env.
