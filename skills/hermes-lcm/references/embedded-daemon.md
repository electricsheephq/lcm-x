# Hindsight embedded daemon: uv environment ownership (t_9a594422)

Established 2026-11-27 on the Hermes VM (code-monkey, round-3 revision after
principal-engineer review of kanban card t_9a594422).

**Authoritative copy:** `~/.hermes/plugins/hermes-lcm-x/skills/hermes-lcm/references/embedded-daemon.md`
(the plugin bundle that `register_skill` serves to every profile and the
installer seeds profile copies from). The nine profile/default copies listed
under "Copies of this reference" are mirrors; if they disagree, this file wins.
Durable route: land this file in upstream `electricsheephq/lcm-x` under
`skills/hermes-lcm/references/` — until then every copy is VM-local and a
re-seed from the plugin bundle (or a re-install) drops it from the profile
copies, because the bundle is what seeds them.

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

## The layout that stops it (all paths on the Hermes VM)

Two writers inject the uv environment, and the daemon runs from whichever
tool dir its spawner carried:

| Path | Role |
|---|---|
| `~/.hermes/.env` | sets `UV_TOOL_DIR=/home/claude/.hermes/installs/hindsight-tool` and `UV_CACHE_DIR=/home/claude/.hermes/installs/uv-cache`. Loaded by `hermes_cli.env_loader` into os.environ of EVERY Hermes process (gateway, dashboard, workers); the daemon manager copies os.environ into the daemon child. Deliberately contains NO index/constraint — resolution knobs stay in the wrapper (t_2644d83f first-index-wins lesson). |
| `~/.local/bin/uvx` | bash wrapper (real binary at `~/.local/bin/uvx.bin`). For argv containing `hindsight-api` it exports (only if unset) `UV_CONSTRAINT=~/.hermes/installs/hindsight-tool/constraints.txt`, `UV_INDEX=https://download.pytorch.org/whl/cpu`, `UV_INDEX_STRATEGY=unsafe-best-match`, and `UV_CACHE_DIR=~/.hermes/installs/hindsight-tool/cache` as fallback when .env/uv.toml are gone. Other uvx calls pass through untouched. |
| `~/.config/uv/uv.toml` | `cache-dir = /home/claude/.hermes/installs/hindsight-tool/cache` (the moved old `~/.cache/uv`, `mv`'d intact) — the fallback-for-the-fallback for bare `uv` calls outside Hermes. Keep resolution knobs OUT of this file. |
| `~/.hermes/installs/hindsight-tool/constraints.txt` | `torch==2.15.0+cpu` (cp314 x86_64 wheel verified present on the CPU index). |
| `~/.hindsight/profiles/hermes.env` | `HINDSIGHT_API_EMBEDDINGS_PROVIDER=local`, `HINDSIGHT_API_EMBEDDINGS_LOCAL_FORCE_CPU=true`, `HINDSIGHT_API_RERANKER_LOCAL_FORCE_CPU=true`, `HINDSIGHT_EMBED_API_VERSION=0.10.3`. All `HINDSIGHT_*` keys are forwarded verbatim into the daemon child env. |

**Which environment the daemon actually runs from (verified 2026-11-27):**
there are TWO pinned CPU tool installs because the two observed spawn paths
carry different environments:

- Spawn with `UV_TOOL_DIR` present (the normal case — launcher inherited
  `~/.hermes/.env`): daemon exe is
  `~/.hermes/installs/hindsight-tool/hindsight-api/bin/python`. This is the
  `uv tool install --pin hindsight-api==0.10.3` env (receipt:
  `~/.hermes/installs/hindsight-tool/hindsight-api/uv-receipt.toml`, records
  constraints + CPU index + unsafe-best-match).
- Spawn WITHOUT it (e.g. from a shell that never sourced `~/.hermes/.env`):
  uvx falls to the default tool dir and runs
  `~/.local/share/uv/tools/hindsight-api/bin/python`. Also CPU-pinned
  (built through the wrapper).

Both answer `2.15.0+cpu None` and carry no `nvidia/` or `triton/` dirs, so
either spawn is safe — but check `readlink /proc/<pid>/exe` against this
table instead of assuming. Two uv CACHES exist too:
`~/.hermes/installs/uv-cache` (from `~/.hermes/.env`, holds `torch-2.15.0+cpu`)
and `~/.hermes/installs/hindsight-tool/cache` (from uv.toml/wrapper, the
relocated old `~/.cache/uv`). A bare `~/.cache/uv` may reappear empty after
the move — harmless; uv.toml + env keep it unused.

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

Proven 2026-11-27 on `~/.hermes/installs/hindsight-tool/cache`: "Removed
15943 files (5.1GiB)", cache 8197 MB -> 3019 MB, disk 17G -> 22G avail,
daemon restarted through the clean with zero downloads. Before removing,
verify no env references the archives: `find <tool dirs> <cache>/environments-v2
-type l | grep <archive-hash>` and a `/proc/*/exe` scan; a CPU tool env
never links a CUDA archive. `uv cache clean <cache> torch` is safe when the
live envs are +cpu — the constraint pins +cpu, so a rebuild cannot pull
cu132 back.

## Drift checks / restore recipe

- If a uv upgrade re-materialises `~/.local/bin/uvx` over the wrapper (file
  becomes a stripped ELF again), the CPU pin for *fresh resolutions* silently
  regresses. Restore: `mv ~/.local/bin/uvx ~/.local/bin/uvx.bin`, re-create
  the wrapper per the table above, `chmod +x`. (`~/.hermes/.env` still holds
  the tool dir + caches; the installed envs stay CPU unless re-resolved
  without the constraint.)
- Verify a running daemon env is CPU-only:
  `readlink /proc/<pid>/exe` should land in one of the two tool-env paths
  above (an ephemeral `.../cache/archive-v0/<hash>/bin/python` is acceptable
  only if it is CPU-pinned), `ls <that env>/lib/python*/site-packages/` must
  have NO `nvidia/` or `triton/` dirs, and the dist-info must be
  `torch-2.15.0+cpu.dist-info`.
- Torch can be re-pinned by bumping the single line in
  `constraints.txt` to a `+cpu` version listed at
  `https://download.pytorch.org/whl/cpu/torch/`.
- To rebuild the pinned tool install deliberately:
  `UV_TOOL_DIR=~/.hermes/installs/hindsight-tool uv tool install --pin \
  --constraints ~/.hermes/installs/hindsight-tool/constraints.txt \
  --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
  hindsight-api==0.10.3`

## Copies of this reference

Authoritative: `~/.hermes/plugins/hermes-lcm-x/skills/hermes-lcm/references/embedded-daemon.md`.
Mirrors (sync from the authoritative file):
`~/.hermes/plugins/hermes-lcm/skills/hermes-lcm/references/` (legacy plugin
bundle) and `references/embedded-daemon.md` inside `hermes-lcm/` under
`~/.hermes/skills/` plus each of the eight profile dirs
(`code-monkey, principal-engineer, qa, ops, bones, rorschach, designer,
mad-shopper`). Sync one-liner:

```bash
SRC=~/.hermes/plugins/hermes-lcm-x/skills/hermes-lcm/references/embedded-daemon.md
for d in ~/.hermes/plugins/hermes-lcm/skills/hermes-lcm ~/.hermes/skills/hermes-lcm \
         ~/.hermes/profiles/*/skills/hermes-lcm; do
  [ -d "$d" ] && mkdir -p "$d/references" && cp "$SRC" "$d/references/embedded-daemon.md"
done
```

## Related surfaces

- Daemon log: `~/.hindsight/profiles/hermes.log` (shows `Downloading ...`
  lines on env rebuild; absence across a restart is the cheap health
  signal).
- Plugin entry (both mirrors are hardlinks/symlinks of the same tree):
  `~/.hermes/plugins/hindsight/embedded.py`.
- The Hermes-managed uv copies under `~/.hermes/tools/uv-*` and Hermes's OWN
  plugin packages use `~/.hermes/installs/<hash>/environments/...` envs; do
  not conflate them with the daemon's uvx env.
