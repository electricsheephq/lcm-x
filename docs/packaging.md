# Packaging and distribution posture

## Current decision

LCM-X intentionally remains a clone-or-symlink Hermes user plugin for now. From
v0.24.0 the plugin name and install directory are `hermes-lcm-x` and the context
engine is `lcm-x` (#471; breaking for configs that enable only `hermes-lcm` — see
the operator guide's migration section). The supported install path is:

```bash
git clone https://github.com/electricsheephq/lcm-x \
  ~/.hermes/plugins/hermes-lcm-x
```

For profile-specific installs, clone under `~/.hermes/profiles/<profile>/plugins/hermes-lcm-x`. For development checkouts, `scripts/install.sh` links core and its skill under the `HERMES_HOME` root (default `~/.hermes`), or its named `HERMES_PROFILE`. With a root-shaped home, unset or `default` explicitly targets the root despite sticky host profile selection. It refuses conflicting paths, enables core through the host unless a separate older copy needs migration, and natively installs the optional companion with host-owned consent. Companion failure prints a retry and preserves core full-text operation; context-engine selection stays manual. It never deletes legacy files.
A profile-shaped `HERMES_HOME=<root>/profiles/<name>` selects that profile; a conflicting `HERMES_PROFILE` is refused before links.

Installer profile names must be canonical lowercase, unpadded ASCII (1–64
letters/digits, `_` or `-` after the first character). Use `default` for `Default`
and `work` for padded `Work`; other spellings are refused before links or host calls.

On Windows, `scripts\install.ps1` (PowerShell 7.2+) does the same against `%LOCALAPPDATA%\hermes` (or `HERMES_HOME`), using symbolic links or, where those are not permitted, directory junctions.

## Why not pip-style packaging yet?

The repository is a Hermes plugin, not a standalone Python application. Runtime discovery currently depends on:

- `plugin.yaml` declaring the plugin name and registered tools
- the repo root containing `__init__.py` for Hermes plugin registration
- the operator placing or symlinking the checkout into Hermes' plugin search path
- no required third-party runtime dependencies beyond Python 3.11+ and optional accelerators such as `tiktoken` and `regex`

The repository deliberately has no `pyproject.toml` or package metadata. Package metadata waits until Hermes plugin packaging/discovery has a stable target for pip-installed plugins: adding generic Python packaging before the host install contract is clear would create a second install story without making first-run activation simpler.

The lint settings live in `ruff.toml` for the same reason. Hermes' package manager (`pm/`, after v2026.9.24) treats any plugin checkout with a `pyproject.toml` as a uv workspace member. It adds a `[project]` name to a member's `pyproject.toml` and keeps its other fields. A lint-only file has no `[project]` table, so the result has a name and no `version`, `uv lock` rejects it, and the Hermes update adds `hermes-lcm-x` to `plugins.disabled` (#631). Do not add a `pyproject.toml` back; `tests/test_issue_631_not_a_pm_member.py` guards this.

## Next packaging step

Make packaging a separate implementation lane only when one of these is true:

1. Hermes Agent documents a stable pip/distribution entrypoint for plugins.
2. Users need version-pinned installs without direct git checkouts.
3. Release automation needs packaged artifacts beyond GitHub tags/releases.

The narrow next step would be packaging metadata plus tests that prove a packaged install still exposes `hermes-lcm-x`, context engine `lcm-x`, and 13 default LCM tools (16 with assertion, adaptive-retrieval and entities flags on) through `hermes plugins`. The manifest still declares all 16. Until then, clone/symlink remains the documented path.

## Current install and update references

- Quickstart: [README](../README.md)
- Detailed install/update/verify: [Operator guide](operator-guide.md)
- Standalone install script contract: [`tests/test_packaging_install.py`](../tests/test_packaging_install.py)
