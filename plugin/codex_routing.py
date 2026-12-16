"""Codex OAuth route detection.

Isolated from ``engine.py`` (WS5 seam) so the Codex-specific routing checks —
which provider is the ChatGPT Codex OAuth route and which model slugs on it
get the gpt-5.5 threshold auto-raise — live in one cohesive place. These are
pure helpers with no engine state; ``compaction_policy.py`` composes them with
the compaction threshold policy. LCM budgets against the context length the
host passes on this route, as on every other provider (#3596).
"""

from __future__ import annotations


def _bare_model_slug(model: str | None) -> str:
    return (model or "").strip().lower().rsplit("/", 1)[-1]


def _is_openai_codex_route(provider: str | None) -> bool:
    return (provider or "").strip().lower() == "openai-codex"


def _is_codex_gpt55_route(model: str | None, provider: str | None) -> bool:
    """Return True for gpt-5.5 on ChatGPT Codex OAuth, mirroring Hermes core."""
    if not _is_openai_codex_route(provider):
        return False
    bare_model = _bare_model_slug(model)
    return (
        bare_model == "gpt-5.5"
        or bare_model.startswith("gpt-5.5-")
        or bare_model.startswith("gpt-5.5.")
    )
