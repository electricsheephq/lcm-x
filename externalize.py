"""Helpers for optional large-payload externalization.

Externalization started as a pre-compaction serializer guard for oversized tool
outputs. The same durable payload format is also used by the ingest path so
obvious oversized content can be kept out of SQLite/FTS while still being
recoverable through the LCM inspection and expansion tools.
"""

from __future__ import annotations

import codecs
import contextvars
import fnmatch
from contextlib import contextmanager
import hashlib
import json
import logging
import math
import os
import re
import stat
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, BinaryIO, Dict

try:
    from .config import containment_base_dir
    from .message_content import canonical_text
except ImportError:  # Standalone reliability scorer / older bench imports.
    from config import containment_base_dir
    from message_content import canonical_text

DEFAULT_LARGE_OUTPUT_DIRNAME = "lcm-large-outputs"
_EXTERNALIZED_OPENER_RE = re.compile(r"\[(?:Externalized|GC'd externalized) (?:tool output|payload):")
_EXTERNALIZED_REF_RE = re.compile(_EXTERNALIZED_OPENER_RE.pattern + r".*?;\s*ref=([^;\]\s]+)\]")
_EXTERNALIZED_SEARCH_HEADER_BYTES = 64 * 1024
_EXTERNALIZED_SEARCH_TAIL_BYTES = 64 * 1024

_payload_lookup_memo: contextvars.ContextVar[dict[Path, tuple[dict[str, set[str]], set[str]]] | None] = (
    contextvars.ContextVar("lcm_payload_lookup_memo", default=None)
)
_PAYLOAD_NAME_PREFIX_RE = re.compile(r"(?<=_)[0-9a-f]{12}(?=_)")


@contextmanager
def payload_lookup_scope():
    """Reuse one directory index within an assembly, including nested scopes."""
    if _payload_lookup_memo.get() is not None:
        yield
        return
    token = _payload_lookup_memo.set({})
    try:
        yield
    finally:
        _payload_lookup_memo.reset(token)


def _index_payload_name(index: dict[str, set[str]], name: str) -> None:
    # Index every matching segment, not just filenames minted by this module:
    # the lookup's *_{digest_prefix}_*.json glob accepts arbitrary surrounding text.
    if not name.endswith(".json"):
        return
    for match in _PAYLOAD_NAME_PREFIX_RE.finditer(name):
        index.setdefault(match.group(), set()).add(name)


def _payload_lookup_candidates(storage_dir: Path, digest_prefix: str):
    memo = _payload_lookup_memo.get()
    if memo is None:
        yield sorted(storage_dir.glob(f"*_{digest_prefix}_*.json"))
        return
    if storage_dir not in memo:
        index: dict[str, set[str]] = {}
        try:
            with os.scandir(storage_dir) as entries:
                for entry in entries:
                    _index_payload_name(index, entry.name)
        except OSError:
            pass  # The existing glob below remains the miss fallback.
        memo[storage_dir] = (index, set())
    index, globbed = memo[storage_dir]
    yield [storage_dir / name for name in sorted(index.get(digest_prefix, ()))]
    # Reached only when none of the indexed candidates passed the existing checks.
    # Another process's writes after this digest's glob wait until the next scope;
    # this module's writes keep the index current throughout the scope.
    if digest_prefix in globbed:
        return
    candidates = sorted(storage_dir.glob(f"*_{digest_prefix}_*.json"))
    for path in candidates:
        _index_payload_name(index, path.name)
    globbed.add(digest_prefix)
    yield candidates


def _placeholder_metadata(value: Any) -> str:
    text = str(value or "?")
    safe = re.sub(r"[^A-Za-z0-9_.:/-]+", "-", text).strip("-")
    return (safe or "?")[:120]


logger = logging.getLogger(__name__)


def _tool_call_stub(tool_call_id: str) -> str:
    return (tool_call_id or "tool-result").replace("/", "-").replace(":", "-")[:48]


def _safe_stub(value: str, fallback: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "-", (value or "").strip())
    return (text or fallback)[:48]


def _content_digest_prefix(content: str) -> str:
    return hashlib.sha256(canonical_text(content or "").encode("utf-8")).hexdigest()[:12]


# Every payload filename this module mints -- ``externalize_ingest_payload`` and both
# branches of ``maybe_externalize_payload`` -- is built as
#     f"{time.strftime('%Y%m%d_%H%M%S')}_{stub...}_{_content_digest_prefix(...)}_{time.time_ns():x}.json"
# so the date_time head, the 12-hex content digest, and the hex nanosecond suffix are
# invariant across all three. That makes the ref name itself carry generation
# provenance: a scanner can tell an LCM-minted ref from a hand-written docs example
# without touching the filesystem, which is the only way a ref stays diagnosable after
# its payload file is deleted or GC'd. Keep this in sync with the three minting sites.
_GENERATED_PAYLOAD_REF_RE = re.compile(r"\d{8}_\d{6}_.+_[0-9a-f]{12}_[0-9a-f]+\.json")


def is_generated_payload_ref_name(ref: str) -> bool:
    """Return true when ``ref`` has the filename shape this module mints.

    Existence of the payload file is deliberately not consulted: the caller that
    needs this predicate is diagnosing refs whose file is *gone*.
    """
    if not isinstance(ref, str) or not ref:
        return False
    return bool(_GENERATED_PAYLOAD_REF_RE.fullmatch(Path(ref).name))


def _preview_sha256(preview_prefix: Any) -> str:
    if not preview_prefix:
        return ""
    return hashlib.sha256(str(preview_prefix).encode("utf-8")).hexdigest()


def _fsync_directory(path: Path) -> None:
    if os.name == "nt":
        # Windows cannot use this POSIX directory-fsync path: opening a
        # directory requires Windows-specific handle semantics
        # (FILE_FLAG_BACKUP_SEMANTICS) not exposed by this os.open() call.
        # The payload file itself has already been fsynced by the caller.
        # Skip the parent-directory fsync on Windows; crash-durability
        # semantics therefore differ from the POSIX path.
        return
    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    dir_fd = os.open(path, flags)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _missing_directory_components(path: Path) -> list[Path]:
    missing: list[Path] = []
    current = path
    while not current.exists():
        missing.append(current)
        parent = current.parent
        if parent == current:
            break
        current = parent
    return list(reversed(missing))


_WARNED_EXTERNALIZATION_PATHS: set[str] = set()


def _warn_externalization_path_outside_base(path: Path, allowed_base: Path) -> None:
    key = str(path)
    if key in _WARNED_EXTERNALIZATION_PATHS:
        return
    _WARNED_EXTERNALIZATION_PATHS.add(key)
    logger.warning(
        "LCM externalized-payload path %s is outside the hermes_home base %s; "
        "set LCM_HERMES_BASE_DIR to enforce strict containment",
        path,
        allowed_base,
    )


def get_large_output_storage_dir(config, hermes_home: str = "", *, create: bool) -> Path:
    configured = getattr(config, "large_output_externalization_path", "") or ""
    if configured:
        path = Path(configured).expanduser().resolve()
        # Check containment for configured paths when LCM_HERMES_BASE_DIR is set
        env_base = containment_base_dir()
        if env_base:
            allowed_base = Path(env_base).expanduser().resolve()
            try:
                path.relative_to(allowed_base)
            except ValueError:
                raise ValueError(f"Path {path} is not within allowed base {allowed_base}")
        elif hermes_home:
            # No explicit base configured: hermes_home is the natural default
            # containment root. A configured path may legitimately point to
            # another volume, so warn (once) rather than break a running
            # deployment; set LCM_HERMES_BASE_DIR to enforce strictly.
            allowed_base = Path(hermes_home).expanduser().resolve()
            try:
                path.relative_to(allowed_base)
            except ValueError:
                _warn_externalization_path_outside_base(path, allowed_base)
    else:
        base = Path(hermes_home).expanduser().resolve() if hermes_home else Path("~/.hermes").expanduser().resolve()
        path = base / DEFAULT_LARGE_OUTPUT_DIRNAME
        # Check containment within allowed base for default/hermes_home-based paths
        # Only enforced when LCM_HERMES_BASE_DIR is explicitly set
        env_base = containment_base_dir()
        if env_base:
            allowed_base = Path(env_base).expanduser().resolve()
            try:
                path.relative_to(allowed_base)
            except ValueError:
                raise ValueError(f"Path {path} is not within allowed base {allowed_base}")
    if create:
        missing_dirs = _missing_directory_components(path)
        path.mkdir(parents=True, exist_ok=True)
        for created_dir in missing_dirs:
            _fsync_directory(created_dir.parent)
        try:
            path.chmod(0o700)
        except OSError as exc:
            logger.warning("Could not restrict LCM externalized payload directory permissions for %s: %s", path, exc)
    return path


def _unlink_partial_payload(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("Could not remove partial LCM externalized payload %s: %s", path, exc)


def _write_externalized_payload(path: Path, payload: Dict[str, Any]) -> None:
    data = canonical_text(json.dumps(payload, ensure_ascii=False, indent=2))
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            fd = -1
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        _fsync_directory(path.parent)
    except OSError:
        _unlink_partial_payload(path)
        raise
    finally:
        if fd >= 0:
            os.close(fd)
    memo = _payload_lookup_memo.get()
    if memo is not None and path.parent in memo:
        _index_payload_name(memo[path.parent][0], path.name)


def _replace_externalized_payload(path: Path, payload: Dict[str, Any]) -> None:
    tmp_path = path.with_name(f"{path.name}.{time.time_ns():x}.tmp")
    try:
        _write_externalized_payload(tmp_path, payload)
        tmp_path.replace(path)
        _fsync_directory(path.parent)
    except OSError:
        _unlink_partial_payload(tmp_path)
        raise


def _persisted_output_marker_entry_from_metadata(metadata: Dict[str, Any] | None) -> Dict[str, Any] | None:
    if not metadata:
        return None
    source_path = metadata.get("persisted_output_source_path")
    expected_chars = metadata.get("persisted_output_expected_chars")
    preview_sha256 = metadata.get("persisted_output_preview_sha256") or _preview_sha256(
        metadata.get("persisted_output_preview_prefix")
    )
    redacted_preview_sha256 = metadata.get("persisted_output_redacted_preview_sha256")
    file_size = metadata.get("persisted_output_file_size")
    file_mtime_ns = metadata.get("persisted_output_file_mtime_ns")
    file_ctime_ns = metadata.get("persisted_output_file_ctime_ns")

    if source_path is None or expected_chars is None:
        return None
    try:
        expected_chars = int(expected_chars)
    except (TypeError, ValueError):
        return None
    source_path = str(source_path)
    if not source_path:
        return None
    entry = {
        "source_path": source_path,
        "expected_chars": expected_chars,
    }
    if preview_sha256:
        entry["preview_sha256"] = str(preview_sha256)
    if redacted_preview_sha256:
        entry["redacted_preview_sha256"] = str(redacted_preview_sha256)
    if file_size is not None:
        try:
            entry["file_size"] = int(file_size)
        except (TypeError, ValueError):
            pass
    if file_mtime_ns is not None:
        try:
            entry["file_mtime_ns"] = int(file_mtime_ns)
        except (TypeError, ValueError):
            pass
    if file_ctime_ns is not None:
        try:
            entry["file_ctime_ns"] = int(file_ctime_ns)
        except (TypeError, ValueError):
            pass
    return entry


def _persisted_output_marker_entries(
    payload: Dict[str, Any],
    *,
    include_legacy_preview_prefix: bool = False,
) -> list[Dict[str, Any]]:
    entries: list[Dict[str, Any]] = []
    seen: set[tuple[str, int, str, str, int | None, int | None, int | None]] = set()
    try:
        from .ingest_protection import _has_lossy_sensitive_redaction
    except Exception:
        _has_lossy_sensitive_redaction = None  # type: ignore[assignment]
    payload_content_has_lossy_redaction = bool(
        _has_lossy_sensitive_redaction
        and _has_lossy_sensitive_redaction(str(payload.get("content") or ""))
    )

    def add(
        source_path: Any,
        expected_chars: Any,
        preview_prefix: Any = None,
        preview_sha256: Any = None,
        redacted_preview_sha256: Any = None,
        file_size: Any = None,
        file_mtime_ns: Any = None,
        file_ctime_ns: Any = None,
    ) -> None:
        if source_path is None or expected_chars is None:
            return
        try:
            chars = int(expected_chars)
        except (TypeError, ValueError):
            return
        source = str(source_path)
        if not source:
            return
        preview_digest = "" if payload_content_has_lossy_redaction else str(preview_sha256 or "")
        if not preview_digest and preview_prefix and not payload_content_has_lossy_redaction:
            preview_digest = _preview_sha256(preview_prefix)
        redacted_preview_digest = str(redacted_preview_sha256 or "")
        try:
            size = int(file_size) if file_size is not None else None
        except (TypeError, ValueError):
            size = None
        try:
            mtime_ns = int(file_mtime_ns) if file_mtime_ns is not None else None
        except (TypeError, ValueError):
            mtime_ns = None
        try:
            ctime_ns = int(file_ctime_ns) if file_ctime_ns is not None else None
        except (TypeError, ValueError):
            ctime_ns = None
        key = (source, chars, preview_digest, redacted_preview_digest, size, mtime_ns, ctime_ns)
        if key in seen:
            return
        seen.add(key)
        entry = {"source_path": source, "expected_chars": chars}
        if preview_digest:
            entry["preview_sha256"] = preview_digest
        if redacted_preview_digest:
            entry["redacted_preview_sha256"] = redacted_preview_digest
        if size is not None:
            entry["file_size"] = size
        if mtime_ns is not None:
            entry["file_mtime_ns"] = mtime_ns
        if ctime_ns is not None:
            entry["file_ctime_ns"] = ctime_ns
        if include_legacy_preview_prefix and preview_prefix:
            entry["legacy_preview_prefix"] = str(preview_prefix)
        entries.append(entry)

    add(
        payload.get("persisted_output_source_path"),
        payload.get("persisted_output_expected_chars"),
        payload.get("persisted_output_preview_prefix"),
        payload.get("persisted_output_preview_sha256"),
        payload.get("persisted_output_redacted_preview_sha256"),
        payload.get("persisted_output_file_size"),
        payload.get("persisted_output_file_mtime_ns"),
        payload.get("persisted_output_file_ctime_ns"),
    )
    markers = payload.get("persisted_output_markers")
    if isinstance(markers, list):
        for marker in markers:
            if not isinstance(marker, dict):
                continue
            add(
                marker.get("source_path"),
                marker.get("expected_chars"),
                marker.get("preview_prefix"),
                marker.get("preview_sha256"),
                marker.get("redacted_preview_sha256"),
                marker.get("file_size"),
                marker.get("file_mtime_ns"),
                marker.get("file_ctime_ns"),
            )
    return entries


def _safe_persisted_output_metadata(metadata: Dict[str, Any] | None) -> Dict[str, Any]:
    marker = _persisted_output_marker_entry_from_metadata(metadata)
    if marker is None:
        return {}
    safe = {
        "persisted_output_source_path": marker["source_path"],
        "persisted_output_expected_chars": marker["expected_chars"],
    }
    if marker.get("preview_sha256"):
        safe["persisted_output_preview_sha256"] = marker["preview_sha256"]
    if marker.get("redacted_preview_sha256"):
        safe["persisted_output_redacted_preview_sha256"] = marker["redacted_preview_sha256"]
    if marker.get("file_size") is not None:
        safe["persisted_output_file_size"] = marker["file_size"]
    if marker.get("file_mtime_ns") is not None:
        safe["persisted_output_file_mtime_ns"] = marker["file_mtime_ns"]
    if marker.get("file_ctime_ns") is not None:
        safe["persisted_output_file_ctime_ns"] = marker["file_ctime_ns"]
    return safe


def _redacted_legacy_preview_sha256(marker: Dict[str, Any], config) -> str:
    legacy_preview_prefix = marker.get("legacy_preview_prefix")
    if not legacy_preview_prefix:
        return ""
    try:
        from .ingest_protection import _has_lossy_sensitive_redaction, redact_sensitive_value
    except Exception:
        return ""
    redacted_preview = redact_sensitive_value(
        str(legacy_preview_prefix),
        config,
        parse_json_strings=False,
    )
    if _has_lossy_sensitive_redaction(str(redacted_preview)):
        return ""
    return _preview_sha256(redacted_preview)


def _persisted_output_marker_matches_preview_digest(
    marker: Dict[str, Any],
    preview_sha256: str,
    *,
    config,
    allow_redacted_preview_match: bool = True,
) -> bool:
    if not preview_sha256:
        return False
    if preview_sha256 == str(marker.get("preview_sha256") or ""):
        return True
    if not allow_redacted_preview_match:
        return False
    if preview_sha256 == str(marker.get("redacted_preview_sha256") or ""):
        return True
    return preview_sha256 == _redacted_legacy_preview_sha256(marker, config)


def _marker_file_not_newer_than_payload(marker: Dict[str, Any], payload: Dict[str, Any]) -> bool:
    """Return true when a live marker file still matches the durable payload era."""
    source_path = marker.get("source_path")
    created_at = payload.get("created_at")
    if not source_path or created_at is None:
        return False
    try:
        current_stat = Path(str(source_path)).stat()
        marker_size = marker.get("file_size")
        marker_mtime_ns = marker.get("file_mtime_ns")
        marker_ctime_ns = marker.get("file_ctime_ns")
        if marker_size is None or marker_mtime_ns is None or marker_ctime_ns is None:
            return False
        return (
            int(current_stat.st_size) == int(marker_size)
            and int(current_stat.st_mtime_ns) == int(marker_mtime_ns)
            and int(current_stat.st_ctime_ns) == int(marker_ctime_ns)
        )
    except (OSError, TypeError, ValueError):
        return False


def _sanitize_persisted_output_marker_metadata(payload: Dict[str, Any]) -> bool:
    """Remove legacy raw persisted-output previews from durable metadata.

    Older payloads stored marker preview text as ``preview_prefix``. That preview
    is enough to leak secrets when the recovered content itself has been
    redacted, so durable metadata now stores only SHA-256 proofs. This helper is
    intentionally tolerant of old payloads and rewrites them opportunistically
    when they are touched again.
    """
    changed = False
    try:
        from .ingest_protection import _has_lossy_sensitive_redaction
    except Exception:
        _has_lossy_sensitive_redaction = None  # type: ignore[assignment]
    payload_content_has_lossy_redaction = bool(
        _has_lossy_sensitive_redaction
        and _has_lossy_sensitive_redaction(str(payload.get("content") or ""))
    )
    entries = _persisted_output_marker_entries(payload)

    if "persisted_output_preview_prefix" in payload:
        payload.pop("persisted_output_preview_prefix", None)
        changed = True

    marker_list = payload.get("persisted_output_markers")
    if entries and marker_list != entries:
        payload["persisted_output_markers"] = entries
        changed = True

    first_digest = next((entry.get("preview_sha256") for entry in entries if entry.get("preview_sha256")), "")
    if first_digest and payload.get("persisted_output_preview_sha256") != first_digest:
        payload["persisted_output_preview_sha256"] = first_digest
        changed = True
    elif not first_digest and payload_content_has_lossy_redaction and "persisted_output_preview_sha256" in payload:
        payload.pop("persisted_output_preview_sha256", None)
        changed = True

    first_redacted_digest = next(
        (entry.get("redacted_preview_sha256") for entry in entries if entry.get("redacted_preview_sha256")),
        "",
    )
    if first_redacted_digest and payload.get("persisted_output_redacted_preview_sha256") != first_redacted_digest:
        payload["persisted_output_redacted_preview_sha256"] = first_redacted_digest
        changed = True

    first_file_size = next((entry.get("file_size") for entry in entries if entry.get("file_size") is not None), None)
    if first_file_size is not None and payload.get("persisted_output_file_size") != first_file_size:
        payload["persisted_output_file_size"] = first_file_size
        changed = True

    first_file_mtime_ns = next((entry.get("file_mtime_ns") for entry in entries if entry.get("file_mtime_ns") is not None), None)
    if first_file_mtime_ns is not None and payload.get("persisted_output_file_mtime_ns") != first_file_mtime_ns:
        payload["persisted_output_file_mtime_ns"] = first_file_mtime_ns
        changed = True

    first_file_ctime_ns = next((entry.get("file_ctime_ns") for entry in entries if entry.get("file_ctime_ns") is not None), None)
    if first_file_ctime_ns is not None and payload.get("persisted_output_file_ctime_ns") != first_file_ctime_ns:
        payload["persisted_output_file_ctime_ns"] = first_file_ctime_ns
        changed = True

    return changed


def _merge_persisted_output_marker_metadata(payload: Dict[str, Any], metadata: Dict[str, Any] | None) -> bool:
    changed = _sanitize_persisted_output_marker_metadata(payload)
    marker = _persisted_output_marker_entry_from_metadata(metadata)
    if marker is not None:
        try:
            from .ingest_protection import _has_lossy_sensitive_redaction
        except Exception:
            _has_lossy_sensitive_redaction = None  # type: ignore[assignment]
        if _has_lossy_sensitive_redaction and _has_lossy_sensitive_redaction(str(payload.get("content") or "")):
            marker.pop("preview_sha256", None)
    if marker is None:
        return changed
    entries = _persisted_output_marker_entries(payload)
    key = (
        marker["source_path"],
        marker["expected_chars"],
        marker.get("preview_sha256", ""),
        marker.get("redacted_preview_sha256", ""),
        marker.get("file_size"),
        marker.get("file_mtime_ns"),
        marker.get("file_ctime_ns"),
    )
    if any(
        (
            entry["source_path"],
            entry["expected_chars"],
            entry.get("preview_sha256", ""),
            entry.get("redacted_preview_sha256", ""),
            entry.get("file_size"),
            entry.get("file_mtime_ns"),
            entry.get("file_ctime_ns"),
        ) == key
        for entry in entries
    ):
        return changed
    entries.append(marker)
    payload["persisted_output_markers"] = entries
    payload.setdefault("persisted_output_source_path", marker["source_path"])
    payload.setdefault("persisted_output_expected_chars", marker["expected_chars"])
    if marker.get("preview_sha256"):
        payload.setdefault("persisted_output_preview_sha256", marker["preview_sha256"])
    if marker.get("redacted_preview_sha256"):
        payload.setdefault("persisted_output_redacted_preview_sha256", marker["redacted_preview_sha256"])
    if marker.get("file_size") is not None:
        payload.setdefault("persisted_output_file_size", marker["file_size"])
    if marker.get("file_mtime_ns") is not None:
        payload.setdefault("persisted_output_file_mtime_ns", marker["file_mtime_ns"])
    if marker.get("file_ctime_ns") is not None:
        payload.setdefault("persisted_output_file_ctime_ns", marker["file_ctime_ns"])
    return True


def resolve_large_output_storage_dir(config, hermes_home: str = "") -> Path:
    return get_large_output_storage_dir(config, hermes_home=hermes_home, create=True)


def _externalized_summary(path: Path, payload: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "ref": path.name,
        "kind": payload.get("kind", "tool_result"),
        "tool_call_id": payload.get("tool_call_id", ""),
        "role": payload.get("role", ""),
        "session_id": payload.get("session_id", ""),
        "field_path": payload.get("field_path", ""),
        "content_chars": payload.get("content_chars", len(payload.get("content", ""))),
        "content_bytes": payload.get("content_bytes", len((payload.get("content", "") or "").encode("utf-8"))),
        "created_at": payload.get("created_at"),
    } | ({"tool_name": payload["tool_name"]} if payload.get("tool_name") else {}) | (
        {"structured": True} if payload.get("structured") is True else {}
    )


# #680: the tool name is capped so the stub stays one line within the 512-character
# placeholder limit that v0.24.7 readers (``is_externalized_placeholder``) enforce.
_PLACEHOLDER_TOOL_NAME_MAX_CHARS = 64
_PLACEHOLDER_MAX_CHARS = 512
# #1016: the ``raw_payload`` stub's head/tail preview is sized to the room the 512 rule leaves,
# so v0.26.1 and older readers (rollback) still recognize the stub.
_RAW_PAYLOAD_PREVIEW_MIN_CHARS = 40
_RAW_PAYLOAD_PREVIEW_JOINER = " ... "
# Only this many chars per ``room`` char are scanned at each end of a large payload, so a
# multi-megabyte message is never split or copied whole to build a few hundred preview chars.
_RAW_PAYLOAD_PREVIEW_SCAN_FACTOR = 8
_RAW_PAYLOAD_PREVIEW_TRANSLATION = str.maketrans({"[": "(", "]": ")", ";": ",", '"': "'"})
# The replay identity matcher (here and in v0.26.1) skips a stub that holds this kind.
_RAW_PAYLOAD_PREVIEW_QUARANTINE_RE = re.compile("quarantined_assistant_output", re.IGNORECASE)
# Context scanned before the tail window: enough to hold the label of a cut credential and the BEGIN
# line of a cut PEM key (an 8192-bit RSA key is about 6.4k chars).
_RAW_PAYLOAD_PREVIEW_CONTEXT = 8192
# The catalog's credential-value alphabet; a run of it cut by the tail scan's start is dropped.
_RAW_PAYLOAD_PREVIEW_CUT_RUN_RE = re.compile(r"[A-Za-z0-9._~+/=-]*")


def _raw_payload_preview_text(text: str) -> str:
    from .ingest_protection import redact_catalog_sensitive_text

    # Redact before collapsing and slicing: a slice that cuts a credential's label blinds every detector.
    text = " ".join(redact_catalog_sensitive_text(text).split())
    text = _RAW_PAYLOAD_PREVIEW_QUARANTINE_RE.sub("quarantined-assistant-output", text)
    return text.translate(_RAW_PAYLOAD_PREVIEW_TRANSLATION).replace("ref=", "ref_")


def _raw_payload_preview(content: str, room: int) -> str:
    """#1016: a deterministic, whitespace-collapsed head/tail preview of at most ``room`` chars that
    cannot forge stub syntax: ``[``/``]``/``;`` are mapped and ``ref=`` is neutralized, so no
    recognizer (fullmatch or finditer) can read a ref, or the end of the stub, out of the user's text.
    Each scan window is redacted with the full sensitive-pattern catalog first, whatever the config."""
    content = content or ""
    keep = room - len(_RAW_PAYLOAD_PREVIEW_JOINER)
    head = keep * 7 // 10
    window = room * _RAW_PAYLOAD_PREVIEW_SCAN_FACTOR
    if len(content) > 2 * window:
        head_text = _raw_payload_preview_text(content[:window])[:head]
        # The tail scan reaches back far enough to see the label or PEM BEGIN line of a credential the
        # window cuts, and drops a credential-alphabet run its own start cuts, so no unlabeled tail of a
        # credential reaches the preview.
        start = max(window, len(content) - window - _RAW_PAYLOAD_PREVIEW_CONTEXT)
        tail_scan = content[start:]
        if _RAW_PAYLOAD_PREVIEW_CUT_RUN_RE.fullmatch(content[start - 1]):
            tail_scan = tail_scan[_RAW_PAYLOAD_PREVIEW_CUT_RUN_RE.match(tail_scan).end() :]
        tail_text = _raw_payload_preview_text(tail_scan)[-(keep - head):]
        return f"{head_text}{_RAW_PAYLOAD_PREVIEW_JOINER}{tail_text}"
    text = _raw_payload_preview_text(content)
    if len(text) <= room:
        return text
    return f"{text[:head]}{_RAW_PAYLOAD_PREVIEW_JOINER}{text[len(text) - (keep - head):]}"


def _media_payload_text_part(part: Dict[str, Any]) -> str | None:
    """Match the text field shapes accepted by assistant structured-part cleanup."""
    from .message_content import _extract_text_part_value

    for key in ("text", "content", "value"):
        value = part.get(key)
        text = _extract_text_part_value(value)
        if text is None and isinstance(value, dict):
            nested = value.get("text")
            text = nested if isinstance(nested, str) else None
        if text is not None:
            return text
    return None


# A media repr above this is never parsed or previewed (it only bounds a pathological AST); a few MiB
# of media bytes in a repr parse in milliseconds.
_MEDIA_REPR_PARSE_LIMIT = 64 * 1_048_576
# Parse memory and time grow with the number of tokens, not bytes: a repr holding more than this many
# significant tokens (separators, operators, numbers, adjacent string literals) is never parsed. A string
# or bytes literal is one token however large, so a caption beside MiBs of image bytes is still parsed.
_MEDIA_REPR_ELEMENT_LIMIT = 50_000
_MEDIA_REPR_IGNORED_TOKENS = {"NEWLINE", "NL", "COMMENT", "INDENT", "DEDENT", "ENDMARKER", "ENCODING"}


def _media_repr_exceeds_element_limit(content: str) -> bool:
    import io
    import tokenize

    # Every token spans at least one character, so short content never needs the tokenizer.
    if len(content) <= _MEDIA_REPR_ELEMENT_LIMIT:
        return False
    ignored = {getattr(tokenize, name) for name in _MEDIA_REPR_IGNORED_TOKENS}
    count = 0
    try:
        for token in tokenize.generate_tokens(io.StringIO(content).readline):
            if token.type not in ignored:
                count += 1
                if count > _MEDIA_REPR_ELEMENT_LIMIT:
                    return True
    except (tokenize.TokenError, SyntaxError):
        # The parser rejects untokenizable input at the same point, before building an AST.
        return False
    return False


def _media_payload_preview_content(content: str) -> str:
    """Extract text only; remove opaque media before the bounded preview slices it."""
    import ast

    from .ingest_content import _MEDIA_VALUE_KEYS, _replace_wrapped_base64_blocks

    media_keys = set(_MEDIA_VALUE_KEYS)
    # Descriptor fields hold one opaque leaf; a dict or list under them is an envelope and is walked.
    descriptor_keys = {
        "data", "mime_type", "mimetype", "mime", "content_type", "content-type", "contenttype",
        "media_type", "media-type", "mediatype", "format", "encoding", "detail",
    }
    media_descriptor_keys = media_keys | (descriptor_keys - {"format", "encoding", "detail"})
    text_types = {"text", "input_text", "output_text"}
    containers = (dict, list, tuple, set, frozenset)
    generic_repr = False

    try:
        value = json.loads(content)
    except json.JSONDecodeError:
        value = content
        stripped = content.strip()
        # A dict repr may start with any key type (0, None, a tuple), but always spans {...}; an empty
        # {} or [] followed by prose cannot be a container repr.
        repr_like = re.match(r"\s*(?:\[\s*(?:[\{\('\"]|b['\"])|\{\s*(?:['\"]|b['\"]))", content)
        if repr_like or (stripped.startswith("{") and stripped.endswith("}")):
            # Normalization may have used repr for non-JSON media parts. Never preview that repr, and
            # never preview an oversized candidate unparsed: it may be a repr with a non-string first key.
            if len(content) > _MEDIA_REPR_PARSE_LIMIT:
                return ""
            if _media_repr_exceeds_element_limit(content):
                return ""
            parsed, ok = None, False
            try:
                parsed, ok = ast.literal_eval(content), True
            except (ValueError, SyntaxError, RecursionError, TypeError, MemoryError):
                pass
            if repr_like and not ok:
                return ""
            # A brace-spanned string is a repr only when it parses to a dict; otherwise it is prose.
            if repr_like or isinstance(parsed, dict):
                value = parsed
                # A parsed repr dict is a generic mapping unless it is a text part: walk it untyped so a
                # caption beside a non-text "type" field survives, as the unparsed repr text did on main.
                kind = parsed.get("type") if isinstance(parsed, dict) else None
                generic_repr = isinstance(parsed, dict) and not (isinstance(kind, str) and kind in text_types)
                # A top-level set or tuple repr holds its text directly, like a list.
                if isinstance(parsed, (set, frozenset)):
                    value = sorted(parsed, key=repr)
                elif isinstance(parsed, tuple):
                    value = list(parsed)
    if isinstance(value, dict):
        value = [value]
    if isinstance(value, list):
        parts = []
        for part in value:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                if "type" in part and not generic_repr:
                    if isinstance(part.get("type"), str) and part["type"] in text_types:
                        text = _media_payload_text_part(part)
                        if text:
                            parts.append(text)
                else:
                    stack = [(part, 0)]
                    while stack:
                        leaf, depth = stack.pop()
                        if depth > 32:
                            continue
                        if isinstance(leaf, str):
                            parts.append(leaf)
                        elif isinstance(leaf, dict):
                            media_descriptor = any(str(k).lower() in media_descriptor_keys for k in leaf)
                            stack.extend((v, depth + 1) for k, v in reversed(list(leaf.items()))
                                         if (key := str(k).lower()) not in media_keys
                                         and (not media_descriptor or key not in descriptor_keys
                                              or isinstance(v, containers)))
                        elif isinstance(leaf, (list, tuple)):
                            stack.extend((v, depth + 1) for v in reversed(leaf))
                        elif isinstance(leaf, (set, frozenset)):
                            # Parsed reprs can hold sets; sort them so the preview is deterministic.
                            stack.extend((v, depth + 1) for v in sorted(leaf, key=repr, reverse=True))
        text = "\n".join(parts)
    else:
        text = value if isinstance(value, str) else ""
    # Strip even short media bodies with lenient headers; the header bound keeps scanning linear.
    text = re.sub(
        r"data:[^,\n]{0,256}?;base64,(?:[A-Za-z0-9+/=_-]|\\/|\\u002[fF])*",
        "", text or "", flags=re.IGNORECASE,
    )
    # Bare media-sized runs only: retain shorter identifiers, hashes and filenames.
    text = re.sub(r"[A-Za-z0-9+/_-]{256,}={0,2}", "", text)
    text = _replace_wrapped_base64_blocks(text, lambda _: "").strip()
    text = re.sub(r"<img\s+src\s*=\s*(['\"])\s*\1\s*/?>|background\s*:\s*url\(\s*\)",
                  "", text, flags=re.IGNORECASE)
    return text if any(ch.isalnum() for ch in text) else ""


def _build_externalized_placeholder(summary: Dict[str, Any], *, content: str | None = None) -> str:
    kind = _placeholder_metadata(summary.get("kind", "tool_result") or "tool_result")
    if kind == "media_payload" and content:
        try:
            content = _media_payload_preview_content(content)
        except MemoryError:
            raise
        except Exception:
            return _build_externalized_placeholder(summary)
    if kind in {"raw_payload", "media_payload"} and content:
        # #1016: say what the payload holds and how to read it, within the 512 rule; ``ref=`` stays last.
        ref = summary.get("ref", "")
        head = (
            f"[Externalized payload: kind={kind}; role={_placeholder_metadata(summary.get('role') or '?')}; "
            f"chars={summary.get('content_chars', 0)}; bytes={summary.get('content_bytes', 0)}; "
        )
        rest = f'read it with lcm_expand(externalized_ref="{ref}"); ref={ref}]'
        # Strictly under the 512 rule, as raw_payload stubs always were.
        room = _PLACEHOLDER_MAX_CHARS - 1 - len(head) - len(rest) - len('preview=""; ')
        if room >= _RAW_PAYLOAD_PREVIEW_MIN_CHARS:
            try:
                return f'{head}preview="{_raw_payload_preview(content, room)}"; {rest}'
            except MemoryError:
                raise
            except Exception:
                if kind != "media_payload":
                    raise
                return _build_externalized_placeholder(summary)
        if len(head) + len(rest) < _PLACEHOLDER_MAX_CHARS:
            return f"{head}{rest}"
    if kind != "tool_result":
        role = _placeholder_metadata(summary.get("role") or "?")
        return (
            f"[Externalized payload: kind={kind}; role={role}; "
            f"chars={summary.get('content_chars', 0)}; bytes={summary.get('content_bytes', 0)}; "
            f"ref={summary.get('ref', '')}]"
        )
    # #680: name the tool and say how to read the original. ``ref=`` stays the last
    # field so the v0.24.7 ref regex (and a rollback to it) reads the same ref.
    ref = summary.get("ref", "")
    rest = (
        f"; tool_call_id={_placeholder_metadata(summary.get('tool_call_id') or '?')}; "
        f"chars={summary.get('content_chars', 0)}; bytes={summary.get('content_bytes', 0)}; "
        f'read it with lcm_expand(externalized_ref="{ref}"); ref={ref}]'
    )
    head = "[Externalized tool output: tool="
    room = _PLACEHOLDER_MAX_CHARS - len(head) - len(rest)
    tool = _placeholder_metadata(summary.get("tool_name") or "?")[: max(1, min(_PLACEHOLDER_TOOL_NAME_MAX_CHARS, room))]
    return f"{head}{tool}{rest}"


def build_transcript_gc_placeholder(summary: Dict[str, Any]) -> str:
    kind = _placeholder_metadata(summary.get("kind", "tool_result") or "tool_result")
    if kind != "tool_result":
        role = _placeholder_metadata(summary.get("role") or "?")
        return (
            f"[GC'd externalized payload: kind={kind}; role={role}; "
            f"chars={summary.get('content_chars', 0)}; ref={summary.get('ref', '')}]"
        )
    return (
        f"[GC'd externalized tool output: tool_call_id={_placeholder_metadata(summary.get('tool_call_id') or '?')}; "
        f"chars={summary.get('content_chars', 0)}; ref={summary.get('ref', '')}]"
    )


def extract_externalized_ref(text: str) -> str | None:
    refs = extract_externalized_refs(text)
    return refs[0] if refs else None


def extract_externalized_refs(text: str) -> list[str]:
    if not isinstance(text, str) or not text:
        return []
    refs: list[str] = []
    for match in _EXTERNALIZED_REF_RE.finditer(text):
        ref = match.group(1).strip()
        if not ref or "/" in ref or "\\" in ref or Path(ref).name != ref or ref in refs:
            continue
        refs.append(ref)
    return refs


def is_externalized_placeholder(text: str) -> bool:
    """Return true for a compact legacy externalized payload/tool marker."""
    if not isinstance(text, str):
        return False
    stripped = text.strip()
    if not stripped or len(stripped) > 512:
        return False
    return bool(_EXTERNALIZED_REF_RE.fullmatch(stripped))


def has_embedded_externalized_placeholder(text: str) -> bool:
    """Return true when replay can extract a marker from a larger text."""
    return bool(extract_externalized_refs(text)) and not _is_standalone_externalized_placeholder(text)


def _is_standalone_externalized_placeholder(text: str) -> bool:
    stripped = text.strip()
    # The first match must end at the last character and contain no second opener.
    match = _EXTERNALIZED_REF_RE.match(stripped)
    return (match is not None and match.end() == len(stripped)
            and _EXTERNALIZED_OPENER_RE.search(stripped, 1) is None)


def _mark_stands_alone(content: str) -> bool:
    """Whether a text is one file mark and nothing else, or a message in parts (as stored: JSON) holds one text part with no
    other text than the mark, in any shape in which LCM-X's own note for a large tool result keeps its host's part."""
    if _is_standalone_externalized_placeholder(content):
        return True
    if len(content) > 4 * _PLACEHOLDER_MAX_CHARS or not content.startswith(('[{"', '["')):
        return False
    try:
        parts = json.loads(content)
    except (ValueError, RecursionError):
        return False
    part = parts[0] if len(parts) == 1 else None
    if isinstance(part, dict) and str(part.get("type")).lower() in ("text", "input_text", "output_text"):
        part = {key: value for key, value in part.items() if key not in ("type", "cache_control")}
        while isinstance(part, dict) and len(part) == 1:
            part = next(iter(part.values()))
    return isinstance(part, str) and _is_standalone_externalized_placeholder(part)


def _read_payload(path: Path, handle=None) -> dict[str, Any]:
    # Treat malformed files like unreadable ones. An invented empty result would count as replay evidence.
    try:
        payload = json.loads(path.read_text(encoding="utf-8") if handle is None else handle.read())
    except json.JSONDecodeError:
        raise  # The call index remembers invalid JSON but retries I/O failures.
    except (ValueError, RecursionError) as exc:
        raise OSError("Damaged payload") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("content"), str):
        raise OSError("Damaged payload")
    return payload


def load_externalized_payload(ref: str, *, config, hermes_home: str = "") -> Dict[str, Any] | None:
    if not ref or Path(ref).name != ref:
        return None
    storage_dir = get_large_output_storage_dir(config, hermes_home=hermes_home, create=False)
    if not storage_dir.exists() or not storage_dir.is_dir():
        return None
    path = storage_dir / ref
    if not path.exists() or not path.is_file():
        return None
    try:
        payload = _read_payload(path)
    except (OSError, json.JSONDecodeError):
        return None
    summary = _externalized_summary(path, payload)
    summary["content"] = payload.get("content", "")
    return summary


def _decode_json_string_fragment(raw: bytes) -> str:
    """Decode a possibly truncated JSON string without reading beyond its bound."""
    candidate = raw
    while candidate:
        try:
            value = json.loads(b'"' + candidate + b'"')
        except (UnicodeDecodeError, json.JSONDecodeError):
            candidate = candidate[:-1]
            continue
        return value if isinstance(value, str) else ""
    return ""


def _numeric_json_field(data: bytes, field: str) -> int | float | None:
    pattern = re.compile(rb'"' + re.escape(field.encode("ascii")) + rb'"\s*:\s*(-?[0-9]+(?:\.[0-9]+)?)')
    match = pattern.search(data)
    if match is None:
        return None
    text = match.group(1).decode("ascii")
    try:
        return float(text) if "." in text else int(text)
    except ValueError:
        return None


def _normalized_content_size(value: int | float | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            return None
    try:
        normalized = int(value)
    except (OverflowError, TypeError, ValueError):
        return None
    return normalized if normalized >= 0 else None


def _parse_top_level_json_string_fields_before_content(text: str) -> tuple[dict[str, str], int | None]:
    decoder = json.JSONDecoder()
    fields: dict[str, str] = {}
    length = len(text)
    index = 0

    def skip_json_whitespace(pos: int) -> int:
        while pos < length and text[pos] in " \t\n\r":
            pos += 1
        return pos

    index = skip_json_whitespace(index)
    if index >= length or text[index] != "{":
        return fields, None
    index += 1

    while True:
        index = skip_json_whitespace(index)
        if index >= length or text[index] == "}":
            return fields, None
        if text[index] != '"':
            return fields, None
        try:
            key, index = decoder.raw_decode(text, index)
        except json.JSONDecodeError:
            return fields, None
        if not isinstance(key, str):
            return fields, None
        index = skip_json_whitespace(index)
        if index >= length or text[index] != ":":
            return fields, None
        index += 1
        index = skip_json_whitespace(index)
        if key == "content":
            return fields, index if index < length and text[index] == '"' else None
        if index >= length:
            return fields, None
        try:
            value, index = decoder.raw_decode(text, index)
        except json.JSONDecodeError:
            return fields, None
        if isinstance(value, str):
            fields[key] = value
        elif key == "session_id":
            fields.pop(key, None)
        index = skip_json_whitespace(index)
        if index >= length:
            return fields, None
        if text[index] == ",":
            index += 1
            continue
        if text[index] == "}":
            return fields, None
        return fields, None


def _inspect_top_level_json_string_fields_before_content(text: str) -> tuple[dict[str, str], bool]:
    fields, content_quote_index = _parse_top_level_json_string_fields_before_content(text)
    return fields, content_quote_index is not None


def _read_externalized_payload_metadata_prefix_from_handle(
    handle: BinaryIO,
    *,
    max_read_bytes: int,
) -> tuple[str, dict[str, str], bool, bool]:
    """Read through the opening quote of the top-level content string."""
    prefix = bytearray()
    text_parts: list[str] = []
    decoder = codecs.getincrementaldecoder("utf-8")("strict")
    prefix_truncated = False
    read_limit = max(1, int(max_read_bytes))
    fields: dict[str, str] = {}

    while len(prefix) < read_limit:
        chunk = handle.read(min(4096, read_limit - len(prefix)))
        if not chunk:
            break
        prefix.extend(chunk)
        try:
            decoded = decoder.decode(chunk, final=False)
        except UnicodeDecodeError as exc:
            raise ValueError("invalid_payload") from exc
        if decoded:
            text_parts.append(decoded)
        prefix_text = "".join(text_parts)
        fields, content_quote_index = _parse_top_level_json_string_fields_before_content(prefix_text)
        if content_quote_index is not None:
            metadata_prefix_text = prefix_text[: content_quote_index + 1]
            return metadata_prefix_text, fields, True, False

    prefix_truncated = len(prefix) >= read_limit and bool(handle.read(1))
    if not prefix_truncated:
        try:
            final_text = decoder.decode(b"", final=True)
        except UnicodeDecodeError as exc:
            raise ValueError("invalid_payload") from exc
        if final_text:
            text_parts.append(final_text)
    return "".join(text_parts), fields, False, prefix_truncated


def read_externalized_payload_structured_owner(
    ref: str, *, config, hermes_home: str = "",
) -> tuple[str, str, str] | None:
    """Return kind, call and session for a saved structured payload, if known."""
    try:
        if not ref or Path(ref).name != ref:
            return None
        storage_dir = get_large_output_storage_dir(config, hermes_home=hermes_home, create=False)
        path = storage_dir / ref
        if not path.is_file():
            return None
        with path.open("rb", buffering=0) as handle:
            end = handle.seek(0, os.SEEK_END)
            handle.seek(max(0, end - 4096))
            _, newline, suffix = handle.read(4096).partition(b"\n")
            if not newline:
                return None
            # A cut inside a nested value leaves extra closing delimiters.
            # Parse the suffix as an object to require a top-level flag.
            tail = json.loads("{" + suffix.decode("utf-8"))
            if not isinstance(tail, dict) or tail.get("structured") is not True:
                return None
            handle.seek(0)
            _, fields, content_seen, _ = _read_externalized_payload_metadata_prefix_from_handle(
                handle, max_read_bytes=4096,
            )
        if not content_seen:
            return None
        for key in ("kind", "tool_call_id", "session_id"):
            if key not in fields or (key in tail and tail[key] != fields[key]):
                return None
        return fields["kind"], fields["tool_call_id"], fields["session_id"]
    except Exception:
        return None


def read_externalized_payload_metadata_prefix(
    path: Path,
    *,
    max_read_bytes: int,
) -> tuple[str, bool, bool]:
    with path.open("rb") as handle:
        prefix_text, _fields, content_key_seen, prefix_truncated = (
            _read_externalized_payload_metadata_prefix_from_handle(
                handle,
                max_read_bytes=max_read_bytes,
            )
        )
    return prefix_text, content_key_seen, prefix_truncated


def read_externalized_payload_search_prefix(
    ref: str,
    *,
    config,
    hermes_home: str = "",
    max_content_bytes: int = 512_000,
) -> Dict[str, Any]:
    """Read bounded metadata and the first bytes of one payload's content.

    This deliberately does not deserialize the full sidecar. It reads at most a
    small header, ``max_content_bytes`` from the JSON content string, and a
    small tail for size metadata.
    """
    if (
        not ref
        or Path(ref).name != ref
        or "/" in ref
        or "\\" in ref
        or not ref.endswith(".json")
    ):
        return {"status": "invalid_ref", "ref": ref}
    storage_dir = get_large_output_storage_dir(config, hermes_home=hermes_home, create=False)
    path = storage_dir / ref
    try:
        expected_stat = os.lstat(path)
    except FileNotFoundError:
        return {"status": "missing", "ref": ref}
    except OSError:
        return {"status": "unreadable", "ref": ref}
    if stat.S_ISLNK(expected_stat.st_mode):
        return {"status": "symlink", "ref": ref}
    if not stat.S_ISREG(expected_stat.st_mode):
        return {"status": "missing", "ref": ref}

    content_limit = max(1, min(int(max_content_bytes), 512_000))
    fd = -1
    try:
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        flags |= getattr(os, "O_BINARY", 0)
        fd = os.open(path, flags)
        opened_stat = os.fstat(fd)
        if (
            not stat.S_ISREG(opened_stat.st_mode)
            or (opened_stat.st_dev, opened_stat.st_ino)
            != (expected_stat.st_dev, expected_stat.st_ino)
        ):
            return {"status": "unreadable", "ref": ref}
        file_size = opened_stat.st_size
        with os.fdopen(fd, "rb") as handle:
            fd = -1
            metadata_prefix_text, metadata_fields, content_key_seen, _prefix_truncated = (
                _read_externalized_payload_metadata_prefix_from_handle(
                    handle,
                    max_read_bytes=_EXTERNALIZED_SEARCH_HEADER_BYTES,
                )
            )
            if not content_key_seen:
                return {"status": "unsupported_payload", "ref": ref}
            handle.seek(len(metadata_prefix_text.encode("utf-8")))
            raw = bytearray()
            escaped = False
            closed = False
            while len(raw) < content_limit:
                chunk = handle.read(min(64 * 1024, content_limit - len(raw)))
                if not chunk:
                    break
                for byte in chunk:
                    if not escaped and byte == 0x22:
                        closed = True
                        break
                    raw.append(byte)
                    if escaped:
                        escaped = False
                    elif byte == 0x5C:
                        escaped = True
                if closed:
                    break
            handle.seek(max(0, file_size - _EXTERNALIZED_SEARCH_TAIL_BYTES))
            tail = handle.read(_EXTERNALIZED_SEARCH_TAIL_BYTES)
    except (OSError, ValueError):
        return {"status": "unreadable", "ref": ref}
    finally:
        if fd >= 0:
            os.close(fd)

    content = _decode_json_string_fragment(bytes(raw))
    original_bytes = _numeric_json_field(tail, "content_bytes")
    original_chars = _numeric_json_field(tail, "content_chars")
    created_at = _numeric_json_field(tail, "created_at")
    try:
        created_at_float = float(created_at or 0)
    except (OverflowError, ValueError):
        created_at_float = 0.0
    if not math.isfinite(created_at_float):
        created_at_float = 0.0
    return {
        "status": "ok",
        "ref": ref,
        "kind": metadata_fields.get("kind") or "tool_result",
        "tool_call_id": metadata_fields.get("tool_call_id", ""),
        "role": metadata_fields.get("role", ""),
        "session_id": metadata_fields.get("session_id", ""),
        "content": content,
        "content_scanned_bytes": len(raw),
        "original_content_bytes": _normalized_content_size(original_bytes),
        "original_content_chars": _normalized_content_size(original_chars),
        "created_at": created_at_float,
        "scan_truncated": not closed,
    }


def externalized_tool_result_has_persisted_output_marker(ref: str, *, config, hermes_home: str = "") -> bool:
    if not ref or Path(ref).name != ref:
        return False
    storage_dir = get_large_output_storage_dir(config, hermes_home=hermes_home, create=False)
    if not storage_dir.exists() or not storage_dir.is_dir():
        return False
    path = storage_dir / ref
    try:
        payload = _read_payload(path)
    except (OSError, json.JSONDecodeError):
        return False
    if payload.get("kind", "tool_result") != "tool_result":
        return False
    return bool(_persisted_output_marker_entries(payload))


def reassign_externalized_payloads(
    old_session_id: str,
    new_session_id: str,
    *,
    config,
    hermes_home: str = "",
) -> int:
    """Move externalized payload session metadata across a logical session boundary."""
    if not old_session_id or not new_session_id or old_session_id == new_session_id:
        return 0
    storage_dir = get_large_output_storage_dir(config, hermes_home=hermes_home, create=False)
    if not storage_dir.exists() or not storage_dir.is_dir():
        return 0

    moved = 0
    for path in storage_dir.glob("*.json"):
        if not path.is_file():
            continue
        try:
            payload = _read_payload(path)
        except (OSError, json.JSONDecodeError):
            continue
        if (payload.get("session_id") or "") != old_session_id:
            continue
        payload["session_id"] = new_session_id
        tmp_path = path.with_name(f"{path.name}.tmp")
        try:
            _write_externalized_payload(tmp_path, payload)
            tmp_path.replace(path)
            _fsync_directory(path.parent)
        except OSError as exc:
            logger.warning("Externalized payload session reassignment skipped for %s: %s", path.name, exc)
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            continue
        moved += 1
    return moved


def find_externalized_payload_for_message(
    content: str,
    *,
    tool_call_id: str = "",
    session_id: str = "",
    kind: str | None = "tool_result",
    role: str = "",
    config,
    hermes_home: str = "",
) -> Dict[str, Any] | None:
    if not content:
        return None
    storage_dir = get_large_output_storage_dir(config, hermes_home=hermes_home, create=False)
    if not storage_dir.exists() or not storage_dir.is_dir():
        return None

    digest_prefix = _content_digest_prefix(content)
    for candidates in _payload_lookup_candidates(storage_dir, digest_prefix):
        fallback_match = None
        for path in candidates:
            try:
                payload = _read_payload(path)
            except (OSError, json.JSONDecodeError):
                continue
            if kind is not None and payload.get("kind", "tool_result") != kind:
                continue
            if (payload.get("tool_call_id") or "") != (tool_call_id or ""):
                continue
            payload_role = payload.get("role") or ""
            if role and payload_role and payload_role != role:
                continue
            if payload.get("content") != content:
                continue
            summary = _externalized_summary(path, payload)
            payload_session_id = (payload.get("session_id") or "")
            if session_id:
                if payload_session_id == session_id:
                    return summary
                continue
            if fallback_match is None:
                fallback_match = summary
        if fallback_match is not None:
            return fallback_match
    return None


# #2856: a tool-call lookup walks the old scan's sorted file list but opens a file only when its cached
# entry cannot decide it. An entry records the call id stored in the file (None when no call can match;
# _EVERY_CALL when the old scan would skip or raise on it before its id test) and holds only while the
# file's stat signature is unchanged. A lookup stops where the old scan stops, so the files it opens are
# a subset of the old scan's, in the same order, and the payload it checks is read now, never cached.
# An entry is stored only when the descriptor actually read (fstat) matches the path's stat before and
# after the read; the stat after the read is defensive (not load-bearing on APFS in review probes).
# Accepted limits: the racy window assumes timestamps no coarser than 2 s, file timestamps on the clock
# of time.time_ns() that does not step back into a cached second, and a change time that moves on every
# content change and rename (true on APFS and ext4; not on FAT/exFAT or some network mounts). A stored
# call id that is not a string is indexed as absent (callers pass str). A folder the cap evicts pays the
# cold path (each file parsed when first reached) again on its next lookups.
_CALL_INDEX_RACY_NS = 2_000_000_000  # a change this recent may share its timestamp tick with the next one
# Listed paths plus entries over all folders, checked after each listing and each walk: about 6 folders
# the size of the 8,559-file reference folder, some 50 MB; one walk may exceed it by its own entries until
# it ends, and a folder larger than the cap alone is evicted after each lookup (it stays correct, cold).
_CALL_INDEX_MAX_ITEMS = 100_000
_EVERY_CALL = object()
_call_index_lock = threading.Lock()
_call_index: "OrderedDict[Path, list]" = OrderedDict()  # folder -> [signature or None, sorted paths, entries]


def _stat_signature(st: os.stat_result) -> tuple[int, ...]:
    return (st.st_size, st.st_mtime_ns, st.st_ino, st.st_ctime_ns, st.st_dev, st.st_nlink)


def _settled_signature(path: Path, now_ns: int) -> tuple[int, ...] | None:
    try:
        signature = _stat_signature(os.stat(path))
    except OSError:
        return None
    return signature if now_ns - max(signature[1], signature[3]) >= _CALL_INDEX_RACY_NS else None


def _call_index_items() -> int:
    return sum(len(folder[1]) + len(folder[2]) for folder in _call_index.values())


def _trim_call_index() -> None:
    """Evict least recently used folders until the cache holds at most _CALL_INDEX_MAX_ITEMS items."""
    with _call_index_lock:
        while _call_index and _call_index_items() > _CALL_INDEX_MAX_ITEMS:
            _call_index.popitem(last=False)


def _folder_call_index(storage_dir: Path, now_ns: int) -> list | None:
    """The folder's sorted listing and entries, listed again when the folder's stat moved; None when the
    folder cannot be listed now (the caller then lists it as the old scan does, and nothing is cached)."""
    signature = _settled_signature(storage_dir, now_ns)
    with _call_index_lock:
        folder = _call_index.get(storage_dir)
    if folder is None or signature is None or folder[0] != signature:
        try:
            with os.scandir(storage_dir) as listing:
                names = [entry.name for entry in listing if fnmatch.fnmatch(entry.name, "*.json")]
        except OSError:
            return None  # never cache a listing an error cut short
        kept = folder[2] if folder else {}
        folder = [signature, sorted(storage_dir / name for name in names), {n: kept[n] for n in names if n in kept}]
    with _call_index_lock:
        _call_index[storage_dir] = folder
        _call_index.move_to_end(storage_dir)
    _trim_call_index()
    return folder


def _tool_call_payloads(storage_dir: Path, tool_call_id: str):
    """Yield, in the old scan's order, every payload the old scan's call-id test could pass or raise on."""
    now_ns = time.time_ns()
    folder = _folder_call_index(storage_dir, now_ns)
    paths, entries = (folder[1], folder[2]) if folder else (sorted(storage_dir.glob("*.json")), {})
    try:
        for path in paths:
            before = _settled_signature(path, now_ns)
            entry = entries.get(path.name)
            if before is not None and entry is not None and entry[0] == before:
                if entry[1] is not _EVERY_CALL and entry[1] != tool_call_id:
                    continue  # decided without opening: the old scan skips it at its kind or call-id test
            key, parsed, error, opened = _EVERY_CALL, False, None, None
            try:
                with path.open(encoding="utf-8") as handle:
                    opened = _stat_signature(os.fstat(handle.fileno()))
                    payload = _read_payload(path, handle)
                parsed = True
            except json.JSONDecodeError:
                key = None
            except OSError:
                pass  # skipped, and read again next time
            except Exception as exc:  # the old scan raises here
                error = exc
            if parsed and isinstance(payload, dict):
                call_id = payload.get("tool_call_id") or "" if payload.get("kind", "tool_result") == "tool_result" else None
                key = call_id if isinstance(call_id, str) else None
            if before is not None and opened == before == _settled_signature(path, now_ns):  # this file, unchanged
                entries[path.name] = (before, key)
            else:
                entries.pop(path.name, None)
            if error is not None:
                raise error
            if parsed and (key is _EVERY_CALL or key == tool_call_id):
                yield payload
    finally:
        _trim_call_index()


def find_externalized_tool_result_content_for_call(
    *,
    tool_call_id: str,
    session_id: str = "",
    expected_chars: int | None = None,
    persisted_output_source_path: str | None = None,
    persisted_output_preview_sha256: str | None = None,
    require_persisted_output_file_not_newer: bool = False,
    allow_redacted_preview_match: bool = True,
    config,
    hermes_home: str = "",
) -> str | None:
    """Return durable externalized tool-result content for a matching marker.

    This is used only for replay identity recovery when Hermes' temporary
    persisted-output file has already been cleaned up but LCM previously stored
    the recovered full tool output durably. A reused tool-call id alone is not
    sufficient proof; marker-specific metadata captured before redaction must
    match when provided.
    """
    if not tool_call_id:
        return None
    if (expected_chars is not None or persisted_output_source_path) and not persisted_output_preview_sha256:
        return None
    storage_dir = get_large_output_storage_dir(config, hermes_home=hermes_home, create=False)
    if not storage_dir.exists() or not storage_dir.is_dir():
        return None
    for payload in _tool_call_payloads(storage_dir, tool_call_id):
        if payload.get("kind", "tool_result") != "tool_result":
            continue
        if (payload.get("tool_call_id") or "") != tool_call_id:
            continue
        if session_id and (payload.get("session_id") or "") != session_id:
            continue
        payload_role = payload.get("role") or ""
        if payload_role and payload_role != "tool":
            continue
        content = payload.get("content")
        if not isinstance(content, str):
            continue
        if (
            expected_chars is not None
            or persisted_output_source_path
            or persisted_output_preview_sha256
            or require_persisted_output_file_not_newer
        ):
            marker_matches = False
            for marker in _persisted_output_marker_entries(payload, include_legacy_preview_prefix=True):
                if expected_chars is not None and marker.get("expected_chars") != expected_chars:
                    continue
                if persisted_output_source_path and marker.get("source_path") != persisted_output_source_path:
                    continue
                if (
                    persisted_output_preview_sha256
                    and not _persisted_output_marker_matches_preview_digest(
                        marker,
                        persisted_output_preview_sha256,
                        config=config,
                        allow_redacted_preview_match=allow_redacted_preview_match,
                    )
                ):
                    continue
                if require_persisted_output_file_not_newer and not _marker_file_not_newer_than_payload(marker, payload):
                    continue
                marker_matches = True
                break
            if not marker_matches:
                continue
        return content
    return None


# #671: a no-write assembly (the stub-first trial) builds ingest-payload placeholders without writing their files.
ingest_payload_writes = contextvars.ContextVar("lcm_ingest_payload_writes", default=True)


def externalize_ingest_payload(
    content: str,
    *,
    role: str = "",
    session_id: str = "",
    field_path: str = "",
    config,
    hermes_home: str = "",
    kind: str = "ingest_payload",
) -> Dict[str, Any] | None:
    if not content:
        return None
    content = canonical_text(content)
    try:
        storage_dir = resolve_large_output_storage_dir(config, hermes_home=hermes_home)
    except OSError as exc:
        logger.warning("LCM ingest payload externalization skipped (non-blocking): %s", exc)
        return None

    digest_prefix = _content_digest_prefix(content)
    timestamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    unique_suffix = f"{time.time_ns():x}"
    kind_stub = _safe_stub(kind, "ingest_payload")
    field_stub = re.sub(r"[^A-Za-z0-9_.-]+", "-", field_path or "payload")[:48]
    filename = f"{timestamp}_{kind_stub}_{field_stub}_{digest_prefix}_{unique_suffix}.json"
    path = storage_dir / filename
    payload = {
        "kind": kind,
        "role": role,
        "session_id": session_id,
        "field_path": field_path,
        "content": content,
        "content_chars": len(content),
        "content_bytes": len(content.encode("utf-8")),
        "created_at": time.time(),
    }
    try:
        if ingest_payload_writes.get():
            _write_externalized_payload(path, payload)
    except OSError as exc:
        logger.warning("LCM ingest payload externalization skipped (non-blocking): %s", exc)
        return None

    summary = _externalized_summary(path, payload)
    placeholder = (
        f"[Externalized LCM ingest payload: kind={_placeholder_metadata(summary.get('kind') or kind)}; "
        f"field={_placeholder_metadata(summary.get('field_path') or '?')}; chars={summary.get('content_chars', 0)}; "
        f"bytes={summary.get('content_bytes', 0)}; ref={summary.get('ref', '')}]"
    )
    return {
        "placeholder": placeholder,
        "path": path,
        "payload": payload,
    }


def maybe_externalize_tool_output(
    content: str,
    *,
    tool_call_id: str = "",
    session_id: str = "",
    config,
    hermes_home: str = "",
    force: bool = False,
    tool_name: str = "",
    write: bool = True,
    create_storage: bool = True,
    structured: bool | None = None,
) -> Dict[str, Any] | None:
    return maybe_externalize_payload(
        content,
        kind="tool_result",
        tool_call_id=tool_call_id,
        session_id=session_id,
        role="tool",
        config=config,
        hermes_home=hermes_home,
        force=force,
        tool_name=tool_name,
        write=write,
        structured=structured,
        **({} if create_storage else {"create_storage": False}),
    )


def maybe_externalize_payload(
    content: str,
    *,
    kind: str = "raw_payload",
    tool_call_id: str = "",
    session_id: str = "",
    role: str = "",
    config,
    hermes_home: str = "",
    force: bool = False,
    metadata: Dict[str, Any] | None = None,
    tool_name: str = "",
    write: bool = True,
    create_storage: bool = True,
    structured: bool | None = None,
) -> Dict[str, Any] | None:
    """Externalize one normalized payload if configured (``write=False``: the placeholder it would get, no file;
    ``create_storage=False``, #787 background preparation only: no storage directory is created either).
    ``structured`` records whether the original content was a list or dict. An unknown
    form leaves the note alone, and a known text removes it when reusing a file.

    Returns a dict with a compact placeholder and the durable JSON payload path,
    or ``None`` when disabled, below threshold and not forced, or storage is
    unavailable. On storage failure callers should keep the original content so
    there is no silent data loss.
    """
    if not getattr(config, "large_output_externalization_enabled", False):
        return None

    threshold = max(1, int(getattr(config, "large_output_externalization_threshold_chars", 0) or 0))
    if not content or (len(content) <= threshold and not force):
        return None
    content = canonical_text(content)

    try:
        storage_dir = (
            resolve_large_output_storage_dir(config, hermes_home=hermes_home)
            if create_storage
            else get_large_output_storage_dir(config, hermes_home=hermes_home, create=False)  # #787 worker
        )
    except OSError as exc:
        logger.warning("Large payload externalization skipped (non-blocking): %s", exc)
        return None

    existing = find_externalized_payload_for_message(
        content,
        tool_call_id=tool_call_id,
        session_id=session_id,
        kind=kind,
        role=role,
        config=config,
        hermes_home=hermes_home,
    )
    if existing is not None:
        existing_path = storage_dir / existing["ref"]
        forget_form = structured is False and existing.get("structured") is True
        if write and (metadata or forget_form):
            try:
                existing_payload = _read_payload(existing_path)
            except (OSError, json.JSONDecodeError):
                existing_payload = None
            if existing_payload is not None:
                updated = bool(metadata and _merge_persisted_output_marker_metadata(existing_payload, metadata))
                if forget_form:
                    updated = existing_payload.pop("structured", None) is not None or updated
            if existing_payload is not None and updated:
                try:
                    _replace_externalized_payload(existing_path, existing_payload)
                    existing = _externalized_summary(existing_path, existing_payload)
                except OSError as exc:
                    logger.warning("Large payload metadata update skipped (non-blocking): %s", exc)
        if tool_name and existing.get("tool_name") != tool_name:
            # #680: the supplied name wins (an older payload may hold none, or another call's).
            existing = {**existing, "tool_name": tool_name}
        return {
            "placeholder": _build_externalized_placeholder(existing, content=content),
            "path": existing_path,
            "payload": existing,
        }

    digest_prefix = _content_digest_prefix(content)
    timestamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    unique_suffix = f"{time.time_ns():x}"
    if kind == "tool_result":
        # Keep the original filename shape for compatibility with existing
        # externalized tool-output stores and tests.
        filename = f"{timestamp}_{_tool_call_stub(tool_call_id)}_{digest_prefix}_{unique_suffix}.json"
    else:
        filename = (
            f"{timestamp}_{_safe_stub(kind, 'payload')}_"
            f"{_safe_stub(role, 'message')}_{digest_prefix}_{unique_suffix}.json"
        )
    path = storage_dir / filename

    payload = {
        "kind": kind,
        "tool_call_id": tool_call_id,
        "role": role,
        "session_id": session_id,
        "content": content,
        "content_chars": len(content),
        "content_bytes": len(content.encode("utf-8")),
        "created_at": time.time(),
    }
    if tool_name and kind == "tool_result":
        payload["tool_name"] = str(tool_name)
    if structured is True:
        payload["structured"] = True
    if metadata:
        payload.update(_safe_persisted_output_metadata(metadata))
        _merge_persisted_output_marker_metadata(payload, metadata)
    try:
        if write:
            _write_externalized_payload(path, payload)
    except OSError as exc:
        logger.warning("Large payload externalization skipped (non-blocking): %s", exc)
        return None

    placeholder = _build_externalized_placeholder(
        {
            "kind": kind,
            "tool_call_id": tool_call_id,
            "tool_name": payload.get("tool_name", ""),
            "role": role,
            "content_chars": payload["content_chars"],
            "content_bytes": payload["content_bytes"],
            "ref": path.name,
        },
        content=content,
    )
    return {
        "placeholder": placeholder,
        "path": path,
        "payload": payload,
    }
