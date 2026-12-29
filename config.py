"""LCM configuration with defaults and env var overrides."""
import contextvars
import ipaddress
import json
import logging
import math
import os
import re
import sys
import shlex
from collections import ChainMap
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

try:
    import yaml
except Exception:  # pragma: no cover - optional fallback for minimal installs
    yaml = None


try:
    import ruamel.yaml as ruamel_yaml
except Exception:  # pragma: no cover - optional fallback for minimal installs
    ruamel_yaml = None


logger = logging.getLogger(__name__)


_profile_envs: dict[str, Mapping[str, str]] = {}


def profile_bound(fn):
    """Carry the scheduling profile into each invocation, including threads.

    Only the host's profile binding should travel: LCM-X's own per-turn context
    variables start from their defaults, as they would in a fresh thread.
    """
    captured = contextvars.copy_context()

    def run(*args, **kwargs):
        return captured.copy().run(_run_with_lcm_defaults, fn, args, kwargs)

    return run


def _run_with_lcm_defaults(fn, args, kwargs):
    try:
        from .externalize import _payload_lookup_memo, ingest_payload_writes
    except ImportError:  # config.py loaded outside the package
        pass
    else:
        _payload_lookup_memo.set(None)
        ingest_payload_writes.set(True)
    return fn(*args, **kwargs)


@lru_cache(maxsize=128)
def _resolved_profile_home(raw_home: str) -> str:
    return str(Path(raw_home).resolve())


def lcm_env():
    """Resolve the home before consulting its registration pin.

    Non-routing hosts and processes without Hermes keep live process-env
    semantics. Only positively detected routing may fail closed; never call get_secret.
    """
    try:
        from agent import secret_scope
        routing = secret_scope.serves_routed_profile()
    except Exception:
        return os.environ
    if not routing:
        return os.environ
    try:
        bound_home = secret_scope.current_secret_scope_home()
        from hermes_cli.config import get_hermes_home
        home = get_hermes_home()
        home = _resolved_profile_home(str(home)) if home else None
        mapping = secret_scope.current_secret_scope()
        if mapping is not None and bound_home:
            try:
                from hermes_constants import get_hermes_home_override
                # A stamped scope can route without overriding the launch home.
                if get_hermes_home_override() is None:
                    home = _resolved_profile_home(str(bound_home))
            except Exception:
                pass  # Older/partial hosts retain the existing home check.
        if bound_home and home != _resolved_profile_home(str(bound_home)):
            mapping = None
        if mapping is None:
            if home in _profile_envs:
                return _profile_envs[home]
            mapping = secret_scope.build_profile_secret_scope(Path(home)) if home else {}
        return MappingProxyType(ChainMap({"HERMES_HOME": home}, mapping)) if home else mapping
    except Exception:
        return {}


def lcm_env_get(name: str, default=None):
    return lcm_env().get(name, default)


def containment_base_dir():
    """The operator's storage containment root stays process-wide.

    It is never routed through a profile, so a profile can neither drop nor widen it.
    """
    return os.environ.get("LCM_HERMES_BASE_DIR")


DEFAULT_SUMMARY_SENDER_PLATFORMS = (
    "telegram,discord,whatsapp,whatsapp_cloud,slack,signal,mattermost,matrix,sms,dingtalk,feishu,"
    "wecom,weixin,bluebubbles,qqbot,yuanbao,desktop,local"
)


def _parse_pattern_list(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


# Default lcm_recall RRF arm weights. Conservative down-weight of the weak FTS
# arm (the LongMemEval harness will tune from here); summary/chunk vector arms
# keep full say. See docs/retrieval-tools.md.
_DEFAULT_RECALL_ARM_WEIGHTS: dict[str, float] = {
    "fts": 0.5,
    "summary": 1.0,
    "chunk": 1.0,
}


def _parse_arm_weights(
    raw: str, defaults: dict[str, float], *, warnings: list[str] | None = None,
) -> dict[str, float]:
    """Leniently parse ``arm=weight`` pairs (e.g. ``fts=0.5,summary=1.0``).

    Unknown arm names, malformed pairs, and non-finite/non-numeric weights are
    skipped; any arm not overridden keeps its default. A wholly unparsable value
    therefore degrades to the defaults rather than erroring the tool.

    A negative weight is invalid -- it would invert RRF rank-monotonicity (a
    rank-1 hit scoring below a rank-2 hit) -- so it is rejected and the arm keeps
    its default with a logged warning. ``0.0`` is legal and cleanly drops the arm.
    The optional warning sink reports dropped pairs without changing the result.
    """
    weights = dict(defaults)
    dropped = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            dropped.append(part)
            continue
        name, _, value = part.partition("=")
        name = name.strip().lower()
        if name not in defaults:
            dropped.append(part)
            continue
        try:
            parsed = float(value.strip())
        except (TypeError, ValueError):
            dropped.append(part)
            continue
        if parsed != parsed or parsed in (float("inf"), float("-inf")):
            dropped.append(part)
            continue
        if parsed < 0.0:
            logger.warning(
                "LCM_RECALL_ARM_WEIGHTS: negative weight %r for arm %r is "
                "invalid; using default %r",
                parsed,
                name,
                defaults[name],
            )
            dropped.append(part)
            continue
        weights[name] = parsed
    _warn_dropped_env_items(warnings, "LCM_RECALL_ARM_WEIGHTS", dropped, weights)
    return weights


def _warn_dropped_env_items(
    warnings: list[str] | None, key: str, dropped: list[str], value: Any,
) -> None:
    if warnings is not None and dropped:
        items = ", ".join(repr(item)[:40] for item in dropped)
        warnings.append(f"invalid env {key}: ignored items [{items}]; using {value!r}")


def _warn_invalid_env(warnings: list[str] | None, key: str, raw: str, value: Any) -> None:
    if warnings is not None and raw.strip():
        using = "the store then decides" if key == "LCM_ROLLUP_FROM_FIRST_LEVEL" else f"using {value!r}"
        warnings.append(f"invalid env {key}={repr(raw)[:40]} ignored; {using}")


def _parse_int_env(key: str, default: int, *, warnings: list[str] | None = None) -> int:
    raw = lcm_env_get(key)
    if raw is None:
        return default
    try:
        return int(raw)
    except (TypeError, ValueError):
        _warn_invalid_env(warnings, key, raw, default)
        return default


def _recall_snippet_window_hits(
    value: Any, *, warnings: list[str] | None = None, allow_string: bool = True,
    source: str = "recall_snippet_window_hits", name: str = "recall_snippet_window_hits",
    max_count: int = 25,
) -> int:
    """Validate the opt-in window count; match tools._LCM_RECALL_LIMIT_CAP."""
    try:
        if isinstance(value, bool) or not isinstance(value, (int, str) if allow_string else int):
            raise ValueError
        count = int(value)
        if count < 0:
            raise ValueError
    except (TypeError, ValueError):
        if warnings is not None:
            warnings.append(f"invalid {source}={value!r} ignored; using {name}=0")
        return 0
    # Mirrors tools._LCM_RECALL_LIMIT_CAP (25).
    return min(count, max_count)


def _recall_extra_entries(value: Any, **kwargs) -> int:
    return _recall_snippet_window_hits(value, **{
        "source": "recall_extra_entries", "name": "recall_extra_entries", **kwargs,
    })


def _recall_later_statements(value: Any, **kwargs) -> int:
    return _recall_snippet_window_hits(value, **{
        "source": "recall_later_statements", "name": "recall_later_statements",
        "max_count": 5, **kwargs,
    })


def _recall_recency_floor(
    value: Any, *, warnings: list[str], allow_string: bool, source: str,
) -> float:
    try:
        if isinstance(value, bool) or not isinstance(value, (int, float, str) if allow_string else (int, float)):
            raise ValueError
        floor = float(value)
        if not 0.0 <= floor <= 1.0:
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        warnings.append(f"invalid {source}={value!r} ignored; using recall_recency_floor=0.5")
        return 0.5
    return floor


def _parse_float_env(key: str, default: float, *, warnings: list[str] | None = None) -> float:
    raw = lcm_env_get(key)
    if raw is None:
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        _warn_invalid_env(warnings, key, raw, default)
        return default


def _parse_bool_env(
    key: str, default: bool, *, unknown: bool | None = None,
    true_values: tuple[str, ...] = ("1", "true", "yes", "on"),
    false_values: tuple[str, ...] = ("0", "false", "no", "off"),
    warnings: list[str] | None = None,
) -> bool:
    """Read on every call; unknown (including blank) keeps default unless specified."""
    raw = lcm_env_get(key)
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized in true_values:
        return True
    if normalized in false_values:
        return False
    value = default if unknown is None else unknown
    if warnings is not None:
        _warn_invalid_env(warnings, key, raw, value)
    return value


def _disabled_tool_names() -> set[str]:
    """Tools disabled via LCM_DISABLED_TOOLS (comma-separated lcm_* names)."""
    return set(_parse_pattern_list(lcm_env_get("LCM_DISABLED_TOOLS", "")))


def _parse_str_env(key: str, default):
    return lcm_env_get(key, default)


_HOST_MESSAGE_UID_MODES = ("off", "shadow", "on")
_host_message_uid_mode_warned = False


def host_message_uid_mode() -> str:
    """``LCM_HOST_MESSAGE_UID``: ``off`` disables UID capture and new bindings, and stops these binding reads:
    store-complete copy exclusion (#1124), the tail-rewind veto for a bound stored row, tool-segment replay
    binding, the survival-fit carrier split and the alias-conflict count. It does not stop the NULL-stamp audit
    proof (#1403, ``identity_anchor``): bindings left from an earlier ``shadow`` run can still prove an
    occurrence there after a switch to ``off``. ``shadow`` (default) writes bindings and never skips a row on a
    UID alone, but its bindings are read as evidence by all of the above. In every mode, an incoming
    ``message_uid`` on the row vetoes the stamp-tail rewind. ``on`` also recognises replay by a byte-proven
    UID binding, maps live rows to their bound store rows first, removes node-covered live rows from
    the returned list when a leaf publishes, excludes UID-proven copies from summariser input, and
    bounds the cold cursor search. Alias UID conflicts are count-only diagnostics (#1519).
    An unknown value means ``shadow``, with one WARNING per process."""
    global _host_message_uid_mode_warned
    raw = (lcm_env_get("LCM_HOST_MESSAGE_UID") or "").strip().lower()
    if raw and raw not in _HOST_MESSAGE_UID_MODES and not _host_message_uid_mode_warned:
        _host_message_uid_mode_warned = True
        logger.warning("invalid env LCM_HOST_MESSAGE_UID=%r ignored; using shadow", raw)
    return raw if raw in _HOST_MESSAGE_UID_MODES else "shadow"


def host_uid_recognition_enabled() -> bool:
    return host_message_uid_mode() == "on"


def uid_recognition_enabled(owner) -> bool:
    """Use the owner's UID recognition policy when it provides one."""
    enabled = getattr(owner, "_uid_recognition_enabled", None)
    return enabled is not None and enabled()


_ingest_ledger_mode_warned = False


def ingest_ledger_mode() -> str:
    """Unknown ``LCM_INGEST_LEDGER`` values mean shadow, warning once per process."""
    global _ingest_ledger_mode_warned
    raw = (lcm_env_get("LCM_INGEST_LEDGER") or "").strip().lower()
    if raw and raw not in ("off", "shadow") and not _ingest_ledger_mode_warned:
        _ingest_ledger_mode_warned = True
        logger.warning("invalid env LCM_INGEST_LEDGER=%r ignored; using shadow", raw)
    return raw if raw in ("off", "shadow") else "shadow"


def identity_anchor_enabled() -> bool:
    return _parse_bool_env("LCM_IDENTITY_ANCHOR", True, unknown=True, true_values=())


def _parse_int_env_with_source(
    key: str,
    default: int,
    *,
    default_source: str = "default",
) -> tuple[int, str, str | None]:
    raw = lcm_env_get(key)
    if raw is None:
        return default, default_source, None
    try:
        return int(raw), f"env:{key}", None
    except (TypeError, ValueError):
        return default, default_source, f"invalid env {key}={raw!r} ignored"


_sqlite_mmap_size_warned = False


def sqlite_mmap_size() -> int:
    """Memory-map read budget in bytes; invalid overrides warn once per process."""
    global _sqlite_mmap_size_warned
    default = 268_435_456
    value, _, warning = _parse_int_env_with_source("LCM_SQLITE_MMAP_SIZE", default)
    if warning or value < 0:
        if not _sqlite_mmap_size_warned:
            _sqlite_mmap_size_warned = True
            logger.warning("invalid env LCM_SQLITE_MMAP_SIZE ignored; using %s", default)
        return default
    return value


def _parse_float_env_with_source(
    key: str,
    default: float,
    *,
    default_source: str = "default",
) -> tuple[float, str, str | None]:
    raw = lcm_env_get(key)
    if raw is None:
        return default, default_source, None
    try:
        return float(raw), f"env:{key}", None
    except (TypeError, ValueError):
        return default, default_source, f"invalid env {key}={raw!r} ignored"


def _config_bool_disabled(value) -> bool:
    if isinstance(value, bool):
        return value is False
    if isinstance(value, (int, float)):
        return value == 0
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"0", "false", "no", "off"}:
            return True
        try:
            return float(normalized) == 0
        except ValueError:
            return False
    return False


def resolve_hermes_home(engine_home: Any = None) -> Path:
    """Resolve the Hermes home directory via engine override, host API, env, or ~/.hermes."""
    if engine_home:
        return Path(engine_home).expanduser()
    try:
        from hermes_cli.config import get_hermes_home
        return Path(get_hermes_home()).expanduser()
    except Exception:
        return Path(lcm_env_get("HERMES_HOME") or Path.home() / ".hermes").expanduser()


def _hermes_config_path() -> Path:
    return resolve_hermes_home() / "config.yaml"


_YAML_QUOTED_SCALAR = r""""(?:\\.|[^"\\])*"|'(?:''|[^'])*'"""
_YAML_SPECIAL_FLOATS = {
    ".inf": math.inf,
    ".Inf": math.inf,
    ".INF": math.inf,
    "+.inf": math.inf,
    "+.Inf": math.inf,
    "+.INF": math.inf,
    "-.inf": -math.inf,
    "-.Inf": -math.inf,
    "-.INF": -math.inf,
    ".nan": math.nan,
    ".NaN": math.nan,
    ".NAN": math.nan,
}


def _plain_yaml_value(value, memo=None):
    if memo is None:
        memo = {}
    if id(value) in memo:
        return memo[id(value)]
    if isinstance(value, (dict, list, tuple)):
        result = {} if isinstance(value, dict) else []
        memo[id(value)] = result
        if isinstance(value, dict):
            result.update((_plain_yaml_value(k, memo), _plain_yaml_value(v, memo)) for k, v in value.items())
        else:
            result.extend(_plain_yaml_value(item, memo) for item in value)
        return result
    if value is None:
        return None
    for scalar_type in (str, bool, int, float):
        if isinstance(value, scalar_type):
            return scalar_type(value)
    return str(value)


def _parse_yaml_fallback_scalar(value: str):
    value = value.strip()
    quoted = re.match(_YAML_QUOTED_SCALAR, value)
    if quoted:
        token = quoted.group()
        try:
            return json.loads(token) if token[0] == '"' else token[1:-1].replace("''", "'")
        except ValueError:
            pass  # Unsupported escape: retain the old parser's result below.
    if value.startswith("["):
        items = []
        start = 1
        # Quoted tokens consume their own commas, hashes and escaped quotes.
        quoted_item = r"(?:^|(?<=,))\s*(?:" + _YAML_QUOTED_SCALAR + ")"
        for match in re.finditer(quoted_item + r"|[,\]\[]|(?<!\S)#", value[1:]):
            token = match.group()
            if token in {"#", "["}:
                break  # Unsupported list shape: retain the old result.
            if token in {",", "]"}:
                end = match.start() + 1
                item = value[start:end].strip()
                if item or token == ",":
                    items.append(_parse_yaml_fallback_scalar(item))
                if token == "]":
                    return items
                start = match.end() + 1
    for match in re.finditer(r"^(?:" + _YAML_QUOTED_SCALAR + r")|(?<!\S)#", value):
        if match.group() == "#":
            value = value[:match.start()]
            break
    value = value.rstrip()
    if not quoted and value in _YAML_SPECIAL_FLOATS:
        return _YAML_SPECIAL_FLOATS[value]
    value = value.strip("'\"")
    lowered = value.lower()
    if lowered in {"true", "yes", "on"}:
        return True
    if lowered in {"false", "no", "off"}:
        return False
    try:
        return float(value) if "." in value else int(value)
    except ValueError:
        return value


def _config_yaml_file_identity(cfg_path: Path) -> tuple | None:
    """Stat identity of the file, or None when it cannot be statted (fresh-read path)."""
    try:
        st = cfg_path.stat()
    except OSError:
        return None
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


# Parsed-document cache for _load_hermes_config_yaml (#3515). One plugin
# registration makes ~11 calls against the same profile file and each call used
# to parse the whole document (measured: ~1.0 s of every process start-up). A
# parse is a pure function of the file bytes plus the parser that reads them,
# so rows key on file identity — path + (dev, ino, size, mtime_ns, ctime_ns) —
# pinned to the parser object that produced the document. Every call re-stats
# the file, so the staleness *decision* is never cached; any doubt (no row,
# changed identity, swapped parser) takes the original uncached path, and so
# does every failure (stat, read, parse — only successful parses are stored).
# One row per path: a rewrite replaces the row instead of accumulating
# history, and a file that cannot be statted (deleted, or a race with a
# rename-replace) retires its row, so a recreation is never served stale —
# the absence marker the host's declaration cache carries in its signature.
# Two in-place rewrites inside one coarse clock tick with identical size are
# indistinguishable by stat identity; that is the same assumption the host's
# pm/declaration_cache and plugin_catalog memos make, and in-place same-size
# same-tick config writers do not exist (editors rename over the file, which
# moves ino/ctime). Cached documents are SHARED across callers — callers must
# treat the returned dict as read-only (all in-tree callers already do), the
# same contract as the host's plugin-catalog memo.
_CONFIG_YAML_CACHE: dict[str, tuple[tuple, object, dict]] = {}


def _load_hermes_config_yaml(cfg_path: Path | None = None) -> dict[str, Any]:
    """Read the profile config.yaml; the parsed document is cached per file identity.

    The returned dict is shared with other callers: treat it as read-only.
    """
    cfg_path = _hermes_config_path() if cfg_path is None else cfg_path
    key = str(cfg_path)
    identity = _config_yaml_file_identity(cfg_path)
    parser = yaml if yaml is not None else ruamel_yaml
    if identity is None:
        _CONFIG_YAML_CACHE.pop(key, None)  # absent/unstattable: retire the row
    else:
        row = _CONFIG_YAML_CACHE.get(key)
        if row is not None and row[0] == identity and row[1] is parser:
            return row[2]
    try:
        text = cfg_path.read_text()
    except Exception:
        return {}
    doc: dict[str, Any] | None = None
    if parser is not None:
        try:
            if parser is yaml:
                loaded = yaml.safe_load(text) or {}
            else:
                loaded = _plain_yaml_value(ruamel_yaml.YAML(typ="safe", pure=True).load(text))
            doc = loaded if isinstance(loaded, dict) else {}
        except Exception:
            return {}
    else:
        root: dict[str, Any] = {}
        stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
        for raw_line in text.splitlines():
            line = raw_line.rstrip()
            content = line
            quoted_scalar = r"(?:^\s*|^[^:#]*:\s*)(?:" + _YAML_QUOTED_SCALAR + ")"
            if line.partition(":")[2].lstrip().startswith("["):
                quoted_scalar = r"(?<=[\[,])\s*(?:" + _YAML_QUOTED_SCALAR + ")|" + quoted_scalar
            for match in re.finditer(quoted_scalar + r"|(?<!\S)#", line):
                if match.group() == "#":
                    content = line[:match.start()]
                    break
            if ":" not in content:
                continue
            indent = len(line) - len(line.lstrip(" \t"))
            key_name, raw_value = line.strip().split(":", 1)
            # Unquote the key as well as the value below. PyYAML resolves `"": 0.5`
            # to an empty-string key, which callers reject; without this the
            # fallback keeps the literal two-character key `""` and the entry
            # survives. That divergence only appears where PyYAML is absent, so it
            # passes locally and fails in CI.
            key_name = key_name.strip().strip("'\"")
            while stack and indent <= stack[-1][0]:
                stack.pop()
            parent = stack[-1][1] if stack else root
            value = raw_value.strip()
            if not value or value.startswith("#"):
                child: dict[str, Any] = {}
                parent[key_name] = child
                stack.append((indent, child))
                continue
            parent[key_name] = _parse_yaml_fallback_scalar(value)
        doc = root
    if identity is not None:
        _CONFIG_YAML_CACHE[key] = (identity, parser, doc)
    return doc


_SUPPORTED_LCM_CONFIG_YAML_KEYS = {
    "context_threshold",
    "context_threshold_tokens",
    "model_thresholds",
    "summary_reasoning_effort",
    "summary_sender_platforms",
    "expansion_reasoning_effort",
    "embedding_query_prefix", "embedding_document_prefix",
    "recall_adjacent_reply",
    "recall_guidance", "recall_session_hints", "recall_min_sessions",
    "recall_snippet_window_hits",
    "recall_extra_entries",
    "recall_later_statements",
    "recall_recency_floor", "recall_grep_stemmed",
    "large_output_active_replay_stub_threshold_tokens",
    "large_output_active_replay_stub_aged_threshold_tokens",
    "recall_summary_event_time",
}


def _load_hermes_config_yaml_for_env(env: Mapping[str, str] | None = None, *, with_presence: bool = False):
    """The profile's Hermes config. With ``with_presence``, also whether its file could be read (#2924)."""
    env = lcm_env() if env is None else env
    if env is not os.environ:
        home = env.get("HERMES_HOME")
        path = Path(home) / "config.yaml" if home else None
        cfg = _load_hermes_config_yaml(path) if path is not None else {}
    else:
        path = _hermes_config_path() if with_presence else None
        cfg = _load_hermes_config_yaml()
    if not with_presence:
        return cfg
    try:
        readable = path is not None and path.is_file() and os.access(path, os.R_OK)
    except Exception:
        readable = False
    return cfg, readable


def _ignored_lcm_config_yaml_keys(
    cfg: dict[str, Any] | None = None, *, env: Mapping[str, str] | None = None
) -> list[str]:
    cfg = cfg if cfg is not None else _load_hermes_config_yaml_for_env(env)
    lcm_section = cfg.get("lcm") if isinstance(cfg, dict) else None
    if not isinstance(lcm_section, dict):
        return []
    return sorted(
        str(key)
        for key in lcm_section
        if str(key) not in _SUPPORTED_LCM_CONFIG_YAML_KEYS
    )


def _load_model_thresholds_from_yaml(*, env: Mapping[str, str] | None = None) -> dict[str, float]:
    """Read ``lcm.model_thresholds`` from config.yaml.

    Returns a dict mapping model-name substrings to threshold fractions.
    Empty dict if not set or invalid.
    """
    cfg = _load_hermes_config_yaml_for_env(env)
    try:
        lcm_section = cfg.get("lcm") or {}
        if not isinstance(lcm_section, dict):
            return {}
        raw = lcm_section.get("model_thresholds")
        if not isinstance(raw, dict):
            return {}
        result: dict[str, float] = {}
        for key, val in raw.items():
            normalized_key = str(key).strip()
            if not normalized_key or isinstance(val, bool):
                continue
            if isinstance(val, (int, float)):
                threshold = float(val)
                if _is_valid_context_threshold(threshold):
                    result[normalized_key] = threshold
        return result
    except Exception:
        return {}


def _is_valid_context_threshold(value: float) -> bool:
    return (
        value == value
        and value not in (float("inf"), float("-inf"))
        and 0.0 < value <= 1.0
    )


def _parse_model_thresholds_env(raw: str, *, warnings: list[str] | None = None) -> dict[str, float]:
    """Parse ``LCM_MODEL_THRESHOLDS`` env var.

    Format: ``"glm-5.2:0.70,glm-5.2-1M:0.25"``. An optional warning sink
    reports dropped pairs; callers without it retain the dictionary-only result.
    """
    result: dict[str, float] = {}
    dropped = []
    for pair in raw.split(","):
        pair = pair.strip()
        if not pair:
            continue
        if ":" not in pair:
            dropped.append(pair)
            continue
        key, _, val = pair.rpartition(":")
        key = key.strip()
        if not key:
            dropped.append(pair)
            continue
        try:
            threshold = float(val.strip())
        except ValueError:
            dropped.append(pair)
            continue
        if _is_valid_context_threshold(threshold):
            result[key] = threshold
        else:
            dropped.append(pair)
    _warn_dropped_env_items(warnings, "LCM_MODEL_THRESHOLDS", dropped, result)
    return result


_FLOORED_COMPRESSION_THRESHOLD_SOURCE = "config_yaml:compression.threshold(floored)"


def _hermes_compression_threshold_with_source(
    default: float, *, env: Mapping[str, str] | None = None
) -> tuple[float, str]:
    value, source, _warning = _hermes_compression_threshold_with_source_and_warning(default, env=env)
    return value, source


def _hermes_compression_threshold_with_source_and_warning(
    default: float, *, env: Mapping[str, str] | None = None
) -> tuple[float, str, str | None]:
    """Resolve the non-env threshold; an inherited host value is raised to at least ``default`` (#1013).

    ``lcm.context_threshold`` is the explicit way to go lower and is not floored.
    """
    cfg = _load_hermes_config_yaml_for_env(env)
    try:
        lcm_section = cfg.get("lcm") or {}
        if isinstance(lcm_section, dict):
            lcm_val = lcm_section.get("context_threshold")
            if lcm_val is not None:
                return float(lcm_val), "config_yaml:lcm.context_threshold", None
        compression = cfg.get("compression") or {}
        if not isinstance(compression, dict):
            return default, "default", None
        if _config_bool_disabled(compression.get("enabled")):
            return default, "default", None
        comp_val = compression.get("threshold")
        if comp_val is not None:
            inherited = float(comp_val)
            if inherited < default:
                return default, _FLOORED_COMPRESSION_THRESHOLD_SOURCE, (
                    f"inherited compression.threshold={inherited:g} raised to the LCM default {default:g}; "
                    "set lcm.context_threshold or LCM_CONTEXT_THRESHOLD to go lower"
                )
            return inherited, "config_yaml:compression.threshold", None
    except Exception:
        return default, "default", None
    return default, "default", None


def _lcm_absolute_threshold_tokens_with_source(
    default: int, raw_env: str | None, *, env: Mapping[str, str] | None = None,
) -> tuple[int, str, str | None]:
    """Resolve the absolute compaction trigger (#48).

    ``LCM_ABSOLUTE_THRESHOLD_TOKENS`` wins whenever it holds an integer, including
    ``0`` (which turns a config.yaml value off), mirroring LCM_CONTEXT_THRESHOLD over
    lcm.context_threshold. An empty env value counts as unset, as the engine has
    always treated it. Otherwise ``lcm.context_threshold_tokens`` applies; 0 or an
    absent key means no absolute trigger.
    Routed reads use only their resolved home; non-routed reads use the host resolver.
    """
    value, source, warning = default, "default", None
    cfg = _load_hermes_config_yaml_for_env(env)
    lcm_section = cfg.get("lcm") if isinstance(cfg, dict) else None
    raw_yaml = lcm_section.get("context_threshold_tokens") if isinstance(lcm_section, dict) else None
    if raw_yaml not in (None, {}, "{}", "null", "~", ""):
        parsed = None
        if not isinstance(raw_yaml, bool):
            try:
                parsed = int(str(raw_yaml).strip())
            except ValueError:
                parsed = None
        if parsed is None or parsed < 0:
            warning = (f"invalid config.yaml lcm.context_threshold_tokens={raw_yaml!r} ignored "
                       "(must be a non-negative integer)")
        elif parsed > 0:
            value, source = parsed, "config_yaml:lcm.context_threshold_tokens"
    if raw_env is not None and raw_env.strip():
        try:
            int(raw_env)  # Validate provenance without caching the live env override.
            return value, "env:LCM_ABSOLUTE_THRESHOLD_TOKENS", None
        except ValueError:
            return value, source, f"invalid env LCM_ABSOLUTE_THRESHOLD_TOKENS={raw_env!r} ignored"
    return value, source, warning


# Hermes defaults (agent/conversation_compression_deadline.py, agent/auxiliary_client.py).
_HERMES_DEFAULT_CONTEXT_TIMEOUT_SECONDS = 120.0
_HERMES_COMPRESSION_TIMEOUT_FLOOR_SECONDS = 300.0
_HERMES_DEFAULT_AUX_TIMEOUT_SECONDS = 30.0


def _hermes_auxiliary_compression_timeout_value(cfg: dict[str, Any]) -> Any:
    auxiliary = cfg.get("auxiliary")
    compression = auxiliary.get("compression") if isinstance(auxiliary, dict) else None
    return compression.get("timeout") if isinstance(compression, dict) else None


def _hermes_auxiliary_compression_timeout_ms_with_source(
    default: int, *, env: Mapping[str, str] | None = None
) -> tuple[int, str]:
    """Read Hermes auxiliary.compression.timeout when no LCM override is present.

    Hermes uses seconds for the auxiliary compression timeout, while LCM stores
    the summary timeout in milliseconds. Aligning the default keeps LCM summary
    calls from timing out earlier than the host compression route unless
    ``LCM_SUMMARY_TIMEOUT_MS`` is explicitly configured. Returns the value in
    milliseconds and its source.
    """
    cfg = _load_hermes_config_yaml_for_env(env)
    try:
        value = _hermes_auxiliary_compression_timeout_value(cfg)
        if value is None:
            return default, "default"
        return int(float(value) * 1000), "config_yaml:auxiliary.compression.timeout"
    except Exception:
        return default, "default"


def _hermes_context_timeout_seconds_with_source(*, env: Mapping[str, str] | None = None) -> tuple[float, str]:
    """Read the profile's effective host idle limit, as Hermes resolves it. Zero means no limit to keep under.

    Mirrors Hermes ``resolve_context_compression_timeouts`` with ``_effective_aux_timeout``: a readable profile without
    the key uses the default idle (enabled); zero or negative disables the watchdog; an enabled limit is raised to
    max(auxiliary timeout, 300 s) when that is above zero (a NaN auxiliary value raises nothing). With no readable
    profile, an idle of NaN (Hermes then times out at once, whatever LCM-X does) or an infinite limit, LCM-X keeps its
    own bound.
    """
    cfg, readable = _load_hermes_config_yaml_for_env(env, with_presence=True)
    if not readable:
        return 0.0, "default"
    compression = cfg.get("compression")
    compression = compression if isinstance(compression, dict) else {}
    value = compression.get("context_timeout_seconds")
    seconds, source = _HERMES_DEFAULT_CONTEXT_TIMEOUT_SECONDS, "hermes_default:compression.context_timeout_seconds"
    if value is not None:
        try:
            seconds, source = float(value), "config_yaml:compression.context_timeout_seconds"
        except (TypeError, ValueError, OverflowError):
            pass  # Hermes keeps its default for an unreadable value
    if not (seconds > 0):
        return 0.0, source  # disabled (zero, negative) or NaN
    aux = _HERMES_DEFAULT_AUX_TIMEOUT_SECONDS
    raw_aux = _hermes_auxiliary_compression_timeout_value(cfg)
    if raw_aux is not None:
        if isinstance(raw_aux, str) and "${" in raw_aux:
            aux = 0.0  # LCM-X reads the YAML literal, not Hermes's expansion: the floor applies (#2928 tradeoff)
        else:
            try:
                aux = float(raw_aux)
            except (TypeError, ValueError, OverflowError):
                pass
    aux = max(aux, _HERMES_COMPRESSION_TIMEOUT_FLOOR_SECONDS)  # Hermes's argument order: a NaN stays NaN
    if aux > 0:
        seconds = max(seconds, aux)
    return (0.0 if math.isinf(seconds) else seconds), source


def _compression_slots(cfg: dict) -> int | None:
    try:
        value = cfg["auxiliary"]["compression"]["max_concurrency"]
        return None if isinstance(value, bool) else int(value)
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


def hermes_auxiliary_compression_max_concurrency(hermes_home: str = "") -> int | None:
    """#787: the profile's auxiliary.compression.max_concurrency; None when unset or not a number."""
    path = Path(hermes_home) / "config.yaml" if hermes_home else None
    try:
        return _compression_slots(_load_hermes_config_yaml(path))
    except Exception:
        return None


_UNKNOWN_ROUTE = "the summary model’s address is unknown"
_LOCAL_ROUTE = "the summary model runs on this computer or its network"


def _address_hold(address: str) -> str:
    """Classify the spelling alone. Even a DNS lookup could make profile loading wait."""
    address = address.strip().lower()
    if address.startswith(("/", "unix:", "http+unix:", "https+unix:")):
        return _LOCAL_ROUTE
    try:
        url = urlsplit(address if "://" in address else "//" + address)
        host = (url.hostname or "").rstrip(".")
        if not host or url.scheme not in ("", "http", "https") or "$" in host or any(c.isspace() for c in host):
            return _UNKNOWN_ROUTE
        _ = url.port
    except ValueError:
        return _UNKNOWN_ROUTE
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return _LOCAL_ROUTE if "." not in host or host.endswith((".local", ".localhost")) else ""
    ip = getattr(ip, "ipv4_mapped", None) or ip
    return "" if ip.is_global and not ip.is_multicast else _LOCAL_ROUTE


def _preparation_hold(cfg: dict, model: str, fallbacks: list[str], env: Mapping[str, str]) -> str:
    """Mirror Hermes 1.0.8/1.1.0's compression routes without opening clients or resolving credentials."""
    if _compression_slots(cfg) == 1:
        return "Hermes allows only one compression request at a time"
    try:
        from .model_routing import _PROVIDER_PREFIXES, parse_lcm_model_override
    except ImportError:  # standalone config readers have no host
        return _UNKNOWN_ROUTE

    def block(value):
        return value if isinstance(value, dict) else {}

    aux = block(block(cfg.get("auxiliary")).get("compression"))
    main = block(cfg.get("model"))
    # Hermes binds overrides to this context. Never start the host or construct a client to read them.
    auxiliary = sys.modules.get("agent.auxiliary_client")
    runtime = vars(auxiliary).get("_runtime_main_value") if auxiliary is not None else None
    if callable(runtime):
        provider, address = runtime("provider"), runtime("base_url")
        if provider or address:
            main = {"provider": provider or main.get("provider"), "base_url": address}
    named = {}
    providers = block(cfg.get("providers"))
    legacy = cfg.get("custom_providers")
    entries = list(providers.items())
    if isinstance(legacy, list):
        entries.extend(("", row) for row in legacy if isinstance(row, dict))
    for key, row in entries:
        row = block(row)
        address = row.get("api") or row.get("url") or row.get("base_url")
        if address and row.get("enabled") is not False:
            for name in (key, row.get("name")):
                if name:
                    alias = str(name).strip().lower().removeprefix("custom:")
                    named.setdefault(alias, address)
                    named.setdefault(alias.replace(" ", "-"), address)

    def check(route, override=None):
        provider = str(route.get("provider") or "").strip().lower().removeprefix("custom:")
        address = route.get("base_url") if not override or provider in ("", override) else None
        provider = override or provider
        if provider in ("", "auto") and route is aux:
            # With no provider Hermes can inherit main even with a task URL (it depends on credentials).
            return (_address_hold(str(address)) if address else "") or check(main)
        if provider == "openai-codex":
            address = address or env.get("HERMES_CODEX_BASE_URL")
        address = address or named.get(provider)
        if not address and provider == "custom":
            address = main.get("base_url") or env.get("OPENAI_BASE_URL")
        if address:
            return _address_hold(str(address))
        if provider in ("ollama", "vllm", "llamacpp", "llama.cpp", "llama-cpp"):
            return _LOCAL_ROUTE
        # A known hosted provider has its own public endpoint even without a configured URL.
        if provider in {"openai", "openai-codex", "openrouter", "anthropic", "nous", "gemini", "google",
                        "deepseek", "cerebras", "xai", "groq", "mistral", "zai", "minimax", "kimi-coding"}:
            return ""
        return _UNKNOWN_ROUTE

    def resolves(provider):
        return provider in named or provider in _PROVIDER_PREFIXES

    inherits_main = False
    for value in (model, *fallbacks):
        route = parse_lcm_model_override(value, provider_resolver=resolves)
        if reason := check(aux, route.provider):
            return reason
        if not route.provider and str(aux.get("provider") or "").strip().lower() in ("", "auto"):
            inherits_main = True
    chains = [aux.get("fallback_chain")]
    if inherits_main:
        chains.append(cfg.get("fallback_providers") or [cfg.get("fallback_model")])
    for chain in chains:
        for entry in chain if isinstance(chain, list) else ():
            if entry and (reason := check(block(entry))):
                return reason
    return ""


def hermes_auxiliary_compression_route(hermes_home: str = "") -> tuple[str, ...]:
    """What the profile's auxiliary.compression says about the model for summaries, "" for what it leaves out."""
    path = Path(hermes_home) / "config.yaml" if hermes_home else None
    names = ("provider", "model", "base_url", "reasoning_effort", "extra_body")
    try:
        compression = (_load_hermes_config_yaml(path).get("auxiliary") or {}).get("compression") or {}
        return tuple(str(compression.get(name) or "") for name in names)
    except Exception:
        return ("",) * len(names)


def _lcm_config_string_with_source(
    env_name: str, yaml_key: str, default: str, *, env: Mapping[str, str] | None = None
) -> tuple[str, str]:
    env_value = lcm_env_get(env_name) if env is None else env.get(env_name)
    if env_value is not None:
        return env_value, "env"
    cfg = _load_hermes_config_yaml_for_env(env)
    try:
        lcm_section = cfg.get("lcm") or {}
        if isinstance(lcm_section, dict):
            value = lcm_section.get(yaml_key)
            if value is not None:
                return str(value), f"config_yaml:lcm.{yaml_key}"
    except Exception:
        return default, "default"
    return default, "default"


_SUPPORTED_REASONING_EFFORTS = {"none", "minimal", "low", "medium", "high", "xhigh"}


def _normalize_reasoning_effort(value: str) -> str:
    """Return a supported reasoning-effort token, or "" when unset/unsupported."""
    normalized = value.strip().lower()
    return normalized if normalized in _SUPPORTED_REASONING_EFFORTS else ""


def _lcm_reasoning_effort_with_source(
    env_name: str, yaml_key: str, default: str, *, env: Mapping[str, str] | None = None
) -> tuple[str, str, str | None]:
    """Resolve a reasoning-effort setting, ignoring unsupported values.

    An unsupported configured value falls back to the safe default (empty = the
    task/provider default) and reports a warning that ``/lcm doctor`` and
    ``lcm_status`` surface, rather than failing the whole config load over one
    misspelled setting.
    """
    raw, source = _lcm_config_string_with_source(env_name, yaml_key, default, env=env)
    if raw.strip() and not _normalize_reasoning_effort(raw):
        logger.warning(
            "unsupported %s=%r ignored; using the task/provider reasoning default",
            yaml_key,
            raw,
        )
        return default, "default", f"invalid {yaml_key}={raw!r} ignored"
    return _normalize_reasoning_effort(raw), source, None


def _hermes_codex_gpt55_autoraise_with_source(
    default: bool, *, env: Mapping[str, str] | None = None
) -> tuple[bool, str]:
    cfg = _load_hermes_config_yaml_for_env(env)
    try:
        compression = cfg.get("compression") or {}
        if not isinstance(compression, dict):
            return default, "default"
        value = compression.get("codex_gpt55_autoraise")
        if value is None:
            return default, "default"
        return (not _config_bool_disabled(value)), "config_yaml:compression.codex_gpt55_autoraise"
    except Exception:
        return default, "default"


# Diagnostic bounds only: (minimum, maximum, minimum inclusive). Maximum is
# inclusive when present. Consumers retain their existing clamping/use rules.
_ENV_RANGES = {
    "context_threshold": (0.0, 1.0, False),
    "survival_reserve": (0.0, 0.9, True),
    "leaf_chunk_tokens": (1, None, True),
    "summary_timeout_ms": (0, None, False),
    "retention_archive_days": (1, None, True),
}


def _warn_env_range(name: str, value: Any, warnings: list[str]) -> None:
    if name not in _ENV_RANGES:
        return
    minimum, maximum, inclusive = _ENV_RANGES[name]
    if (value >= minimum if inclusive else value > minimum) and (maximum is None or value <= maximum):
        return
    key = f"LCM_{name.upper()}"
    raw = lcm_env_get(key)
    bounds = f"{'>=' if inclusive else '>'} {minimum}"
    if maximum is not None:
        bounds += f" and <= {maximum}"
    effect = f"using {value!r} unchanged"
    if name == "survival_reserve":
        effect += f"; survival reserve clamped to {min(maximum, max(minimum, value))!r}"
    elif name == "leaf_chunk_tokens":
        effect += f"; treated as {minimum} for leaf sizing"
    elif name == "summary_timeout_ms":
        effect += "; summary calls receive a timeout of <=0 s; only pre-compaction extraction is floored at 0.001 s"
    elif name == "retention_archive_days":
        effect += "; retention archive eligibility gets no age floor below 1 day"
    warnings.append(f"out-of-range env {key}={repr(raw)[:40]} (must be {bounds}); {effect}")


def survival_reserve_fraction(config: Any) -> float:
    """Resolve the survival reserve with the existing default, coercion and clamp."""
    return min(0.9, max(0.0, float(getattr(config, "survival_reserve", 0.15) or 0.0)))


def _parse_turn_start_defer_ceiling(raw: Any, config: "LCMConfig", source: str, warnings: list[str]) -> float:
    try:
        value = None if isinstance(raw, bool) else float(raw)
    except (TypeError, ValueError, OverflowError):
        value = None
    if value is not None and (value == 0 or (
        0 < value < 1
        and Decimal(str(value)) < 1 - Decimal(str(survival_reserve_fraction(config)))
    )):
        return value
    warnings.append(f"invalid {source}={raw!r} ignored; using 0 (expected 0 or a finite ratio "
                    "greater than 0 and below 1 - survival reserve)")
    return 0.0


# Accepted spellings, in configuration-reference and diagnostic display order.
EMBEDDING_PROVIDER_SPELLINGS: dict[str, tuple[str, ...]] = {
    "voyage": ("voyage", "voyageai"),
    "ollama": ("ollama",),
    "fastembed": ("fastembed", "fast-embed"),
    "openai-compatible": ("openai-compatible", "openai", "siliconflow"),
}
PREANSWER_EVIDENCE_MODES = ("off", "legacy_selective", "requirements_v1")
EMBEDDING_STORAGE_DTYPES = ("float32", "int8")


def normalize_embedding_provider(spelling: str) -> str:
    """Normalize provider spelling before alias resolution."""
    return str(spelling or "").strip().lower()


def embedding_provider_id(spelling: str) -> str:
    """Map an already-normalized spelling to its id; preserve unknown values."""
    return next((provider for provider, spellings in EMBEDDING_PROVIDER_SPELLINGS.items()
                 if spelling in spellings), spelling)


def effective_embedding_model(provider: str, configured_model: str) -> str:
    """Only fastembed supplies a built-in model; cloud configuration fails closed."""
    return str(configured_model or "").strip() or (
        "BAAI/bge-small-en-v1.5"
        if embedding_provider_id(normalize_embedding_provider(provider)) == "fastembed" else ""
    )


LOCAL_EMBEDDINGS_COMPANION = "hermes-lcm-x-local-embeddings"
# Every printed command installs the companion from this commit. It need not be LCM-X's own commit: the host fetches
# exactly the one named, and only the companion's folder. tests/test_companion_command.py says when to move it.
LOCAL_EMBEDDINGS_COMPANION_COMMIT = "5f3848c49456db48bdbf11ed42cace5d9d9823cf"


def _companion_target() -> tuple[Path, str]:
    """The install root and profile a companion command must name, including profile-shaped homes."""
    # A routed chat names its own profile: one gateway can serve several (Hermes too strips and expands the value).
    # Without routing, Hermes' own resolver knows the home in use, a bound profile before the launch variable.
    env = lcm_env()  # a routed chat's view is read-only; the process environment is not
    raw = str(env.get("HERMES_HOME") or "").strip() if isinstance(env, MappingProxyType) else ""
    home = Path(os.path.expandvars(raw)).expanduser() if raw else resolve_hermes_home()
    profile = lcm_env_get("HERMES_PROFILE") or "default"
    if home.parent.name == "profiles":
        profile, home = home.name, home.parent.parent
    return home, profile


def companion_enable_command() -> str:
    """Match install.sh's explicit root/profile target."""
    home, profile = _companion_target()
    if os.name == "nt":
        ps_home = str(home).replace("'", "''")
        ps_profile = str(profile).replace("'", "''")
        return f"$env:HERMES_HOME='{ps_home}'; hermes -p '{ps_profile}' plugins enable {LOCAL_EMBEDDINGS_COMPANION}"
    return f"HERMES_HOME={shlex.quote(str(home))} hermes -p {shlex.quote(profile)} plugins enable {LOCAL_EMBEDDINGS_COMPANION}"


def companion_command() -> str:
    """The one command that brings the local-embeddings package to this home, ready to paste.

    Install the companion, or enable the copy that is already there. A home that plain ``hermes`` reaches is not named.
    """
    home, profile = _companion_target()
    profile_home = home if profile == "default" else home / "profiles" / profile
    enable = companion_enable_command()
    if os.path.lexists(profile_home / "plugins" / LOCAL_EMBEDDINGS_COMPANION):
        return enable
    prefix = enable.removesuffix(f" plugins enable {LOCAL_EMBEDDINGS_COMPANION}")
    if os.name == "nt":
        usual = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "hermes"
    else:
        usual = Path.home() / ".hermes"
    if home == usual:
        try:  # `hermes profile use` leaves a profile that plain `hermes` follows
            followed = (home / "active_profile").read_text(encoding="utf-8-sig").strip() or "default"
        except (OSError, UnicodeDecodeError):
            followed = "default"
        prefix = "hermes" if profile == followed == "default" else f"hermes -p {profile}"
    return (f"{prefix} plugins install electricsheephq/lcm-x/companions/{LOCAL_EMBEDDINGS_COMPANION} "
            f"--ref {LOCAL_EMBEDDINGS_COMPANION_COMMIT} --enable")


_ENV_CHOICES = {
    "recall_delivery_unit": (("hits", "session"), str.lower, "ignored; using 'hits'"),
    "recall_delivery_order": (("score", "time"), str.lower, "ignored; using 'score'"),
    "recall_hide_copies": (("off", "all"), str.lower, "ignored; using 'off'"),
    "embedding_provider": (
        tuple(spelling for spellings in EMBEDDING_PROVIDER_SPELLINGS.values() for spelling in spellings),
        str.lower, "provider resolution raises ProviderUnavailable when requested",
    ),
    "preanswer_evidence_mode": (
        PREANSWER_EVIDENCE_MODES, str.casefold, "ignored; using 'off'",
    ),
    "embedding_storage_dtype": (EMBEDDING_STORAGE_DTYPES, str.lower, "ignored; using 'float32'"),
    "survival_fit_notice": (("chat", "log"), str.lower, "ignored; using 'chat'"),
}

# Deprecation/removal versions shared by the loader and generated reference.
ENV_FIELD_DEPRECATIONS: dict[str, tuple[str, str]] = {
    "deferred_maintenance_enabled": ("v0.30.0", "v0.36.0"),
}


def _warn_env_choice(name: str, raw: str, warnings: list[str]) -> None:
    if name not in _ENV_CHOICES or not raw.strip():
        return
    choices, normalize, effect = _ENV_CHOICES[name]
    if normalize(raw.strip()) not in choices:
        key = f"LCM_{name.upper()}"
        warnings.append(f"unsupported env {key}={repr(raw)[:40]}; accepted {choices!r}; {effect}")


@dataclass(frozen=True)
class _EnvFieldSpec:
    """One scalar ``LCM_*`` environment override: which config field it sets,
    its environment variable, and the Python type used to parse it. ``removed``
    names the release that took the setting out: still parsed, and ignored."""

    name: str
    env_key: str
    py_type: type
    removed: str = ""


# Single source of truth for the scalar LCM_* env overrides. ``from_env`` applies
# the non-source-tracked entries uniformly, and ``presets`` derives its
# preset-field lookups from the same list so the field/env/type mapping is not
# duplicated. Order mirrors the historical ``from_env`` order for readability.
ENV_FIELD_SPECS: tuple[_EnvFieldSpec, ...] = (
    _EnvFieldSpec("fresh_tail_count", "LCM_FRESH_TAIL_COUNT", int),
    _EnvFieldSpec("fresh_tail_max_tokens", "LCM_FRESH_TAIL_MAX_TOKENS", int),
    _EnvFieldSpec("fresh_tail_pressure_yield_enabled", "LCM_FRESH_TAIL_PRESSURE_YIELD_ENABLED", bool),
    _EnvFieldSpec(
        "fresh_tail_pressure_yield_min_observations",
        "LCM_FRESH_TAIL_PRESSURE_YIELD_MIN_OBSERVATIONS",
        int,
    ),
    _EnvFieldSpec("leaf_chunk_tokens", "LCM_LEAF_CHUNK_TOKENS", int),
    _EnvFieldSpec("leaf_target_ratio", "LCM_LEAF_TARGET_RATIO", float),
    _EnvFieldSpec("leaf_target_min_tokens", "LCM_LEAF_TARGET_MIN_TOKENS", int),
    _EnvFieldSpec("leaf_target_max_tokens", "LCM_LEAF_TARGET_MAX_TOKENS", int),
    _EnvFieldSpec("context_threshold", "LCM_CONTEXT_THRESHOLD", float),
    _EnvFieldSpec("incremental_max_depth", "LCM_INCREMENTAL_MAX_DEPTH", int),
    _EnvFieldSpec("condensation_fanin", "LCM_CONDENSATION_FANIN", int),
    _EnvFieldSpec("dynamic_leaf_chunk_enabled", "LCM_DYNAMIC_LEAF_CHUNK_ENABLED", bool),
    _EnvFieldSpec("dynamic_leaf_chunk_max", "LCM_DYNAMIC_LEAF_CHUNK_MAX", int),
    _EnvFieldSpec("cache_friendly_condensation_enabled", "LCM_CACHE_FRIENDLY_CONDENSATION_ENABLED", bool),
    _EnvFieldSpec("cache_friendly_min_debt_groups", "LCM_CACHE_FRIENDLY_MIN_DEBT_GROUPS", int),
    _EnvFieldSpec("deferred_maintenance_enabled", "LCM_DEFERRED_MAINTENANCE_ENABLED", bool),
    _EnvFieldSpec("deferred_maintenance_max_passes", "LCM_DEFERRED_MAINTENANCE_MAX_PASSES", int),
    _EnvFieldSpec("critical_budget_pressure_ratio", "LCM_CRITICAL_BUDGET_PRESSURE_RATIO", float),
    _EnvFieldSpec("threshold_full_sweep_enabled", "LCM_THRESHOLD_FULL_SWEEP_ENABLED", bool),
    _EnvFieldSpec("summary_prefix_target_tokens", "LCM_SUMMARY_PREFIX_TARGET_TOKENS", int),
    _EnvFieldSpec("foreground_soft_seconds", "LCM_FOREGROUND_SOFT_SECONDS", float),
    _EnvFieldSpec("foreground_hard_seconds", "LCM_FOREGROUND_HARD_SECONDS", float),
    _EnvFieldSpec("l2_budget_ratio", "LCM_L2_BUDGET_RATIO", float),
    _EnvFieldSpec("l3_truncate_tokens", "LCM_L3_TRUNCATE_TOKENS", int),
    _EnvFieldSpec("max_assembly_tokens", "LCM_MAX_ASSEMBLY_TOKENS", int),
    _EnvFieldSpec("reserve_tokens_floor", "LCM_RESERVE_TOKENS_FLOOR", int),
    _EnvFieldSpec("custom_instructions", "LCM_CUSTOM_INSTRUCTIONS", str),
    _EnvFieldSpec("summary_prompt_version", "LCM_SUMMARY_PROMPT_VERSION", int),
    _EnvFieldSpec("summary_input_stamps", "LCM_SUMMARY_INPUT_STAMPS", bool),
    _EnvFieldSpec("summary_coverage_line", "LCM_SUMMARY_COVERAGE_LINE", bool),
    _EnvFieldSpec("summary_coverage_line_legacy", "LCM_SUMMARY_COVERAGE_LINE_LEGACY", bool),
    _EnvFieldSpec("summary_citation_dates", "LCM_SUMMARY_CITATION_DATES", bool),
    _EnvFieldSpec("summary_time_zone", "LCM_SUMMARY_TIME_ZONE", str),
    _EnvFieldSpec("summary_sender_platforms", "LCM_SUMMARY_SENDER_PLATFORMS", str),
    _EnvFieldSpec("extraction_enabled", "LCM_EXTRACTION_ENABLED", bool),
    _EnvFieldSpec("extraction_model", "LCM_EXTRACTION_MODEL", str),
    _EnvFieldSpec("extraction_output_path", "LCM_EXTRACTION_OUTPUT_PATH", str),
    _EnvFieldSpec("entities_enabled", "LCM_ENTITIES_ENABLED", bool),
    _EnvFieldSpec("assertions_enabled", "LCM_ASSERTIONS_ENABLED", bool),
    _EnvFieldSpec("query_views_enabled", "LCM_QUERY_VIEWS_ENABLED", bool),
    _EnvFieldSpec(
        "adaptive_retrieval_enabled", "LCM_ADAPTIVE_RETRIEVAL_ENABLED", bool
    ),
    _EnvFieldSpec(
        "assertion_extraction_enabled", "LCM_ASSERTION_EXTRACTION_ENABLED", bool
    ),
    _EnvFieldSpec("assertion_extraction_model", "LCM_ASSERTION_EXTRACTION_MODEL", str),
    _EnvFieldSpec(
        "assertion_extraction_max_sources_per_pass",
        "LCM_ASSERTION_EXTRACTION_MAX_SOURCES_PER_PASS",
        int,
    ),
    _EnvFieldSpec(
        "assertion_extraction_timeout_seconds",
        "LCM_ASSERTION_EXTRACTION_TIMEOUT_SECONDS",
        float,
    ),
    _EnvFieldSpec("sensitive_patterns_enabled", "LCM_SENSITIVE_PATTERNS_ENABLED", bool),
    _EnvFieldSpec("embedding_privacy_enabled", "LCM_EMBEDDING_PRIVACY_ENABLED", bool),
    _EnvFieldSpec("large_output_externalization_enabled", "LCM_LARGE_OUTPUT_EXTERNALIZATION_ENABLED", bool),
    _EnvFieldSpec("host_row_recovery_enabled", "LCM_HOST_ROW_RECOVERY_ENABLED", bool),
    _EnvFieldSpec("large_output_externalization_threshold_chars", "LCM_LARGE_OUTPUT_EXTERNALIZATION_THRESHOLD_CHARS", int),
    _EnvFieldSpec("large_output_externalization_path", "LCM_LARGE_OUTPUT_EXTERNALIZATION_PATH", str),
    _EnvFieldSpec("large_output_active_replay_stubbing_enabled", "LCM_LARGE_OUTPUT_ACTIVE_REPLAY_STUBBING_ENABLED", bool),
    _EnvFieldSpec("large_output_active_replay_stub_threshold_tokens", "LCM_LARGE_OUTPUT_ACTIVE_REPLAY_STUB_THRESHOLD_TOKENS", int),
    _EnvFieldSpec(
        "large_output_active_replay_stub_aged_threshold_tokens",
        "LCM_LARGE_OUTPUT_ACTIVE_REPLAY_STUB_AGED_THRESHOLD_TOKENS",
        int,
    ),
    _EnvFieldSpec("large_output_transcript_gc_enabled", "LCM_LARGE_OUTPUT_TRANSCRIPT_GC_ENABLED", bool),
    _EnvFieldSpec("stub_first_exit_target_ratio", "LCM_STUB_FIRST_EXIT_TARGET_RATIO", float),
    _EnvFieldSpec("depth_target_ratio", "LCM_DEPTH_TARGET_RATIO", float),
    _EnvFieldSpec("summary_prefix_target_ratio", "LCM_SUMMARY_PREFIX_TARGET_RATIO", float),
    _EnvFieldSpec("summary_model", "LCM_SUMMARY_MODEL", str),
    _EnvFieldSpec("native_recovery", "LCM_NATIVE_RECOVERY", bool),
    _EnvFieldSpec("survival_fit", "LCM_SURVIVAL_FIT", bool),
    _EnvFieldSpec("survival_fit_notice", "LCM_SURVIVAL_FIT_NOTICE", str),
    _EnvFieldSpec("survival_reserve", "LCM_SURVIVAL_RESERVE", float),
    _EnvFieldSpec("turn_start_defer_ceiling", "LCM_TURN_START_DEFER_CEILING", float),
    _EnvFieldSpec("summary_circuit_breaker_failure_threshold", "LCM_SUMMARY_CIRCUIT_BREAKER_FAILURE_THRESHOLD", int),
    _EnvFieldSpec("summary_circuit_breaker_cooldown_seconds", "LCM_SUMMARY_CIRCUIT_BREAKER_COOLDOWN_SECONDS", int),
    _EnvFieldSpec("summary_circuit_breaker_rejection_threshold", "LCM_SUMMARY_CIRCUIT_BREAKER_REJECTION_THRESHOLD", int),
    _EnvFieldSpec("summary_spend_max_calls", "LCM_SUMMARY_SPEND_MAX_CALLS", int),
    _EnvFieldSpec("summary_spend_window_seconds", "LCM_SUMMARY_SPEND_WINDOW_SECONDS", float),
    _EnvFieldSpec("summary_spend_backoff_seconds", "LCM_SUMMARY_SPEND_BACKOFF_SECONDS", float),
    _EnvFieldSpec("expansion_model", "LCM_EXPANSION_MODEL", str),
    _EnvFieldSpec("expansion_context_tokens", "LCM_EXPANSION_CONTEXT_TOKENS", int),
    _EnvFieldSpec("summary_timeout_ms", "LCM_SUMMARY_TIMEOUT_MS", int),
    _EnvFieldSpec("expansion_timeout_ms", "LCM_EXPANSION_TIMEOUT_MS", int),
    _EnvFieldSpec("database_path", "LCM_DATABASE_PATH", str),
    _EnvFieldSpec("allow_shared_database", "LCM_ALLOW_SHARED_DATABASE", bool),
    _EnvFieldSpec("embeddings_enabled", "LCM_EMBEDDINGS_ENABLED", bool),
    _EnvFieldSpec("rerank_enabled", "LCM_RERANK_ENABLED", bool),
    _EnvFieldSpec("rerank_model", "LCM_RERANK_MODEL", str),
    _EnvFieldSpec("rerank_window_limit", "LCM_RERANK_WINDOW_LIMIT", int),
    _EnvFieldSpec("rerank_margin", "LCM_RERANK_MARGIN", float),
    _EnvFieldSpec("recall_scan_rows", "LCM_RECALL_SCAN_ROWS", int),
    _EnvFieldSpec("recall_scan_max_rows", "LCM_RECALL_SCAN_MAX_ROWS", int),
    _EnvFieldSpec("recall_scan_budget_s", "LCM_RECALL_SCAN_BUDGET_S", float),
    _EnvFieldSpec("recall_reference_strict", "LCM_RECALL_REFERENCE_STRICT", bool),
    _EnvFieldSpec("recall_delivery_unit", "LCM_RECALL_DELIVERY_UNIT", str),
    _EnvFieldSpec("recall_delivery_order", "LCM_RECALL_DELIVERY_ORDER", str),
    _EnvFieldSpec("recall_hide_copies", "LCM_RECALL_HIDE_COPIES", str),
    _EnvFieldSpec("recall_summary_event_time", "LCM_RECALL_SUMMARY_EVENT_TIME", bool),
    _EnvFieldSpec("recall_adjacent_reply", "LCM_RECALL_ADJACENT_REPLY", bool),
    _EnvFieldSpec("recall_snippet_window_hits", "LCM_RECALL_SNIPPET_WINDOW_HITS", int),
    _EnvFieldSpec("recall_extra_entries", "LCM_RECALL_EXTRA_ENTRIES", int),
    _EnvFieldSpec("recall_later_statements", "LCM_RECALL_LATER_STATEMENTS", int),
    _EnvFieldSpec("recall_min_sessions", "LCM_RECALL_MIN_SESSIONS", int),
    _EnvFieldSpec("recall_session_hints", "LCM_RECALL_SESSION_HINTS", bool),
    _EnvFieldSpec("recall_guidance", "LCM_RECALL_GUIDANCE", str),
    _EnvFieldSpec("recall_fts_anchor", "LCM_RECALL_FTS_ANCHOR", bool),
    _EnvFieldSpec("recall_recency_floor", "LCM_RECALL_RECENCY_FLOOR", float),
    _EnvFieldSpec("recall_grep_stemmed", "LCM_RECALL_GREP_STEMMED", bool),
    _EnvFieldSpec("proactive_recall_enabled", "LCM_PROACTIVE_RECALL_ENABLED", bool),
    _EnvFieldSpec("proactive_recall_min_score", "LCM_PROACTIVE_RECALL_MIN_SCORE", float),
    _EnvFieldSpec("proactive_recall_budget_tokens", "LCM_PROACTIVE_RECALL_BUDGET_TOKENS", int),
    _EnvFieldSpec("proactive_recall_provider", "LCM_PROACTIVE_RECALL_PROVIDER", str),
    _EnvFieldSpec("preanswer_evidence_enabled", "LCM_PREANSWER_EVIDENCE_ENABLED", bool),
    _EnvFieldSpec("preanswer_evidence_mode", "LCM_PREANSWER_EVIDENCE_MODE", str),
    _EnvFieldSpec("selective_compiler_enabled", "LCM_SELECTIVE_COMPILER_ENABLED", bool),
    _EnvFieldSpec("selective_compiler_model", "LCM_SELECTIVE_COMPILER_MODEL", str),
    _EnvFieldSpec("embedding_bounded_scan_rows", "LCM_EMBEDDING_BOUNDED_SCAN_ROWS", int),
    _EnvFieldSpec("embedding_storage_dtype", "LCM_EMBEDDING_STORAGE_DTYPE", str),
    _EnvFieldSpec("embedding_store_dim", "LCM_EMBEDDING_STORE_DIM", int),
    _EnvFieldSpec("embedding_binary_prescreen", "LCM_EMBEDDING_BINARY_PRESCREEN", bool),
    _EnvFieldSpec("knn_prescreen_multiplier", "LCM_KNN_PRESCREEN_MULTIPLIER", int),
    _EnvFieldSpec("embedding_provider", "LCM_EMBEDDING_PROVIDER", str),
    _EnvFieldSpec("embedding_model", "LCM_EMBEDDING_MODEL", str),
    _EnvFieldSpec("embedding_query_prefix", "LCM_EMBEDDING_QUERY_PREFIX", str),
    _EnvFieldSpec("embedding_document_prefix", "LCM_EMBEDDING_DOCUMENT_PREFIX", str),
    _EnvFieldSpec("embedding_content_policy", "LCM_EMBED_CONTENT_POLICY", str),
    _EnvFieldSpec("ollama_base_url", "LCM_OLLAMA_BASE_URL", str),
    _EnvFieldSpec(
        "embedding_base_url", "LCM_EMBEDDING_BASE_URL", str
    ),
    _EnvFieldSpec(
        "embedding_api_key_env", "LCM_EMBEDDING_API_KEY_ENV", str
    ),
    _EnvFieldSpec("embedding_query_timeout_s", "LCM_EMBEDDING_QUERY_TIMEOUT_S", float),
    _EnvFieldSpec("recall_query_timeout_s", "LCM_RECALL_QUERY_TIMEOUT_S", float),
    _EnvFieldSpec("embedding_backfill_timeout_s", "LCM_EMBEDDING_BACKFILL_TIMEOUT_S", float),
    _EnvFieldSpec("embedding_max_batch_items", "LCM_EMBEDDING_MAX_BATCH_ITEMS", int),
    _EnvFieldSpec("embedding_request_fill", "LCM_EMBEDDING_REQUEST_FILL", float),
    _EnvFieldSpec("embedding_auto_catchup_enabled", "LCM_EMBEDDING_AUTO_CATCHUP_ENABLED", bool),
    _EnvFieldSpec("embedding_query_spend_max_calls", "LCM_EMBEDDING_QUERY_SPEND_MAX_CALLS", int),
    _EnvFieldSpec("embedding_query_spend_window_seconds", "LCM_EMBEDDING_QUERY_SPEND_WINDOW_SECONDS", float),
    _EnvFieldSpec("embedding_query_spend_backoff_seconds", "LCM_EMBEDDING_QUERY_SPEND_BACKOFF_SECONDS", float),
    _EnvFieldSpec("new_session_retain_depth", "LCM_NEW_SESSION_RETAIN_DEPTH", int),
    _EnvFieldSpec("doctor_clean_apply_enabled", "LCM_DOCTOR_CLEAN_APPLY_ENABLED", bool),
    _EnvFieldSpec("retention_archive_days", "LCM_RETENTION_ARCHIVE_DAYS", int),
    _EnvFieldSpec("empty_lifecycle_gc_enabled", "LCM_EMPTY_LIFECYCLE_GC_ENABLED", bool),
    _EnvFieldSpec("empty_lifecycle_gc_threshold", "LCM_EMPTY_LIFECYCLE_GC_THRESHOLD", int),
    _EnvFieldSpec("temporal_rollups_enabled", "LCM_TEMPORAL_ROLLUPS_ENABLED", bool),
    _EnvFieldSpec("event_time_dates", "LCM_EVENT_TIME_DATES", bool),
    _EnvFieldSpec("rollup_daily_target_tokens", "LCM_ROLLUP_DAILY_TARGET_TOKENS", int),
    _EnvFieldSpec("rollup_daily_max_tokens", "LCM_ROLLUP_DAILY_MAX_TOKENS", int),
    _EnvFieldSpec("rollup_aggregate_max_tokens", "LCM_ROLLUP_AGGREGATE_MAX_TOKENS", int),
    _EnvFieldSpec("rollup_builds_per_pass", "LCM_ROLLUP_BUILDS_PER_PASS", int),
    _EnvFieldSpec("rollup_builds_per_turn", "LCM_ROLLUP_BUILDS_PER_TURN", int, removed="v0.36.0"),
    _EnvFieldSpec("rollup_lookback_days", "LCM_ROLLUP_LOOKBACK_DAYS", int, removed="v0.36.0"),
    _EnvFieldSpec("rollup_maintenance_budget_ms", "LCM_ROLLUP_MAINTENANCE_BUDGET_MS", int),
    _EnvFieldSpec("background_leaf_prep_enabled", "LCM_BACKGROUND_LEAF_PREP_ENABLED", bool),
    _EnvFieldSpec("background_leaf_prep_max_calls", "LCM_BACKGROUND_LEAF_PREP_MAX_CALLS", int),
    _EnvFieldSpec("background_leaf_prep_window_s", "LCM_BACKGROUND_LEAF_PREP_WINDOW_S", float),
    _EnvFieldSpec("background_merge_prep_enabled", "LCM_BACKGROUND_MERGE_PREP_ENABLED", bool),
    _EnvFieldSpec("recall_exact_rerun_enabled", "LCM_RECALL_EXACT_RERUN_ENABLED", bool),
    _EnvFieldSpec("rollup_paged_read_enabled", "LCM_ROLLUP_PAGED_READ_ENABLED", bool),
    _EnvFieldSpec("rollup_from_first_level", "LCM_ROLLUP_FROM_FIRST_LEVEL", bool),
    _EnvFieldSpec("local_days", "LCM_LOCAL_DAYS", bool),
    _EnvFieldSpec("cover_notes_enabled", "LCM_COVER_NOTES_ENABLED", bool),
    _EnvFieldSpec("recent_other_chats", "LCM_RECENT_OTHER_CHATS", bool),
)

_PARSER_BY_TYPE = {
    int: _parse_int_env,
    float: _parse_float_env,
    bool: _parse_bool_env,
    str: _parse_str_env,
}

# Fields whose env reading needs provenance tracking or a computed default;
# ``from_env`` handles these explicitly, so the uniform loop skips them.
_SOURCE_TRACKED_ENV_FIELDS = frozenset({
    "recall_guidance", "recall_session_hints", "recall_min_sessions",
    "recall_snippet_window_hits",
    "recall_extra_entries",
    "recall_later_statements",
    "recall_recency_floor", "recall_grep_stemmed",
    "large_output_active_replay_stub_threshold_tokens",
    "large_output_active_replay_stub_aged_threshold_tokens",
    "fresh_tail_count",
    "fresh_tail_max_tokens",
    "leaf_chunk_tokens",
    "leaf_target_ratio",
    "leaf_target_min_tokens",
    "leaf_target_max_tokens",
    "context_threshold",
    "summary_spend_max_calls",
    "summary_spend_window_seconds",
    "summary_spend_backoff_seconds",
    "summary_timeout_ms",
    "summary_prompt_version",
    "stub_first_exit_target_ratio",
    "embedding_request_fill",
    "depth_target_ratio",
    "summary_prefix_target_ratio",
    "turn_start_defer_ceiling",
})

# Fields exposed as runtime preset overrides (consumed by presets.py).
_PRESET_ENV_FIELDS = frozenset({
    "context_threshold",
    "fresh_tail_count",
    "leaf_chunk_tokens",
    "condensation_fanin",
    "incremental_max_depth",
})


@dataclass
class LCMConfig:
    """All tunables for the LCM engine."""

    # -- Fresh tail: recent messages never compacted ---
    fresh_tail_count: int = 24
    # Token cap for the protected suffix (0 = no explicit cap; the engine then
    # derives one from the context window, see _effective_fresh_tail_max_tokens)
    fresh_tail_max_tokens: int = 24_000
    # Let the count-protected tail yield to a derived token bound when the
    # host reports sustained over-threshold pressure and the tail is the only
    # reason compaction cannot make progress. Fires only in a state that
    # otherwise ends at the provider hard limit (see #441).
    fresh_tail_pressure_yield_enabled: bool = True
    # How many consecutive blocked entry-point invocations (preflight or
    # compress observing over-threshold pressure with the tail as the only
    # blocker) it takes before the yield arms. This is what "sustained" means:
    # below this count fresh_tail_count stays a hard suffix. 1 yields on the
    # first blocked observation; the evidence streak resets whenever pressure
    # drops below threshold, a compaction pass succeeds, or the session resets.
    fresh_tail_pressure_yield_min_observations: int = 3

    # -- Compaction thresholds ---
    # Max source tokens in a leaf chunk before summarization triggers
    leaf_chunk_tokens: int = 40_000
    # Fraction of context window that triggers compaction (0.0–1.0)
    context_threshold: float = 0.75
    # Per-model threshold overrides. Keys are matched as substrings against
    # the model name (longest match wins). When a key matches, its value
    # replaces context_threshold for that model. Loaded from
    # ``lcm.model_thresholds`` in config.yaml or ``LCM_MODEL_THRESHOLDS``
    # env var ("key1:0.25,key2:0.70"). Empty dict = use context_threshold
    # for all models.
    model_thresholds: dict[str, float] = field(default_factory=dict)
    # Mirror Hermes Agent's Codex gpt-5.5 route-specific threshold auto-raise
    # when LCM is inheriting the host compression threshold. Explicit LCM
    # threshold overrides remain authoritative.
    codex_gpt55_autoraise_enabled: bool = True
    # Max condensation depth (-1 = unlimited, 0 = leaf only)
    incremental_max_depth: int = 3
    # How many same-depth summaries trigger condensation
    condensation_fanin: int = 4
    # When enabled, leaf compaction may use a larger working chunk size based on backlog pressure
    dynamic_leaf_chunk_enabled: bool = False
    # Upper bound for the working dynamic leaf chunk threshold
    dynamic_leaf_chunk_max: int = 40_000
    # Removed in v0.30.0; parsed and ignored (#1246)
    cache_friendly_condensation_enabled: bool = False
    # Removed in v0.30.0; parsed and ignored (#1246)
    cache_friendly_min_debt_groups: int = 2
    # When enabled, turns can persist raw-backlog maintenance debt and use
    # later bounded catch-up passes to reduce it.
    deferred_maintenance_enabled: bool = False
    # Maximum extra leaf passes a debt-triggered later turn may spend on
    # catch-up work.
    deferred_maintenance_max_passes: int = 4
    # Disabled at 0.0. When set, only bypass deferred maintenance polite
    # gates once prompt pressure reaches this fraction of the context window.
    critical_budget_pressure_ratio: float = 0.0
    # Run one bounded synchronous sweep after threshold pressure is reached.
    threshold_full_sweep_enabled: bool = True
    # Target frontier-summary size after a sweep (0 = one leaf budget, capped at a quarter of the compaction threshold;
    # less when a large fixed load leaves too little room for it and the fresh tail, #2854).
    summary_prefix_target_tokens: int = 0
    # #605: from compress() entry, after the first stored leaf or condensed node no summariser call starts unless it is expected
    # to end by this many seconds (0 = no soft target; at most the hard bound).
    foreground_soft_seconds: float = 60.0
    # #605: no summariser call starts unless it is expected to end, with the finalize reserve, by this many
    # seconds from compress() entry (0, a negative or an invalid value = the built-in 120).
    foreground_hard_seconds: float = 0.0

    # -- Escalation ---
    # L2 bullet budget as fraction of L1
    l2_budget_ratio: float = 0.50
    # L3 deterministic truncate token limit
    l3_truncate_tokens: int = 512

    # -- Assembly guardrails ---
    # Hard cap for the assembled active context (0 = disabled). Exception (#1162): keep the newest visible
    # assistant reply beyond the cap when it would otherwise be dropped before being summarised.
    # Hermes re-adds that reply after compaction anyway; keeping it here puts it in the right place.
    max_assembly_tokens: int = 0
    # Reserve this many tokens from the model context window before assembly
    # (0 = disabled). Effective cap becomes context_length - reserve_tokens_floor.
    reserve_tokens_floor: int = 0

    # -- Session and message filtering ---
    # Sessions to exclude from LCM storage entirely.
    ignore_session_patterns: list[str] = field(default_factory=list)
    # Sessions that may read carried-over LCM state but never write new data.
    stateless_session_patterns: list[str] = field(default_factory=list)
    # Per-message regex patterns; matching messages are skipped before LCM storage.
    ignore_message_patterns: list[str] = field(default_factory=list)
    # Diagnostics: where each pattern list came from.
    ignore_session_patterns_source: str = "default"
    stateless_session_patterns_source: str = "default"
    ignore_message_patterns_source: str = "default"

    # -- Summary instructions ---
    # Custom instructions injected into all summarization prompts
    custom_instructions: str = ""

    # -- Pre-compaction extraction ---
    # Extract decisions/commitments to files before compaction
    extraction_enabled: bool = False
    # Model for extraction (empty = fall back to summary_model)
    extraction_model: str = ""
    # Directory for daily extraction files (empty = auto: ~/.hermes/lcm-extractions/)
    extraction_output_path: str = ""

    # First flag-on open creates entity_memory_v1 (six tables); flag-off preserves them.
    # Rollback/forget boundary: docs/entities-adr.md D11 (forget is not purge).
    entities_enabled: bool = False

    # -- V4 assertion sidecar --
    # Materializes the rebuildable assertion tables in the same profile lcm.db.
    # This does not enable extraction or backfill; it only binds schema/read APIs.
    assertions_enabled: bool = False
    # Materializes demand-shaped query evidence views in the same profile DB.
    # Default off; enabling this store does not invoke a model or retrieval provider.
    query_views_enabled: bool = False
    # Exposes the bounded single-turn retrieval controller. Enabling it also
    # binds the same-database query-view store needed for warm evidence reuse.
    # The controller itself never invokes a model or provider.
    adaptive_retrieval_enabled: bool = False
    # Enables the separate structured exact-row extractor. Default off: merely
    # enabling the assertion store never performs a model/provider call.
    assertion_extraction_enabled: bool = False
    # Empty falls back to extraction_model, then summary_model.
    assertion_extraction_model: str = ""
    # Per pre-compaction batch. Runtime clamps to [1, 8].
    assertion_extraction_max_sources_per_pass: int = 4
    # Per exact source provider call. Runtime clamps to [0.1, 120] seconds.
    assertion_extraction_timeout_seconds: float = 30.0

    # -- Sensitive-pattern handling ---
    # Durable redaction is opt-in. When enabled, named patterns redact matching
    # secrets before LCM storage, FTS indexing, summarization, or externalization.
    sensitive_patterns_enabled: bool = False
    # Experimental filter for cloud provider input. Only explicit True enables
    # it. None (including unset) and False use the privacy:off vector revision.
    embedding_privacy_enabled: bool | None = None
    # Named catalog entries shared by durable redaction and provider-copy privacy.
    sensitive_patterns: list[str] = field(
        default_factory=lambda: ["api_key", "bearer_token", "password_assignment", "private_key"]
    )
    # Diagnostics: where the sensitive pattern list came from.
    sensitive_patterns_source: str = "default"

    # -- Large tool-output externalization ---
    # When enabled, oversized tool results are written to plugin-managed storage
    # and replaced with compact references in pre-compaction serializer input.
    large_output_externalization_enabled: bool = True
    host_row_recovery_enabled: bool = False
    # Character threshold above which tool results are externalized.
    large_output_externalization_threshold_chars: int = 12_000
    # Explicit storage directory for externalized payloads (empty = auto under hermes home).
    large_output_externalization_path: str = ""
    # Replace eligible textual tool results with durable compact refs in
    # provider-visible replay. Current-turn ingest is intercepted immediately;
    # historical assembly separately respects the protected fresh tail. This
    # is on by default and requires large-output externalization.
    large_output_active_replay_stubbing_enabled: bool = True
    # Token-aware active-replay threshold. The character threshold above still
    # controls ordinary ingest externalization; this threshold controls when a
    # provider-visible textual tool result is replaced by its durable ref.
    # It applies at first sight (the live interceptor at ingest) (#671).
    large_output_active_replay_stub_threshold_tokens: int = 10_000
    # Aged tier (#671): at a compaction, a tool result outside the fresh tail is
    # stubbed from this many tokens. 0 = use the first-sight threshold above; a
    # value above the first-sight threshold is capped at it.
    large_output_active_replay_stub_aged_threshold_tokens: int = 2_000
    # Removed in v0.30.0; parsed and ignored (#1246)
    large_output_transcript_gc_enabled: bool = False

    # -- Models ---
    summary_model: str = ""       # empty = use Hermes auxiliary model
    # Optional reasoning override for summary LLM calls. Empty = use task/default routing.
    summary_reasoning_effort: str = ""
    # Optional fallback summary models tried after summary_model/task default.
    summary_fallback_models: list[str] = field(default_factory=list)
    # Consecutive failed summary calls before a route is skipped temporarily.
    summary_circuit_breaker_failure_threshold: int = 2
    # Seconds to skip an open summary route before allowing a retry.
    summary_circuit_breaker_cooldown_seconds: int = 300
    # Consecutive rejected summary results (no usable text, or not shorter than
    # the source) before a route is skipped temporarily; minimum 1.
    summary_circuit_breaker_rejection_threshold: int = 6
    # Sliding-window cap for paid/auxiliary summarizer calls before falling
    # back to deterministic L3 truncation. 0 disables the spend guard.
    summary_spend_max_calls: int = 24
    # Window, in seconds, over which summary spend calls are counted.
    summary_spend_window_seconds: float = 600.0
    # Backoff, in seconds, after the spend window is exhausted.
    summary_spend_backoff_seconds: float = 1800.0
    expansion_model: str = ""     # empty = fall back to summary_model / Hermes auxiliary model
    # Optional reasoning override for lcm_expand_query synthesis calls.
    expansion_reasoning_effort: str = ""
    # Serialized summary/raw/child-source/externalized context budget fed to lcm_expand_query's auxiliary LLM before it returns a bounded answer.
    expansion_context_tokens: int = 32_000

    # -- Timeouts ---
    # One summariser call; matches the host's own auxiliary.compression default (120 s). The foreground budget still
    # cuts a call short when less time is left.
    summary_timeout_ms: int = 120_000
    expansion_timeout_ms: int = 120_000

    # -- Storage ---
    database_path: str = ""       # empty = HERMES_HOME/lcm.db; LCM_DATABASE_PATH may override
    allow_shared_database: bool = False

    # -- Embeddings (automatic local default; non-local providers require opt-in) ---
    embeddings_enabled: bool | None = None  # None distinguishes omitted consent.
    # lcm_recall cross-encoder rerank stage over the top fused candidates.
    # Default-off: recall ships value on RRF order alone, and rerank is one extra
    # billable API call the operator opts into. The lite default preserves the
    # established latency/cost posture; operators may explicitly select Voyage's
    # quality-oriented rerank-2.5 model.
    rerank_enabled: bool = False
    # Voyage rerank model for the lcm_recall rerank stage. The default equals
    # the provider-side literal, so unset == historical behavior byte-for-byte;
    # a non-default value is a NEW declared config owing its own A/A' run
    # (architect ruling, eval-queue #252).
    rerank_model: str = "rerank-2.5-lite"
    # Optional product clamp for the lcm_recall rerank window. Zero preserves
    # the historical ``min(50, max(1, limit * 4))`` window byte-for-byte.
    rerank_window_limit: int = 0
    # Optional rank-1 margin gate for the lcm_recall rerank stage. Zero
    # preserves the historical rerank ordering byte-for-byte.
    rerank_margin: float = 0.0
    embedding_bounded_scan_rows: int = 2_000
    # Vector storage dtype for NEWLY-registered embedding profiles: float32
    # (default; a stock install keeps summary vectors byte-identical) or int8
    # (per-vector symmetric quantization + a binary sign-bit prescreen column,
    # unlocking full-corpus two-stage KNN). dtype is part of the profile identity
    # hash, so an int8 identity never mixes with existing float32 vectors.
    embedding_storage_dtype: str = "float32"
    # Optional Matryoshka store dimension for newly-registered profiles (0 =
    # full profile dim). When >0 and < the provider dim, vectors are truncated
    # to this many leading dims and renormalized before storage/quantization.
    # Also a profile-identity component (the stored dim is hashed), so truncated
    # vectors never mix with full-dim ones.
    embedding_store_dim: int = 0
    # Write the sign-bit prescreen for float32 identities too (int8 always writes
    # it). float32-vec + prescreen = the full-corpus two-stage KNN with EXACT
    # float rescore of survivors (highest recall, ~10x less query RAM than a full
    # float32 scan). Default-off keeps stock float32 identities byte-identical and
    # binary-free (legacy bounded path); enable it on a DISTINCT identity so
    # prescreen rows never mix into a legacy float32 identity.
    embedding_binary_prescreen: bool = False
    # Stage-1 prescreen breadth for the two-stage (binary Hamming -> int8/float
    # rescore) KNN: M = knn_prescreen_multiplier x k survivors are rescored.
    # Larger widens the approximate prescreen toward exact recall at more cost.
    knn_prescreen_multiplier: int = 4
    # lcm_recall candidate-scan BATCH SIZE. lcm_recall promises "all
    # conversations, all time", so it must NOT inherit the small
    # recency-truncating grep bound above (that structurally hides the oldest
    # memories). It used to be a hard bound, which made the promise false at
    # scale: at 185k vectors it scored only the 25k most-recent and recall for
    # ageing content went to zero (FINDING-F31 §2). The scan now covers the
    # WHOLE corpus and this value bounds only how many vectors are resident per
    # batch (a running top-k spans the batches), so it trades peak memory, not
    # coverage.
    recall_scan_rows: int = 25_000
    # Hard candidate cap for the lcm_recall scan; 0 = unlimited (the default:
    # cover everything). Set it only for a pathological corpus -- a capped scan
    # reports coverage='bounded' and discloses the scanned/total ratio, exactly
    # as the old recency window did.
    recall_scan_max_rows: int = 0
    # Optional hard latency budget for the lcm_recall scan, in seconds; 0 = no
    # early stop (the default). When set, a scan that overruns it stops between
    # batches and degrades to coverage='bounded' rather than silently paying an
    # unbounded cost. This is the ONLY thing that truncates a default scan.
    recall_scan_budget_s: float = 0.0
    # Per-arm RRF fusion weights for lcm_recall's 3-arm hybrid (fts/summary/chunk).
    # Down-weighting the weak FTS arm keeps naive equal-weight fusion from dragging
    # fused recall below its best (vector) arm — measured −21 R@5 on LongMemEval.
    # Override via LCM_RECALL_ARM_WEIGHTS ("fts=0.5,summary=1.0,chunk=1.0").
    recall_arm_weights: dict[str, float] = field(
        default_factory=lambda: dict(_DEFAULT_RECALL_ARM_WEIGHTS)
    )
    # Reference-strict delivery for detail='answer_ready' (FINDING-F35 §2): a hit
    # that cannot carry a truthful (store_id, char_start, char_end) source span is
    # never delivered as evidence; the next-ranked citable hit takes its slot and
    # the omission count is surfaced in provenance.answer_ready. ON by default --
    # delivering evidence the product cannot cite is a correctness defect, and the
    # consumers that validate references fail CLOSED on an unreferenced card, so a
    # single uncitable hit destroys the whole response. Set False only for a host
    # that renders recall without citations and wants summary hits back; disabled,
    # the answer_ready response is byte-identical to the pre-F35 delivery.
    recall_reference_strict: bool = True
    recall_delivery_unit: str = "hits"
    recall_delivery_order: str = "score"
    recall_hide_copies: str = "off"
    # Opt-in: model-called lcm_recall summary hits carry event_time_start/end,
    # the MIN/MAX host observed_at over all their source messages (never write
    # time). Default-off keeps every response byte-identical.
    recall_summary_event_time: bool = False
    recall_adjacent_reply: bool = False
    recall_snippet_window_hits: int = 0
    recall_extra_entries: int = 0
    recall_later_statements: int = 0
    # Preserve today's recency prior; 1.0 disables decay, including undated hits.
    recall_recency_floor: float = 0.5
    # Opt-in Porter-index grep and relevance ordering for an implicit-sort OR query.
    recall_grep_stemmed: bool = False
    # lcm_recall FTS anchor slot: with two or more arms, the FTS arm's best
    # message is kept inside the delivered window (at most one session evicted).
    # Evidence (#950): frozen LongMemEval-M LOCAL replay, R@10 0.898 -> 0.905 (470 q).
    # FTS-only (embeddings-off) output is unchanged; False restores the previous order.
    recall_fts_anchor: bool = True
    recall_min_sessions: int = 0
    recall_session_hints: bool = False
    recall_guidance: str = "v1"
    # -- Proactive memory injection (SPEC F, default-OFF) ---
    # At active-context assembly, embed the newest user message and run the
    # lcm_recall pipeline to surface cross-session memories the model would
    # otherwise have to lcm_recall by hand. Default-off => byte-identical
    # assembly; when disabled the whole path is skipped before any work.
    proactive_recall_enabled: bool = False
    # Relevance floor on lcm_recall's RRF/composite score (~0.014-0.05); a single
    # top-ranked arm hit is ~0.016, so this floor mainly drops ancient or
    # low-ranked hits. Reranking only reorders the bounded candidate window and
    # deliberately does not replace this score with Voyage's incompatible 0..1
    # relevance scale, so this threshold keeps the same meaning in both modes.
    proactive_recall_min_score: float = 0.01
    # Hard token budget for the single injected "relevant memories" block.
    proactive_recall_budget_tokens: int = 500
    # Optional embedding-provider override for the injection query only (e.g.
    # keep a local fastembed provider for the offline injection path even when
    # interactive search uses voyage). Empty => reuse the main provider/model.
    proactive_recall_provider: str = ""
    # Product-owned automatic evidence validation at the official
    # ``pre_llm_call`` seam. Default-off preserves the exact ordinary hook
    # context and performs no retrieval or computation work.
    preanswer_evidence_enabled: bool = False
    # Empty preserves the historical boolean-only behavior: when the master
    # flag is true it resolves to ``legacy_selective``. Explicit values are
    # off | legacy_selective | requirements_v1. The master flag remains the
    # default-off activation boundary.
    preanswer_evidence_mode: str = ""
    # Optional minimal semantic selector for code-derived closed operations.
    # It is independent and default-off; enabling pre-answer evidence alone
    # still performs only the provider-free session-bundle path.
    selective_compiler_enabled: bool = False
    selective_compiler_model: str = ""
    embedding_provider: str | None = None  # Resolved immediately in __post_init__.
    embedding_model: str = ""
    embedding_query_prefix: str = ""
    embedding_document_prefix: str = ""
    # Content-aware chunk policy for the raw-history chunk corpus:
    # conversational (default) | heads | full. Unknown values degrade to the
    # default in the chunker's normalize_content_policy.
    embedding_content_policy: str = "conversational"
    ollama_base_url: str = "http://127.0.0.1:11434"
    embedding_base_url: str = ""
    embedding_api_key_env: str = "LCM_EMBEDDING_API_KEY"
    embedding_query_timeout_s: float = 3.0
    # Dedicated deadline for lcm_recall. It fans out three sequential arms (FTS +
    # summary KNN + chunk KNN) plus fusion, hydration, and an optional rerank, so
    # it needs more headroom than lcm_grep's single-arm query deadline above
    # (which stays 3.0s). sprint-opt-2.
    recall_query_timeout_s: float = 8.0
    # Per-provider-operation deadline for bulk document embedding. This is
    # deliberately separate from the latency-sensitive query deadline; the
    # whole backfill invocation is additionally governed by
    # LCM_EMBEDDING_BACKFILL_BUDGET_S (0 = unlimited, checked between batches).
    embedding_backfill_timeout_s: float = 120.0
    # Voyage caps a single embeddings request at 1000 input items; document
    # batches split at this many items in addition to the token budget.
    embedding_max_batch_items: int = 1000
    # Share of Voyage's request limits for manual chunk backfill (0 = off).
    embedding_request_fill: float = 0.0
    # Sliding-window spend guard for the latency-sensitive QUERY embedding path
    # (resolve_provider(for_backfill=False)). The historical hardcoded default
    # was 60 calls / 60s window / 60s backoff -- a backfill-economy control that
    # silently gutted retrieval when a tight query loop (e.g. a benchmark firing
    # hundreds of query embeds in a minute) crossed 60 calls and every further
    # call was rejected pre-network with ProviderRateLimited (~9k tokens for 451
    # query embeds is negligible spend, so the low ceiling bought nothing). The
    # default is now generous; max_calls=0 disables the guard entirely. Backfill
    # keeps its own bulk contract (max_calls=0) and is unaffected.
    embedding_query_spend_max_calls: int = 600
    embedding_query_spend_window_seconds: float = 60.0
    embedding_query_spend_backoff_seconds: float = 60.0

    # -- Session carry-over ---
    # Depth retained after /new (-1 = all, 0 = nothing, 2 = keep d2+)
    new_session_retain_depth: int = 2
    # Safety gate: destructive `/lcm doctor clean apply` workflow is disabled by default.
    doctor_clean_apply_enabled: bool = False

    # -- Retention analysis ---
    # Read-only age threshold for `/lcm doctor retention archive`: a session's
    # fully summarized raw rows are reported as archive-eligible only after it
    # has been quiet for at least this many days. No mutation path ships with
    # this setting (docs/operator-guide.md).
    retention_archive_days: int = 30

    # -- Lifecycle GC ---
    # Enables automatic pruning of lifecycle rows for sessions that never
    # ingested any messages or nodes (gateway restart orphans, ephemeral
    # cron ticks, etc.).  Runs at session-start when the lifecycle table
    # exceeds ``empty_lifecycle_gc_threshold`` rows.
    empty_lifecycle_gc_enabled: bool = True
    # Number of lifecycle rows at which the GC pass fires.  Default 200
    # so fresh installs skip the work until enough churn has occurred.
    empty_lifecycle_gc_threshold: int = 200
    # Age guard for automatic lifecycle GC. Startup GC must not delete
    # recently-bound empty rows because another live engine may not have
    # ingested its first message yet. Set to 0 only in trusted/test
    # environments that intentionally want immediate empty-row pruning.
    empty_lifecycle_gc_max_age_hours: float | None = 24.0

    # -- Temporal rollups ---
    # Enabled by default; the engine's ingest/build hooks are flag-gated.
    temporal_rollups_enabled: bool = True
    rollup_daily_target_tokens: int = 5_000
    rollup_daily_max_tokens: int = 15_000
    rollup_aggregate_max_tokens: int = 20_000
    rollup_builds_per_pass: int = 2
    # Best-effort wall-clock budget checked between builds. A slow summarizer
    # may finish its current build and leave later rollups lagging until a future pass.
    rollup_maintenance_budget_ms: int = 5_000

    # -- Diagnostics ---
    # Field-level provenance for values loaded through from_env(). Manual
    # LCMConfig(...) instances leave this empty and status treats them as manual/default.
    config_sources: dict[str, str] = field(default_factory=dict)
    config_source_warnings: list[str] = field(default_factory=list)
    ignored_config_yaml_lcm_keys: list[str] = field(default_factory=list)

    # Appended for positional-constructor compatibility with every field that
    # predates native recovery. Keyword construction remains preferred.
    # Removed in v0.25.0; parsed and ignored.
    native_recovery: bool = False
    # #582: fit an over-window compress() result by dropping the oldest stored user turns (never a row).
    survival_fit: bool = True
    # Share of the model window the survival fit keeps free for the response and host overhead.
    survival_reserve: float = 0.15
    # #614: leaf summary target = min(max, max(min, int(source_tokens * ratio))); the L1 call
    # receives twice the target as max_tokens. Defaults reproduce the historical constants.
    leaf_target_ratio: float = 0.20
    leaf_target_min_tokens: int = 2_000
    leaf_target_max_tokens: int = 2_000
    # Summariser prompt version (#646): 1 = original prompts and 2x output
    # ceiling; 2 = v2 prompts, focus directives in the policy, 3x ceiling;
    # 3 = version 1 with name/value pairing rules at merge depths.
    # 4 and 5 record dated events and keep the original 2x ceiling.
    summary_prompt_version: int = 1
    # #787 slice 1: prepare leaf summaries off-turn and publish them at the threshold crossing.
    background_leaf_prep_enabled: bool = True
    # #787: the background preparation's own spend guard: at most this many summariser calls per window.
    background_leaf_prep_max_calls: int = 12
    background_leaf_prep_window_s: float = 600.0
    # #671 stub-first exit: a share of the threshold that lowers the exit's target to
    # min(threshold - leaf chunk, 0.95 x threshold, int(ratio x threshold)); 0 = the built-in target.
    stub_first_exit_target_ratio: float = 0.0
    # Shares of the model window. Zero disables the depth target or leaves the prefix ratio unset.
    depth_target_ratio: float = 0.60
    summary_prefix_target_ratio: float = 0.0
    # #48: absolute compaction trigger in tokens (0 = ratio-based). from_env() reads
    # LCM_ABSOLUTE_THRESHOLD_TOKENS, then config.yaml lcm.context_threshold_tokens.
    absolute_threshold_tokens: int = 0

    # Loader provenance only, not a user setting. Manual configs are explicit.
    embeddings_enabled_explicit: bool = True
    _embeddings_enabled_supplied: bool | None = field(default=None, repr=False)

    # Below this share of the model window, wait until turn start to compact. Zero disables deferral.
    # Appended last so positional LCMConfig(...) construction keeps every earlier field's position.
    turn_start_defer_ceiling: float = 0.0
    embedding_auto_catchup_enabled: bool = True
    event_time_dates: bool = True
    # #2924: the effective host idle limit, if enabled; appended last for the same reason.
    hermes_context_timeout_seconds: float = 0.0
    background_merge_prep_enabled: bool = True

    summary_input_stamps: bool = False
    summary_coverage_line: bool = False
    summary_time_zone: str = "UTC"
    summary_sender_platforms: str = DEFAULT_SUMMARY_SENDER_PLATFORMS
    # The history switches came after the summary fields; appended last for the same reason.
    recall_exact_rerun_enabled: bool = False
    rollup_paged_read_enabled: bool = True
    # The citation-date switch came after the history switches; appended last for the same reason.
    summary_citation_dates: bool = False
    rollup_builds_per_turn: int = 0  # Removed in v0.36.0; read and ignored.
    rollup_lookback_days: int = 90  # Removed in v0.36.0; read and ignored.
    summary_coverage_line_legacy: bool = False  # Appended for positional compatibility.
    rollup_from_first_level: bool | None = None  # None: on only for a store whose rollup tables this release made
    local_days: bool | None = None  # None: the days of the store's own zone, where it keeps one
    cover_notes_enabled: bool = False
    survival_fit_notice: str = "chat"  # #3432: "log" keeps the survival fit's one-time warning out of the chat
    recent_other_chats: bool = True  # lcm_recent also brings the other local chats, or this conversation's earlier sessions

    @staticmethod
    def _checked_summary_sender_platforms(raw: object, warnings: list[str]) -> str:
        invalid = "invalid LCM_SUMMARY_SENDER_PLATFORMS; using the default platforms"
        if not isinstance(raw, str):
            warnings.append(invalid)
            return DEFAULT_SUMMARY_SENDER_PLATFORMS
        platforms = _parse_pattern_list(raw.lower())
        if not platforms:
            warnings.append("empty LCM_SUMMARY_SENDER_PLATFORMS; using the default platforms")
            return DEFAULT_SUMMARY_SENDER_PLATFORMS
        if any(
            name != "*" and (
                not re.fullmatch(r"[a-z0-9_.-]{1,32}", name)
                or not re.search(r"[a-z]", name)
                or name in {"true", "false", "yes", "no", "on", "off", "none", "null"}
            )
            for name in platforms
        ):
            warnings.append(invalid)
            return DEFAULT_SUMMARY_SENDER_PLATFORMS
        return "*" if "*" in platforms else ",".join(platforms)

    @staticmethod
    def _checked_summary_zone(name: str, warnings: list[str]) -> str:
        if name != "UTC":
            try:
                ZoneInfo(name)
            except Exception:
                warnings.append(f"invalid LCM_SUMMARY_TIME_ZONE={name!r}; using UTC")
                return "UTC"
        return name

    def __post_init__(self):
        self.summary_time_zone = self._checked_summary_zone(self.summary_time_zone, self.config_source_warnings)
        self.summary_sender_platforms = self._checked_summary_sender_platforms(
            self.summary_sender_platforms, self.config_source_warnings,
        )
        self.turn_start_defer_ceiling = _parse_turn_start_defer_ceiling(
            self.turn_start_defer_ceiling, self, "turn_start_defer_ceiling", self.config_source_warnings,
        )
        # A copy keeps its consent marker; a copy reset to None is an omitted setting again.
        if self._embeddings_enabled_supplied is None or self.embeddings_enabled is None:
            self._embeddings_enabled_supplied = self.embeddings_enabled is not None
        model_only = not str(self.embedding_provider or "").strip() and bool(self.embedding_model)
        if not str(self.embedding_provider or "").strip():
            self.embedding_provider = "" if model_only else "fastembed"
        if self.embeddings_enabled is None:
            self.embeddings_enabled = not model_only and embedding_provider_id(normalize_embedding_provider(self.embedding_provider)) in {"", "fastembed"}

    @classmethod
    def from_env(cls) -> "LCMConfig":
        """Build config from environment variables (LCM_ prefix)."""
        env = lcm_env()
        pinned = env is not os.environ and bool(env.get("HERMES_HOME"))
        if pinned:
            _profile_envs[env["HERMES_HOME"]] = MappingProxyType(dict(env))
        c = cls()
        raw_provider = env.get("LCM_EMBEDDING_PROVIDER", "").strip()
        model_only = bool(env.get("LCM_EMBEDDING_MODEL", "").strip()) and not raw_provider
        if model_only:
            c.embedding_provider = ""  # A runtime model alone never selected a provider.
        # Invalid bools retain the historical OFF fallback and warning. The
        # flipped unset default belongs only to the local arm, never cloud consent.
        c.embeddings_enabled = (
            "LCM_EMBEDDINGS_ENABLED" not in env and not model_only
            and embedding_provider_id(normalize_embedding_provider(raw_provider or c.embedding_provider)) in {"", "fastembed"}
        )
        c.embeddings_enabled_explicit = env.get("LCM_EMBEDDINGS_ENABLED", "").strip().lower() in (
            "1", "true", "yes", "on", "0", "false", "no", "off")
        c._embeddings_enabled_supplied = c.embeddings_enabled_explicit
        c._absolute_threshold_tokens = env.get("LCM_ABSOLUTE_THRESHOLD_TOKENS", "") if pinned else None
        config_sources: dict[str, str] = {}
        config_source_warnings: list[str] = []

        def _record(field: str, source: str, warning: str | None = None) -> None:
            config_sources[field] = source
            if warning:
                config_source_warnings.append(warning)
            elif source == f"env:LCM_{field.upper()}":
                _warn_env_range(field, getattr(c, field), config_source_warnings)

        cfg_yaml = _load_hermes_config_yaml_for_env(env)
        raw_summary_fallback_models = lcm_env_get("LCM_SUMMARY_FALLBACK_MODELS")
        if raw_summary_fallback_models is not None:
            c.summary_fallback_models = _parse_pattern_list(raw_summary_fallback_models)

        # Select the defaults before parsing overrides, so explicit values win and invalid-value warnings
        # describe the settings actually used. Merge preparation needs the leaf worker.
        leaf = _PARSER_BY_TYPE[bool]("LCM_BACKGROUND_LEAF_PREP_ENABLED", None)
        merge = _PARSER_BY_TYPE[bool]("LCM_BACKGROUND_MERGE_PREP_ENABLED", None)
        if leaf is True or (leaf is None and merge is True):
            c.background_leaf_prep_enabled = True
            config_sources["background_leaf_prep_enabled"] = "env:LCM_" + (
                "BACKGROUND_LEAF_PREP_ENABLED" if leaf else "BACKGROUND_MERGE_PREP_ENABLED")
        elif leaf is False:
            c.background_leaf_prep_enabled = False
        elif c.background_leaf_prep_enabled:
            model = env.get("LCM_SUMMARY_MODEL", c.summary_model)
            c._preparation_off_reason = _preparation_hold(cfg_yaml, model, c.summary_fallback_models, env)
            c.background_leaf_prep_enabled = not c._preparation_off_reason
        if not c.background_leaf_prep_enabled:
            c.background_merge_prep_enabled = False
            c.leaf_chunk_tokens = 24_000
            c.depth_target_ratio = 0.0
            c.background_leaf_prep_max_calls = 8

        prefix_yaml = cfg_yaml.get("lcm", {}) if isinstance(cfg_yaml, dict) else {}
        raw_floor = env.get("LCM_RECALL_RECENCY_FLOOR", "").strip()
        floor_value = raw_floor or (prefix_yaml.get("recall_recency_floor", c.recall_recency_floor)
                                   if isinstance(prefix_yaml, dict) else c.recall_recency_floor)
        floor_source = "env:LCM_RECALL_RECENCY_FLOOR" if raw_floor else (
            "config_yaml:lcm.recall_recency_floor" if isinstance(prefix_yaml, dict)
            and "recall_recency_floor" in prefix_yaml else "default")
        warning_count = len(config_source_warnings)
        c.recall_recency_floor = _recall_recency_floor(
            floor_value, warnings=config_source_warnings, allow_string=bool(raw_floor),
            source="env LCM_RECALL_RECENCY_FLOOR" if raw_floor else "config.yaml lcm.recall_recency_floor",
        )
        _record("recall_recency_floor", floor_source
                if len(config_source_warnings) == warning_count else "default")
        _record("recall_grep_stemmed", "default")

        for name in ("embedding_query_prefix", "embedding_document_prefix"):
            if isinstance(prefix_yaml, dict) and isinstance(prefix_yaml.get(name), str):
                setattr(c, name, prefix_yaml[name])

        if isinstance(prefix_yaml, dict) and "recall_adjacent_reply" in prefix_yaml:
            value = prefix_yaml["recall_adjacent_reply"]
            if isinstance(value, bool):
                c.recall_adjacent_reply = value
            else:
                config_source_warnings.append("invalid config.yaml lcm.recall_adjacent_reply ignored; expected bool")

        for name, expected in (("recall_guidance", "v1, v2 or look"), ("recall_session_hints", "bool"),
                               ("recall_grep_stemmed", "bool")):
            key = "LCM_" + name.upper()
            raw = env.get(key, "").strip()
            value = raw or (prefix_yaml.get(name, getattr(c, name)) if isinstance(prefix_yaml, dict) else getattr(c, name))
            source = f"env:{key}" if raw else (f"config_yaml:lcm.{name}"
                if isinstance(prefix_yaml, dict) and name in prefix_yaml else "default")
            if expected == "bool" and raw:
                value = _PARSER_BY_TYPE[bool](key, None)
            if name == "recall_guidance" and isinstance(value, str):
                value = value.strip().lower()
            valid = isinstance(value, bool) if expected == "bool" else value in ("v1", "v2", "look")
            setattr(c, name, value if valid else getattr(cls, name))
            if raw or source != "default":
                _record(name, source if valid else "default", None if valid else
                        f"invalid {'env ' + key if raw else 'config.yaml lcm.' + name} ignored; expected {expected}")

        window_hits = prefix_yaml.get("recall_snippet_window_hits", 0) if isinstance(prefix_yaml, dict) else 0
        window_env = env.get("LCM_RECALL_SNIPPET_WINDOW_HITS", "")
        window_source = (
            "env:LCM_RECALL_SNIPPET_WINDOW_HITS" if window_env.strip()
            else "config_yaml:lcm.recall_snippet_window_hits"
            if isinstance(prefix_yaml, dict) and "recall_snippet_window_hits" in prefix_yaml else "default"
        )
        warning_count = len(config_source_warnings)
        c.recall_snippet_window_hits = _recall_snippet_window_hits(
            window_env if window_env.strip() else window_hits, warnings=config_source_warnings,
            allow_string=bool(window_env.strip()),
            source="env LCM_RECALL_SNIPPET_WINDOW_HITS" if window_env.strip()
            else "config.yaml lcm.recall_snippet_window_hits",
        )
        _record("recall_snippet_window_hits", window_source
                if len(config_source_warnings) == warning_count else "default")

        window_hits = prefix_yaml.get("recall_extra_entries", 0) if isinstance(prefix_yaml, dict) else 0
        window_env = env.get("LCM_RECALL_EXTRA_ENTRIES", "")
        window_source = (
            "env:LCM_RECALL_EXTRA_ENTRIES" if window_env.strip()
            else "config_yaml:lcm.recall_extra_entries"
            if isinstance(prefix_yaml, dict) and "recall_extra_entries" in prefix_yaml else "default"
        )
        warning_count = len(config_source_warnings)
        c.recall_extra_entries = _recall_extra_entries(
            window_env if window_env.strip() else window_hits, warnings=config_source_warnings,
            allow_string=bool(window_env.strip()),
            source="env LCM_RECALL_EXTRA_ENTRIES" if window_env.strip()
            else "config.yaml lcm.recall_extra_entries",
        )
        _record("recall_extra_entries", window_source
                if len(config_source_warnings) == warning_count else "default")

        window_hits = prefix_yaml.get("recall_later_statements", 0) if isinstance(prefix_yaml, dict) else 0
        window_env = env.get("LCM_RECALL_LATER_STATEMENTS", "")
        window_source = (
            "env:LCM_RECALL_LATER_STATEMENTS" if window_env.strip()
            else "config_yaml:lcm.recall_later_statements"
            if isinstance(prefix_yaml, dict) and "recall_later_statements" in prefix_yaml else "default"
        )
        warning_count = len(config_source_warnings)
        c.recall_later_statements = _recall_later_statements(
            window_env if window_env.strip() else window_hits, warnings=config_source_warnings,
            allow_string=bool(window_env.strip()),
            source="env LCM_RECALL_LATER_STATEMENTS" if window_env.strip()
            else "config.yaml lcm.recall_later_statements",
        )
        _record("recall_later_statements", window_source
                if len(config_source_warnings) == warning_count else "default")

        raw_floor = env.get("LCM_RECALL_MIN_SESSIONS", "").strip()
        floor_value = raw_floor or (prefix_yaml.get("recall_min_sessions", 0)
                                   if isinstance(prefix_yaml, dict) else 0)
        floor_source = "env:LCM_RECALL_MIN_SESSIONS" if raw_floor else (
            "config_yaml:lcm.recall_min_sessions" if isinstance(prefix_yaml, dict)
            and "recall_min_sessions" in prefix_yaml else "default")
        try:
            if isinstance(floor_value, bool) or (
                    isinstance(floor_value, float) and not floor_value.is_integer()):
                raise ValueError
            c.recall_min_sessions = max(0, min(10, int(floor_value)))
        except (ValueError, TypeError, OverflowError):
            _record("recall_min_sessions", "default", "invalid recall_min_sessions ignored; expected int")
        else:
            _record("recall_min_sessions", floor_source)

        for spec in ENV_FIELD_SPECS:  # A removed setting that config.yaml could hold is still read from there.
            if not spec.removed or spec.name not in _SUPPORTED_LCM_CONFIG_YAML_KEYS:
                continue
            value, source = getattr(c, spec.name), "default"
            if isinstance(prefix_yaml, dict) and type(prefix_yaml.get(spec.name)) is spec.py_type:
                value, source = prefix_yaml[spec.name], f"config_yaml:lcm.{spec.name}"
            if env.get(spec.env_key, "").strip():
                value, source = _PARSER_BY_TYPE[spec.py_type](spec.env_key, value), f"env:{spec.env_key}"
            setattr(c, spec.name, value)
            if source != "default" or spec.py_type is int:  # The numbers always had an entry in the status.
                _record(spec.name, source)

        c.ignored_config_yaml_lcm_keys = _ignored_lcm_config_yaml_keys(cfg_yaml, env=env)

        for name in ("large_output_active_replay_stub_threshold_tokens",
                     "large_output_active_replay_stub_aged_threshold_tokens"):
            default = getattr(c, name)
            raw, source = _lcm_config_string_with_source("LCM_" + name.upper(), name, str(default), env=env)
            warning = None
            try:
                value = int(raw)
                if value < 500 and not (value == 0 and "_aged_" in name):
                    raise ValueError("below floor")
            except (ValueError, TypeError):
                value, source = default, "default"
                warning = f"invalid {name} ignored; use at least 500 tokens (aged 0 inherits first-sight)"
            setattr(c, name, value)
            _record(name, f"env:LCM_{name.upper()}" if source == "env" else source, warning)

        # Source-tracked fields (provenance recording and/or a computed default)
        # stay explicit; the uniform loop below skips them.
        c.fresh_tail_count, source, warning = _parse_int_env_with_source(
            "LCM_FRESH_TAIL_COUNT", c.fresh_tail_count
        )
        _record("fresh_tail_count", source, warning)
        c.fresh_tail_max_tokens, source, warning = _parse_int_env_with_source(
            "LCM_FRESH_TAIL_MAX_TOKENS", c.fresh_tail_max_tokens
        )
        c.fresh_tail_max_tokens = max(0, c.fresh_tail_max_tokens)
        _record("fresh_tail_max_tokens", source, warning)
        c.leaf_chunk_tokens, source, warning = _parse_int_env_with_source(
            "LCM_LEAF_CHUNK_TOKENS", c.leaf_chunk_tokens
        )
        _record("leaf_chunk_tokens", source, warning)
        # #614 leaf summary target; an out-of-range value falls back to its default with a warning.
        c.leaf_target_ratio, source, warning = _parse_float_env_with_source(
            "LCM_LEAF_TARGET_RATIO", c.leaf_target_ratio
        )
        if not 0 < c.leaf_target_ratio <= 1:
            warning = f"invalid env LCM_LEAF_TARGET_RATIO={c.leaf_target_ratio!r} ignored (must be > 0 and <= 1)"
            c.leaf_target_ratio, source = LCMConfig.leaf_target_ratio, "default"
        _record("leaf_target_ratio", source, warning)
        c.leaf_target_min_tokens, min_source, warning = _parse_int_env_with_source(
            "LCM_LEAF_TARGET_MIN_TOKENS", c.leaf_target_min_tokens
        )
        if c.leaf_target_min_tokens < 1:
            warning = f"invalid env LCM_LEAF_TARGET_MIN_TOKENS={c.leaf_target_min_tokens!r} ignored (must be >= 1)"
            c.leaf_target_min_tokens, min_source = LCMConfig.leaf_target_min_tokens, "default"
        _record("leaf_target_min_tokens", min_source, warning)
        c.leaf_target_max_tokens, source, warning = _parse_int_env_with_source(
            "LCM_LEAF_TARGET_MAX_TOKENS", c.leaf_target_max_tokens
        )
        if c.leaf_target_max_tokens < c.leaf_target_min_tokens and source != "default":
            warning = (f"invalid env LCM_LEAF_TARGET_MAX_TOKENS={c.leaf_target_max_tokens!r} ignored "
                       f"(must be >= leaf_target_min_tokens={c.leaf_target_min_tokens})")
            c.leaf_target_max_tokens, source = LCMConfig.leaf_target_max_tokens, "default"
        _record("leaf_target_max_tokens", source, warning)
        if c.leaf_target_max_tokens < c.leaf_target_min_tokens:
            # Only the minimum was set, above the default maximum: the minimum is the offending key.
            _record("leaf_target_min_tokens", "default",
                    f"invalid env LCM_LEAF_TARGET_MIN_TOKENS={c.leaf_target_min_tokens!r} ignored "
                    f"(must be <= leaf_target_max_tokens={c.leaf_target_max_tokens}; "
                    "set LCM_LEAF_TARGET_MAX_TOKENS to raise the maximum)")
            c.leaf_target_min_tokens = LCMConfig.leaf_target_min_tokens
        if (config_sources.get("leaf_target_ratio") == "env:LCM_LEAF_TARGET_RATIO"
                and c.leaf_target_min_tokens == c.leaf_target_max_tokens):
            config_source_warnings.append(
                "LCM_LEAF_TARGET_RATIO has no effect while the minimum equals the maximum; "
                "set LCM_LEAF_TARGET_MAX_TOKENS")
        context_default, context_source, floor_warning = _hermes_compression_threshold_with_source_and_warning(
            c.context_threshold, env=env
        )
        c.context_threshold, source, warning = _parse_float_env_with_source(
            "LCM_CONTEXT_THRESHOLD",
            context_default,
            default_source=context_source,
        )
        _record("context_threshold", source, warning)
        if source == _FLOORED_COMPRESSION_THRESHOLD_SOURCE and floor_warning:
            config_source_warnings.append(floor_warning)
        c.absolute_threshold_tokens, source, warning = _lcm_absolute_threshold_tokens_with_source(
            c.absolute_threshold_tokens, env.get("LCM_ABSOLUTE_THRESHOLD_TOKENS"), env=env
        )
        _record("absolute_threshold_tokens", source, warning)
        # Per-model threshold overrides: load from lcm.model_thresholds in
        # config.yaml, then LCM_MODEL_THRESHOLDS env var (comma-separated
        # key:value pairs). Env overrides config.yaml.
        c.model_thresholds = _load_model_thresholds_from_yaml(env=env)
        _raw_env_thresholds = lcm_env_get("LCM_MODEL_THRESHOLDS")
        if _raw_env_thresholds is not None:
            c.model_thresholds = _parse_model_thresholds_env(
                _raw_env_thresholds, warnings=config_source_warnings
            )
        c.codex_gpt55_autoraise_enabled, source = _hermes_codex_gpt55_autoraise_with_source(
            c.codex_gpt55_autoraise_enabled, env=env
        )
        _record("codex_gpt55_autoraise_enabled", source)
        c.summary_spend_max_calls, source, warning = _parse_int_env_with_source(
            "LCM_SUMMARY_SPEND_MAX_CALLS",
            c.summary_spend_max_calls,
        )
        _record("summary_spend_max_calls", source, warning)
        c.summary_spend_window_seconds, source, warning = _parse_float_env_with_source(
            "LCM_SUMMARY_SPEND_WINDOW_SECONDS",
            c.summary_spend_window_seconds,
        )
        _record("summary_spend_window_seconds", source, warning)
        c.summary_spend_backoff_seconds, source, warning = _parse_float_env_with_source(
            "LCM_SUMMARY_SPEND_BACKOFF_SECONDS",
            c.summary_spend_backoff_seconds,
        )
        _record("summary_spend_backoff_seconds", source, warning)
        c.summary_reasoning_effort, source, warning = _lcm_reasoning_effort_with_source(
            "LCM_SUMMARY_REASONING_EFFORT", "summary_reasoning_effort", c.summary_reasoning_effort, env=env
        )
        _record("summary_reasoning_effort", source, warning)
        c.expansion_reasoning_effort, source, warning = _lcm_reasoning_effort_with_source(
            "LCM_EXPANSION_REASONING_EFFORT", "expansion_reasoning_effort", c.expansion_reasoning_effort, env=env
        )
        _record("expansion_reasoning_effort", source, warning)
        summary_timeout_default, summary_timeout_source = _hermes_auxiliary_compression_timeout_ms_with_source(
            c.summary_timeout_ms, env=env
        )
        c.summary_timeout_ms, source, warning = _parse_int_env_with_source(
            "LCM_SUMMARY_TIMEOUT_MS",
            summary_timeout_default,
            default_source=summary_timeout_source,
        )
        _record("summary_timeout_ms", source, warning)
        c.hermes_context_timeout_seconds, source = _hermes_context_timeout_seconds_with_source(env=env)
        _record("hermes_context_timeout_seconds", source)
        c.summary_prompt_version, source, warning = _parse_int_env_with_source(
            "LCM_SUMMARY_PROMPT_VERSION", c.summary_prompt_version
        )
        if c.summary_prompt_version not in (1, 2, 3, 4, 5):
            warning = f"unsupported env LCM_SUMMARY_PROMPT_VERSION={c.summary_prompt_version!r} ignored; using 1"
            c.summary_prompt_version, source = 1, "default"
        _record("summary_prompt_version", source, warning)
        # #671 stub-first exit target; an out-of-range value falls back to the built-in target with a warning.
        c.stub_first_exit_target_ratio, source, warning = _parse_float_env_with_source(
            "LCM_STUB_FIRST_EXIT_TARGET_RATIO", c.stub_first_exit_target_ratio
        )
        if not 0 <= c.stub_first_exit_target_ratio <= 1:
            warning = (f"invalid env LCM_STUB_FIRST_EXIT_TARGET_RATIO={c.stub_first_exit_target_ratio!r} ignored "
                       "(must be >= 0 and <= 1)")
            c.stub_first_exit_target_ratio, source = LCMConfig.stub_first_exit_target_ratio, "default"
        _record("stub_first_exit_target_ratio", source, warning)
        fill_key = "LCM_EMBEDDING_REQUEST_FILL"
        c.embedding_request_fill, source, warning = _parse_float_env_with_source(
            fill_key, c.embedding_request_fill
        )
        if not 0 <= c.embedding_request_fill <= 1:
            warning = (f"invalid env {fill_key}={c.embedding_request_fill!r} ignored "
                       "(must be >= 0 and <= 1)")
            c.embedding_request_fill, source = LCMConfig.embedding_request_fill, "default"
        _record("embedding_request_fill", source, warning)
        for name, key in (
            ("depth_target_ratio", "LCM_DEPTH_TARGET_RATIO"),
            ("summary_prefix_target_ratio", "LCM_SUMMARY_PREFIX_TARGET_RATIO"),
        ):
            default = getattr(c, name)
            ratio, source, warning = _parse_float_env_with_source(key, default)
            if not 0 <= ratio < 1:
                warning = f"invalid env {key}={ratio!r} ignored (must be >= 0 and < 1)"
                ratio, source = default, "default"
            setattr(c, name, ratio)
            _record(name, source, warning)

        # Every other scalar LCM_* override is applied uniformly from the spec.
        for spec in ENV_FIELD_SPECS:
            if spec.name in _SOURCE_TRACKED_ENV_FIELDS:
                continue
            parser = _PARSER_BY_TYPE[spec.py_type]
            default = getattr(c, spec.name)
            warning_count = len(config_source_warnings)
            if spec.py_type is str:
                value = parser(spec.env_key, default)
                if lcm_env_get(spec.env_key) is not None:
                    _warn_env_choice(spec.name, value, config_source_warnings)
            else:
                value = parser(spec.env_key, default, warnings=config_source_warnings)
                if lcm_env_get(spec.env_key, "").strip() and len(config_source_warnings) == warning_count:
                    _warn_env_range(spec.name, value, config_source_warnings)
            setattr(c, spec.name, value)
            if value is True and spec.name in ENV_FIELD_DEPRECATIONS:
                _since, removal = ENV_FIELD_DEPRECATIONS[spec.name]
                config_source_warnings.append(
                    f"deprecated: {spec.env_key} is set; this experiment is removed in {removal} (#1246). "
                    "Until then it behaves as before."
                )

        c.summary_time_zone = c._checked_summary_zone(c.summary_time_zone, config_source_warnings)
        sender_platform_source = None
        warning_count = len(config_source_warnings)
        if "LCM_SUMMARY_SENDER_PLATFORMS" in env:
            sender_platform_source = "env:LCM_SUMMARY_SENDER_PLATFORMS"
        elif isinstance(prefix_yaml, dict) and "summary_sender_platforms" in prefix_yaml:
            sender_platform_source = "config_yaml:lcm.summary_sender_platforms"
            raw_platforms = prefix_yaml["summary_sender_platforms"]
            if isinstance(raw_platforms, str):
                c.summary_sender_platforms = raw_platforms
            else:
                config_source_warnings.append("invalid config.yaml lcm.summary_sender_platforms; expected a string")
        c.summary_sender_platforms = c._checked_summary_sender_platforms(
            c.summary_sender_platforms, config_source_warnings,
        )
        if sender_platform_source:
            _record("summary_sender_platforms", sender_platform_source
                    if len(config_source_warnings) == warning_count else "default")
        if c.summary_prompt_version in (4, 5) and not c.summary_input_stamps:
            config_source_warnings.append(
                "LCM_SUMMARY_PROMPT_VERSION 4 and 5 expect LCM_SUMMARY_INPUT_STAMPS=true; "
                "without it the summariser is not told the current date"
            )
        if c.summary_citation_dates and (
            not c.summary_coverage_line or not c.summary_input_stamps or c.summary_prompt_version not in (4, 5)
        ):
            config_source_warnings.append(
                "LCM_SUMMARY_CITATION_DATES has no effect unless LCM_SUMMARY_COVERAGE_LINE=true, "
                "LCM_SUMMARY_INPUT_STAMPS=true and LCM_SUMMARY_PROMPT_VERSION is 4 or 5"
            )

        # Validate after the scalar loop so the configured survival reserve is available.
        defer_key = "LCM_TURN_START_DEFER_CEILING"
        if defer_key in env:
            warning_count = len(config_source_warnings)
            c.turn_start_defer_ceiling = _parse_turn_start_defer_ceiling(
                env[defer_key], c, f"env {defer_key}", config_source_warnings,
            )
            source = f"env:{defer_key}" if len(config_source_warnings) == warning_count else "default"
            _record("turn_start_defer_ceiling", source)

        c.recall_delivery_unit = c.recall_delivery_unit.strip().lower()
        if c.recall_delivery_unit not in ("hits", "session"):
            c.recall_delivery_unit = "hits"
        c.recall_delivery_order = c.recall_delivery_order.strip().lower()
        if c.recall_delivery_order not in ("score", "time"):
            c.recall_delivery_order = "score"
        c.recall_hide_copies = c.recall_hide_copies.strip().lower()
        if c.recall_hide_copies not in ("off", "all"):
            c.recall_hide_copies = "off"
        c.survival_fit_notice = c.survival_fit_notice.strip().lower()
        if c.survival_fit_notice not in ("chat", "log"):
            c.survival_fit_notice = "chat"
        # The environment (applied above) wins; otherwise lcm.recall_summary_event_time.
        raw, source = _lcm_config_string_with_source(
            "LCM_RECALL_SUMMARY_EVENT_TIME", "recall_summary_event_time", "", env=env)
        if source.startswith("config_yaml:"):
            normalized = raw.strip().lower()
            if normalized in ("1", "true", "yes", "on", "0", "false", "no", "off"):
                c.recall_summary_event_time = normalized in ("1", "true", "yes", "on")
                _record("recall_summary_event_time", source)
            else:
                _record("recall_summary_event_time", "default",
                        f"invalid {source[len('config_yaml:'):]}={raw!r} ignored; using false")

        # Pattern-list overrides carry a source sidecar and stay explicit.
        raw_sensitive_patterns = lcm_env_get("LCM_SENSITIVE_PATTERNS")
        if raw_sensitive_patterns is not None:
            c.sensitive_patterns = _parse_pattern_list(raw_sensitive_patterns)
            c.sensitive_patterns_source = "env"
        raw_max_age = lcm_env_get("LCM_EMPTY_LIFECYCLE_GC_MAX_AGE_HOURS")
        if raw_max_age is not None:
            try:
                c.empty_lifecycle_gc_max_age_hours = float(raw_max_age)
            except (TypeError, ValueError):
                _warn_invalid_env(
                    config_source_warnings, "LCM_EMPTY_LIFECYCLE_GC_MAX_AGE_HOURS",
                    raw_max_age, c.empty_lifecycle_gc_max_age_hours,
                )

        raw_arm_weights = lcm_env_get("LCM_RECALL_ARM_WEIGHTS")
        if raw_arm_weights is not None:
            c.recall_arm_weights = _parse_arm_weights(
                raw_arm_weights, _DEFAULT_RECALL_ARM_WEIGHTS, warnings=config_source_warnings
            )

        raw_ignore = lcm_env_get("LCM_IGNORE_SESSION_PATTERNS")
        if raw_ignore is not None:
            c.ignore_session_patterns = _parse_pattern_list(raw_ignore)
            c.ignore_session_patterns_source = "env"

        raw_stateless = lcm_env_get("LCM_STATELESS_SESSION_PATTERNS")
        if raw_stateless is not None:
            c.stateless_session_patterns = _parse_pattern_list(raw_stateless)
            c.stateless_session_patterns_source = "env"

        raw_ignore_messages = lcm_env_get("LCM_IGNORE_MESSAGE_PATTERNS")
        if raw_ignore_messages is not None:
            c.ignore_message_patterns = _parse_pattern_list(raw_ignore_messages)
            c.ignore_message_patterns_source = "env"

        if not raw_provider and not model_only:
            c.embedding_provider = "fastembed"
        c.config_sources = config_sources
        c.config_source_warnings = config_source_warnings
        return c


_REMOVED_SETTINGS_WARNED: set[str] = set()


def warn_removed_settings(config: LCMConfig) -> None:
    """One log line per process for each removed setting that is not at its default; the value is ignored."""
    for spec in ENV_FIELD_SPECS:
        default = getattr(LCMConfig, spec.name, None)
        if spec.removed and spec.env_key not in _REMOVED_SETTINGS_WARNED and getattr(config, spec.name, default) != default:
            _REMOVED_SETTINGS_WARNED.add(spec.env_key)
            logger.warning("%s was removed in %s and has no effect", spec.env_key, spec.removed)
